"""Verovio + resvg_py Multi-Label SVG renderer for dieza-unet-v7+.

Renders MusicXML (.xml / .mxl) scores in-process via Verovio, isolates every SVG leaf
drawing element via ``display="none"`` (matching C:\\go\\dieza-omr\\go\\internal\\ml\\synthsvg.go
1:1 for classes 0..23 and extending to v7 classes 24..31), and extracts:
  - Grayscale engraving image (uint8 [H, W], white=255, black=0)
  - 32-class Multi-Label uint32 [H, W] bitmask (preserving all symbol overlaps)
  - Head 2 geometry targets (slur/tie endpoints + nearest notehead targets, stem_up/stem_down masks)
  - Head 3 text boxes + ground-truth strings + kind + estimated interline_px
"""

from __future__ import annotations

import io
import math
import os
import pathlib
import random
import re
import unicodedata
import zipfile
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import resvg_py
import verovio
from lxml import etree
from PIL import Image
from scipy import ndimage

from dieza_unet_v7.constants import TARGET_INTERLINE, V7_CLASSES
from dieza_unet_v7.data.xml_cyrillic import (
    _find_mxl_rootfile,
    inject_lyrics_into_musicxml,
    validate_choral_text,
)

# Silence noisy Verovio stdout/stderr warnings during batch rendering
verovio.enableLog(verovio.LOG_OFF)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(V7_CLASSES)}

# Vendored open-license TTF/OTF directory (Tinos, PT Serif, DejaVu Serif, Charis SIL, Leipzig, Bravura)
DEFAULT_FONT_DIR: pathlib.Path = pathlib.Path(__file__).resolve().parents[1] / "fonts"

# Supported SMuFL engraving fonts in Verovio
MUSIC_FONTS: tuple[str, ...] = ("Leipzig", "Bravura", "Leland", "Gootville", "Petaluma")
BUNDLED_MUSIC_FONTS: tuple[str, ...] = ("Leipzig", "Bravura")
_MUSIC_FONT_NAMES_LOWER: frozenset[str] = frozenset(f.lower() for f in MUSIC_FONTS)

# Open-license vendored text font variations for deterministic choral typography diversity (U-01)
TEXT_FONT_PRESETS: tuple[str | None, ...] = (
    None,
    "Tinos",
    "PT Serif",
    "DejaVu Serif",
    "Charis SIL",
    "Tinos italic",
    "PT Serif bold",
    "DejaVu Serif italic",
    "Charis SIL bold",
    "Tinos bold italic",
    "PT Serif italic",
    "DejaVu Serif bold",
)

# Map legacy/proprietary serif requests to metric-compatible vendored OFL fallbacks
_FONT_FAMILY_FALLBACKS: dict[str, str] = {
    "times new roman": "Tinos",
    "times": "Tinos",
    "liberation serif": "Tinos",
    "georgia": "PT Serif",
    "serif": "Tinos",
}

DEFAULT_SVG_ADDITIONAL_ATTRIBUTES: tuple[str, ...] = (
    "slur@startid",
    "slur@endid",
    "tie@startid",
    "tie@endid",
    "staff@n",
)

# Elements that are non-drawing containers/metadata (skip entire subtree)
_SKIP_TAGS: frozenset[str] = frozenset({"defs", "style", "desc", "title", "metadata"})

# SVG leaf drawing elements (matching synthsvg.go)
_DRAW_TAGS: frozenset[str] = frozenset(
    {"path", "use", "rect", "polygon", "polyline", "ellipse", "circle", "text", "line"}
)

# SMuFL glyph codepoints for C-clefs (class 30: ClefC)
_CLEF_C_GLYPHS: frozenset[str] = frozenset({"E05C", "E05D", "E05E", "E05F", "E060", "E061"})
_CLEF_G_GLYPHS: frozenset[str] = frozenset(
    {"E050", "E051", "E052", "E053", "E054", "E055", "E056", "E057"}
)
_CLEF_F_GLYPHS: frozenset[str] = frozenset({"E062", "E063", "E064", "E065", "E066"})

# SMuFL dynamic glyphs (E520..E53D) -> canonical OCR text string
_SMUFL_DYNAMIC_TEXT: dict[str, str] = {
    "E520": "p",
    "E521": "m",
    "E522": "f",
    "E523": "r",
    "E524": "s",
    "E525": "z",
    "E526": "n",
    "E527": "pppppp",
    "E528": "ppppp",
    "E529": "pppp",
    "E52A": "ppp",
    "E52B": "pp",
    "E52C": "mp",
    "E52D": "mf",
    "E52E": "pf",
    "E52F": "ff",
    "E530": "fff",
    "E531": "ffff",
    "E532": "fffff",
    "E533": "ffffff",
    "E534": "fp",
    "E535": "fz",
    "E536": "sf",
    "E537": "sfp",
    "E538": "sfpp",
    "E539": "sfz",
    "E53A": "sfzp",
    "E53B": "sffz",
    "E53C": "rf",
    "E53D": "rfz",
}

# Characters with upper diacritics for Class 31 (TextDiacritic / T-yo supervision)
_EXPLICIT_DIACRITIC_CHARS: frozenset[str] = frozenset("ёЁйЙіІЇїЎў")

_SVG_NS = "http://www.w3.org/2000/svg"
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_TRANSFORM_RE = re.compile(r"(translate|scale)\s*\(([^)]*)\)")
_PATH_CMD_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_STAFF_LINE_RE = re.compile(
    r"M\s*([-+]?\d+(?:\.\d+)?)[,\s]+([-+]?\d+(?:\.\d+)?)\s*L\s*([-+]?\d+(?:\.\d+)?)[,\s]+([-+]?\d+(?:\.\d+)?)"
)

_MAX_RASTER_PIXELS = 16_000_000
# Endpoint-to-notehead distance ceilings (in interline units) grounded against Verovio output (U-02):
# normal/chord anchors are ~0.7–2.4 IL, steep 2-octave stem-side slurs reach ~4.3 IL,
# while cross-system broken arcs sit >= 12 IL away (242–996 px at IL=20).
_MAX_SPANNING_ENDPOINT_DIST_IL = 6.0
_MAX_REF_ENDPOINT_DIST_IL = 8.0


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _get_href(elem: etree._Element) -> str:
    return elem.get("href") or elem.get(_XLINK_HREF) or ""


def _parse_length(val: str | None) -> float:
    if not val:
        return 0.0
    m = _NUM_RE.search(val)
    return float(m.group(0)) if m else 0.0


def _has_upper_diacritic(ch: str) -> bool:
    if ch in _EXPLICIT_DIACRITIC_CHARS:
        return True
    if not ch or ord(ch) < 128:
        return False
    decomp = unicodedata.normalize("NFD", ch)
    if len(decomp) <= 1:
        return False
    # Exclude combining marks placed below letters: comma below (U+0326, Romanian ȘșȚț),
    # cedilla (U+0327), ogonek (U+0328), and Greek ypogegrammeni / iota subscript (U+0345).
    for c in decomp[1:]:
        if unicodedata.combining(c) and c not in ("\u0326", "\u0327", "\u0328", "\u0345"):
            return True
    return False


def _contains_greek(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if 0x0370 <= code <= 0x03FF or 0x1F00 <= code <= 0x1FFF:
            return True
    return False


def _normalize_text_for_choral(text: str) -> str:
    replacements = {
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2212": "-",
        "\u015e": "\u0218",  # obsolete Romanian Ş -> Ș
        "\u015f": "\u0219",  # obsolete Romanian ş -> ș
        "\u0162": "\u021a",  # obsolete Romanian Ţ -> Ț
        "\u0163": "\u021b",  # obsolete Romanian ţ -> ț
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return " ".join(text.split()).strip()


def _parse_transform(attr: str | None) -> tuple[float, float, float, float]:
    """Parse SVG translate/scale transform into (tx, ty, sx, sy)."""
    tx, ty, sx, sy = 0.0, 0.0, 1.0, 1.0
    if not attr:
        return tx, ty, sx, sy
    for kind, body in _TRANSFORM_RE.findall(attr):
        nums = [float(x) for x in _NUM_RE.findall(body)]
        if kind == "translate" and nums:
            dx = nums[0]
            dy = nums[1] if len(nums) > 1 else 0.0
            tx += dx * sx
            ty += dy * sy
        elif kind == "scale" and nums:
            fx = nums[0]
            fy = nums[1] if len(nums) > 1 else fx
            sx *= fx
            sy *= fy
    return tx, ty, sx, sy


def _compose_transform(
    parent: tuple[float, float, float, float],
    local: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ptx, pty, psx, psy = parent
    ltx, lty, lsx, lsy = local
    return (ptx + psx * ltx, pty + psy * lty, psx * lsx, psy * lsy)


def _apply_transform(
    t: tuple[float, float, float, float],
    x: float,
    y: float,
) -> tuple[float, float]:
    tx, ty, sx, sy = t
    return tx + sx * x, ty + sy * y


@lru_cache(maxsize=4)
def get_available_verovio_fonts(resource_path: str | None = None) -> frozenset[str]:
    """Discover SMuFL music fonts actually bundled with the installed Verovio resource directory."""
    roots: list[pathlib.Path] = []
    if resource_path:
        roots.append(pathlib.Path(resource_path))
    roots.append(pathlib.Path(verovio.__file__).resolve().parent / "data")

    found: set[str] = set()
    for base in roots:
        fonts_dir = base / "fonts"
        if not fonts_dir.is_dir():
            continue
        for p in fonts_dir.iterdir():
            if not p.is_file():
                continue
            stem = p.stem
            if (
                p.suffix.lower() == ".woff2"
                and not stem.endswith("_subset")
                and not stem.lower().startswith("tinos")
            ):
                found.add(stem)
    if not found:
        return frozenset(BUNDLED_MUSIC_FONTS)
    return frozenset(found)


def resolve_font_dirs(font_dirs: Sequence[str | pathlib.Path] | None = None) -> list[str]:
    """Return existing font directories containing .ttf/.otf files (env override -> explicit -> vendored)."""
    candidates: list[pathlib.Path] = []
    if font_dirs is not None:
        candidates.extend(pathlib.Path(d) for d in font_dirs)
    else:
        env_dir = os.environ.get("DIEZA_FONT_DIR", "").strip()
        if env_dir:
            candidates.append(pathlib.Path(env_dir))
        candidates.append(DEFAULT_FONT_DIR)

    resolved: list[str] = []
    seen: set[str] = set()
    for d in candidates:
        if not d.is_dir():
            continue
        has_fonts = any(p.suffix.lower() in (".ttf", ".otf") for p in d.iterdir() if p.is_file())
        if not has_fonts:
            continue
        norm = str(d.resolve())
        if norm not in seen:
            seen.add(norm)
            resolved.append(norm)
    return resolved


def _is_smufl_pua_char(ch: str) -> bool:
    code = ord(ch)
    return 0xE000 <= code <= 0xF8FF


def _is_smufl_font_family(font_family: str | None) -> bool:
    if not font_family:
        return False
    first = font_family.split(",", 1)[0].strip().strip("'\"").lower()
    return first in _MUSIC_FONT_NAMES_LOWER


def _parse_text_font_spec(text_font: str) -> tuple[str, str | None, str | None]:
    """Parse e.g. 'PT Serif bold italic' -> ('PT Serif', 'bold', 'italic')."""
    spec = text_font.strip()
    weight: str | None = None
    style: str | None = None
    tokens = spec.split()
    kept: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low == "bold":
            weight = "bold"
        elif low == "italic":
            style = "italic"
        elif low == "normal":
            pass
        else:
            kept.append(tok)
    family = " ".join(kept).strip() or "Tinos"
    return family, weight, style


def _build_css_font_family(family: str) -> str:
    if "," in family:
        return family
    mapped = _FONT_FAMILY_FALLBACKS.get(family.strip().lower())
    chain: list[str] = []
    if mapped and mapped.lower() != family.strip().lower():
        chain.append(f"'{mapped}'")
    chain.append(f"'{family}'")
    for fb in ("Tinos", "DejaVu Serif"):
        if fb.lower() not in {c.strip("'\"").lower() for c in chain}:
            chain.append(f"'{fb}'")
    chain.append("serif")
    return ", ".join(chain)


def _strip_text_metadata_nodes(root: etree._Element) -> None:
    """Strip non-visual <title>/<desc>/<metadata> inside <text> and repair Verovio Windows mojibake (U-28).

    Verovio emits ``<title class="labelAttr">title|page</title>`` inside ``pgHead`` ``<tspan>`` nodes;
    in ``resvg_py``/usvg that child corrupts the parent ``<tspan>`` positioning and clips centered titles
    to ``x=0``. On Windows, Verovio 6.5.0 also emits CP1252-mojibaked UTF-8 dashes (``â€“``/``â€”``)
    inside ``pgHead autogenerated`` running headers.
    """
    to_remove: list[etree._Element] = []
    for text_el in root.iter():
        if _local_name(text_el.tag) != "text":
            continue
        for desc in text_el.iter():
            if desc is text_el:
                continue
            if _local_name(desc.tag) in _SKIP_TAGS:
                to_remove.append(desc)

    for node in to_remove:
        parent = node.getparent()
        if parent is None:
            continue
        tail = node.tail
        if tail:
            prev = node.getprevious()
            if prev is not None:
                prev.tail = (prev.tail or "") + tail
            else:
                parent.text = (parent.text or "") + tail
        parent.remove(node)

    for g in root.iter():
        if _local_name(g.tag) != "g":
            continue
        cls = set((g.get("class") or "").split())
        if "autogenerated" in cls and (cls & {"pgHead", "pgHead2"}):
            for el in g.iter():
                if el.text and ("\u00e2\u20ac\u201c" in el.text or "\u00e2\u20ac\u201d" in el.text):
                    el.text = el.text.replace("\u00e2\u20ac\u201c", "\u2013").replace("\u00e2\u20ac\u201d", "\u2014")
                if el.tail and ("\u00e2\u20ac\u201c" in el.tail or "\u00e2\u20ac\u201d" in el.tail):
                    el.tail = el.tail.replace("\u00e2\u20ac\u201c", "\u2013").replace("\u00e2\u20ac\u201d", "\u2014")


def _inject_text_font_css(svg_str: str, text_font: str | None) -> str:
    """Apply choral text typography to non-SMuFL text elements without clobbering Leipzig/Bravura tspans."""
    root = etree.fromstring(svg_str.encode("utf-8"))
    _strip_text_metadata_nodes(root)
    if text_font:
        family, weight, style = _parse_text_font_spec(text_font)
        css_family = _build_css_font_family(family)
    else:
        css_family = "'Tinos', 'DejaVu Serif', serif"
        weight, style = None, None

    # Update definition-scale default font-family so resvg_py with skip_system_fonts=True finds Tinos
    for el in root.iter():
        if _local_name(el.tag) == "svg" and "definition-scale" in (el.get("class") or "").split():
            el.set("font-family", css_family)
            break

    # Apply explicit typography directly on non-SMuFL <text>/<tspan> elements (never override Leipzig/Bravura!)
    # Greek glyphs are missing in PT Serif and Charis SIL, so force Tinos/DejaVu Serif on Greek elements.
    greek_css_family = "'Tinos', 'DejaVu Serif', serif"
    family_is_greek_safe = (
        not text_font
        or family.strip().lower() in ("tinos", "dejavu serif")
    )

    def _apply(el: etree._Element, in_smufl: bool) -> None:
        tag = _local_name(el.tag)
        if tag in _SKIP_TAGS:
            return
        el_smufl = in_smufl or _is_smufl_font_family(el.get("font-family"))
        if not el_smufl and el.text and any(_is_smufl_pua_char(ch) for ch in el.text):
            el_smufl = True
        if tag in ("text", "tspan") and not el_smufl:
            has_smufl_child = any(
                _is_smufl_font_family(sub.get("font-family"))
                or (sub.text and any(_is_smufl_pua_char(ch) for ch in sub.text))
                for sub in el.iter()
                if sub is not el
            )
            if not has_smufl_child:
                el_has_greek = _contains_greek("".join(el.itertext()))
                if text_font or (el_has_greek and not family_is_greek_safe):
                    el.set("font-family", greek_css_family if el_has_greek and not family_is_greek_safe else css_family)
                if text_font and weight:
                    el.set("font-weight", weight)
                if text_font and style:
                    el.set("font-style", style)
        for child in el:
            _apply(child, el_smufl)

    _apply(root, False)

    return etree.tostring(root, encoding="unicode")


def _unpack_musicxml_bytes(xml_bytes: bytes) -> bytes:
    """Return raw MusicXML bytes whether input is uncompressed .xml or zipped .mxl."""
    if zipfile.is_zipfile(io.BytesIO(xml_bytes)):
        with zipfile.ZipFile(io.BytesIO(xml_bytes), "r") as zf:
            rootfile = _find_mxl_rootfile(zf)
            return zf.read(rootfile)
    return xml_bytes


def render_musicxml_to_svgs(
    xml_bytes: bytes,
    font: str = "Leipzig",
    scale: int = 100,
    spacing_staff: int = 12,
    spacing_system: int | None = None,
    page_width: int = 2100,
    page_height: int = 2970,
    max_pages: int = 4,
    text_font: str | None = None,
    svg_additional_attributes: Sequence[str] | None = None,
    resource_path: str | None = None,
    header: bool = False,
) -> list[bytes]:
    """Render MusicXML (.xml or .mxl) bytes to per-page Verovio SVG bytes.

    Validates ``font`` against installed Verovio SMuFL fonts (no silent fallback under LOG_OFF)
    and requests ``slur@startid``, ``slur@endid``, ``tie@startid``, ``tie@endid``, ``staff@n``
    so Head 2 slur endpoints bind to exact note/chord IDs and staff numbers.
    ``header=True`` prints title/composer above the first page. The footer stays off: Verovio only draws
    its own logo there (U-28).
    """
    if max_pages <= 0:
        return []

    avail_fonts = get_available_verovio_fonts(resource_path)
    if font not in avail_fonts:
        raise ValueError(
            f"SMuFL font {font!r} is not installed in Verovio (available: {sorted(avail_fonts)}). "
            "Vendor additional SMuFL resources or use one of the installed fonts."
        )

    raw_xml = _unpack_musicxml_bytes(xml_bytes)
    try:
        xml_str = raw_xml.decode("utf-8")
    except UnicodeDecodeError:
        xml_str = raw_xml.decode("latin-1", errors="replace")

    tk = verovio.toolkit()
    if resource_path:
        tk.setResourcePath(str(resource_path))

    attrs = (
        list(svg_additional_attributes)
        if svg_additional_attributes is not None
        else list(DEFAULT_SVG_ADDITIONAL_ATTRIBUTES)
    )
    options: dict[str, Any] = {
        "inputFrom": "musicxml",
        "font": font,
        "scale": max(10, int(scale)),
        "spacingStaff": max(1, int(spacing_staff)),
        "pageWidth": max(400, int(page_width)),
        "pageHeight": max(400, int(page_height)),
        "header": "auto" if header else "none",
        "footer": "none",
        "smuflTextFont": "none",
        "adjustPageHeight": True,
        "mnumInterval": 1,
        "svgAdditionalAttribute": attrs,
    }
    if spacing_system is not None:
        options["spacingSystem"] = max(1, int(spacing_system))
    tk.setOptions(options)

    if not tk.loadData(xml_str):
        raise ValueError("Verovio failed to load MusicXML data.")

    n_pages = min(int(tk.getPageCount()), int(max_pages))
    svgs: list[bytes] = []
    for page_idx in range(1, n_pages + 1):
        svg_str = tk.renderToSVG(page_idx)
        if not svg_str or "<svg" not in svg_str:
            continue
        svg_str = _inject_text_font_css(svg_str, text_font)
        svgs.append(svg_str.encode("utf-8"))

    return svgs


# ---------------------------------------------------------------------------
# SVG DOM classification (0..23 matching synthsvg.go + 24..30 v7 extensions)
# ---------------------------------------------------------------------------


def _classify_svg_leaf(tag: str, href: str, class_stack: list[frozenset[str]]) -> int:
    """Map an SVG leaf drawing element to its V7_CLASSES index (0..30).

    Follows C:\\go\\dieza-omr\\go\\internal\\ml\\synthsvg.go for classes 0..23,
    and separates v7 classes 24..30 (Slur, Tie, Hairpin, Dynamic, Accent, BarNumber, ClefC).
    """
    glyph = href.lstrip("#").split("-", 1)[0] if href else ""

    for i in range(len(class_stack) - 1, -1, -1):
        classes = class_stack[i]
        is_direct_parent = i == len(class_stack) - 1

        # Key signature accidentals
        if "keyAccid" in classes or "keySig" in classes:
            if glyph == "E260":
                return CLASS_TO_ID["KeyFlat"]
            if glyph == "E262":
                return CLASS_TO_ID["KeySharp"]
            return CLASS_TO_ID["Other"]

        # Inline accidentals
        if "accid" in classes:
            if glyph in ("E260", "E264"):
                return CLASS_TO_ID["Flat"]
            if glyph == "E261":
                return CLASS_TO_ID["Natural"]
            if glyph in ("E262", "E263"):
                return CLASS_TO_ID["Sharp"]
            return CLASS_TO_ID["Other"]

        # Noteheads
        if "notehead" in classes:
            if glyph == "E0A4":
                return CLASS_TO_ID["HeadBlack"]
            if glyph == "E0A3":
                return CLASS_TO_ID["HeadHalf"]
            if glyph in ("E0A2", "E0A0"):
                return CLASS_TO_ID["HeadWhole"]
            return CLASS_TO_ID["Other"]

        # Clefs (G, F, and v7 ClefC = 30)
        if "clef" in classes:
            if glyph in _CLEF_G_GLYPHS:
                return CLASS_TO_ID["ClefG"]
            if glyph in _CLEF_F_GLYPHS:
                return CLASS_TO_ID["ClefF"]
            if glyph in _CLEF_C_GLYPHS:
                return CLASS_TO_ID["ClefC"]
            return CLASS_TO_ID["Other"]

        # Rests
        if "rest" in classes or "mRest" in classes:
            if glyph in ("E4E1", "E4E2", "E4E3", "E4E4"):
                return CLASS_TO_ID["RestLong"]
            if glyph == "E4E5":
                return CLASS_TO_ID["RestQuarter"]
            if glyph in ("E4E6", "E4E7", "E4E8", "E4E9", "E4EA", "E4EB", "E4EC"):
                return CLASS_TO_ID["RestShort"]
            return CLASS_TO_ID["Other"]

        # Time signature
        if "meterSig" in classes or "meterSigGrp" in classes:
            return CLASS_TO_ID["Timesig"]

        # Ledger lines
        if "ledgerLines" in classes or "ledgerLinesAbove" in classes or "ledgerLinesBelow" in classes:
            return CLASS_TO_ID["Ledger"]

        # Direct-parent geometric elements (staff, stem, beam)
        if "staff" in classes and is_direct_parent and tag == "path":
            return CLASS_TO_ID["Staff"]
        if "stem" in classes and is_direct_parent and tag == "path":
            return CLASS_TO_ID["Stem"]
        if "beam" in classes and is_direct_parent and tag == "polygon":
            return CLASS_TO_ID["Beam"]

        # Flags, barlines, augmentation dots
        if "flag" in classes:
            return CLASS_TO_ID["Flag"]
        if "barLine" in classes:
            return CLASS_TO_ID["Barline"]
        if "dots" in classes:
            return CLASS_TO_ID["Dot"]

        # --- V7 classes 24..29 ---
        if "slur" in classes:
            return CLASS_TO_ID["Slur"]
        if "tie" in classes:
            return CLASS_TO_ID["Tie"]
        if "hairpin" in classes:
            return CLASS_TO_ID["Hairpin"]
        if "dynam" in classes:
            # Distinct Dynamic (27) so Head 1 separates dynamics from lyrics (Text=22)
            return CLASS_TO_ID["Dynamic"]
        if "artic" in classes or "fermata" in classes:
            return CLASS_TO_ID["Accent"]
        if "mNum" in classes or "reh" in classes:
            # Decorative rehearsal-box border <rect> in <g class="reh"> is NOT BarNumber glyph ink
            if "reh" in classes and tag == "rect":
                return CLASS_TO_ID["Other"]
            return CLASS_TO_ID["BarNumber"]

        # Text-bearing groups (lyrics, tempo, directions, labels, fingerings)
        if classes & {"tempo", "label", "labelAbbr", "syl", "dir", "fing"}:
            return CLASS_TO_ID["Text"]

    # Standalone <text> outside dynamic/barnumber/timesig groups
    if tag == "text":
        return CLASS_TO_ID["Text"]

    # Fallback SMuFL articulation/fermata glyphs even outside <g class="artic">
    if glyph and glyph.startswith("E4") and len(glyph) == 4:
        code = int(glyph, 16)
        if 0xE4A0 <= code <= 0xE4DF:
            return CLASS_TO_ID["Accent"]

    return CLASS_TO_ID["Other"]


# ---------------------------------------------------------------------------
# SVG geometry helpers (defs bboxes, path anchors, staff interline, text boxes)
# ---------------------------------------------------------------------------


def _parse_path_points(d: str) -> list[tuple[float, float]]:
    """Extract all anchor points (M, L, H, V, C, S, Q, T, A endpoints) from an SVG path."""
    tokens = _PATH_CMD_RE.findall(d)
    pts: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    cmd = ""
    i = 0
    n = len(tokens)

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    while i < n:
        if _is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
                pts.append((cx, cy))
                continue
        if not cmd:
            break

        try:
            if cmd in ("M", "m", "L", "l", "T", "t"):
                x = float(tokens[i])
                y = float(tokens[i + 1])
                i += 2
                if cmd.islower():
                    cx += x
                    cy += y
                else:
                    cx, cy = x, y
                if cmd in ("M", "m"):
                    sx, sy = cx, cy
                    cmd = "l" if cmd == "m" else "L"
                pts.append((cx, cy))
            elif cmd in ("H", "h"):
                x = float(tokens[i])
                i += 1
                cx = cx + x if cmd == "h" else x
                pts.append((cx, cy))
            elif cmd in ("V", "v"):
                y = float(tokens[i])
                i += 1
                cy = cy + y if cmd == "v" else y
                pts.append((cx, cy))
            elif cmd in ("C", "c"):
                x = float(tokens[i + 4])
                y = float(tokens[i + 5])
                i += 6
                if cmd == "c":
                    cx += x
                    cy += y
                else:
                    cx, cy = x, y
                pts.append((cx, cy))
            elif cmd in ("S", "s", "Q", "q"):
                x = float(tokens[i + 2])
                y = float(tokens[i + 3])
                i += 4
                if cmd.islower():
                    cx += x
                    cy += y
                else:
                    cx, cy = x, y
                pts.append((cx, cy))
            elif cmd in ("A", "a"):
                x = float(tokens[i + 5])
                y = float(tokens[i + 6])
                i += 7
                if cmd == "a":
                    cx += x
                    cy += y
                else:
                    cx, cy = x, y
                pts.append((cx, cy))
            else:
                i += 1
        except (IndexError, ValueError):
            break

    return pts


def _parse_defs_glyph_bboxes(root: etree._Element) -> dict[str, tuple[float, float, float, float]]:
    """Compute local bounding boxes (min_x, min_y, max_x, max_y) for <defs> SMuFL glyph paths."""
    bboxes: dict[str, tuple[float, float, float, float]] = {}
    for el in root.iter():
        if _local_name(el.tag) != "defs":
            continue
        for child in el.iter():
            cid = child.get("id")
            if not cid or _local_name(child.tag) != "path":
                continue
            d = child.get("d")
            if not d:
                continue
            pts = _parse_path_points(d)
            if not pts:
                continue
            t = _parse_transform(child.get("transform"))
            xs = [t[0] + t[2] * x for x, _ in pts]
            ys = [t[1] + t[3] * y for _, y in pts]
            bboxes[cid] = (min(xs), min(ys), max(xs), max(ys))
    return bboxes


def _extract_svg_viewport(
    root: etree._Element,
) -> tuple[float, float, float, float, float, float]:
    """Return (svg_w, svg_h, vb_x, vb_y, vb_w, vb_h)."""
    svg_w = _parse_length(root.get("width"))
    svg_h = _parse_length(root.get("height"))

    vb_str = root.get("viewBox")
    # Verovio wraps music in an inner <svg class="definition-scale" viewBox="0 0 W H">
    for child in root:
        if _local_name(child.tag) == "svg" and "definition-scale" in (child.get("class") or "").split():
            if child.get("viewBox"):
                vb_str = child.get("viewBox")
            break

    if vb_str:
        nums = [float(x) for x in _NUM_RE.findall(vb_str)]
        if len(nums) == 4:
            vb_x, vb_y, vb_w, vb_h = nums
        else:
            vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, max(svg_w, 1.0), max(svg_h, 1.0)
    else:
        vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, max(svg_w, 1.0), max(svg_h, 1.0)

    if svg_w <= 0.0:
        svg_w = vb_w
    if svg_h <= 0.0:
        svg_h = vb_h
    return svg_w, svg_h, vb_x, vb_y, max(vb_w, 1.0), max(vb_h, 1.0)


def _estimate_interline_vb(root: etree._Element) -> float:
    """Estimate median staff-line spacing (interline) in viewBox coordinates."""
    spacings: list[float] = []

    def _walk(elem: etree._Element, t: tuple[float, float, float, float]) -> None:
        tag = _local_name(elem.tag)
        if tag in _SKIP_TAGS:
            return
        cur_t = _compose_transform(t, _parse_transform(elem.get("transform")))
        classes = set((elem.get("class") or "").split())
        if tag == "g" and "staff" in classes:
            line_ys: list[float] = []
            for child in elem:
                if _local_name(child.tag) != "path":
                    continue
                d = child.get("d") or ""
                m = _STAFF_LINE_RE.search(d)
                if not m:
                    continue
                x1, y1, x2, y2 = (float(m.group(k)) for k in range(1, 5))
                if abs(x2 - x1) > 20.0 and abs(y2 - y1) <= 2.0:
                    _, ty = _apply_transform(cur_t, x1, y1)
                    line_ys.append(ty)
            if len(line_ys) >= 2:
                ys = sorted({round(y, 2) for y in line_ys})
                diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
                # Keep positive staff-line diffs (typical Verovio interline is ~180 vb units)
                valid_diffs = [d for d in diffs if 10.0 <= d <= 600.0]
                if valid_diffs:
                    med = float(np.median(valid_diffs))
                    # Filter out inter-staff gaps (> 1.5x local median)
                    tight = [d for d in valid_diffs if 0.7 * med <= d <= 1.3 * med]
                    spacings.extend(tight if tight else valid_diffs)
        for child in elem:
            _walk(child, cur_t)

    _walk(root, (0.0, 0.0, 1.0, 1.0))
    if not spacings:
        return 0.0
    return float(np.median(spacings))


def _extract_stem_direction(
    stem_elem: etree._Element,
    stem_path: etree._Element,
    parent_elem: etree._Element | None,
    stem_t: tuple[float, float, float, float],
    parent_t: tuple[float, float, float, float],
    defs_bboxes: dict[str, tuple[float, float, float, float]],
) -> bool:
    """Return True if stem points UP, False if stem points DOWN."""
    pts = _parse_path_points(stem_path.get("d") or "")
    if not pts:
        return True
    t_pts = [_apply_transform(stem_t, x, y) for x, y in pts]
    stem_ys = [y for _, y in t_pts]
    stem_y_mid = 0.5 * (min(stem_ys) + max(stem_ys))

    # Compare against sibling notehead Y-center(s) in parent <g class="note"> or <g class="chord">
    if parent_elem is not None:
        nh_ys: list[float] = []

        def _collect_noteheads(el: etree._Element, t: tuple[float, float, float, float]) -> None:
            cur_t = _compose_transform(t, _parse_transform(el.get("transform")))
            cls = set((el.get("class") or "").split())
            if _local_name(el.tag) == "g" and "notehead" in cls:
                for u in el:
                    if _local_name(u.tag) == "use":
                        ut = _compose_transform(cur_t, _parse_transform(u.get("transform")))
                        gid = _get_href(u).lstrip("#")
                        if gid in defs_bboxes:
                            _, y0, _, y1 = defs_bboxes[gid]
                            _, py0 = _apply_transform(ut, 0.0, y0)
                            _, py1 = _apply_transform(ut, 0.0, y1)
                            nh_ys.append(0.5 * (py0 + py1))
                        else:
                            nh_ys.append(ut[1])
                return
            for ch in el:
                if ch is not stem_elem:
                    _collect_noteheads(ch, cur_t)

        for ch in parent_elem:
            if ch is not stem_elem:
                _collect_noteheads(ch, parent_t)

        if nh_ys:
            mean_nh_y = float(np.mean(nh_ys))
            # In SVG coordinates Y increases downward: stem above notehead -> stem_y_mid < mean_nh_y
            return stem_y_mid < mean_nh_y

    # Fallback: Verovio draws stem path starting near notehead toward stem tip
    return t_pts[-1][1] < t_pts[0][1]


def _extract_slur_endpoints(
    path_elem: etree._Element,
    t: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Extract (start_vb, end_vb) endpoints from a Verovio slur/tie Bezier contour."""
    pts = _parse_path_points(path_elem.get("d") or "")
    if len(pts) < 2:
        return None
    t_pts = [_apply_transform(t, x, y) for x, y in pts]
    p0 = t_pts[0]
    # Find anchor point farthest from M start point
    p1 = max(t_pts[1:], key=lambda p: (p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2)
    if (p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 < 1e-3:
        return None
    # Canonical left-to-right ordering
    if p0[0] > p1[0]:
        p0, p1 = p1, p0
    return p0, p1


_WIDE_CHARS: frozenset[str] = frozenset("шщжмюыфдШЩЖМЮЫФДWMmŒœÆæ")
_NARROW_CHARS: frozenset[str] = frozenset("iIl1.,;:'!| ")


def _estimate_text_width_vb(text: str, fs_vb: float) -> float:
    """Estimate text advance width in viewBox units, accounting for wide Cyrillic glyphs (U-07)."""
    if not text:
        return fs_vb * 0.7
    total = 0.0
    for ch in text:
        if ch in _WIDE_CHARS:
            total += 0.90
        elif ch in _NARROW_CHARS:
            total += 0.36
        elif ch.isupper() or ("\u0400" <= ch <= "\u04ff"):
            total += 0.70
        else:
            total += 0.60
    return max(fs_vb * total, fs_vb * 0.65 * len(text), fs_vb * 0.70)


def _extract_font_size(
    text_elem: etree._Element,
    default_vb: float = 405.0,
    include_smufl: bool = False,
) -> float:
    """Extract effective non-zero font-size in viewBox units, optionally including SMuFL glyph tspans (U-27)."""
    sizes: list[float] = []

    def _walk_fs(el: etree._Element, in_smufl: bool) -> None:
        is_smufl = in_smufl or _is_smufl_font_family(el.get("font-family"))
        if not is_smufl and el.text and any(_is_smufl_pua_char(ch) for ch in el.text):
            is_smufl = True
        if include_smufl or not is_smufl:
            fs = el.get("font-size")
            if fs:
                val = _parse_length(fs)
                if val > 1.0:
                    sizes.append(val)
        for child in el:
            _walk_fs(child, is_smufl)

    _walk_fs(text_elem, False)
    return max(sizes) if sizes else default_vb


def _has_mixed_smufl_and_text(text_elem: etree._Element) -> bool:
    """Return True if <text> mixes non-whitespace SMuFL PUA glyphs with non-SMuFL prose."""
    segs = _split_text_and_smufl_segments(text_elem)
    has_smufl = any(is_sm and s.strip() for is_sm, s in segs)
    has_prose = any((not is_sm) and s.strip() for is_sm, s in segs)
    return has_smufl and has_prose


def _split_string_by_smufl(text: str, force_smufl: bool) -> list[tuple[bool, str]]:
    parts: list[tuple[bool, str]] = []
    for ch in text:
        is_sm = force_smufl or _is_smufl_pua_char(ch)
        if parts and parts[-1][0] == is_sm:
            parts[-1] = (is_sm, parts[-1][1] + ch)
        else:
            parts.append((is_sm, ch))
    return parts


def _make_tspan(parent: etree._Element, text: str) -> etree._Element:
    tag = f"{{{_SVG_NS}}}tspan" if isinstance(parent.tag, str) and "}" in parent.tag else "tspan"
    sp = etree.Element(tag)
    sp.text = text
    return sp


def _needs_tspan_split(el: etree._Element, in_smufl: bool) -> bool:
    el_smufl = in_smufl or _is_smufl_font_family(el.get("font-family"))
    if len(el) == 0:
        raw = el.text or ""
        if not raw.strip() or el_smufl:
            return False
        parts = _split_string_by_smufl(raw, False)
        return any(is_sm and s.strip() for is_sm, s in parts) and any(
            (not is_sm) and s.strip() for is_sm, s in parts
        )
    if (el.text or "").strip():
        return True
    for child in el:
        if (child.tail or "").strip():
            return True
        if _needs_tspan_split(child, el_smufl):
            return True
    return False


def _split_node_to_pure_tspans(el: etree._Element, in_smufl: bool) -> None:
    el_smufl = in_smufl or _is_smufl_font_family(el.get("font-family"))
    if len(el) == 0:
        raw = el.text or ""
        if raw.strip() and not el_smufl:
            parts = _split_string_by_smufl(raw, False)
            if any(is_sm and s.strip() for is_sm, s in parts) and any(
                (not is_sm) and s.strip() for is_sm, s in parts
            ):
                el.text = None
                for _, seg_txt in parts:
                    el.append(_make_tspan(el, seg_txt))
        return

    old_children = list(el)
    lead_text = el.text
    el.text = None
    new_children: list[etree._Element] = []
    if lead_text:
        if lead_text.strip():
            for _, seg_txt in _split_string_by_smufl(lead_text, el_smufl):
                new_children.append(_make_tspan(el, seg_txt))
        else:
            el.text = lead_text
    for child in old_children:
        tail = child.tail
        child.tail = None
        _split_node_to_pure_tspans(child, el_smufl)
        new_children.append(child)
        if tail:
            if tail.strip():
                for _, seg_txt in _split_string_by_smufl(tail, el_smufl):
                    new_children.append(_make_tspan(el, seg_txt))
            else:
                child.tail = tail
    el[:] = new_children


def _split_and_collect_mixed_dynamic_runs(
    text_elem: etree._Element,
    default_vb: float = 405.0,
    ancestor_hidden: bool = False,
) -> list[dict[str, Any]] | None:
    """For mixed <g class='dynam'><text>, return pure per-<tspan> runs with separate font-size & class (U-27).

    Verovio already wraps prose and SMuFL glyphs in separate leaf <tspan> elements, so no DOM mutation
    happens for standard Verovio SVGs; synthetic flat mixed <text> nodes are wrapped into pure <tspan>s
    so ``visibility="hidden"`` isolation works identically for both.
    """
    if not _has_mixed_smufl_and_text(text_elem):
        return None

    if _needs_tspan_split(text_elem, False):
        _split_node_to_pure_tspans(text_elem, False)

    runs: list[dict[str, Any]] = []

    def _collect(el: etree._Element, in_smufl: bool, cur_fs_vb: float, in_hidden: bool) -> None:
        fs_attr = el.get("font-size")
        fs_val = _parse_length(fs_attr) if fs_attr else 0.0
        next_fs = fs_val if fs_val > 1.0 else cur_fs_vb
        el_smufl = in_smufl or _is_smufl_font_family(el.get("font-family"))
        next_hidden = in_hidden or (el.get("display") == "none")

        if len(el) == 0:
            raw = el.text or ""
            if not raw.strip():
                return
            is_sm = el_smufl or any(_is_smufl_pua_char(ch) for ch in raw)
            if is_sm:
                decoded = "".join(
                    _SMUFL_DYNAMIC_TEXT.get(f"{ord(ch):04X}", "")
                    for ch in raw
                    if _is_smufl_pua_char(ch)
                )
                norm_text = _normalize_text_for_choral(decoded)
                kind = "dynamic"
                source_cid = CLASS_TO_ID["Dynamic"]
            else:
                norm_text = _normalize_text_for_choral(raw)
                kind = "other"
                source_cid = CLASS_TO_ID["Text"]
            runs.append(
                {
                    "elem": el,
                    "is_smufl": is_sm,
                    "fs_vb": next_fs,
                    "text_raw": raw,
                    "text": norm_text,
                    "kind": kind,
                    "source_cid": source_cid,
                    "hidden": next_hidden,
                }
            )
            return

        for child in el:
            _collect(child, el_smufl, next_fs, next_hidden)

    _collect(text_elem, False, default_vb, ancestor_hidden or (text_elem.get("display") == "none"))
    return runs if runs else None


def _build_mixed_dynamic_est_items(
    te: etree._Element,
    runs: list[dict[str, Any]],
    te_t: tuple[float, float, float, float],
    vb_x: float,
    vb_y: float,
    vb_to_px_x: float,
    vb_to_px_y: float,
) -> list[dict[str, Any]]:
    """Build fallback estimated bbox items using each run's own font-size and target class ID."""
    def _vb_to_px(x: float, y: float) -> tuple[float, float]:
        return (x - vb_x) * vb_to_px_x, (y - vb_y) * vb_to_px_y

    tx = _parse_length(te.get("x"))
    ty = _parse_length(te.get("y"))
    ax, ay = _apply_transform(te_t, tx, ty)
    anchor = (te.get("text-anchor") or "start").strip().lower()

    entries: list[tuple[int, dict[str, Any], float]] = []
    for run_idx, run in enumerate(runs):
        seg_str = run["text"]
        if not seg_str:
            continue
        fs_vb = float(run["fs_vb"])
        if run["is_smufl"]:
            seg_w = max(fs_vb * 0.9 * len(seg_str), fs_vb)
        else:
            seg_w = _estimate_text_width_vb(seg_str, fs_vb)
        entries.append((run_idx, run, seg_w))

    total_w = sum(w for _, _, w in entries)
    if anchor == "middle":
        cursor_x = ax - 0.5 * total_w
    elif anchor == "end":
        cursor_x = ax - total_w
    else:
        cursor_x = ax

    items: list[dict[str, Any]] = []
    for run_idx, run, seg_w in entries:
        fs_vb = float(run["fs_vb"])
        vy1 = ay - 0.95 * fs_vb
        vy2 = ay + 0.30 * fs_vb
        px1, py1 = _vb_to_px(cursor_x, vy1)
        px2, py2 = _vb_to_px(cursor_x + seg_w, vy2)
        items.append(
            {
                "text": run["text"],
                "kind": run["kind"],
                "est_bbox": [min(px1, px2), min(py1, py2), max(px1, px2), max(py1, py2)],
                "font_size_px": fs_vb * vb_to_px_y,
                "source_cid": run["source_cid"],
                "mixed_key": (id(te), run_idx),
            }
        )
        cursor_x += seg_w
    return items


def _split_text_and_smufl_segments(text_elem: etree._Element) -> list[tuple[bool, str]]:
    """Split a <text> element into ordered (is_smufl, text) segments separating SMuFL PUA glyphs from prose."""
    raw_parts: list[tuple[bool, str]] = []

    def _emit_chars(s: str | None, force_smufl: bool) -> None:
        if not s:
            return
        for ch in s:
            is_sm = force_smufl or _is_smufl_pua_char(ch)
            if raw_parts and raw_parts[-1][0] == is_sm:
                raw_parts[-1] = (is_sm, raw_parts[-1][1] + ch)
            else:
                raw_parts.append((is_sm, ch))

    def _walk_seg(el: etree._Element, in_smufl: bool) -> None:
        is_sm = in_smufl or _is_smufl_font_family(el.get("font-family"))
        _emit_chars(el.text, is_sm)
        for child in el:
            _walk_seg(child, is_sm)
            _emit_chars(child.tail, is_sm)

    _walk_seg(text_elem, False)
    return raw_parts


def _extract_header_items(
    group_elem: etree._Element,
    group_t: tuple[float, float, float, float],
    vb_x: float,
    vb_y: float,
    vb_to_px_x: float,
    vb_to_px_y: float,
) -> list[dict[str, Any]]:
    """Text items of ``<g class="pgHead">``: position and anchor sit on nested ``<tspan class="rend">`` (U-28).

    Every positioned tspan starts a new line; text without its own position continues the current line.
    """
    items: list[dict[str, Any]] = []
    for te in group_elem:
        if _local_name(te.tag) != "text":
            continue
        te_t = _compose_transform(group_t, _parse_transform(te.get("transform")))
        lines: list[dict[str, Any]] = []

        def _collect(
            el: etree._Element,
            anchor: str,
            fs_vb: float,
            lines: list[dict[str, Any]] = lines,
        ) -> None:
            if _local_name(el.tag) not in ("text", "tspan"):  # e.g. <title class="labelAttr">
                return
            anchor = (el.get("text-anchor") or anchor).strip().lower()
            fs_vb = _parse_length(el.get("font-size")) or fs_vb
            if el.get("y") is not None or el.get("dy") is not None:
                known = el.get("x") is not None and el.get("y") is not None and el.get("dy") is None
                lines.append({"x": el.get("x"), "y": el.get("y"), "anchor": anchor, "parts": [], "known": known})
            if el.text and el.text.strip() and lines:
                lines[-1]["parts"].append((el.text, fs_vb))
            for child in el:
                _collect(child, anchor, fs_vb)
                if child.tail and child.tail.strip() and lines:
                    lines[-1]["parts"].append((child.tail, fs_vb))

        _collect(te, "start", 0.0)
        for line in lines:
            text = _normalize_text_for_choral("".join(part for part, _ in line["parts"]))
            fs_vb = max((fs for _, fs in line["parts"]), default=0.0)
            if not line["known"] or not text or fs_vb <= 0.0:
                continue
            ax, ay = _apply_transform(te_t, _parse_length(line["x"]), _parse_length(line["y"]))
            width = _estimate_text_width_vb(text, fs_vb)
            shift = {"middle": 0.5, "end": 1.0}.get(line["anchor"], 0.0)
            x1 = (ax - shift * width - vb_x) * vb_to_px_x
            y1 = (ay - 0.95 * fs_vb - vb_y) * vb_to_px_y
            items.append(
                {
                    "text": text,
                    "kind": "title",
                    "est_bbox": [x1, y1, x1 + width * vb_to_px_x, y1 + 1.25 * fs_vb * vb_to_px_y],
                    "font_size_px": fs_vb * vb_to_px_y,
                    "baseline_px": (ay - vb_y) * vb_to_px_y,
                    "source_cid": CLASS_TO_ID["Text"],
                }
            )
    return items


def _extract_text_group_info(
    group_elem: etree._Element,
    group_classes: frozenset[str],
    group_t: tuple[float, float, float, float],
    defs_bboxes: dict[str, tuple[float, float, float, float]],
    vb_x: float,
    vb_y: float,
    vb_to_px_x: float,
    vb_to_px_y: float,
) -> list[dict[str, Any]]:
    """Extract raw text items (text, kind, est_bbox_px, source_class_id) from a Verovio text group."""
    if "pgHead" in group_classes:
        return _extract_header_items(group_elem, group_t, vb_x, vb_y, vb_to_px_x, vb_to_px_y)
    if "syl" in group_classes:
        kind = "lyric"
        source_cid = CLASS_TO_ID["Text"]
    elif "dynam" in group_classes:
        kind = "dynamic"
        source_cid = CLASS_TO_ID["Dynamic"]
    elif "tempo" in group_classes:
        kind = "tempo"
        source_cid = CLASS_TO_ID["Text"]
    elif "mNum" in group_classes or "reh" in group_classes:
        kind = "bar_number"
        source_cid = CLASS_TO_ID["BarNumber"]
    elif group_classes & {"dir", "label", "labelAbbr"}:
        kind = "other"
        source_cid = CLASS_TO_ID["Text"]
    else:
        return []

    def _vb_to_px(x: float, y: float) -> tuple[float, float]:
        return (x - vb_x) * vb_to_px_x, (y - vb_y) * vb_to_px_y

    items: list[dict[str, Any]] = []

    # 1. Check <text> children (lyrics, directions, tempo, mNum, label, text/mixed dynamics)
    text_els = [ch for ch in group_elem if _local_name(ch.tag) == "text"]
    for te in text_els:
        if kind == "dynamic" and _has_mixed_smufl_and_text(te):
            # Mixed <words>+<dynamics> <text> elements are split into pure per-<tspan> runs in _walk (U-27)
            continue
        segments = _split_text_and_smufl_segments(te)
        has_smufl_seg = any(is_sm for is_sm, _ in segments)
        te_t = _compose_transform(group_t, _parse_transform(te.get("transform")))
        tx = _parse_length(te.get("x"))
        ty = _parse_length(te.get("y"))
        ax, ay = _apply_transform(te_t, tx, ty)
        fs_vb = _extract_font_size(te, include_smufl=has_smufl_seg)
        anchor = (te.get("text-anchor") or "start").strip().lower()

        if has_smufl_seg:
            # Split mixed <words>+<dynamics> inside <g class="dynam"><text> (U-27)
            parsed_segs: list[tuple[str, str, float]] = []
            for is_sm, seg_txt in segments:
                if is_sm:
                    decoded = "".join(
                        _SMUFL_DYNAMIC_TEXT.get(f"{ord(ch):04X}", "")
                        for ch in seg_txt
                        if _is_smufl_pua_char(ch)
                    )
                    decoded = _normalize_text_for_choral(decoded)
                    if decoded:
                        parsed_segs.append(("dynamic", decoded, max(fs_vb * 0.9 * len(decoded), fs_vb)))
                else:
                    norm_seg = _normalize_text_for_choral(seg_txt)
                    if norm_seg:
                        seg_kind = "other" if kind == "dynamic" else kind
                        parsed_segs.append((seg_kind, norm_seg, _estimate_text_width_vb(norm_seg, fs_vb)))

            total_w = sum(w for _, _, w in parsed_segs)
            if anchor == "middle":
                cursor_x = ax - 0.5 * total_w
            elif anchor == "end":
                cursor_x = ax - total_w
            else:
                cursor_x = ax

            vy1 = ay - 0.95 * fs_vb
            vy2 = ay + 0.30 * fs_vb
            for seg_kind, seg_str, seg_w in parsed_segs:
                px1, py1 = _vb_to_px(cursor_x, vy1)
                px2, py2 = _vb_to_px(cursor_x + seg_w, vy2)
                items.append(
                    {
                        "text": seg_str,
                        "kind": seg_kind,
                        "est_bbox": [min(px1, px2), min(py1, py2), max(px1, px2), max(py1, py2)],
                        "font_size_px": fs_vb * vb_to_px_y,
                        "source_cid": source_cid,
                    }
                )
                cursor_x += seg_w
            continue

        raw_str = "".join(te.itertext())
        norm_str = _normalize_text_for_choral(raw_str)
        if not norm_str:
            continue
        # In <g class="syl">, skip standalone hyphen/melisma connector <text> (lacks class="text" tspan)
        if kind == "lyric" and norm_str in ("-", "_", "–", "—"):
            has_text_tspan = any(
                "text" in (sp.get("class") or "").split()
                for sp in te.iter()
                if _local_name(sp.tag) == "tspan"
            )
            if not has_text_tspan:
                continue

        est_w_vb = _estimate_text_width_vb(norm_str, fs_vb)
        if anchor == "middle":
            vx1, vx2 = ax - 0.5 * est_w_vb, ax + 0.5 * est_w_vb
        elif anchor == "end":
            vx1, vx2 = ax - est_w_vb, ax
        else:
            vx1, vx2 = ax, ax + est_w_vb
        # Baseline is at ay; ascenders + diacritics extend ~0.95*fs above, descenders ~0.30*fs below
        vy1 = ay - 0.95 * fs_vb
        vy2 = ay + 0.30 * fs_vb

        px1, py1 = _vb_to_px(vx1, vy1)
        px2, py2 = _vb_to_px(vx2, vy2)
        items.append(
            {
                "text": norm_str,
                "kind": kind,
                "est_bbox": [min(px1, px2), min(py1, py2), max(px1, px2), max(py1, py2)],
                "font_size_px": fs_vb * vb_to_px_y,
                "source_cid": source_cid,
            }
        )

    # 2. Check SMuFL <use> glyphs inside <g class="dynam"> (e.g. f, p, mf, pp, sfz)
    if kind == "dynamic":
        use_els = [ch for ch in group_elem if _local_name(ch.tag) == "use"]
        if use_els:
            glyph_parts: list[tuple[float, str, tuple[float, float, float, float]]] = []
            for ue in use_els:
                href = _get_href(ue)
                gid = href.lstrip("#")
                code = gid.split("-", 1)[0]
                label = _SMUFL_DYNAMIC_TEXT.get(code, "")
                ut = _compose_transform(group_t, _parse_transform(ue.get("transform")))
                if gid in defs_bboxes:
                    gx0, gy0, gx1, gy1 = defs_bboxes[gid]
                    x0, y0 = _apply_transform(ut, gx0, gy0)
                    x1, y1 = _apply_transform(ut, gx1, gy1)
                    px0, py0 = _vb_to_px(min(x0, x1), min(y0, y1))
                    px1, py1 = _vb_to_px(max(x0, x1), max(y0, y1))
                    box = (min(px0, px1), min(py0, py1), max(px0, px1), max(py0, py1))
                else:
                    cx, cy = _vb_to_px(ut[0], ut[1])
                    box = (cx - 10.0, cy - 12.0, cx + 10.0, cy + 12.0)
                if label:
                    glyph_parts.append((box[0], label, box))

            if glyph_parts:
                glyph_parts.sort(key=lambda p: p[0])
                dyn_str = "".join(p[1] for p in glyph_parts)
                x1 = min(p[2][0] for p in glyph_parts)
                y1 = min(p[2][1] for p in glyph_parts)
                x2 = max(p[2][2] for p in glyph_parts)
                y2 = max(p[2][3] for p in glyph_parts)
                items.append(
                    {
                        "text": dyn_str,
                        "kind": "dynamic",
                        "est_bbox": [x1, y1, x2, y2],
                        "font_size_px": max(y2 - y1, 12.0),
                        "source_cid": source_cid,
                    }
                )

    return items


def _snap_bbox_to_mask(
    est_bbox: list[float],
    mask_bool: np.ndarray | None,
    font_size_px: float,
    width: int,
    height: int,
) -> list[float]:
    """Tighten an estimated SVG text bbox to actual rasterized ink pixels without merging neighbors."""
    ex1, ey1, ex2, ey2 = est_bbox
    cx1 = float(np.clip(ex1, 0.0, width - 1))
    cy1 = float(np.clip(ey1, 0.0, height - 1))
    cx2 = float(np.clip(ex2, 0.0, width))
    cy2 = float(np.clip(ey2, 0.0, height))

    if mask_bool is None or cx2 <= cx1 or cy2 <= cy1:
        return [cx1, cy1, max(cx2, cx1 + 1.0), max(cy2, cy1 + 1.0)]

    pad_x = max(3, round(0.45 * font_size_px))
    pad_y = max(3, round(0.35 * font_size_px))
    sx1 = max(0, math.floor(cx1) - pad_x)
    sy1 = max(0, math.floor(cy1) - pad_y)
    sx2 = min(width, math.ceil(cx2) + pad_x)
    sy2 = min(height, math.ceil(cy2) + pad_y)

    if sx2 <= sx1 or sy2 <= sy1:
        return [cx1, cy1, max(cx2, cx1 + 1.0), max(cy2, cy1 + 1.0)]

    crop = mask_bool[sy1:sy2, sx1:sx2]
    ys, xs = np.nonzero(crop)
    if len(xs) == 0:
        return [cx1, cy1, max(cx2, cx1 + 1.0), max(cy2, cy1 + 1.0)]

    # Tight pixel bounds inside the local window (+1px margin)
    tx1 = float(max(0, sx1 + int(xs.min()) - 1))
    ty1 = float(max(0, sy1 + int(ys.min()) - 1))
    tx2 = float(min(width, sx1 + int(xs.max()) + 2))
    ty2 = float(min(height, sy1 + int(ys.max()) + 2))
    return [tx1, ty1, tx2, ty2]


def _snap_line_to_mask(
    est_bbox: list[float],
    mask_bool: np.ndarray | None,
    baseline_px: float,
    font_size_px: float,
    width: int,
    height: int,
) -> list[float]:
    """Tight box of one header line, ignoring glyphs of the lines right above and below.

    Header lines are only 0.88 em apart, so their glyph boxes overlap and a plain window would swallow
    neighbours. A glyph belongs to the line whose baseline its vertical centre is near.
    """
    pad = 0.45 * font_size_px
    x1 = max(0, math.floor(est_bbox[0] - pad))
    x2 = min(width, math.ceil(est_bbox[2] + pad))
    y1 = max(0, math.floor(baseline_px - font_size_px))
    y2 = min(height, math.ceil(baseline_px + 0.35 * font_size_px))
    if mask_bool is not None and x2 > x1 and y2 > y1:
        labels, _ = ndimage.label(mask_bool[y1:y2, x1:x2], structure=np.ones((3, 3), dtype=bool))
        own = []
        for ys, xs in ndimage.find_objects(labels):
            centre = (y1 + 0.5 * (ys.start + ys.stop) - baseline_px) / font_size_px
            if -0.82 <= centre <= 0.08:
                own.append((xs.start, ys.start, xs.stop, ys.stop))
        if own:
            bx = np.asarray(own)
            return [
                float(max(0, x1 + bx[:, 0].min() - 1)),
                float(max(0, y1 + bx[:, 1].min() - 1)),
                float(min(width, x1 + bx[:, 2].max() + 1)),
                float(min(height, y1 + bx[:, 3].max() + 1)),
            ]
    return _snap_bbox_to_mask(est_bbox, None, font_size_px, width, height)


def _render_svg_rgba(
    svg_str: str,
    zoom: float,
    font_dirs: Sequence[str | pathlib.Path] | None = None,
    skip_system_fonts: bool | None = None,
) -> np.ndarray:
    """Rasterize SVG string to straight-alpha RGBA uint8 [H, W, 4] via resvg_py with vendored TTF fonts."""
    dirs = resolve_font_dirs(font_dirs)
    skip_sys = bool(dirs) if skip_system_fonts is None else bool(skip_system_fonts)
    kwargs: dict[str, Any] = {
        "svg_string": svg_str,
        "zoom": float(zoom),
        "skip_system_fonts": skip_sys,
    }
    if dirs:
        kwargs["font_dirs"] = dirs
        kwargs["font_family"] = "Tinos"
        kwargs["serif_family"] = "Tinos"
        kwargs["sans_serif_family"] = "DejaVu Serif"
    png_bytes = resvg_py.svg_to_bytes(**kwargs)
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    return rgba


def _composite_rgba_on_white(rgba: np.ndarray) -> np.ndarray:
    """Composite straight-alpha RGBA [H, W, 4] onto white (255) -> grayscale uint8 [H, W]."""
    r = rgba[..., 0].astype(np.float32)
    g = rgba[..., 1].astype(np.float32)
    b = rgba[..., 2].astype(np.float32)
    a = rgba[..., 3].astype(np.float32) / 255.0
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    gray = lum * a + 255.0 * (1.0 - a)
    return np.clip(np.rint(gray), 0.0, 255.0).astype(np.uint8)


def _extract_diacritic_mask(
    text_boxes: list[dict[str, Any]],
    text_ink: np.ndarray | None,
    height: int,
    width: int,
) -> np.ndarray:
    """Build bool [H, W] mask for Class 31 (TextDiacritic) over Cyrillic 'ё'/'й' & Latin accents."""
    diac_mask = np.zeros((height, width), dtype=bool)
    for tb in text_boxes:
        text = tb["text"]
        if not text:
            continue
        diac_indices = [idx for idx, ch in enumerate(text) if _has_upper_diacritic(ch)]
        if not diac_indices:
            continue

        x1, y1, x2, y2 = tb["bbox"]
        ix1 = max(0, math.floor(x1))
        iy1 = max(0, math.floor(y1))
        ix2 = min(width, math.ceil(x2))
        iy2 = min(height, math.ceil(y2))
        box_w = ix2 - ix1
        box_h = iy2 - iy1
        if box_w <= 0 or box_h <= 0:
            continue

        # Upper ~38% of the text box captures the diacritic dots/accents above x-height
        dy1 = max(0, iy1 - 1)
        dy2 = min(height, iy1 + max(3, round(box_h * 0.38)))
        if dy2 <= dy1:
            continue

        n_chars = max(len(text), 1)
        char_w = box_w / float(n_chars)
        marked_any = False

        for c_idx in diac_indices:
            cx1 = max(ix1, math.floor(ix1 + (c_idx - 0.35) * char_w))
            cx2 = min(ix2, math.ceil(ix1 + (c_idx + 1.35) * char_w))
            if cx2 <= cx1:
                continue
            if text_ink is not None:
                ink_patch = text_ink[dy1:dy2, cx1:cx2]
                if np.any(ink_patch):
                    diac_mask[dy1:dy2, cx1:cx2] |= ink_patch
                    marked_any = True

        # Fallback ONLY to actual rasterized ink in upper band of the word (never fill blank paper, U-07)
        if not marked_any and text_ink is not None and np.any(text_ink[dy1:dy2, ix1:ix2]):
            diac_mask[dy1:dy2, ix1:ix2] |= text_ink[dy1:dy2, ix1:ix2]

    return diac_mask


def rasterize_svg_to_multilabel(
    svg_bytes: bytes,
    dpi_scale: float = 1.0,
    normalize_interline: bool = True,
    target_interline: float = TARGET_INTERLINE,
    font_dirs: Sequence[str | pathlib.Path] | None = None,
    skip_system_fonts: bool | None = None,
    fail_on_empty_text: bool = True,
) -> dict[str, Any]:
    """Rasterize a Verovio SVG into grayscale image, 32-class uint32 bitmask, geometry, and text boxes.

    Uses leaf-element ``display="none"`` isolation (matching ``synthsvg.go``) so overlapping
    musical symbols each set their own bit ``1 << class_id`` in ``mask_u32``.
    """
    root = etree.fromstring(svg_bytes)
    _strip_text_metadata_nodes(root)
    svg_w, svg_h, vb_x, vb_y, vb_w, vb_h = _extract_svg_viewport(root)
    native_interline_vb = _estimate_interline_vb(root)
    native_interline_px = native_interline_vb * (svg_h / vb_h) if native_interline_vb > 0.0 else 0.0

    if normalize_interline and native_interline_px > 1.0:
        zoom = (float(target_interline) / native_interline_px) * float(dpi_scale)
    else:
        zoom = float(dpi_scale)
    zoom = float(np.clip(zoom, 0.25, 4.0))

    est_w = max(1, round(svg_w * zoom))
    est_h = max(1, round(svg_h * zoom))
    if est_w * est_h > _MAX_RASTER_PIXELS:
        shrink = math.sqrt(_MAX_RASTER_PIXELS / float(est_w * est_h))
        zoom *= shrink

    # 1. Render full grayscale engraving first so exact raster (out_h, out_w) is authoritative
    full_svg_str = etree.tostring(root, encoding="unicode")
    full_rgba = _render_svg_rgba(
        full_svg_str, zoom=zoom, font_dirs=font_dirs, skip_system_fonts=skip_system_fonts
    )
    out_h, out_w = int(full_rgba.shape[0]), int(full_rgba.shape[1])
    gray_u8 = _composite_rgba_on_white(full_rgba)

    vb_to_px_x = out_w / vb_w
    vb_to_px_y = out_h / vb_h
    interline_px = (
        native_interline_vb * vb_to_px_y if native_interline_vb > 0.0 else float(target_interline)
    )

    defs_bboxes = _parse_defs_glyph_bboxes(root)

    draw_leaves: list[tuple[etree._Element, int]] = []
    mixed_dynam_leaves: list[tuple[etree._Element, list[dict[str, Any]]]] = []
    stem_up_leaves: list[etree._Element] = []
    stem_down_leaves: list[etree._Element] = []
    notehead_centers: list[tuple[float, float]] = []
    noteheads_by_staff: dict[str, list[tuple[float, float]]] = {}
    noteheads_by_id: dict[str, list[tuple[float, float]]] = {}
    note_id_to_staff: dict[str, str] = {}
    staff_y_ranges: dict[str, list[float]] = {}
    raw_slurs: list[dict[str, Any]] = []
    raw_text_items: list[dict[str, Any]] = []
    visible_text_cids: set[int] = set()

    text_group_classes = frozenset({"syl", "dir", "tempo", "dynam", "mNum", "reh", "label", "labelAbbr", "pgHead"})

    def _vb_to_px(x: float, y: float) -> tuple[float, float]:
        return (x - vb_x) * vb_to_px_x, (y - vb_y) * vb_to_px_y

    def _walk(
        elem: etree._Element,
        parent: etree._Element | None,
        parent_t: tuple[float, float, float, float],
        grandparent_t: tuple[float, float, float, float],
        class_stack: list[frozenset[str]],
        current_staff_n: str | None,
        note_id_stack: list[str],
        slur_meta: dict[str, Any] | None,
        ancestor_hidden: bool = False,
    ) -> None:
        tag = _local_name(elem.tag)
        if not tag or tag in _SKIP_TAGS:
            return

        cur_t = _compose_transform(parent_t, _parse_transform(elem.get("transform")))
        cur_classes = frozenset((elem.get("class") or "").split())
        is_hidden = ancestor_hidden or (elem.get("display") == "none")

        next_staff_n = current_staff_n
        if tag == "g" and "staff" in cur_classes:
            sn = elem.get("data-n") or elem.get("id")
            if sn:
                next_staff_n = str(sn)

        pushed_id = False
        if tag == "g" and (cur_classes & {"note", "chord"}):
            el_id = elem.get("id")
            if el_id:
                note_id_stack.append(el_id)
                pushed_id = True

        next_slur_meta = slur_meta
        if tag == "g" and (cur_classes & {"slur", "tie"}):
            next_slur_meta = {
                "startid": (elem.get("data-startid") or "").lstrip("#"),
                "endid": (elem.get("data-endid") or "").lstrip("#"),
                "spanning": "spanning" in cur_classes,
                "staff": next_staff_n,
            }

        if tag in _DRAW_TAGS:
            cid = _classify_svg_leaf(tag, _get_href(elem), class_stack)

            if tag == "text" and cid == CLASS_TO_ID["Dynamic"]:
                mixed_runs = _split_and_collect_mixed_dynamic_runs(elem, ancestor_hidden=ancestor_hidden)
                if mixed_runs is not None:
                    mixed_dynam_leaves.append((elem, mixed_runs))
                    for run in mixed_runs:
                        if not run["hidden"] and run["text_raw"].strip():
                            visible_text_cids.add(run["source_cid"])
                    raw_text_items.extend(
                        _build_mixed_dynamic_est_items(
                            elem,
                            mixed_runs,
                            cur_t,
                            vb_x=vb_x,
                            vb_y=vb_y,
                            vb_to_px_x=vb_to_px_x,
                            vb_to_px_y=vb_to_px_y,
                        )
                    )
                    if pushed_id:
                        note_id_stack.pop()
                    return

            draw_leaves.append((elem, cid))

            if tag == "text":
                txt_content = "".join(elem.itertext()).strip()
                if txt_content and not is_hidden:
                    visible_text_cids.add(cid)

            # Track stem up/down direction from sibling notehead Y-center (using grandparent_t!)
            if cid == CLASS_TO_ID["Stem"] and parent is not None:
                grandparent = parent.getparent()
                is_up = _extract_stem_direction(
                    stem_elem=parent,
                    stem_path=elem,
                    parent_elem=grandparent,
                    stem_t=cur_t,
                    parent_t=grandparent_t,
                    defs_bboxes=defs_bboxes,
                )
                if is_up:
                    stem_up_leaves.append(elem)
                else:
                    stem_down_leaves.append(elem)

            # Track notehead centers indexed by note/chord XML ID and staff number
            if tag == "use" and class_stack and "notehead" in class_stack[-1]:
                gid = _get_href(elem).lstrip("#")
                if gid in defs_bboxes:
                    gx0, gy0, gx1, gy1 = defs_bboxes[gid]
                    x0, y0 = _apply_transform(cur_t, gx0, gy0)
                    x1, y1 = _apply_transform(cur_t, gx1, gy1)
                    cx_vb, cy_vb = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                else:
                    cx_vb, cy_vb = cur_t[0] + 0.5 * native_interline_vb, cur_t[1]
                pt_px = _vb_to_px(cx_vb, cy_vb)
                notehead_centers.append(pt_px)
                if next_staff_n is not None:
                    noteheads_by_staff.setdefault(next_staff_n, []).append(pt_px)
                    staff_y_ranges.setdefault(next_staff_n, []).append(pt_px[1])
                for nid in note_id_stack:
                    noteheads_by_id.setdefault(nid, []).append(pt_px)
                    if next_staff_n is not None:
                        note_id_to_staff.setdefault(nid, next_staff_n)

            # Track slur / tie Bezier endpoints with DOM @startid/@endid and staff context
            if tag == "path" and cid in (CLASS_TO_ID["Slur"], CLASS_TO_ID["Tie"]):
                ep = _extract_slur_endpoints(elem, cur_t)
                if ep is not None:
                    p0_px = _vb_to_px(ep[0][0], ep[0][1])
                    p1_px = _vb_to_px(ep[1][0], ep[1][1])
                    kind = "slur" if cid == CLASS_TO_ID["Slur"] else "tie"
                    sm = next_slur_meta or {}
                    raw_slurs.append(
                        {
                            "p0": p0_px,
                            "p1": p1_px,
                            "kind": kind,
                            "startid": sm.get("startid", ""),
                            "endid": sm.get("endid", ""),
                            "spanning": bool(sm.get("spanning", False)),
                            "staff": sm.get("staff", next_staff_n),
                        }
                    )

            if pushed_id:
                note_id_stack.pop()
            return

        # Extract text-box metadata on semantic text container groups
        if tag == "g" and (cur_classes & text_group_classes):
            raw_text_items.extend(
                _extract_text_group_info(
                    group_elem=elem,
                    group_classes=cur_classes,
                    group_t=cur_t,
                    defs_bboxes=defs_bboxes,
                    vb_x=vb_x,
                    vb_y=vb_y,
                    vb_to_px_x=vb_to_px_x,
                    vb_to_px_y=vb_to_px_y,
                )
            )

        class_stack.append(cur_classes)
        for child in elem:
            _walk(
                child,
                elem,
                cur_t,
                parent_t,
                class_stack,
                next_staff_n,
                note_id_stack,
                next_slur_meta,
                is_hidden,
            )
        class_stack.pop()
        if pushed_id:
            note_id_stack.pop()

    _walk(root, None, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), [], None, [], None)

    # 2. Isolate & rasterize each active class via leaf display="none"
    # (and visibility="hidden" on mixed <g class="dynam"><text> tspans to preserve exact layout, U-27)
    mask_u32 = np.zeros((out_h, out_w), dtype=np.uint32)
    mixed_cids = {run["source_cid"] for _, runs in mixed_dynam_leaves for run in runs}
    present_classes = sorted({cid for _, cid in draw_leaves} | mixed_cids)
    saved_display = [(el, el.get("display")) for el, _ in draw_leaves]
    saved_mixed_display = [(te, te.get("display")) for te, _ in mixed_dynam_leaves]
    saved_visibility = [
        (run["elem"], run["elem"].get("visibility"))
        for _, runs in mixed_dynam_leaves
        for run in runs
    ]

    layer_masks_for_text: dict[int, np.ndarray] = {}
    mixed_exact_bboxes: dict[tuple[int, int], list[float]] = {}
    text_like_cids = {
        CLASS_TO_ID["Text"],
        CLASS_TO_ID["Dynamic"],
        CLASS_TO_ID["BarNumber"],
    }
    tracked_text_cids = text_like_cids | visible_text_cids
    empty_text_cids: list[int] = []

    try:
        for cid in present_classes:
            for el, el_cid in draw_leaves:
                if el_cid == cid:
                    if "display" in el.attrib:
                        del el.attrib["display"]
                else:
                    el.set("display", "none")

            for te, runs in mixed_dynam_leaves:
                if any(run["source_cid"] == cid for run in runs):
                    if "display" in te.attrib:
                        del te.attrib["display"]
                    for run in runs:
                        if run["source_cid"] == cid:
                            run["elem"].attrib.pop("visibility", None)
                        else:
                            run["elem"].set("visibility", "hidden")
                else:
                    te.set("display", "none")

            iso_svg = etree.tostring(root, encoding="unicode")
            iso_rgba = _render_svg_rgba(
                iso_svg, zoom=zoom, font_dirs=font_dirs, skip_system_fonts=skip_system_fonts
            )
            active = iso_rgba[..., 3] > 0
            if np.any(active):
                mask_u32[active] |= np.uint32(1) << np.uint32(cid)
            if cid in tracked_text_cids:
                layer_masks_for_text[cid] = active

        # 3. Isolate & rasterize stem_up and stem_down masks
        stem_up_mask = np.zeros((out_h, out_w), dtype=bool)
        if stem_up_leaves:
            up_set = set(stem_up_leaves)
            for el, _ in draw_leaves:
                if el in up_set:
                    if "display" in el.attrib:
                        del el.attrib["display"]
                else:
                    el.set("display", "none")
            for te, _ in mixed_dynam_leaves:
                te.set("display", "none")
            up_rgba = _render_svg_rgba(
                etree.tostring(root, encoding="unicode"),
                zoom=zoom,
                font_dirs=font_dirs,
                skip_system_fonts=skip_system_fonts,
            )
            stem_up_mask = up_rgba[..., 3] > 0

        stem_down_mask = np.zeros((out_h, out_w), dtype=bool)
        if stem_down_leaves:
            down_set = set(stem_down_leaves)
            for el, _ in draw_leaves:
                if el in down_set:
                    if "display" in el.attrib:
                        del el.attrib["display"]
                else:
                    el.set("display", "none")
            for te, _ in mixed_dynam_leaves:
                te.set("display", "none")
            down_rgba = _render_svg_rgba(
                etree.tostring(root, encoding="unicode"),
                zoom=zoom,
                font_dirs=font_dirs,
                skip_system_fonts=skip_system_fonts,
            )
            stem_down_mask = down_rgba[..., 3] > 0

        # 3b. Isolate each segment of mixed <g class="dynam"><text> for exact per-segment bbox (U-27)
        if mixed_dynam_leaves:
            for el, _ in draw_leaves:
                el.set("display", "none")
            for te, _ in mixed_dynam_leaves:
                te.set("display", "none")
            for te, runs in mixed_dynam_leaves:
                if "display" in te.attrib:
                    del te.attrib["display"]
                for run_idx, run in enumerate(runs):
                    if not run["text"]:
                        continue
                    for j, other in enumerate(runs):
                        if j == run_idx:
                            other["elem"].attrib.pop("visibility", None)
                        else:
                            other["elem"].set("visibility", "hidden")
                    seg_rgba = _render_svg_rgba(
                        etree.tostring(root, encoding="unicode"),
                        zoom=zoom,
                        font_dirs=font_dirs,
                        skip_system_fonts=skip_system_fonts,
                    )
                    seg_active = seg_rgba[..., 3] > 0
                    if np.any(seg_active):
                        ys, xs = np.nonzero(seg_active)
                        mixed_exact_bboxes[(id(te), run_idx)] = [
                            float(max(0, int(xs.min()) - 1)),
                            float(max(0, int(ys.min()) - 1)),
                            float(min(out_w, int(xs.max()) + 2)),
                            float(min(out_h, int(ys.max()) + 2)),
                        ]
                te.set("display", "none")

        # 3c. Fail-fast check (U-01): verify <text> ink separately from <use> glyphs for every class
        # that actually contains visible <text> elements (so <g class="dynam"><use> cannot mask 0-ink text).
        if fail_on_empty_text and visible_text_cids:
            non_text_cids = {cid for el, cid in draw_leaves if _local_name(el.tag) != "text"}
            for cid_v in sorted(visible_text_cids):
                cid_mask = layer_masks_for_text.get(cid_v)
                if cid_mask is None or not np.any(cid_mask):
                    empty_text_cids.append(cid_v)
                    continue
                if cid_v in non_text_cids:
                    for el, el_cid in draw_leaves:
                        if el_cid == cid_v and _local_name(el.tag) == "text":
                            if "display" in el.attrib:
                                del el.attrib["display"]
                        else:
                            el.set("display", "none")
                    for te, runs in mixed_dynam_leaves:
                        if any(run["source_cid"] == cid_v for run in runs):
                            if "display" in te.attrib:
                                del te.attrib["display"]
                            for run in runs:
                                if run["source_cid"] == cid_v:
                                    run["elem"].attrib.pop("visibility", None)
                                else:
                                    run["elem"].set("visibility", "hidden")
                        else:
                            te.set("display", "none")
                    txt_only_rgba = _render_svg_rgba(
                        etree.tostring(root, encoding="unicode"),
                        zoom=zoom,
                        font_dirs=font_dirs,
                        skip_system_fonts=skip_system_fonts,
                    )
                    if not np.any(txt_only_rgba[..., 3] > 0):
                        empty_text_cids.append(cid_v)
    finally:
        for el, orig in saved_display:
            if orig is None:
                if "display" in el.attrib:
                    del el.attrib["display"]
            else:
                el.set("display", orig)
        for te, orig in saved_mixed_display:
            if orig is None:
                if "display" in te.attrib:
                    del te.attrib["display"]
            else:
                te.set("display", orig)
        for sp, orig in saved_visibility:
            if orig is None:
                if "visibility" in sp.attrib:
                    del sp.attrib["visibility"]
            else:
                sp.set("visibility", orig)

    # Combined ink mask across Text | Dynamic | BarNumber (U-07 diacritics)
    combined_text_ink = np.zeros((out_h, out_w), dtype=bool)
    for cid_t in text_like_cids:
        m = layer_masks_for_text.get(cid_t)
        if m is not None:
            combined_text_ink |= m

    if empty_text_cids:
        missing_names = [V7_CLASSES[c] for c in empty_text_cids]
        raise RuntimeError(
            "Font rendering failed (0 text ink pixels for non-empty SVG <text> elements "
            f"in classes: {missing_names}). "
            f"Check vendored .ttf/.otf fonts in {resolve_font_dirs(font_dirs) or [str(DEFAULT_FONT_DIR)]}."
        )

    # 4. Snap text bounding boxes tightly to rasterized Text/Dynamic/BarNumber masks
    text_boxes: list[dict[str, Any]] = []
    for item in raw_text_items:
        mk = item.get("mixed_key")
        if mk is not None and mk in mixed_exact_bboxes:
            snapped = mixed_exact_bboxes[mk]
        elif "baseline_px" in item:
            snapped = _snap_line_to_mask(
                est_bbox=item["est_bbox"],
                mask_bool=layer_masks_for_text.get(item["source_cid"]),
                baseline_px=float(item["baseline_px"]),
                font_size_px=float(item["font_size_px"]),
                width=out_w,
                height=out_h,
            )
        else:
            snapped = _snap_bbox_to_mask(
                est_bbox=item["est_bbox"],
                mask_bool=layer_masks_for_text.get(item["source_cid"]),
                font_size_px=float(item["font_size_px"]),
                width=out_w,
                height=out_h,
            )
        if snapped[2] - snapped[0] >= 2.0 and snapped[3] - snapped[1] >= 2.0:
            text_boxes.append(
                {
                    "bbox": snapped,
                    "text": item["text"],
                    "kind": item["kind"],
                }
            )

    # 5. Class 31: TextDiacritic supervision over union of Text | Dynamic | BarNumber ink (U-07)
    diac_mask = _extract_diacritic_mask(text_boxes, combined_text_ink, height=out_h, width=out_w)
    if np.any(diac_mask):
        mask_u32[diac_mask] |= np.uint32(1) << np.uint32(CLASS_TO_ID["TextDiacritic"])

    # 6. Set BG bit (bit 0) wherever no foreground class is active
    bg = mask_u32 == 0
    mask_u32[bg] = np.uint32(1)

    # 7. Pair slur/tie endpoints with noteheads via @startid/@endid, else same-staff fallback (U-02)
    slurs: list[dict[str, Any]] = []
    nh_arr_all = np.asarray(notehead_centers, dtype=np.float64) if notehead_centers else None
    nh_arr_by_staff: dict[str, np.ndarray] = {
        st: np.asarray(pts, dtype=np.float64) for st, pts in noteheads_by_staff.items() if pts
    }

    def _nearest_in_pool(px: float, py: float, pool: np.ndarray | None) -> list[float] | None:
        if pool is None or len(pool) == 0:
            return None
        dists = (pool[:, 0] - px) ** 2 + (pool[:, 1] - py) ** 2
        idx = int(np.argmin(dists))
        return [float(pool[idx, 0]), float(pool[idx, 1])]

    max_spanning_dist = _MAX_SPANNING_ENDPOINT_DIST_IL * interline_px
    max_ref_dist = _MAX_REF_ENDPOINT_DIST_IL * interline_px

    def _resolve_endpoint(
        px: float,
        py: float,
        ref_id: str,
        staff_n: str | None,
        is_spanning: bool,
    ) -> tuple[list[float], bool]:
        if is_spanning:
            if ref_id:
                id_pts = noteheads_by_id.get(ref_id)
                if id_pts:
                    pool = np.asarray(id_pts, dtype=np.float64)
                    hit = _nearest_in_pool(px, py, pool)
                    if hit is not None and math.hypot(hit[0] - px, hit[1] - py) <= max_spanning_dist:
                        return hit, True
            return [float(px), float(py)], False

        if ref_id:
            id_pts = noteheads_by_id.get(ref_id)
            if id_pts:
                pool = np.asarray(id_pts, dtype=np.float64)
                hit = _nearest_in_pool(px, py, pool)
                if hit is not None and math.hypot(hit[0] - px, hit[1] - py) <= max_ref_dist:
                    return hit, True
            # Referenced notehead is on another page/system -> mark offset invalid (geom_mask = 0)
            return [float(px), float(py)], False

        if is_spanning:
            return [float(px), float(py)], False

        if staff_n is not None and staff_n in nh_arr_by_staff:
            hit = _nearest_in_pool(px, py, nh_arr_by_staff[staff_n])
            if hit is not None:
                return hit, True
            return [float(px), float(py)], False

        hit = _nearest_in_pool(px, py, nh_arr_all)
        if hit is not None:
            return hit, True
        return [float(px), float(py)], False

    staff_median_y: dict[str, float] = {
        st: float(np.median(ys)) for st, ys in staff_y_ranges.items() if ys
    }

    def _infer_slur_staff(rs: dict[str, Any], sy: float, ey: float) -> str | None:
        if rs["staff"] is not None:
            return rs["staff"]
        if rs["startid"] and rs["startid"] in note_id_to_staff:
            return note_id_to_staff[rs["startid"]]
        if rs["endid"] and rs["endid"] in note_id_to_staff:
            return note_id_to_staff[rs["endid"]]
        if staff_median_y:
            mid_y = 0.5 * (sy + ey)
            return min(staff_median_y, key=lambda st: abs(staff_median_y[st] - mid_y))
        return None

    for rs in raw_slurs:
        p0, p1 = rs["p0"], rs["p1"]
        sx = float(np.clip(p0[0], 0.0, out_w - 1.0))
        sy = float(np.clip(p0[1], 0.0, out_h - 1.0))
        ex = float(np.clip(p1[0], 0.0, out_w - 1.0))
        ey = float(np.clip(p1[1], 0.0, out_h - 1.0))
        inferred_staff = _infer_slur_staff(rs, sy, ey)
        t_start, start_valid = _resolve_endpoint(sx, sy, rs["startid"], inferred_staff, rs["spanning"])
        t_end, end_valid = _resolve_endpoint(ex, ey, rs["endid"], inferred_staff, rs["spanning"])
        slurs.append(
            {
                "start_xy": [sx, sy],
                "end_xy": [ex, ey],
                "target_start_xy": t_start,
                "target_end_xy": t_end,
                "start_valid": bool(start_valid),
                "end_valid": bool(end_valid),
                "staff": inferred_staff,
                "kind": rs["kind"],
                # Aliases for ChoralOmrDataset, ScanAugmentor, and build_geom_targets
                "start": [sx, sy],
                "end": [ex, ey],
                "start_note": t_start,
                "end_note": t_end,
            }
        )

    return {
        "image": gray_u8,
        "mask_u32": mask_u32,
        "slurs": slurs,
        "stem_up_mask": stem_up_mask,
        "stem_down_mask": stem_down_mask,
        "text_boxes": text_boxes,
        "interline_px": float(interline_px),
    }


def _coerce_rng(rng: np.random.Generator | random.Random | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, random.Random):
        return np.random.default_rng(rng.randrange(0, 2**31 - 1))
    return np.random.default_rng(rng)


def _sanitize_key(score_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(score_id)).strip("_")
    return cleaned[:96] or "score"


def render_mxl_bytes_to_samples(
    mxl_bytes: bytes,
    score_id: str,
    rng: np.random.Generator | random.Random | int | None = None,
    inject_cyrillic_prob: float = 0.5,
    max_pages: int = 4,
    normalize_interline: bool = True,
    target_interline: float = TARGET_INTERLINE,
    verovio_fonts: Sequence[str] | None = None,
    font_dirs: Sequence[str | pathlib.Path] | None = None,
    skip_system_fonts: bool | None = None,
    header_prob: float = 0.7,
) -> list[dict[str, Any]]:
    """Render an .mxl or .xml score into WebDataset-ready sample dicts for ``write_webdataset_shard``.

    Randomly varies Verovio engraving parameters (font, scale 75..125, staff & system spacing,
    vendored text typography) and injects Russian/Church Slavonic/European choral lyrics with
    probability ``inject_cyrillic_prob``. With probability ``header_prob`` the first page carries its
    printed title and composer, as real scores do.
    """
    gen = _coerce_rng(rng)
    work_bytes = mxl_bytes

    injected_cyrillic = False
    if float(gen.random()) < float(inject_cyrillic_prob):
        work_bytes, _ = inject_lyrics_into_musicxml(
            work_bytes,
            mode="mixed",
            seed=int(gen.integers(0, 2**31 - 1)),
            inject_remarks=True,
        )
        injected_cyrillic = True

    avail_fonts = get_available_verovio_fonts()
    if verovio_fonts:
        font_pool = [f for f in verovio_fonts if f in avail_fonts]
        if not font_pool:
            raise ValueError(
                f"None of requested verovio_fonts={list(verovio_fonts)} are installed "
                f"(available: {sorted(avail_fonts)})."
            )
    else:
        font_pool = sorted(avail_fonts)

    font = font_pool[int(gen.integers(0, len(font_pool)))]
    scale = int(gen.integers(75, 126))
    spacing_staff = int(gen.integers(10, 17))
    spacing_system = int(gen.integers(6, 15))
    text_font = TEXT_FONT_PRESETS[int(gen.integers(0, len(TEXT_FONT_PRESETS)))]

    # Drawn last, so scores without a header keep the look they had for the same seed
    header = bool(gen.random() < header_prob)

    svgs = render_musicxml_to_svgs(
        work_bytes,
        font=font,
        scale=scale,
        spacing_staff=spacing_staff,
        spacing_system=spacing_system,
        max_pages=max_pages,
        text_font=text_font,
        header=header,
    )

    safe_id = _sanitize_key(score_id)
    samples: list[dict[str, Any]] = []
    for page_idx, svg_bytes in enumerate(svgs, start=1):
        rendered = rasterize_svg_to_multilabel(
            svg_bytes,
            dpi_scale=1.0,
            normalize_interline=normalize_interline,
            target_interline=target_interline,
            font_dirs=font_dirs,
            skip_system_fonts=skip_system_fonts,
        )
        mask_u32 = rendered["mask_u32"]
        # Skip blank pages containing only background bits
        if not np.any((mask_u32 & np.uint32(0xFFFFFFFE)) != 0):
            continue

        # Keep only text boxes whose strings are 100% representable in CHORAL_ALPHABET (zero <unk> leaks)
        wds_boxes: list[list[float]] = []
        wds_strings: list[str] = []
        wds_kinds: list[str] = []
        for tb in rendered["text_boxes"]:
            txt = tb["text"]
            if txt and validate_choral_text(txt):
                wds_boxes.append([float(v) for v in tb["bbox"]])
                wds_strings.append(txt)
                wds_kinds.append(str(tb["kind"]))

        samples.append(
            {
                "key": f"{safe_id}_p{page_idx:03d}",
                "image": rendered["image"],
                "mask_u32": mask_u32,
                "stem_up_mask": rendered["stem_up_mask"].astype(np.uint8),
                "stem_down_mask": rendered["stem_down_mask"].astype(np.uint8),
                "interline": float(rendered["interline_px"]),
                "text_boxes": wds_boxes,
                "text_strings": wds_strings,
                "slurs": rendered["slurs"],
                "meta": {
                    "score_id": str(score_id),
                    "page": page_idx,
                    "font": font,
                    "scale": scale,
                    "spacing_staff": spacing_staff,
                    "spacing_system": spacing_system,
                    "text_font": text_font,
                    "header": header,
                    "injected_cyrillic": injected_cyrillic,
                    "text_kinds": wds_kinds,
                },
            }
        )

    return samples
