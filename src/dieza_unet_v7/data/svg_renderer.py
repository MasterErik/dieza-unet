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
import random
import re
import unicodedata
import zipfile
from typing import Any

import numpy as np
import resvg_py
import verovio
from lxml import etree
from PIL import Image

from dieza_unet_v7.constants import TARGET_INTERLINE, V7_CLASSES
from dieza_unet_v7.data.xml_cyrillic import (
    _find_mxl_rootfile,
    inject_lyrics_into_musicxml,
    validate_choral_text,
)

# Silence noisy Verovio stdout/stderr warnings during batch rendering
verovio.enableLog(verovio.LOG_OFF)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(V7_CLASSES)}

# Supported SMuFL engraving fonts in Verovio
MUSIC_FONTS: tuple[str, ...] = ("Leipzig", "Bravura", "Leland", "Gootville", "Petaluma")
BUNDLED_MUSIC_FONTS: tuple[str, ...] = ("Leipzig", "Bravura")

# Text font variations for choral typography diversity
TEXT_FONT_PRESETS: tuple[str | None, ...] = (
    None,
    "Times New Roman",
    "Georgia",
    "DejaVu Serif",
    "Liberation Serif",
    "Times New Roman italic",
    "Georgia bold",
    "DejaVu Serif italic",
    "Liberation Serif bold",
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
    # Check for combining marks that sit above letters (exclude cedilla/ogonek below)
    for c in decomp[1:]:
        if unicodedata.combining(c) and c not in ("\u0327", "\u0328"):
            return True
    return False


def _normalize_text_for_choral(text: str) -> str:
    replacements = {
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2212": "-",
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


def _parse_text_font_spec(text_font: str) -> tuple[str, str | None, str | None]:
    """Parse e.g. 'Georgia bold italic' -> ('Georgia', 'bold', 'italic')."""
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
    family = " ".join(kept).strip() or "Times New Roman"
    return family, weight, style


def _inject_text_font_css(svg_str: str, text_font: str) -> str:
    """Inject CSS font-family/weight/style rules into a Verovio SVG for text typography diversity."""
    family, weight, style = _parse_text_font_spec(text_font)
    css_family = f"'{family}', serif" if "," not in family else family
    decls = [f"font-family: {css_family} !important;"]
    if weight:
        decls.append(f"font-weight: {weight} !important;")
    if style:
        decls.append(f"font-style: {style} !important;")
    css_rule = f"text, tspan {{ {' '.join(decls)} }}"

    root = etree.fromstring(svg_str.encode("utf-8"))
    # Update definition-scale font-family attribute as well
    for el in root.iter():
        if _local_name(el.tag) == "svg" and "definition-scale" in (el.get("class") or "").split():
            el.set("font-family", css_family)
            break

    # Append/create <style type="text/css">
    style_el = None
    for child in root:
        if _local_name(child.tag) == "style":
            style_el = child
            break
    if style_el is None:
        style_el = etree.Element(f"{{{_SVG_NS}}}style", attrib={"type": "text/css"})
        root.insert(0, style_el)
        style_el.text = css_rule
    else:
        style_el.text = (style_el.text or "") + "\n" + css_rule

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
    page_width: int = 2100,
    page_height: int = 2970,
    max_pages: int = 4,
    text_font: str | None = None,
) -> list[bytes]:
    """Render MusicXML (.xml or .mxl) bytes to per-page Verovio SVG bytes.

    Args:
        xml_bytes: Raw MusicXML or zipped .mxl bytes.
        font: SMuFL engraving font name (Leipzig, Bravura, Leland, Gootville, Petaluma).
        scale: Verovio scaling percentage (typical range 75..125).
        spacing_staff: Verovio spacingStaff parameter.
        page_width: Page width in Verovio units.
        page_height: Page height in Verovio units.
        max_pages: Maximum number of pages to render.
        text_font: Optional CSS text font specification (e.g. 'Georgia', 'Times New Roman italic').

    Returns:
        List of UTF-8 encoded SVG byte strings (one per page, up to ``max_pages``).
    """
    if max_pages <= 0:
        return []

    raw_xml = _unpack_musicxml_bytes(xml_bytes)
    try:
        xml_str = raw_xml.decode("utf-8")
    except UnicodeDecodeError:
        xml_str = raw_xml.decode("latin-1", errors="replace")

    tk = verovio.toolkit()
    options: dict[str, Any] = {
        "inputFrom": "musicxml",
        "font": font,
        "scale": max(10, int(scale)),
        "spacingStaff": max(1, int(spacing_staff)),
        "pageWidth": max(400, int(page_width)),
        "pageHeight": max(400, int(page_height)),
        "header": "none",
        "footer": "none",
        "smuflTextFont": "none",
        "adjustPageHeight": True,
        "mnumInterval": 1,
    }
    tk.setOptions(options)

    if not tk.loadData(xml_str):
        raise ValueError("Verovio failed to load MusicXML data.")

    n_pages = min(int(tk.getPageCount()), int(max_pages))
    svgs: list[bytes] = []
    for page_idx in range(1, n_pages + 1):
        svg_str = tk.renderToSVG(page_idx)
        if not svg_str or "<svg" not in svg_str:
            continue
        if text_font:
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


def _extract_font_size(text_elem: etree._Element, default_vb: float = 405.0) -> float:
    """Extract effective non-zero font-size in viewBox units from a <text> or its <tspan> descendants."""
    sizes: list[float] = []
    for el in text_elem.iter():
        fs = el.get("font-size")
        if fs:
            val = _parse_length(fs)
            if val > 1.0:
                sizes.append(val)
    return max(sizes) if sizes else default_vb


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

    # 1. Check <text> children (lyrics, directions, tempo, mNum, label, text-based dynamics)
    text_els = [ch for ch in group_elem if _local_name(ch.tag) == "text"]
    for te in text_els:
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

        te_t = _compose_transform(group_t, _parse_transform(te.get("transform")))
        tx = _parse_length(te.get("x"))
        ty = _parse_length(te.get("y"))
        ax, ay = _apply_transform(te_t, tx, ty)
        fs_vb = _extract_font_size(te)
        est_w_vb = max(fs_vb * 0.55 * max(len(norm_str), 1), fs_vb * 0.6)
        anchor = (te.get("text-anchor") or "start").strip().lower()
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

    pad_x = max(2, round(0.25 * font_size_px))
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


def _render_svg_rgba(svg_str: str, zoom: float) -> np.ndarray:
    """Rasterize SVG string to straight-alpha RGBA uint8 [H, W, 4] via resvg_py."""
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, zoom=float(zoom))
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

        # Fallback to full upper ink band of the word, or upper diacritic zone rectangle
        if not marked_any:
            if text_ink is not None and np.any(text_ink[dy1:dy2, ix1:ix2]):
                diac_mask[dy1:dy2, ix1:ix2] |= text_ink[dy1:dy2, ix1:ix2]
            else:
                for c_idx in diac_indices:
                    cx1 = max(ix1, math.floor(ix1 + c_idx * char_w))
                    cx2 = min(ix2, math.ceil(ix1 + (c_idx + 1) * char_w))
                    if cx2 > cx1:
                        diac_mask[dy1:dy2, cx1:cx2] = True

    return diac_mask


def rasterize_svg_to_multilabel(
    svg_bytes: bytes,
    dpi_scale: float = 1.0,
    normalize_interline: bool = True,
    target_interline: float = TARGET_INTERLINE,
) -> dict[str, Any]:
    """Rasterize a Verovio SVG into grayscale image, 32-class uint32 bitmask, geometry, and text boxes.

    Uses leaf-element ``display="none"`` isolation (matching ``synthsvg.go``) so overlapping
    musical symbols each set their own bit ``1 << class_id`` in ``mask_u32``.

    Args:
        svg_bytes: UTF-8 encoded Verovio SVG bytes.
        dpi_scale: Additional resolution multiplier applied on top of interline normalization.
        normalize_interline: If True, scales vector rasterization so staff interline matches
            ``target_interline`` (20.0 px, matching ``dieza-omr`` TargetIL).
        target_interline: Target staff-line spacing in pixels (default 20.0).

    Returns:
        Dict with keys:
          - ``image``: uint8 [H, W] grayscale engraving (white=255, black=0)
          - ``mask_u32``: uint32 [H, W] 32-class multi-label bitmask (bit 0 = BG)
          - ``slurs``: list[dict] with ``start_xy``, ``end_xy``, ``target_start_xy``,
            ``target_end_xy``, ``kind`` (plus ``start``, ``end``, ``start_note``, ``end_note`` aliases)
          - ``stem_up_mask``: bool [H, W]
          - ``stem_down_mask``: bool [H, W]
          - ``text_boxes``: list[dict] with ``bbox`` ([x1, y1, x2, y2]), ``text``, ``kind``
          - ``interline_px``: float estimated staff-line spacing in output pixels
    """
    root = etree.fromstring(svg_bytes)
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
    full_rgba = _render_svg_rgba(full_svg_str, zoom=zoom)
    out_h, out_w = int(full_rgba.shape[0]), int(full_rgba.shape[1])
    gray_u8 = _composite_rgba_on_white(full_rgba)

    vb_to_px_x = out_w / vb_w
    vb_to_px_y = out_h / vb_h
    interline_px = (
        native_interline_vb * vb_to_px_y if native_interline_vb > 0.0 else float(target_interline)
    )

    defs_bboxes = _parse_defs_glyph_bboxes(root)

    draw_leaves: list[tuple[etree._Element, int]] = []
    stem_up_leaves: list[etree._Element] = []
    stem_down_leaves: list[etree._Element] = []
    notehead_centers: list[tuple[float, float]] = []
    raw_slurs: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    raw_text_items: list[dict[str, Any]] = []

    text_group_classes = frozenset({"syl", "dir", "tempo", "dynam", "mNum", "reh", "label", "labelAbbr"})

    def _vb_to_px(x: float, y: float) -> tuple[float, float]:
        return (x - vb_x) * vb_to_px_x, (y - vb_y) * vb_to_px_y

    def _walk(
        elem: etree._Element,
        parent: etree._Element | None,
        parent_t: tuple[float, float, float, float],
        class_stack: list[frozenset[str]],
    ) -> None:
        tag = _local_name(elem.tag)
        if not tag or tag in _SKIP_TAGS:
            return

        cur_t = _compose_transform(parent_t, _parse_transform(elem.get("transform")))
        cur_classes = frozenset((elem.get("class") or "").split())

        if tag in _DRAW_TAGS:
            cid = _classify_svg_leaf(tag, _get_href(elem), class_stack)
            draw_leaves.append((elem, cid))

            # Track stem up/down direction from sibling notehead Y-center
            if cid == CLASS_TO_ID["Stem"] and parent is not None:
                # parent is <g class="stem">; grandparent is <g class="note"> or <g class="chord">
                grandparent = parent.getparent()
                is_up = _extract_stem_direction(
                    stem_elem=parent,
                    stem_path=elem,
                    parent_elem=grandparent,
                    stem_t=cur_t,
                    parent_t=parent_t,
                    defs_bboxes=defs_bboxes,
                )
                if is_up:
                    stem_up_leaves.append(elem)
                else:
                    stem_down_leaves.append(elem)

            # Track notehead centers
            if tag == "use" and class_stack and "notehead" in class_stack[-1]:
                gid = _get_href(elem).lstrip("#")
                if gid in defs_bboxes:
                    gx0, gy0, gx1, gy1 = defs_bboxes[gid]
                    x0, y0 = _apply_transform(cur_t, gx0, gy0)
                    x1, y1 = _apply_transform(cur_t, gx1, gy1)
                    cx_vb, cy_vb = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                else:
                    cx_vb, cy_vb = cur_t[0] + 0.5 * native_interline_vb, cur_t[1]
                notehead_centers.append(_vb_to_px(cx_vb, cy_vb))

            # Track slur / tie Bezier endpoints
            if tag == "path" and cid in (CLASS_TO_ID["Slur"], CLASS_TO_ID["Tie"]):
                ep = _extract_slur_endpoints(elem, cur_t)
                if ep is not None:
                    p0_px = _vb_to_px(ep[0][0], ep[0][1])
                    p1_px = _vb_to_px(ep[1][0], ep[1][1])
                    kind = "slur" if cid == CLASS_TO_ID["Slur"] else "tie"
                    raw_slurs.append((p0_px, p1_px, kind))

            # Leaf drawing elements (including <text> containing <tspan>) do not recurse further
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
            _walk(child, elem, cur_t, class_stack)
        class_stack.pop()

    _walk(root, None, (0.0, 0.0, 1.0, 1.0), [])

    # 2. Isolate & rasterize each active class via leaf display="none"
    mask_u32 = np.zeros((out_h, out_w), dtype=np.uint32)
    present_classes = sorted({cid for _, cid in draw_leaves})
    saved_display = [(el, el.get("display")) for el, _ in draw_leaves]

    layer_masks_for_text: dict[int, np.ndarray] = {}
    text_like_cids = {
        CLASS_TO_ID["Text"],
        CLASS_TO_ID["Dynamic"],
        CLASS_TO_ID["BarNumber"],
    }

    try:
        for cid in present_classes:
            for el, el_cid in draw_leaves:
                if el_cid == cid:
                    if "display" in el.attrib:
                        del el.attrib["display"]
                else:
                    el.set("display", "none")

            iso_svg = etree.tostring(root, encoding="unicode")
            iso_rgba = _render_svg_rgba(iso_svg, zoom=zoom)
            active = iso_rgba[..., 3] > 0
            if np.any(active):
                mask_u32[active] |= np.uint32(1) << np.uint32(cid)
            if cid in text_like_cids:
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
            up_rgba = _render_svg_rgba(etree.tostring(root, encoding="unicode"), zoom=zoom)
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
            down_rgba = _render_svg_rgba(etree.tostring(root, encoding="unicode"), zoom=zoom)
            stem_down_mask = down_rgba[..., 3] > 0
    finally:
        # Restore original display attributes
        for el, orig in saved_display:
            if orig is None:
                if "display" in el.attrib:
                    del el.attrib["display"]
            else:
                el.set("display", orig)

    # 4. Snap text bounding boxes tightly to rasterized Text/Dynamic/BarNumber masks
    text_boxes: list[dict[str, Any]] = []
    for item in raw_text_items:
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

    # 5. Class 31: TextDiacritic supervision above Cyrillic 'ё'/'й' and Latin accented chars
    text_ink = layer_masks_for_text.get(CLASS_TO_ID["Text"])
    diac_mask = _extract_diacritic_mask(text_boxes, text_ink, height=out_h, width=out_w)
    if np.any(diac_mask):
        mask_u32[diac_mask] |= np.uint32(1) << np.uint32(CLASS_TO_ID["TextDiacritic"])

    # 6. Set BG bit (bit 0) wherever no foreground class is active
    bg = mask_u32 == 0
    mask_u32[bg] = np.uint32(1)

    # 7. Pair slur/tie endpoints with nearest notehead centers
    slurs: list[dict[str, Any]] = []
    nh_arr = np.asarray(notehead_centers, dtype=np.float64) if notehead_centers else None

    def _nearest_notehead(px: float, py: float) -> list[float]:
        if nh_arr is None or len(nh_arr) == 0:
            return [float(px), float(py)]
        dists = (nh_arr[:, 0] - px) ** 2 + (nh_arr[:, 1] - py) ** 2
        idx = int(np.argmin(dists))
        return [float(nh_arr[idx, 0]), float(nh_arr[idx, 1])]

    for p0, p1, kind in raw_slurs:
        sx = float(np.clip(p0[0], 0.0, out_w - 1.0))
        sy = float(np.clip(p0[1], 0.0, out_h - 1.0))
        ex = float(np.clip(p1[0], 0.0, out_w - 1.0))
        ey = float(np.clip(p1[1], 0.0, out_h - 1.0))
        t_start = _nearest_notehead(sx, sy)
        t_end = _nearest_notehead(ex, ey)
        slurs.append(
            {
                "start_xy": [sx, sy],
                "end_xy": [ex, ey],
                "target_start_xy": t_start,
                "target_end_xy": t_end,
                "kind": kind,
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
) -> list[dict[str, Any]]:
    """Render an .mxl or .xml score into WebDataset-ready sample dicts for ``write_webdataset_shard``.

    Randomly varies Verovio engraving parameters (font, scale, staff spacing, text typography)
    and injects Russian/Church Slavonic/European choral lyrics with probability ``inject_cyrillic_prob``.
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

    font = BUNDLED_MUSIC_FONTS[int(gen.integers(0, len(BUNDLED_MUSIC_FONTS)))]
    scale = int(gen.integers(85, 116))
    spacing_staff = int(gen.integers(10, 17))
    text_font = TEXT_FONT_PRESETS[int(gen.integers(0, len(TEXT_FONT_PRESETS)))]

    svgs = render_musicxml_to_svgs(
        work_bytes,
        font=font,
        scale=scale,
        spacing_staff=spacing_staff,
        max_pages=max_pages,
        text_font=text_font,
    )

    safe_id = _sanitize_key(score_id)
    samples: list[dict[str, Any]] = []
    for page_idx, svg_bytes in enumerate(svgs, start=1):
        rendered = rasterize_svg_to_multilabel(
            svg_bytes,
            dpi_scale=1.0,
            normalize_interline=normalize_interline,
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
                    "text_font": text_font,
                    "injected_cyrillic": injected_cyrillic,
                    "text_kinds": wds_kinds,
                },
            }
        )

    return samples
