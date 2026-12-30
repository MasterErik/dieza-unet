"""CLI for PDMX curation, MusicXML Cyrillic/Church Slavonic lyric injection, Verovio shard building, and synthetic WebDataset generation.

Modes:
  1. Synthetic multi-layer choral smoke shards (immediate end-to-end training & testing):
       python scripts/prepare_pdmx.py --smoke-synthetic --out-dir data/smoke --num-samples 8
  2. Strict PDMX metadata filter + 25×4 stratification (choral/keyboard/complex/other) + leak-free split:
       python scripts/prepare_pdmx.py --pdmx-csv PDMX.csv --out-manifest data/pdmx_manifest.csv
  3. MusicXML (.xml / .mxl) Cyrillic, Church Slavonic & European diacritics injection:
       python scripts/prepare_pdmx.py --inject-mxl score.mxl --out-mxl score_cyr.mxl
  4. Build real Verovio + resvg_py Multi-Label WebDataset shards from PDMX mxl.tar.gz:
       python scripts/prepare_pdmx.py --build-shards --manifest data/pdmx_manifest.csv --mxl-tar mxl.tar.gz --out-dir data/pdmx/shards
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import sys
import tarfile
from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

# Allow running directly as `python scripts/prepare_pdmx.py` without editable install
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dieza_unet_v7.constants import TARGET_INTERLINE, V7_CLASSES
from dieza_unet_v7.data.dataset import write_webdataset_shard
from dieza_unet_v7.data.masks import encode_multilabel_u32
from dieza_unet_v7.data.pdmx_filter import curate_pdmx
from dieza_unet_v7.data.svg_renderer import render_mxl_bytes_to_samples
from dieza_unet_v7.data.xml_cyrillic import (
    CHORAL_REMARKS,
    assert_valid_choral_text,
    inject_mxl_file,
)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(V7_CLASSES)}

_SYNTHETIC_LYRIC_SAMPLES: tuple[str, ...] = (
    "слё-зы",
    "звёзд-ный",
    "по-ёт",
    "жи-вёт",
    "ра-до-сти",
    "хлѣбъ",
    "свѣтъ",
    "ми-ло-сті-ю",
    "Ѳе-о-до-ръ",
    "мѵ-ро",
    "пѣснь",
    "Più",
    "dé-jà",
    "Łódź",
    "ži-vot",
    "schön",
    "Fuß",
    "ma-ña-na",
)

_DIACRITIC_CHARS: frozenset[str] = frozenset(
    "ёЁйЙіІЇїЎўéèùčšžżóöüäñÉÈÙČŠŽŻÓÖÜÄÑ"
)


def _load_cyrillic_font(size: int = 24) -> ImageFont.ImageFont:
    vendored = _REPO_ROOT / "assets" / "fonts"
    candidates = [
        str(vendored / "Tinos-Regular.ttf"),
        str(vendored / "PTSerif-Regular.ttf"),
        str(vendored / "DejaVuSerif-Regular.ttf"),
        str(vendored / "CharisSIL-Regular.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    ]
    for path in candidates:
        p = pathlib.Path(path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def generate_synthetic_choral_sample(
    key: str,
    height: int = 896,
    width: int = 896,
    interline: float = TARGET_INTERLINE,
    seed: int = 42,
) -> dict:
    """Synthesize a realistic multi-layer choral OMR page with overlapping layers & Cyrillic lyrics.

    Produces:
      - image: uint8 [H, W] grayscale score (white background, dark musical ink)
      - mask_u32: uint32 [H, W] multi-label bitmask (including Staff+Stem+Slur+Dynamic overlaps)
      - stem_up_mask, stem_down_mask: uint8 [H, W]
      - meta: dict with height, width, interline, text_boxes, text_strings, slurs
    """
    rng = np.random.default_rng(seed)
    il = round(interline)

    img = Image.new("L", (width, height), color=255)
    draw_img = ImageDraw.Draw(img)

    # Separate binary canvas per class so overlaps are strictly preserved in uint32 bitmask!
    layers: dict[int, Image.Image] = {}
    draws: dict[int, ImageDraw.ImageDraw] = {}

    def _draw_layer(class_name: str) -> ImageDraw.ImageDraw:
        cid = CLASS_TO_ID[class_name]
        if cid not in layers:
            layers[cid] = Image.new("L", (width, height), color=0)
            draws[cid] = ImageDraw.Draw(layers[cid])
        return draws[cid]

    stem_up_img = Image.new("L", (width, height), color=0)
    stem_up_draw = ImageDraw.Draw(stem_up_img)
    stem_down_img = Image.new("L", (width, height), color=0)
    stem_down_draw = ImageDraw.Draw(stem_down_img)

    lyric_font = _load_cyrillic_font(size=max(16, round(il * 1.1)))
    dyn_font = _load_cyrillic_font(size=max(16, round(il * 1.0)))
    num_font = _load_cyrillic_font(size=max(14, round(il * 0.85)))

    text_boxes: list[list[float]] = []
    text_strings: list[str] = []
    slurs: list[dict] = []

    margin_x = max(48, il * 3)
    right_x = width - margin_x

    # Place 3 choral systems vertically across the page
    n_staves = max(2, min(4, (height - 120) // (il * 11)))
    staff_spacing = (height - 120) // max(n_staves, 1)

    d_staff = _draw_layer("Staff")
    d_ledger = _draw_layer("Ledger")
    d_bar = _draw_layer("Barline")
    d_stem = _draw_layer("Stem")
    d_beam = _draw_layer("Beam")
    d_flag = _draw_layer("Flag")
    d_head_b = _draw_layer("HeadBlack")
    d_head_h = _draw_layer("HeadHalf")
    d_head_w = _draw_layer("HeadWhole")
    d_dot = _draw_layer("Dot")
    d_sharp = _draw_layer("Sharp")
    d_flat = _draw_layer("Flat")
    d_nat = _draw_layer("Natural")
    d_slur = _draw_layer("Slur")
    d_tie = _draw_layer("Tie")
    d_hairpin = _draw_layer("Hairpin")
    d_dyn = _draw_layer("Dynamic")
    d_accent = _draw_layer("Accent")
    d_barnum = _draw_layer("BarNumber")
    d_text = _draw_layer("Text")
    _draw_layer("TextDiacritic")

    ink_color = int(rng.integers(15, 45))

    for s_idx in range(n_staves):
        top_y = 60 + s_idx * staff_spacing
        bot_y = top_y + 4 * il

        # 1. 5 staff lines
        for line_i in range(5):
            ly = top_y + line_i * il
            draw_img.line([(margin_x, ly), (right_x, ly)], fill=ink_color + 15, width=2)
            d_staff.line([(margin_x, ly), (right_x, ly)], fill=255, width=2)

        # 2. Clef (G, F, or C) + Time signature
        clef_name = ("ClefG", "ClefF", "ClefC")[s_idx % 3]
        d_clef = _draw_layer(clef_name)
        clef_box = [margin_x + 8, top_y - il // 2, margin_x + il + 14, bot_y + il // 2]
        draw_img.arc(clef_box, start=30, end=330, fill=ink_color, width=3)
        d_clef.arc(clef_box, start=30, end=330, fill=255, width=3)

        d_ts = _draw_layer("Timesig")
        ts_x = margin_x + il * 2 + 12
        draw_img.text((ts_x, top_y), "4", fill=ink_color, font=num_font)
        draw_img.text((ts_x, top_y + 2 * il), "4", fill=ink_color, font=num_font)
        d_ts.text((ts_x, top_y), "4", fill=255, font=num_font)
        d_ts.text((ts_x, top_y + 2 * il), "4", fill=255, font=num_font)

        # 3. Bar number above left of staff
        bn_str = str(s_idx * 4 + 1)
        draw_img.text((margin_x, top_y - il - 8), bn_str, fill=ink_color, font=num_font)
        d_barnum.text((margin_x, top_y - il - 8), bn_str, fill=255, font=num_font)

        # 4. Barlines
        n_measures = 3
        meas_w = (right_x - (ts_x + il * 2)) // n_measures
        for m_i in range(n_measures + 1):
            bx = ts_x + il * 2 + m_i * meas_w
            draw_img.line([(bx, top_y), (bx, bot_y)], fill=ink_color, width=2)
            d_bar.line([(bx, top_y), (bx, bot_y)], fill=255, width=2)

        # 5. Notes (heads, stems up/down, beams/flags, accidentals, dots, ledgers, accents)
        note_centers: list[tuple[int, int]] = []
        n_notes = 7
        note_start_x = ts_x + il * 3
        note_step = max(il * 2, (right_x - note_start_x - 30) // max(n_notes, 1))

        for n_i in range(n_notes):
            nx = note_start_x + n_i * note_step + int(rng.integers(-4, 5))
            pitch_step = int(rng.integers(-1, 10))
            ny = top_y + (pitch_step * il) // 2
            rx = max(6, round(il * 0.42))
            ry = max(5, round(il * 0.30))
            note_centers.append((nx, ny))

            # Optional ledger line for notes above/below staff
            if ny < top_y:
                ly = top_y - il
                draw_img.line([(nx - rx - 6, ly), (nx + rx + 6, ly)], fill=ink_color, width=2)
                d_ledger.line([(nx - rx - 6, ly), (nx + rx + 6, ly)], fill=255, width=2)
            elif ny > bot_y:
                ly = bot_y + il
                draw_img.line([(nx - rx - 6, ly), (nx + rx + 6, ly)], fill=ink_color, width=2)
                d_ledger.line([(nx - rx - 6, ly), (nx + rx + 6, ly)], fill=255, width=2)

            # Notehead type
            kind = n_i % 5
            bbox = [nx - rx, ny - ry, nx + rx, ny + ry]
            if kind == 4:
                draw_img.ellipse(bbox, outline=ink_color, width=3)
                d_head_w.ellipse(bbox, outline=255, width=3)
            elif kind == 3:
                draw_img.ellipse(bbox, outline=ink_color, width=3)
                d_head_h.ellipse(bbox, outline=255, width=3)
            else:
                draw_img.ellipse(bbox, fill=ink_color)
                d_head_b.ellipse(bbox, fill=255)

            # Augmentation dot on every 3rd note
            if n_i % 3 == 1:
                dx = nx + rx + 5
                draw_img.ellipse([dx - 2, ny - 2, dx + 2, ny + 2], fill=ink_color)
                d_dot.ellipse([dx - 2, ny - 2, dx + 2, ny + 2], fill=255)

            # Stem (up or down) for non-whole notes
            if kind != 4:
                stem_up = (n_i % 2 == 0)
                stem_len = round(il * 3.0)
                if stem_up:
                    sx = nx + rx - 1
                    sy1, sy2 = ny - stem_len, ny
                    draw_img.line([(sx, sy1), (sx, sy2)], fill=ink_color, width=2)
                    d_stem.line([(sx, sy1), (sx, sy2)], fill=255, width=2)
                    stem_up_draw.line([(sx, sy1), (sx, sy2)], fill=255, width=3)
                    if kind == 1:
                        # Flag
                        draw_img.line([(sx, sy1), (sx + 10, sy1 + 14)], fill=ink_color, width=3)
                        d_flag.line([(sx, sy1), (sx + 10, sy1 + 14)], fill=255, width=3)
                else:
                    sx = nx - rx + 1
                    sy1, sy2 = ny, ny + stem_len
                    draw_img.line([(sx, sy1), (sx, sy2)], fill=ink_color, width=2)
                    d_stem.line([(sx, sy1), (sx, sy2)], fill=255, width=2)
                    stem_down_draw.line([(sx, sy1), (sx, sy2)], fill=255, width=3)

            # Accidental overlapping staff line (tests multi-label overlap!)
            if n_i in (0, 2, 5):
                ax = nx - rx - 12
                acc_draw = (d_sharp, d_flat, d_nat)[n_i % 3]
                draw_img.line([(ax - 3, ny - 9), (ax - 3, ny + 9)], fill=ink_color, width=2)
                draw_img.line([(ax + 3, ny - 9), (ax + 3, ny + 9)], fill=ink_color, width=2)
                draw_img.line([(ax - 6, ny - 3), (ax + 6, ny - 4)], fill=ink_color, width=2)
                draw_img.line([(ax - 6, ny + 4), (ax + 6, ny + 3)], fill=ink_color, width=2)
                acc_draw.line([(ax - 3, ny - 9), (ax - 3, ny + 9)], fill=255, width=2)
                acc_draw.line([(ax + 3, ny - 9), (ax + 3, ny + 9)], fill=255, width=2)
                acc_draw.line([(ax - 6, ny - 3), (ax + 6, ny - 4)], fill=255, width=2)
                acc_draw.line([(ax - 6, ny + 4), (ax + 6, ny + 3)], fill=255, width=2)

            # Accent mark above note
            if n_i == 3:
                ay = top_y - il // 2 - 8
                draw_img.line([(nx - 7, ay - 4), (nx + 7, ay), (nx - 7, ay + 4)], fill=ink_color, width=2)
                d_accent.line([(nx - 7, ay - 4), (nx + 7, ay), (nx - 7, ay + 4)], fill=255, width=2)

        # Beam connecting first two notes
        if len(note_centers) >= 2:
            x_a, y_a = note_centers[0]
            x_b, y_b = note_centers[1]
            by = min(y_a, y_b) - round(il * 2.5)
            draw_img.line([(x_a + 6, by), (x_b + 6, by)], fill=ink_color, width=5)
            d_beam.line([(x_a + 6, by), (x_b + 6, by)], fill=255, width=5)

        # 6. Overlapping Slur + Tie + Dynamic + Hairpin (deliberately crossing staff/stem!)
        if len(note_centers) >= 5:
            p1 = note_centers[0]
            p2 = note_centers[3]
            slur_top = min(p1[1], p2[1]) - il
            slur_bot = max(p1[1], p2[1]) + il
            arc_box = [p1[0], slur_top, p2[0], slur_bot]
            draw_img.arc(arc_box, start=190, end=350, fill=ink_color, width=3)
            d_slur.arc(arc_box, start=190, end=350, fill=255, width=3)
            slurs.append(
                {
                    "type": "slur",
                    "start": [float(p1[0]), float((slur_top + slur_bot) * 0.5)],
                    "end": [float(p2[0]), float((slur_top + slur_bot) * 0.5)],
                    "start_note": [float(p1[0]), float(p1[1])],
                    "end_note": [float(p2[0]), float(p2[1])],
                }
            )

            # Tie between notes 4 and 5
            t1 = note_centers[4]
            t2 = note_centers[5]
            tie_box = [t1[0], t1[1] - 8, t2[0], t1[1] + 18]
            draw_img.arc(tie_box, start=10, end=170, fill=ink_color, width=2)
            d_tie.arc(tie_box, start=10, end=170, fill=255, width=2)

            # Dynamic mark intentionally overlapping slur/stem area (reproduces T-10!)
            dyn_str = ("mf", "p", "f")[s_idx % 3]
            dx_pos = (p1[0] + p2[0]) // 2 - 12
            dy_pos = top_y + il // 2
            draw_img.text((dx_pos, dy_pos), dyn_str, fill=ink_color, font=dyn_font)
            d_dyn.text((dx_pos, dy_pos), dyn_str, fill=255, font=dyn_font)

            # Hairpin wedge below staff
            hy = bot_y + il // 2
            hx1 = note_centers[2][0]
            hx2 = note_centers[5][0]
            draw_img.line([(hx1, hy), (hx2, hy - 6)], fill=ink_color, width=2)
            draw_img.line([(hx1, hy), (hx2, hy + 6)], fill=ink_color, width=2)
            d_hairpin.line([(hx1, hy), (hx2, hy - 6)], fill=255, width=2)
            d_hairpin.line([(hx1, hy), (hx2, hy + 6)], fill=255, width=2)

        # 7. Authentic Cyrillic / Church Slavonic / European Latin choral lyrics below staff
        lyric_y = bot_y + round(il * 1.4)
        cur_x = note_start_x - 10
        n_words = 3
        for w_i in range(n_words):
            text_str = _SYNTHETIC_LYRIC_SAMPLES[(s_idx * 5 + w_i + int(rng.integers(0, 4))) % len(_SYNTHETIC_LYRIC_SAMPLES)]
            assert_valid_choral_text(text_str)
            tb = draw_img.textbbox((cur_x, lyric_y), text_str, font=lyric_font)
            tx1, ty1, tx2, ty2 = [float(v) for v in tb]
            if tx2 >= right_x:
                break
            draw_img.text((cur_x, lyric_y), text_str, fill=ink_color, font=lyric_font)
            d_text.text((cur_x, lyric_y), text_str, fill=255, font=lyric_font)

            # Mark diacritic pixels ONLY on real ink in upper band (no blank-paper rectangle, U-07)
            if any(ch in _DIACRITIC_CHARS for ch in text_str):
                diac_y1 = max(0, int(ty1) - 3)
                diac_y2 = min(height, int(ty1) + max(4, int((ty2 - ty1) * 0.35)))
                diac_x1 = max(0, int(tx1))
                diac_x2 = min(width, int(tx2))
                if diac_y2 > diac_y1 and diac_x2 > diac_x1:
                    txt_arr = np.asarray(layers[CLASS_TO_ID["Text"]], dtype=np.uint8)
                    diac_arr = np.asarray(layers[CLASS_TO_ID["TextDiacritic"]], dtype=np.uint8).copy()
                    diac_arr[diac_y1:diac_y2, diac_x1:diac_x2] |= txt_arr[diac_y1:diac_y2, diac_x1:diac_x2]
                    layers[CLASS_TO_ID["TextDiacritic"]] = Image.fromarray(diac_arr, mode="L")
                    draws[CLASS_TO_ID["TextDiacritic"]] = ImageDraw.Draw(layers[CLASS_TO_ID["TextDiacritic"]])

            text_boxes.append([tx1, ty1, tx2, ty2])
            text_strings.append(text_str)
            cur_x = int(tx2) + round(il * 2.2)

    # Optional choral remark at top of page
    remark = CHORAL_REMARKS[int(rng.integers(0, len(CHORAL_REMARKS)))]
    assert_valid_choral_text(remark)
    rb = draw_img.textbbox((margin_x + 40, 18), remark, font=lyric_font)
    draw_img.text((margin_x + 40, 18), remark, fill=ink_color, font=lyric_font)
    d_text.text((margin_x + 40, 18), remark, fill=255, font=lyric_font)
    text_boxes.append([float(v) for v in rb])
    text_strings.append(remark)

    # Assemble multi-label uint32 bitmask (bit 0 = BG where no foreground bit is active)
    layer_arrays = {cid: np.asarray(im, dtype=np.uint8) for cid, im in layers.items()}
    fg_mask = encode_multilabel_u32(layer_arrays, shape=(height, width))
    bg_layer = (fg_mask == 0).astype(np.uint8)
    layer_arrays[CLASS_TO_ID["BG"]] = bg_layer
    mask_u32 = encode_multilabel_u32(layer_arrays, shape=(height, width))

    return {
        "key": key,
        "image": np.asarray(img, dtype=np.uint8),
        "mask_u32": mask_u32,
        "stem_up_mask": (np.asarray(stem_up_img, dtype=np.uint8) > 0).astype(np.uint8),
        "stem_down_mask": (np.asarray(stem_down_img, dtype=np.uint8) > 0).astype(np.uint8),
        "interline": float(interline),
        "text_boxes": text_boxes,
        "text_strings": text_strings,
        "slurs": slurs,
    }


def run_smoke_synthetic(
    out_dir: str | pathlib.Path,
    num_samples: int = 8,
    tile_size: int = 896,
    shard_size: int = 32,
    seed: int = 42,
) -> list[pathlib.Path]:
    """Generate synthetic WebDataset .tar shard(s) and manifest.json in ``out_dir``."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shard_paths: list[pathlib.Path] = []
    batch: list[dict] = []
    shard_idx = 0

    for i in range(num_samples):
        sample = generate_synthetic_choral_sample(
            key=f"smoke_{i:06d}",
            height=tile_size,
            width=tile_size,
            seed=seed + i * 31,
        )
        batch.append(sample)
        if len(batch) >= shard_size or i == num_samples - 1:
            tar_path = out / f"smoke-{shard_idx:06d}.tar"
            write_webdataset_shard(tar_path, batch)
            shard_paths.append(tar_path)
            batch = []
            shard_idx += 1

    manifest = {
        "num_samples": num_samples,
        "tile_size": tile_size,
        "shards": [p.name for p in shard_paths],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return shard_paths


def _normalize_pdmx_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure tolerance to minor PDMX.csv column naming variations without altering canonical columns."""
    out = df.copy()
    alias_map: dict[str, tuple[str, ...]] = {
        "subset:no_license_conflict": (
            "no_license_conflict",
            "subset_no_license_conflict",
            "subset:no_license_conflicts",
        ),
        "subset:all_valid": (
            "subset:valid_mxl_pdf",
            "all_valid",
            "subset_all_valid",
            "is_valid",
        ),
        "subset:rated_deduplicated": (
            "rated_deduplicated",
            "subset_rated_deduplicated",
        ),
        "has_lyrics": (
            "metadata:has_lyrics",
            "lyrics",
        ),
        "mxl": (
            "mxl_path",
            "musicxml",
            "path",
            "file_path",
        ),
        "composer_name": (
            "composer",
            "metadata:composer",
            "metadata:composer_name",
        ),
        "title": (
            "song_name",
            "metadata:title",
            "name",
        ),
    }
    for canonical, aliases in alias_map.items():
        if canonical in out.columns:
            continue
        # Leave real PDMX.csv's subset:valid_mxl_pdf intact (pdmx_filter handles it directly)
        if canonical == "subset:all_valid" and "subset:valid_mxl_pdf" in out.columns:
            continue
        for alias in aliases:
            if alias in out.columns:
                out[canonical] = out[alias]
                break
    return out


def _canonical_mxl_relpath(raw_path: object) -> str:
    """Normalize tar member / manifest mxl path (forward slashes, no leading './' or '/')."""
    if raw_path is None or (isinstance(raw_path, float) and np.isnan(raw_path)):
        return ""
    p = str(raw_path).strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    return p


def _strip_mxl_prefix(rel_path: str) -> str:
    if rel_path.lower().startswith("mxl/"):
        return rel_path[4:]
    return rel_path


def _render_score_worker(
    args: tuple[bytes, str, str, int, float, int, float, tuple[str, ...] | None],
) -> tuple[str, str, list[dict[str, Any]], str | None]:
    """Top-level picklable worker for multiprocessing shard construction on Windows/Linux."""
    mxl_bytes, score_id, split, seed, cyrillic_prob, max_pages, target_interline, verovio_fonts = args
    try:
        samples = render_mxl_bytes_to_samples(
            mxl_bytes=mxl_bytes,
            score_id=score_id,
            rng=np.random.default_rng(seed),
            inject_cyrillic_prob=cyrillic_prob,
            max_pages=max_pages,
            normalize_interline=True,
            target_interline=target_interline,
            verovio_fonts=verovio_fonts,
        )
        return score_id, split, samples, None
    except Exception as exc:  # noqa: BLE001
        return score_id, split, [], f"{type(exc).__name__}: {exc}"


def _sanitize_score_id(raw_sid: object, row_idx: int) -> str:
    """Create a filesystem- and WebDataset-safe score key (no slashes or dots)."""
    text = str(raw_sid).strip().replace("\\", "/")
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    if "." in text:
        text = text.rsplit(".", 1)[0]
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    if not cleaned:
        cleaned = f"row_{row_idx}"
    return f"{cleaned}_{row_idx}"


def _compute_split_quotas(avail: dict[str, int], max_scores: int | None) -> dict[str, int]:
    """Allocate per-split score quotas proportionally when --max-scores caps the manifest.

    Guarantees non-empty val and test splits receive meaningful representation
    (e.g., at least ~5 scores each when max_scores=40 on an 85/8/7 manifest)
    instead of letting sequential tar order starve smaller splits.
    """
    splits = ("train", "val", "test")
    clean_avail = {s: int(max(0, avail.get(s, 0))) for s in splits}
    total_avail = sum(clean_avail.values())
    if max_scores is None or max_scores >= total_avail:
        return clean_avail

    cap = max(0, int(max_scores))
    present = [s for s in splits if clean_avail[s] > 0]
    if cap == 0 or not present:
        return {s: 0 for s in splits}
    if len(present) == 1:
        s0 = present[0]
        return {s: (min(cap, clean_avail[s]) if s == s0 else 0) for s in splits}

    # Start with exact proportional targets
    raw = {s: cap * (clean_avail[s] / total_avail) for s in present}
    quotas = {s: int(np.floor(raw[s])) for s in present}
    rem = cap - sum(quotas.values())
    if rem > 0:
        for s in sorted(present, key=lambda k: raw[k] - quotas[k], reverse=True)[:rem]:
            quotas[s] += 1

    # Ensure small trial/smoke caps (<= 200) don't starve val/test splits,
    # while large builds (--max-scores 8000) preserve exact proportional manifest fractions (~85/8/7) (U-06).
    eval_splits = [s for s in ("val", "test") if s in present]
    if eval_splits and cap >= len(present) and cap <= 200:
        min_eval_target = max(1, round(cap * 0.125))
        for s in eval_splits:
            desired = min(clean_avail[s], min_eval_target)
            if quotas[s] < desired:
                need = desired - quotas[s]
                donors = [d for d in ("train", "val", "test") if d in present and d != s]
                for donor in donors:
                    if need <= 0:
                        break
                    donor_floor = 1 if donor == "train" else min(clean_avail[donor], min_eval_target)
                    spare = max(0, quotas[donor] - donor_floor)
                    take = min(need, spare)
                    quotas[donor] -= take
                    quotas[s] += take
                    need -= take

    # Clamp to available counts and redistribute any overflow
    overflow = 0
    for s in present:
        if quotas[s] > clean_avail[s]:
            overflow += quotas[s] - clean_avail[s]
            quotas[s] = clean_avail[s]
    while overflow > 0:
        room = [s for s in present if quotas[s] < clean_avail[s]]
        if not room:
            break
        for s in room:
            if overflow <= 0:
                break
            quotas[s] += 1
            overflow -= 1

    return {s: quotas.get(s, 0) for s in splits}


def _render_isolated(
    task: tuple[Any, ...],
    worker: Callable[[tuple[Any, ...]], tuple[str, str, list[dict[str, Any]], str | None]],
) -> tuple[str, str, list[dict[str, Any]], str | None]:
    """Render one score in its own process, so a native crash is reported as that score's error."""
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as solo:
        try:
            return solo.submit(worker, task).result()
        except BrokenProcessPool:
            return task[1], task[2], [], "Renderer process crashed (native abort)"


def _load_manifest_dataframe(manifest_path: str | pathlib.Path) -> pd.DataFrame:
    src = pathlib.Path(manifest_path)
    if src.suffix.lower() == ".json":
        df = pd.read_json(src)
    else:
        df = pd.read_csv(src, low_memory=False)
    return _normalize_pdmx_columns(df)


def _scan_existing_shards(out_root: pathlib.Path) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Scan existing split/*.tar shards so resumed builds continue shard numbering cleanly."""
    next_idx: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    existing: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        sp_dir = out_root / sp
        if not sp_dir.is_dir():
            continue
        tars = sorted(sp_dir.glob(f"{sp}-*.tar"))
        max_num = -1
        for tp in tars:
            existing[sp].append(str(tp.relative_to(out_root)).replace("\\", "/"))
            m = re.search(rf"{re.escape(sp)}-(\d+)\.tar$", tp.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
        next_idx[sp] = max_num + 1
    return next_idx, existing


def _load_resume_state(state_path: pathlib.Path) -> tuple[set[str], dict[str, int], dict[str, int]]:
    """Read completed score records from JSONL state log for resumable --build-shards (U-06)."""
    done_ids: set[str] = set()
    succeeded_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    pages_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    if not state_path.exists():
        return done_ids, succeeded_by_split, pages_by_split
    for line in state_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = str(rec.get("score_id", ""))
        sp = str(rec.get("split", "train"))
        ok = bool(rec.get("ok", False))
        pages = int(rec.get("pages", 0))
        if sid:
            done_ids.add(sid)
        if ok and sp in succeeded_by_split:
            succeeded_by_split[sp] += 1
            pages_by_split[sp] += pages
    return done_ids, succeeded_by_split, pages_by_split


def build_pdmx_shards(
    manifest_path: str | pathlib.Path,
    mxl_tar_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    max_scores: int | None = None,
    max_pages_per_score: int = 4,
    shard_size: int = 100,
    workers: int = 4,
    cyrillic_prob: float = 0.5,
    seed: int = 42,
    target_interline: float = TARGET_INTERLINE,
    verovio_fonts: list[str] | tuple[str, ...] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Stream .mxl members from ``mxl.tar.gz``, render via Verovio+resvg_py, and write split WebDataset shards.

    Supports resumable execution via ``completed_scores.jsonl`` + existing shard numbering and
    counts split quotas only against successfully rendered scores (U-06).
    """
    df = _load_manifest_dataframe(manifest_path)
    if "mxl" not in df.columns:
        raise KeyError("Manifest must contain an 'mxl' (or 'path'/'mxl_path') column.")

    out_root = pathlib.Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / "completed_scores.jsonl"

    if resume:
        done_score_ids, resumed_succeeded, resumed_pages = _load_resume_state(state_path)
        shard_counts, shards_by_split = _scan_existing_shards(out_root)
    else:
        done_score_ids = set()
        resumed_succeeded = {"train": 0, "val": 0, "test": 0}
        resumed_pages = {"train": 0, "val": 0, "test": 0}
        shard_counts = {"train": 0, "val": 0, "test": 0}
        shards_by_split = {"train": [], "val": [], "test": []}
        if state_path.exists():
            state_path.unlink()

    # Build lookup indices from normalized mxl path -> manifest entry
    exact_lookup: dict[str, dict[str, Any]] = {}
    stripped_lookup: dict[str, dict[str, Any]] = {}
    basename_counts: dict[str, int] = {}
    basename_lookup: dict[str, dict[str, Any]] = {}
    avail_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    song_col = next((c for c in ("song_id", "id", "mxl", "path") if c in df.columns), None)
    has_split = "split" in df.columns
    has_stratum = "stratum" in df.columns
    stratum_by_score_id: dict[str, str] = {}

    for row_idx, row in df.iterrows():
        raw_mxl = row["mxl"]
        canon = _canonical_mxl_relpath(raw_mxl)
        if not canon:
            continue
        split_val = str(row["split"]).strip().lower() if has_split and pd.notna(row["split"]) else "train"
        if split_val not in ("train", "val", "test"):
            split_val = "train"
        stratum_val = (
            str(row["stratum"]).strip().lower()
            if has_stratum and pd.notna(row["stratum"]) and str(row["stratum"]).strip()
            else "other"
        )
        raw_sid = row[song_col] if song_col is not None and pd.notna(row[song_col]) else f"row_{row_idx}"
        sid_clean = _sanitize_score_id(raw_sid, int(row_idx))
        stratum_by_score_id[sid_clean] = stratum_val
        entry = {
            "row_idx": int(row_idx),
            "score_id": sid_clean,
            "mxl_path": canon,
            "split": split_val,
            "stratum": stratum_val,
            "seed": int(seed) + int(row_idx) * 9973,
        }
        exact_lookup[canon] = entry
        stripped = _strip_mxl_prefix(canon)
        stripped_lookup.setdefault(stripped, entry)
        base = canon.rsplit("/", 1)[-1]
        basename_counts[base] = basename_counts.get(base, 0) + 1
        basename_lookup[base] = entry
        avail_by_split[split_val] += 1

    unique_basename_lookup = {
        base: entry for base, entry in basename_lookup.items() if basename_counts.get(base, 0) == 1
    }

    split_limits = _compute_split_quotas(avail_by_split, max_scores=max_scores)
    succeeded_by_split: dict[str, int] = dict(resumed_succeeded)
    in_flight_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    matched_by_split: dict[str, int] = dict(resumed_succeeded)

    buffers: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    pages_by_split: dict[str, int] = dict(resumed_pages)
    pending_state_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    def _append_state_records(records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with state_path.open("a", encoding="utf-8") as sf:
            for rec in records:
                sf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _flush_split(split_name: str, force: bool = False) -> None:
        buf = buffers[split_name]
        flushed_any = False
        while len(buf) >= shard_size or (force and len(buf) > 0):
            chunk = buf[:shard_size] if len(buf) >= shard_size else buf[:]
            del buf[: len(chunk)]
            idx = shard_counts[split_name]
            shard_counts[split_name] += 1
            split_dir = out_root / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            tar_file = split_dir / f"{split_name}-{idx:06d}.tar"
            write_webdataset_shard(tar_file, chunk)
            shards_by_split[split_name].append(str(tar_file.relative_to(out_root)).replace("\\", "/"))
            flushed_any = True
        if flushed_any and pending_state_records[split_name]:
            _append_state_records(pending_state_records[split_name])
            pending_state_records[split_name].clear()

    matched_rows: set[int] = set()
    matched_scores = sum(resumed_succeeded.values())
    succeeded_scores = sum(resumed_succeeded.values())
    failed_scores = 0
    skipped_unmatched = 0
    skipped_quota_full = 0
    skipped_resumed = 0
    errors: list[dict[str, str]] = []
    max_error_log = 100

    def _record_result(score_id: str, split_name: str, samples: list[dict[str, Any]], err: str | None) -> None:
        nonlocal succeeded_scores, failed_scores
        in_flight_by_split[split_name] = max(0, in_flight_by_split[split_name] - 1)
        if err is not None:
            failed_scores += 1
            if len(errors) < max_error_log:
                errors.append({"score_id": score_id, "split": split_name, "error": err})
            _append_state_records([{"score_id": score_id, "split": split_name, "ok": False, "pages": 0}])
            return
        if not samples:
            failed_scores += 1
            if len(errors) < max_error_log:
                errors.append({"score_id": score_id, "split": split_name, "error": "Rendered 0 non-empty pages"})
            _append_state_records([{"score_id": score_id, "split": split_name, "ok": False, "pages": 0}])
            return
        if succeeded_by_split[split_name] >= split_limits[split_name]:
            return
        succeeded_scores += 1
        succeeded_by_split[split_name] += 1
        pages_by_split[split_name] += len(samples)
        score_stratum = stratum_by_score_id.get(score_id, "other")
        for sample in samples:
            sample.setdefault("meta", {})["stratum"] = score_stratum
        buffers[split_name].extend(samples)
        pending_state_records[split_name].append(
            {"score_id": score_id, "split": split_name, "ok": True, "pages": len(samples)}
        )
        _flush_split(split_name, force=False)

    def _match_member(member_name: str) -> dict[str, Any] | None:
        canon = _canonical_mxl_relpath(member_name)
        if not canon:
            return None
        if canon in exact_lookup:
            return exact_lookup[canon]
        stripped = _strip_mxl_prefix(canon)
        if stripped in stripped_lookup:
            return stripped_lookup[stripped]
        if stripped in exact_lookup:
            return exact_lookup[stripped]
        prefixed = f"mxl/{stripped}"
        if prefixed in exact_lookup:
            return exact_lookup[prefixed]
        base = canon.rsplit("/", 1)[-1]
        if base in unique_basename_lookup:
            return unique_basename_lookup[base]
        return None

    use_pool = int(workers) > 1
    max_in_flight = max(int(workers) * 3, 4)
    fonts_tuple = tuple(verovio_fonts) if verovio_fonts else None

    executor = concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) if use_pool else None
    in_flight: dict[concurrent.futures.Future, tuple[Any, ...]] = {}

    def _collect(return_when: str) -> None:
        """Record finished futures; if a malformed score killed a worker, retry each lost score in isolation."""
        nonlocal executor, in_flight
        done, _ = concurrent.futures.wait(in_flight, return_when=return_when)
        lost: list[tuple[Any, ...]] = []
        for fut in done:
            task = in_flight.pop(fut)
            try:
                result = fut.result()
            except BrokenProcessPool:
                lost.append(task)
                continue
            _record_result(*result)
        if not lost:
            return
        # A broken pool fails every pending future, so the remaining ones are lost as well.
        lost.extend(in_flight.values())
        in_flight = {}
        executor.shutdown(wait=True)
        for task in lost:
            _record_result(*_render_isolated(task, _render_score_worker))
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=int(workers))

    try:
        with tarfile.open(mxl_tar_path, mode="r|*") as tf:
            for member in tf:
                if all(succeeded_by_split[s] >= split_limits[s] for s in ("train", "val", "test")):
                    break
                if not member.isfile():
                    continue
                low_name = member.name.lower()
                if not low_name.endswith((".mxl", ".xml", ".musicxml")):
                    continue

                entry = _match_member(member.name)
                if entry is None or entry["row_idx"] in matched_rows:
                    skipped_unmatched += 1
                    continue

                if entry["score_id"] in done_score_ids:
                    matched_rows.add(entry["row_idx"])
                    skipped_resumed += 1
                    continue

                sp_name = entry["split"]
                # Wait for in-flight tasks if split appears full only due to pending renders
                while (
                    succeeded_by_split[sp_name] < split_limits[sp_name]
                    and succeeded_by_split[sp_name] + in_flight_by_split[sp_name] >= split_limits[sp_name]
                    and in_flight
                ):
                    _collect(concurrent.futures.FIRST_COMPLETED)

                if succeeded_by_split[sp_name] >= split_limits[sp_name]:
                    skipped_quota_full += 1
                    continue

                fh = tf.extractfile(member)
                if fh is None:
                    continue
                mxl_bytes = fh.read()
                matched_rows.add(entry["row_idx"])
                matched_by_split[sp_name] += 1
                matched_scores += 1
                in_flight_by_split[sp_name] += 1

                task = (
                    mxl_bytes,
                    entry["score_id"],
                    sp_name,
                    entry["seed"],
                    float(cyrillic_prob),
                    int(max_pages_per_score),
                    float(target_interline),
                    fonts_tuple,
                )
                if executor is None:
                    sid, sp, samples, err = _render_score_worker(task)
                    _record_result(sid, sp, samples, err)
                else:
                    try:
                        in_flight[executor.submit(_render_score_worker, task)] = task
                    except BrokenProcessPool:
                        _collect(concurrent.futures.ALL_COMPLETED)
                        in_flight[executor.submit(_render_score_worker, task)] = task
                    if len(in_flight) >= max_in_flight:
                        _collect(concurrent.futures.FIRST_COMPLETED)

        # Drain remaining futures
        while in_flight:
            _collect(concurrent.futures.FIRST_COMPLETED)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    for sp in ("train", "val", "test"):
        _flush_split(sp, force=True)

    summary: dict[str, Any] = {
        "manifest": str(manifest_path),
        "mxl_tar": str(mxl_tar_path),
        "out_dir": str(out_root),
        "manifest_total": len(df),
        "split_limits": split_limits,
        "matched_by_split": matched_by_split,
        "succeeded_by_split": succeeded_by_split,
        "matched_scores": int(matched_scores),
        "succeeded_scores": int(succeeded_scores),
        "failed_scores": int(failed_scores),
        "skipped_unmatched": int(skipped_unmatched),
        "skipped_quota_full": int(skipped_quota_full),
        "skipped_resumed": int(skipped_resumed),
        "total_pages": int(sum(pages_by_split.values())),
        "pages_by_split": pages_by_split,
        "shards_by_split": shards_by_split,
        "max_pages_per_score": int(max_pages_per_score),
        "shard_size": int(shard_size),
        "cyrillic_prob": float(cyrillic_prob),
        "target_interline": float(target_interline),
        "verovio_fonts": list(fonts_tuple) if fonts_tuple is not None else None,
        "resumed": bool(resume),
        "errors": errors,
    }
    (out_root / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PDMX curation, MusicXML Cyrillic injection, Verovio shard builder, and synthetic WebDataset CLI."
    )

    # Mode 1: smoke synthetic shards
    p.add_argument("--smoke-synthetic", action="store_true", help="Generate synthetic multi-layer choral WebDataset .tar shards.")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for --smoke-synthetic or --build-shards.")
    p.add_argument("--num-samples", type=int, default=8, help="Number of synthetic pages to generate.")
    p.add_argument("--tile-size", type=int, default=896, help="Synthetic page height/width in pixels.")
    p.add_argument("--shard-size", type=int, default=None, help="Samples per .tar shard (default 32 for smoke, 100 for build-shards).")

    # Mode 2: PDMX metadata filter + stratification + split
    p.add_argument("--pdmx-csv", type=str, default=None, help="Path to PDMX.csv metadata table.")
    p.add_argument("--out-manifest", type=str, default=None, help="Output manifest path (.csv or .json).")
    p.add_argument("--target-count", type=int, default=None, help="Optional target total score count after stratification.")
    p.add_argument("--val-frac", type=float, default=0.08, help="Validation split fraction.")
    p.add_argument("--test-frac", type=float, default=0.07, help="Test split fraction.")
    p.add_argument("--holdout-json", type=str, default=None, help="Optional JSON file listing closed holdout IDs/patterns.")

    # Mode 3: MusicXML Cyrillic/Church Slavonic injection
    p.add_argument("--inject-mxl", type=str, default=None, help="Input .xml or .mxl file for lyric injection.")
    p.add_argument("--out-mxl", type=str, default=None, help="Output .xml or .mxl file.")
    p.add_argument(
        "--mode",
        type=str,
        default="mixed",
        choices=("mixed", "russian", "slavonic", "european"),
        help="Lyric bank mode for --inject-mxl.",
    )

    # Mode 4: Build real Verovio + resvg_py multi-label WebDataset shards from PDMX mxl.tar.gz
    p.add_argument("--build-shards", action="store_true", help="Stream PDMX mxl.tar.gz and render Multi-Label WebDataset shards.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config to read data.* defaults (verovio_fonts, cyrillic_injection_prob, target_interline).")
    p.add_argument("--manifest", type=str, default=None, help="Path to curated manifest (.csv or .json) for --build-shards.")
    p.add_argument("--mxl-tar", type=str, default=None, help="Path to PDMX mxl.tar.gz archive for --build-shards.")
    p.add_argument("--max-scores", type=int, default=None, help="Optional cap on matched scores to render in --build-shards.")
    p.add_argument("--max-pages-per-score", type=int, default=4, help="Maximum pages rendered per score in --build-shards.")
    p.add_argument("--workers", type=int, default=4, help="Parallel worker processes for --build-shards.")
    p.add_argument("--cyrillic-prob", type=float, default=None, help="Probability of injecting Cyrillic/Slavonic/European lyrics per score (overrides --config).")
    p.add_argument("--no-resume", action="store_true", help="Start --build-shards fresh instead of resuming from completed_scores.jsonl.")

    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.smoke_synthetic:
        if not args.out_dir:
            parser.error("--smoke-synthetic requires --out-dir")
        shard_size = args.shard_size if args.shard_size is not None else 32
        shards = run_smoke_synthetic(
            out_dir=args.out_dir,
            num_samples=args.num_samples,
            tile_size=args.tile_size,
            shard_size=shard_size,
            seed=args.seed,
        )
        print(f"Generated {args.num_samples} synthetic choral samples across {len(shards)} shard(s) in {args.out_dir}")
        return 0

    if args.build_shards:
        if not args.manifest or not args.mxl_tar or not args.out_dir:
            parser.error("--build-shards requires --manifest, --mxl-tar, and --out-dir")
        cfg_data: dict[str, Any] = {}
        if args.config:
            cfg_obj = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8")) or {}
            cfg_data = dict(cfg_obj.get("data", {}) or {})
        cyrillic_prob = (
            float(args.cyrillic_prob)
            if args.cyrillic_prob is not None
            else float(cfg_data.get("cyrillic_injection_prob", 0.5))
        )
        target_il = float(cfg_data.get("target_interline", TARGET_INTERLINE))
        verovio_fonts = cfg_data.get("verovio_fonts")
        shard_size = args.shard_size if args.shard_size is not None else 100
        summary = build_pdmx_shards(
            manifest_path=args.manifest,
            mxl_tar_path=args.mxl_tar,
            out_dir=args.out_dir,
            max_scores=args.max_scores,
            max_pages_per_score=args.max_pages_per_score,
            shard_size=shard_size,
            workers=args.workers,
            cyrillic_prob=cyrillic_prob,
            seed=args.seed,
            target_interline=target_il,
            verovio_fonts=verovio_fonts,
            resume=not args.no_resume,
        )
        print(
            f"Built {summary['total_pages']} pages from {summary['succeeded_scores']}/{summary['matched_scores']} "
            f"scores (failed={summary['failed_scores']}, resumed_skipped={summary['skipped_resumed']}) "
            f"-> {args.out_dir} | pages={summary['pages_by_split']}"
        )
        return 0

    if args.pdmx_csv:
        if not args.out_manifest:
            parser.error("--pdmx-csv requires --out-manifest")
        df = _normalize_pdmx_columns(pd.read_csv(args.pdmx_csv, low_memory=False))
        curated = curate_pdmx(
            df,
            target_count=args.target_count,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            seed=args.seed,
            holdout_json=args.holdout_json,
        )
        out_path = pathlib.Path(args.out_manifest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".json":
            curated.to_json(out_path, orient="records", force_ascii=False, indent=2)
        else:
            curated.to_csv(out_path, index=False)
        counts = curated["split"].value_counts().to_dict() if "split" in curated.columns else {}
        strata = curated["stratum"].value_counts().to_dict() if "stratum" in curated.columns else {}
        tiers = curated["quality_tier"].value_counts().to_dict() if "quality_tier" in curated.columns else {}
        print(f"Curated {len(curated)} PDMX scores -> {out_path} | splits={counts} | strata={strata} | tiers={tiers}")
        return 0

    if args.inject_mxl:
        if not args.out_mxl:
            parser.error("--inject-mxl requires --out-mxl")
        records = inject_mxl_file(
            in_path=args.inject_mxl,
            out_path=args.out_mxl,
            mode=args.mode,
            seed=args.seed,
        )
        print(f"Injected {len(records)} choral lyric/remark entries ({args.mode}) -> {args.out_mxl}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
