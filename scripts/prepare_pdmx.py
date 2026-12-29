"""CLI for PDMX curation, MusicXML Cyrillic/Church Slavonic lyric injection, and synthetic WebDataset generation.

Modes:
  1. Synthetic multi-layer choral smoke shards (immediate end-to-end training & testing):
       python scripts/prepare_pdmx.py --smoke-synthetic --out-dir data/smoke --num-samples 8
  2. Strict PDMX metadata filter + 60/25/15 stratification + leak-free split:
       python scripts/prepare_pdmx.py --pdmx-csv PDMX.csv --out-manifest data/pdmx_manifest.csv
  3. MusicXML (.xml / .mxl) Cyrillic, Church Slavonic & European diacritics injection:
       python scripts/prepare_pdmx.py --inject-mxl score.mxl --out-mxl score_cyr.mxl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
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
    candidates = [
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\georgia.ttf",
        r"C:\Windows\Fonts\arial.ttf",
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
    d_diac = _draw_layer("TextDiacritic")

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

            # Mark diacritic band above text if word has 'ё'/'й'/Latin diacritic
            if any(ch in _DIACRITIC_CHARS for ch in text_str):
                diac_y1 = max(0, int(ty1) - 3)
                diac_y2 = min(height - 1, int(ty1) + max(4, int((ty2 - ty1) * 0.30)))
                d_diac.rectangle([int(tx1), diac_y1, int(tx2), diac_y2], fill=255)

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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PDMX curation, MusicXML Cyrillic injection, and synthetic WebDataset CLI.")

    # Mode 1: smoke synthetic shards
    p.add_argument("--smoke-synthetic", action="store_true", help="Generate synthetic multi-layer choral WebDataset .tar shards.")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for --smoke-synthetic shards.")
    p.add_argument("--num-samples", type=int, default=8, help="Number of synthetic pages to generate.")
    p.add_argument("--tile-size", type=int, default=896, help="Synthetic page height/width in pixels.")
    p.add_argument("--shard-size", type=int, default=32, help="Samples per .tar shard.")

    # Mode 2: PDMX metadata filter + stratification + split
    p.add_argument("--pdmx-csv", type=str, default=None, help="Path to PDMX.csv metadata table.")
    p.add_argument("--out-manifest", type=str, default=None, help="Output manifest path (.csv or .json).")
    p.add_argument("--target-count", type=int, default=None, help="Optional target total score count after stratification.")
    p.add_argument("--val-frac", type=float, default=0.08, help="Validation split fraction.")
    p.add_argument("--test-frac", type=float, default=0.07, help="Test split fraction.")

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

    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.smoke_synthetic:
        if not args.out_dir:
            parser.error("--smoke-synthetic requires --out-dir")
        shards = run_smoke_synthetic(
            out_dir=args.out_dir,
            num_samples=args.num_samples,
            tile_size=args.tile_size,
            shard_size=args.shard_size,
            seed=args.seed,
        )
        print(f"Generated {args.num_samples} synthetic choral samples across {len(shards)} shard(s) in {args.out_dir}")
        return 0

    if args.pdmx_csv:
        if not args.out_manifest:
            parser.error("--pdmx-csv requires --out-manifest")
        df = pd.read_csv(args.pdmx_csv)
        curated = curate_pdmx(
            df,
            target_count=args.target_count,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            seed=args.seed,
        )
        out_path = pathlib.Path(args.out_manifest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".json":
            curated.to_json(out_path, orient="records", force_ascii=False, indent=2)
        else:
            curated.to_csv(out_path, index=False)
        counts = curated["split"].value_counts().to_dict() if "split" in curated.columns else {}
        strata = curated["stratum"].value_counts().to_dict() if "stratum" in curated.columns else {}
        print(f"Curated {len(curated)} PDMX scores -> {out_path} | splits={counts} | strata={strata}")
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
