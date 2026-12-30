"""Tests for Phase 4 real-scan adaptation, Noisy Student self-training, and pseudo-labeling CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dieza_unet_v7.constants import CHORAL_ALPHABET, GEOM_CHANNELS, V7_CLASSES
from dieza_unet_v7.data.dataset import (
    ChoralOmrDataset,
    choral_collate_fn,
    read_webdataset_shard,
    write_webdataset_shard,
)
from dieza_unet_v7.data.masks import encode_multilabel_u32
from dieza_unet_v7.models import DiezaUNetV7, DiezaUNetV7TextHead, build_model_from_config, load_config
from dieza_unet_v7.training.self_train import (
    MixedSyntheticRealDataset,
    export_cvat_package,
    extract_candidate_text_boxes,
    generate_pseudo_label_from_logits,
    rank_hardest_pages,
)

V6_ONNX = REPO_ROOT / "models" / "dieza-unet-v6.onnx"
VISKOV_PDF = REPO_ROOT / "tests" / "fixtures" / "А. Висков - Херувимская песнь.pdf"
V8_CONFIG = REPO_ROOT / "configs" / "v8_0_realscan_large.yaml"


def test_generate_pseudo_label_softmax_confidence_and_entropy() -> None:
    # 24 classes, 4x4 grid with 4 distinct regimes:
    #   row 0: confident BG (class 0, prob ~0.99)
    #   row 1: confident FG HeadBlack (class 3, prob ~0.99)
    #   row 2: uncertain FG (class 9 ~0.55 vs class 0 ~0.45 -> below fg_conf_thresh=0.85)
    #   row 3: uncertain BG (class 0 ~0.75 vs class 1 ~0.25 -> below bg_conf_thresh=0.90)
    logits = np.full((24, 4, 4), -10.0, dtype=np.float32)

    # Row 0: confident BG
    logits[0, 0, :] = 6.0
    # Row 1: confident FG class 3
    logits[3, 1, :] = 6.0
    # Row 2: uncertain FG (logits[9]=0.2, logits[0]=0.0 -> p[9] ~0.55)
    logits[9, 2, :] = 0.2
    logits[0, 2, :] = 0.0
    # Row 3: uncertain BG (logits[0]=1.1, logits[1]=0.0 -> p[0] ~0.75 < 0.90)
    logits[0, 3, :] = 1.1
    logits[1, 3, :] = 0.0

    res = generate_pseudo_label_from_logits(
        logits,
        multilabel=False,
        fg_conf_thresh=0.85,
        bg_conf_thresh=0.90,
    )

    assert res["mask_u32"].shape == (4, 4)
    assert res["mask_u32"].dtype == np.uint32
    assert res["confidence_weight"].shape == (4, 4)
    assert res["confidence_weight"].dtype == np.float32

    # Rows 0 & 1 are confident (weight 1.0); rows 2 & 3 are uncertain (weight 0.0)
    assert np.all(res["confidence_weight"][0, :] == 1.0)
    assert np.all(res["confidence_weight"][1, :] == 1.0)
    assert np.all(res["confidence_weight"][2, :] == 0.0)
    assert np.all(res["confidence_weight"][3, :] == 0.0)

    # Bitmask carries exact confident bits and zero on uncertain rows
    assert np.all(res["mask_u32"][0, :] == np.uint32(1 << 0))
    assert np.all(res["mask_u32"][1, :] == np.uint32(1 << 3))
    assert np.all(res["mask_u32"][2, :] == np.uint32(0))
    assert np.all(res["mask_u32"][3, :] == np.uint32(0))

    assert res["uncertain_fraction"] == pytest.approx(0.5, abs=1e-6)
    assert 0.5 < res["mean_fg_confidence"] < 0.95
    assert res["mean_entropy"] > 0.0

    # Compare entropy: a purely confident logit map must have much lower entropy
    conf_logits = np.full((24, 4, 4), -10.0, dtype=np.float32)
    conf_logits[3, :, :] = 8.0
    conf_res = generate_pseudo_label_from_logits(conf_logits, multilabel=False)
    assert conf_res["mean_entropy"] < res["mean_entropy"]
    assert conf_res["uncertain_fraction"] == pytest.approx(0.0, abs=1e-6)
    assert conf_res["mean_fg_confidence"] > 0.99


def test_generate_pseudo_label_sigmoid_multilabel_overlap_and_uncertainty() -> None:
    # 32 classes sigmoid, 4x4 grid (U-10 / #12 / #23):
    #   row 0: confident BG even when probs[0] drifted to ~0.30 (all FG ~0.002 -> bg_prob=1-max_fg=0.998 >= 0.90)
    #   row 1: confident overlapping FG: Staff(1) + Slur(24) + Dynamic(27) all ~0.99
    #   row 2: partial uncertain overlap: Staff(1) ~0.99, Sharp(9) ~0.55 -> weight MUST be 0.0
    #   row 3: uncertain BG: max_fg = sigmoid(-1.1) ~= 0.25 -> bg_prob ~= 0.75 < 0.90 -> weight MUST be 0.0
    logits = np.full((32, 4, 4), -6.0, dtype=np.float32)

    logits[0, 0, :] = -0.85  # probs[0] ~= 0.30, all FG ~= 0.0025 -> still confident BG!
    logits[1, 1, :] = 5.0
    logits[24, 1, :] = 5.0
    logits[27, 1, :] = 5.0

    logits[1, 2, :] = 5.0
    logits[9, 2, :] = 0.2  # sigmoid(0.2) ~= 0.55 -> uncertain!

    logits[0, 3, :] = 5.0
    logits[1, 3, :] = -1.1  # max_fg ~= 0.25 -> bg_prob ~= 0.75 < 0.90 -> uncertain BG!

    res = generate_pseudo_label_from_logits(
        logits,
        multilabel=True,
        fg_conf_thresh=0.85,
        bg_conf_thresh=0.90,
    )

    assert res["mask_u32"].dtype == np.uint32
    assert res["confidence_weight"].dtype == np.float32

    assert np.all(res["confidence_weight"][0, :] == 1.0)
    assert np.all(res["confidence_weight"][1, :] == 1.0)
    assert np.all(res["confidence_weight"][2, :] == 0.0)
    assert np.all(res["confidence_weight"][3, :] == 0.0)

    expected_overlap = np.uint32((1 << 1) | (1 << 24) | (1 << 27))
    assert np.all(res["mask_u32"][0, :] == np.uint32(1))
    assert np.all(res["mask_u32"][1, :] == expected_overlap)
    assert np.all(res["mask_u32"][2, :] == np.uint32(0))
    assert np.all(res["mask_u32"][3, :] == np.uint32(0))
    assert res["uncertain_fraction"] == pytest.approx(0.5, abs=1e-6)

    # U-20 / #12: extract_candidate_text_boxes reads bit 22 directly from uint32 even when Slur(24) overlaps!
    u32_overlap = np.zeros((48, 64), dtype=np.uint32)
    u32_overlap[20:32, 10:40] = np.uint32((1 << 22) | (1 << 24))
    boxes_u32 = extract_candidate_text_boxes(u32_overlap)
    assert len(boxes_u32) == 1 and boxes_u32[0]["bbox"] == [10.0, 20.0, 40.0, 32.0]


def test_rank_hardest_pages_orders_by_uncertainty_and_entropy() -> None:
    pages = [
        {
            "page_id": "easy",
            "mean_entropy": 0.05,
            "fg_entropy": 0.08,
            "mean_fg_confidence": 0.97,
            "uncertain_fraction": 0.01,
        },
        {
            "page_id": "hardest",
            "mean_entropy": 0.65,
            "fg_entropy": 1.15,
            "mean_fg_confidence": 0.58,
            "uncertain_fraction": 0.32,
        },
        {
            "page_id": "medium",
            "mean_entropy": 0.25,
            "fg_entropy": 0.42,
            "mean_fg_confidence": 0.82,
            "uncertain_fraction": 0.10,
        },
    ]

    ranked = rank_hardest_pages(pages, top_k=2)
    assert len(ranked) == 2
    assert [p["page_id"] for p in ranked] == ["hardest", "medium"]
    assert ranked[0]["difficulty_rank"] == 1
    assert ranked[1]["difficulty_rank"] == 2
    assert ranked[0]["difficulty_score"] > ranked[1]["difficulty_score"]
    # Input list must not be mutated
    assert "difficulty_score" not in pages[0]


def test_export_cvat_package_structure_and_json_validity(tmp_path: Path) -> None:
    h, w = 64, 80
    img = np.full((h, w), 240, dtype=np.uint8)
    mask_u32 = encode_multilabel_u32(
        {
            1: np.pad(np.ones((4, 60), dtype=np.uint8), ((10, 50), (10, 10))),
            22: np.pad(np.ones((12, 30), dtype=np.uint8), ((40, 12), (20, 30))),
            24: np.pad(np.ones((4, 20), dtype=np.uint8), ((20, 40), (25, 35))),
        },
        shape=(h, w),
    )

    pages = [
        {
            "page_id": "scan_page_01",
            "source": "choir_scan.pdf",
            "page_index": 0,
            "image": img,
            "mask_u32": mask_u32,
            "mean_fg_confidence": 0.78,
            "mean_entropy": 0.34,
            "uncertain_fraction": 0.14,
            "difficulty_score": 0.42,
            "difficulty_rank": 1,
        }
    ]

    out_dir = export_cvat_package(pages, tmp_path / "cvat_out")
    assert out_dir == tmp_path / "cvat_out"
    assert (out_dir / "images" / "scan_page_01.png").exists()
    assert (out_dir / "masks" / "scan_page_01.png").exists()
    ann_path = out_dir / "annotations.json"
    assert ann_path.exists()

    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    assert ann["format"] == "dieza-cvat-v1"
    assert ann["num_pages"] == 1
    assert ann["num_classes"] == len(V7_CLASSES) == 32
    assert len(ann["class_legend"]) == 32
    assert [c["name"] for c in ann["class_legend"]] == list(V7_CLASSES)

    page_meta = ann["pages"][0]
    assert page_meta["page_id"] == "scan_page_01"
    assert page_meta["difficulty_score"] == pytest.approx(0.42, abs=1e-5)
    assert page_meta["width"] == w and page_meta["height"] == h
    # Candidate text box automatically detected from class 22 (Text)
    assert len(page_meta["text_boxes"]) >= 1
    assert page_meta["text_boxes"][0]["label"] == "Text"

    # Indexed PNG preserves exact V7 class IDs (including Slur=24 and Text=22) AND lossless u32 saved (#12)
    mask_png = np.asarray(Image.open(out_dir / page_meta["mask"]), dtype=np.uint8)
    assert mask_png.shape == (h, w)
    assert 1 in mask_png and 22 in mask_png and 24 in mask_png
    assert "mask_u32" in page_meta and (out_dir / page_meta["mask_u32"]).exists()

    # Roundtrip through scripts/import_cvat.py -> WebDataset shard (U-20)
    ann["pages"][0]["text_boxes"][0]["text"] = "Слава"
    ann_path.write_text(json.dumps(ann, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import import_cvat

    imported_dir = tmp_path / "cvat_shards"
    imp_rep = import_cvat.import_cvat_package(out_dir, imported_dir)
    assert imp_rep["num_pages"] == 1 and imp_rep["num_text_boxes"] == 1
    ds_cvat = ChoralOmrDataset(imp_rep["shards"], tile_size=64, multilabel=True, augment=False)
    cvat_item = ds_cvat[0]
    assert cvat_item["has_geom_gt"] is False
    assert cvat_item["text_strings"] == ["Слава"]
    assert float(cvat_item["confidence_weight"].min()) == pytest.approx(1.0)


def _make_shard(tar_path: Path, count: int, tag: str, h: int = 64, w: int = 64) -> Path:
    samples = []
    for i in range(count):
        img = np.full((h, w), 250 if tag == "synth" else 220, dtype=np.uint8)
        staff = np.zeros((h, w), dtype=np.uint8)
        staff[16:18, 4:60] = 1
        head = np.zeros((h, w), dtype=np.uint8)
        head[24:32, 20:28] = 1
        slur = np.zeros((h, w), dtype=np.uint8)
        slur[20:22, 16:40] = 1
        bg = ((staff | head | slur) == 0).astype(np.uint8)
        mask_u32 = encode_multilabel_u32({0: bg, 1: staff, 3: head, 24: slur}, shape=(h, w))
        samples.append(
            {
                "key": f"{tag}_{i:04d}",
                "image": img,
                "mask_u32": mask_u32,
                "text_boxes": [[8.0, 42.0, 52.0, 58.0]],
                "text_strings": ["Поётъ" if tag == "synth" else "Хоръ"],
                "slurs": [{"start": [16.0, 21.0], "end": [40.0, 21.0]}],
            }
        )
    return write_webdataset_shard(tar_path, samples)


def test_mixed_synthetic_real_dataset_ratio_and_collate(tmp_path: Path) -> None:
    synth_tar = _make_shard(tmp_path / "synth.tar", count=6, tag="synth")
    real_tar = _make_shard(tmp_path / "real.tar", count=3, tag="real")

    synth_ds = ChoralOmrDataset(synth_tar, tile_size=64, multilabel=True, augment=False, seed=11)
    real_ds = ChoralOmrDataset(real_tar, tile_size=64, multilabel=True, augment=False, seed=22)

    mixed = MixedSyntheticRealDataset(
        synthetic_ds=synth_ds,
        real_ds=real_ds,
        synthetic_ratio=0.70,
        epoch_length=100,
        seed=42,
    )

    assert len(mixed) == 100
    sources = [mixed.source_at(i) for i in range(len(mixed))]
    assert sources.count("synthetic") == 70
    assert sources.count("real") == 30

    # Deterministic for same seed/epoch
    mixed_same = MixedSyntheticRealDataset(
        synthetic_ds=synth_ds,
        real_ds=real_ds,
        synthetic_ratio=0.70,
        epoch_length=100,
        seed=42,
    )
    assert [mixed_same.source_at(i) for i in range(100)] == sources

    # set_epoch reshuffles order while keeping exact 70/30 counts
    mixed.set_epoch(1)
    sources_ep1 = [mixed.source_at(i) for i in range(100)]
    assert sources_ep1.count("synthetic") == 70
    assert sources_ep1.count("real") == 30
    assert sources_ep1 != sources

    # Full compatibility with DataLoader + choral_collate_fn
    loader = DataLoader(mixed, batch_size=8, shuffle=False, collate_fn=choral_collate_fn)
    batch = next(iter(loader))
    assert batch["image"].shape == (8, 1, 64, 64)
    assert batch["mask"].shape == (8, len(V7_CLASSES), 64, 64)
    assert batch["overlap_weight"].shape == (8, 64, 64)
    assert batch["geom"].shape == (8, len(GEOM_CHANNELS), 64, 64)
    assert batch["geom_mask"].shape == (8, 2, 64, 64)
    assert batch["text_boxes"].ndim == 2 and batch["text_boxes"].shape[1] == 5
    assert len(batch["text_strings"]) == batch["text_boxes"].shape[0]
    assert batch["text_targets"].ndim == 1
    assert batch["text_target_lengths"].shape[0] == len(batch["text_strings"])

    # U-09 / U-20 (#8): confidence_weight MUST remain separate from overlap_weight for separate DS pooling!
    class _ConfRealWrapper:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, idx: int) -> dict:
            item = dict(real_ds[idx])
            cw = torch.ones((64, 64), dtype=torch.float32)
            cw[:32, :] = 0.0
            item["confidence_weight"] = cw
            return item

    mixed_cw = MixedSyntheticRealDataset(
        synthetic_ds=synth_ds,
        real_ds=_ConfRealWrapper(),
        synthetic_ratio=0.0,
        epoch_length=2,
        seed=7,
    )
    sample_cw = mixed_cw[0]
    assert float(sample_cw["confidence_weight"][:32, :].max()) == 0.0
    assert float(sample_cw["confidence_weight"][32:, :].min()) == 1.0
    assert float(sample_cw["overlap_weight"][:32, :].min()) >= 1.0


def test_v8_0_realscan_large_config_builds_valid_model() -> None:
    cfg = load_config(V8_CONFIG)
    assert cfg["experiment"] == "dieza_unet_v8_0_realscan_large"
    assert cfg["phase"] == 4
    assert cfg["profile"] == "large"
    assert cfg["model"]["num_classes"] == 32
    assert cfg["model"]["activation"] == "sigmoid"
    assert cfg["model"]["geom_head"] is True
    assert cfg["model"]["geom_channels"] == 8
    assert cfg["model"]["text_head"] is True
    assert cfg["data"]["tile_size"] == 1024
    assert cfg["data"]["synthetic_ratio"] == pytest.approx(0.70)
    assert cfg["data"]["real_ratio"] == pytest.approx(0.30)
    assert cfg["self_training"]["pseudo_conf_threshold"] == pytest.approx(0.85)
    assert cfg["self_training"]["cvat_hardest_k"] == 30
    assert cfg["train"]["epochs"] == 10
    assert cfg["train"]["lr"] == pytest.approx(5.0e-5)

    model = build_model_from_config(cfg)
    assert isinstance(model, DiezaUNetV7)
    assert model.vision.num_classes == 32
    assert model.vision.activation == "sigmoid"
    assert model.vision.geom_head is not None
    assert isinstance(model.text_head, DiezaUNetV7TextHead)

    model.eval()
    x = torch.randn(1, 1, 64, 64)
    boxes = torch.tensor([[0.0, 4.0, 8.0, 56.0, 28.0]], dtype=torch.float32)
    with torch.no_grad():
        out = model(x, boxes=boxes)
    assert out["logits"].shape == (1, 32, 64, 64)
    assert out["geom"].shape == (1, 8, 64, 64)
    assert out["char_logits"].shape[0] == 1 and out["char_logits"].shape[2] == len(CHORAL_ALPHABET)


@pytest.mark.skipif(
    not (V6_ONNX.exists() and VISKOV_PDF.exists()),
    reason="Real v6 ONNX model or Cherubic Hymn fixture PDF not present locally",
)
def test_pseudo_label_cli_smoke_v6_on_viskov_pdf() -> None:
    out_dir = REPO_ROOT / "runs" / "pseudo_v6_smoke"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "pseudo_label.py"),
        "--onnx",
        str(V6_ONNX),
        "--input",
        str(VISKOV_PDF),
        "--out-dir",
        str(out_dir),
        "--conf-thresh",
        "0.85",
        "--cvat-top-k",
        "2",
        "--dpi",
        "120",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, f"pseudo_label.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    report_path = out_dir / "pseudo_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["num_pages"] == 4
    assert len(report["pseudo_shards"]) >= 1
    assert len(report["cvat_hardest_pages"]) == 2
    assert report["summary"]["mean_fg_confidence"] > 0.5

    # Verify CVAT package contents
    cvat_dir = out_dir / "cvat_hardest"
    cvat_ann = json.loads((cvat_dir / "annotations.json").read_text(encoding="utf-8"))
    assert cvat_ann["num_pages"] == 2
    assert len(cvat_ann["class_legend"]) == len(V7_CLASSES)
    for page_entry in cvat_ann["pages"]:
        assert (cvat_dir / page_entry["image"]).exists()
        assert (cvat_dir / page_entry["mask"]).exists()

    # Verify generated WebDataset pseudo .tar shard loads cleanly via ChoralOmrDataset + choral_collate_fn
    shard_paths = [Path(p) for p in report["pseudo_shards"]]
    assert all(p.exists() for p in shard_paths)

    ds = ChoralOmrDataset(shard_paths, tile_size=256, multilabel=False, augment=False, seed=42)
    # 2 hardest pages were excluded into CVAT package BEFORE shard flush -> 4 - 2 = 2 pages in pseudo_shards
    assert len(ds) == 2
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=choral_collate_fn)
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 1, 256, 256)
    assert batch["mask"].shape == (2, 256, 256)
    assert batch["mask"].dtype == torch.int64
    assert "confidence_weight" in batch
    assert not bool(batch["has_geom_gt"].any())
    assert int(batch["mask"].max()) > 0


def test_import_cvat_diff_merge_preserves_multilabel_and_bg_invariant(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import import_cvat

    h, w = 20, 24
    img = np.full((h, w), 235, dtype=np.uint8)

    # Start with valid BG bit 0 everywhere, plus multi-label overlaps and an unlabeled (0) hole.
    mask_u32 = np.ones((h, w), dtype=np.uint32)
    mask_u32[2:8, 2:10] = np.uint32((1 << 22) | (1 << 31))  # Text | TextDiacritic (projects to 31)
    mask_u32[12:16, 4:14] = np.uint32((1 << 1) | (1 << 24))  # Staff | Slur (projects to 24)
    mask_u32[17, 18] = np.uint32(0)  # uncertain hole (no bit set)

    cvat_dir = export_cvat_package(
        [
            {
                "page_id": "diff_page_01",
                "source": "scan_a.pdf",
                "page_index": 0,
                "image": img,
                "mask_u32": mask_u32,
                "mean_fg_confidence": 0.9,
                "mean_entropy": 0.1,
                "uncertain_fraction": 0.05,
            }
        ],
        tmp_path / "cvat_pkg",
    )

    # Apply human edits directly in masks/diff_page_01.png (leaving most of 22|31 and 1|24 untouched).
    mask_png_path = cvat_dir / "masks" / "diff_page_01.png"
    edited_png = np.asarray(Image.open(mask_png_path).convert("L"), dtype=np.uint8).copy()
    edited_png[2, 2] = 0  # erase overlap (22|31) -> BG (bit 0 = 1, bits 22/31 = 0)
    edited_png[2, 3] = 3  # relabel overlap (22|31) -> HeadBlack (bit 3 = 1, BG/22/31 = 0)
    edited_png[2, 4] = 22  # change overlap (22|31) -> Text only (bit 22 = 1, BG/31 = 0)
    edited_png[0, 0] = 22  # paint Text onto BG (bit 22 = 1, BG = 0)
    edited_png[17, 18] = 3  # resolve uncertain hole -> HeadBlack
    Image.fromarray(edited_png, mode="L").save(mask_png_path, format="PNG")

    # Both default (prefer_indexed_edits=False) and True must diff-merge cleanly without clobbering overlaps.
    for flag in (False, True):
        out_dir = tmp_path / f"imported_{int(flag)}"
        rep = import_cvat.import_cvat_package(cvat_dir, out_dir, prefer_indexed_edits=flag)
        assert rep["num_pages"] == 1
        assert rep["num_edited_pixels"] == 5

        samples = read_webdataset_shard(rep["shards"][0])
        assert len(samples) == 1
        merged = samples[0]["mask_u32"]
        assert merged.shape == (h, w)

        # Untouched multi-label overlaps are preserved intact.
        assert merged[5, 6] == np.uint32((1 << 22) | (1 << 31))
        assert merged[13, 8] == np.uint32((1 << 1) | (1 << 24))
        # Untouched BG remains strictly bit 0.
        assert merged[1, 1] == np.uint32(1)
        # Actual edits update cleanly.
        assert merged[2, 2] == np.uint32(1)
        assert merged[2, 3] == np.uint32(1 << 3)
        assert merged[2, 4] == np.uint32(1 << 22)
        assert merged[0, 0] == np.uint32(1 << 22)
        assert merged[17, 18] == np.uint32(1 << 3)

        # BG bit 0 invariant holds across every pixel: bit 0 is set iff no FG bit (1..31) is set.
        has_bg = (merged & np.uint32(1)) != 0
        has_fg = (merged & np.uint32(0xFFFFFFFE)) != 0
        assert np.array_equal(has_bg, ~has_fg)

    # Snapshot diff (masks_orig/<page_id>.png): if exported preview showed 22 instead of projected 31,
    # an untouched pixel stays 22|31 rather than falsely triggering a diff to 22 alone.
    snap_dir = tmp_path / "cvat_snap"
    export_cvat_package(
        [{"page_id": "snap_01", "image": img, "mask_u32": mask_u32}],
        snap_dir,
    )
    snap_orig = np.asarray(Image.open(snap_dir / "masks" / "snap_01.png").convert("L"), dtype=np.uint8).copy()
    snap_orig[4, 4] = 22  # preview differed from priority projection (31)
    snap_orig[17, 18] = 3  # preview showed class 3 on an uncertain (0) pixel
    masks_orig_dir = snap_dir / "masks_orig"
    masks_orig_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(snap_orig, mode="L").save(masks_orig_dir / "snap_01.png", format="PNG")

    snap_edited = snap_orig.copy()
    snap_edited[4, 5] = 0  # real edit against snapshot
    Image.fromarray(snap_edited, mode="L").save(snap_dir / "masks" / "snap_01.png", format="PNG")

    snap_rep = import_cvat.import_cvat_package(snap_dir, tmp_path / "snap_out")
    assert snap_rep["num_edited_pixels"] == 1
    snap_merged = read_webdataset_shard(snap_rep["shards"][0])[0]["mask_u32"]
    assert snap_merged[4, 4] == np.uint32((1 << 22) | (1 << 31))
    assert snap_merged[4, 5] == np.uint32(1)
    assert snap_merged[17, 18] == np.uint32(1 << 3)
    assert np.array_equal((snap_merged & np.uint32(1)) != 0, (snap_merged & np.uint32(0xFFFFFFFE)) == 0)


def test_pseudo_label_two_pass_streaming_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import import_cvat
    import pseudo_label

    inputs_dir = tmp_path / "scans"
    inputs_dir.mkdir()
    h, w = 32, 48
    for i in range(4):
        arr = np.full((h, w), 220 + i * 5, dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(inputs_dir / f"scan_{i}.png", format="PNG")

    dummy_onnx = tmp_path / "dummy.onnx"
    dummy_onnx.write_bytes(b"fake")

    # Deterministic logits keyed by page brightness so ranking is exact:
    # pages 1 & 3 are uncertain/hardest; pages 0 & 2 are confident (page 2 carries 22|31 overlap).
    logits_by_call: list[np.ndarray] = []
    for idx in range(4):
        lg = np.full((len(V7_CLASSES), h, w), -6.0, dtype=np.float32)
        if idx in (0, 2):
            lg[3, 4:10, 4:10] = 6.0  # confident HeadBlack
            if idx == 2:
                lg[22, 12:22, 8:36] = 6.0  # confident Text
                lg[31, 12:18, 12:24] = 6.0  # overlapping TextDiacritic (22|31)
        else:
            # Hard/uncertain pages (page 3 slightly harder than page 1)
            lg[3, 4:24, 4:32] = 0.25 if idx == 3 else 0.40
            lg[1, 12:28, 4:40] = 0.15 if idx == 3 else 0.05
        logits_by_call.append(lg)

    fail_on_call: int | None = None

    class _FakeSegmenter:
        def __init__(self, **kwargs: object) -> None:
            self.calls = 0

        def predict(self, gray_f32: np.ndarray) -> dict[str, object]:
            idx = self.calls
            self.calls += 1
            if fail_on_call is not None and idx == fail_on_call:
                raise RuntimeError("boom during inference")
            return {"logits": logits_by_call[idx], "timing_ms": 1.5, "num_tiles": 1}

    monkeypatch.setattr(pseudo_label, "TiledOnnxSegmenter", _FakeSegmenter)

    orig_rank = pseudo_label.rank_hardest_pages
    rank_saw_no_arrays = False

    def _spy_rank(page_stats: list[dict], top_k: int = 30) -> list[dict]:
        nonlocal rank_saw_no_arrays
        forbidden = {"image", "mask_u32", "pred_classes", "confidence_weight"}
        rank_saw_no_arrays = all(forbidden.isdisjoint(entry.keys()) for entry in page_stats)
        return orig_rank(page_stats, top_k=top_k)

    orig_write = pseudo_label.write_webdataset_shard
    stream_types: list[bool] = []
    written_keys: list[str] = []

    def _spy_write(tar_path: Path, samples: object) -> Path:
        stream_types.append(not isinstance(samples, (list, tuple)))

        def _tap() -> object:
            for s in samples:  # type: ignore[union-attr]
                written_keys.append(str(s["key"]))
                yield s

        return orig_write(tar_path, _tap())

    monkeypatch.setattr(pseudo_label, "rank_hardest_pages", _spy_rank)
    monkeypatch.setattr(pseudo_label, "write_webdataset_shard", _spy_write)

    out_dir = tmp_path / "pseudo_out"
    report = pseudo_label.run_pseudo_labeling(
        onnx_path=dummy_onnx,
        input_path=inputs_dir,
        out_dir=out_dir,
        multilabel=True,
        conf_thresh=0.85,
        bg_conf_thresh=0.90,
        cvat_top_k=2,
        shard_size=1,
        rescale_interline=False,
        exclude_cvat_from_shards=True,
    )

    assert rank_saw_no_arrays is True
    assert stream_types and all(stream_types), "write_webdataset_shard must receive a lazy iterator"
    assert not list(out_dir.glob(".pseudo_stage_*")), "Temp staging dir must be cleaned up"

    assert report["num_pages"] == 4
    assert len(report["pseudo_shards"]) == 2
    assert [p["source"] for p in report["cvat_hardest_pages"]] == ["scan_3.png", "scan_1.png"]
    assert [k.split("_", 1)[1] for k in written_keys] == ["scan_0_p001", "scan_2_p001"]

    shard_samples = [read_webdataset_shard(p)[0] for p in report["pseudo_shards"]]
    # Page 2 retains lossless 22|31 overlap and valid_mask == 1.0 on confident pixels.
    p2_mask = shard_samples[1]["mask_u32"]
    assert p2_mask[14, 16] == np.uint32((1 << 22) | (1 << 31))
    assert p2_mask[0, 0] == np.uint32(1)
    assert float(shard_samples[1]["valid_mask"][14, 16]) == pytest.approx(1.0)
    assert shard_samples[1]["meta"]["source"] == "scan_2.png"
    assert len(shard_samples[1]["meta"]["text_boxes"]) >= 1

    # CVAT export includes masks_orig snapshots for diff-merge roundtrip.
    cvat_dir = out_dir / "cvat_hardest"
    cvat_ann = json.loads((cvat_dir / "annotations.json").read_text(encoding="utf-8"))
    assert cvat_ann["num_pages"] == 2
    assert [p["rank"] for p in cvat_ann["pages"]] == [1, 2]
    for entry in cvat_ann["pages"]:
        assert "mask_orig" in entry
        assert (cvat_dir / entry["mask_orig"]).is_file()
    cvat_imp = import_cvat.import_cvat_package(cvat_dir, tmp_path / "cvat_reimport")
    assert cvat_imp["num_pages"] == 2
    assert cvat_imp["num_edited_pixels"] == 0

    # Verify temp staging dir is cleaned up even when inference fails mid-run.
    fail_on_call = 2
    fail_out = tmp_path / "pseudo_fail"
    with pytest.raises(RuntimeError, match="boom during inference"):
        pseudo_label.run_pseudo_labeling(
            onnx_path=dummy_onnx,
            input_path=inputs_dir,
            out_dir=fail_out,
            multilabel=True,
            cvat_top_k=1,
            rescale_interline=False,
        )
    assert not list(fail_out.glob(".pseudo_stage_*")), "Temp staging dir must be removed on error"
