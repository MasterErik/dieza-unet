"""Tests for the page-level model comparison script."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from dieza_unet_v7.constants import V6_CLASSES
from dieza_unet_v7.data import write_webdataset_shard
from scripts import compare_models as cm


def test_summarize_ignores_absent_classes_and_counts_false_positives():
    gt = np.array([[0, 0, 1, 1]])
    pred = np.array([[0, 2, 1, 0]])
    res = cm.summarize(cm.confusion(gt, pred))
    assert res["iou"][V6_CLASSES[1]] == pytest.approx(0.5)
    assert res["iou"][V6_CLASSES[2]] is None  # not on the page, so it cannot raise or lower the mean
    assert res["iou"]["BG"] == pytest.approx(1 / 3)
    assert res["miou_fg"] == pytest.approx(0.5)


def test_compare_scores_softmax_and_multilabel_models_in_v6_classes(tmp_path: pathlib.Path, monkeypatch):
    mask = np.ones((64, 64), dtype=np.uint32)
    mask[10:20, 10:20] = np.uint32(1 << 3)
    samples = [
        {
            "key": f"p{i}", "image": np.full(mask.shape, 255, dtype=np.uint8), "mask_u32": mask,
            "interline": 20.0, "text_boxes": [], "text_strings": [], "slurs": [],
        }
        for i in range(3)
    ]
    write_webdataset_shard(tmp_path / "t.tar", samples)

    class _Seg:
        def __init__(self, path, **_):
            self.num_classes = 32 if "multi" in str(path) else 24
            self.activation = "softmax"

        def predict(self, img):
            if self.activation == "sigmoid":
                return {"mask_u32": mask, "pred_classes": np.zeros_like(mask)}
            return {"pred_classes": np.zeros(img.shape, dtype=np.uint8)}

    monkeypatch.setattr(cm, "TiledOnnxSegmenter", _Seg)
    models = {"blind": pathlib.Path("a.onnx"), "good": pathlib.Path("multi.onnx")}
    res = cm.compare(models, tmp_path, max_pages=2, threads=1, blend="mean")
    assert res["pages"] == 2
    assert res["models"]["good"]["miou_fg"] == 1.0 and res["models"]["blind"]["miou_fg"] == 0.0
    assert V6_CLASSES[3] in cm.format_table(res)
