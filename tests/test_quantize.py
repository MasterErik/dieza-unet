"""Unit and end-to-end CLI tests for FP16/INT8 quantization, benchmarking, and export_model.py."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dieza_unet_v7.export import (
    benchmark_onnx_model,
    collect_sensitive_nodes,
    convert_onnx_to_fp16,
    export_text_onnx,
    export_vision_onnx,
    quantize_onnx_int8_dynamic,
    quantize_onnx_int8_static,
)
from dieza_unet_v7.models import build_model_from_config
from dieza_unet_v7.training.ema import ModelEMA


def _tiny_v7_config(text_head: bool = True, geom_head: bool = True) -> dict:
    return {
        "experiment": "test_tiny_v7_quantize",
        "model": {
            "in_channels": 1,
            "num_classes": 32 if geom_head else 24,
            "activation": "sigmoid" if geom_head else "softmax",
            "encoder_channels": [16, 32, 64, 96],
            "stage_depths": [1, 1, 1],
            "use_strip_conv": True,
            "strip_kernel": 7,
            "use_rep_blocks": True,
            "use_coord_att": True,
            "bottleneck_attention_layers": 1,
            "deep_supervision": True,
            "geom_head": geom_head,
            "geom_channels": 8,
            "text_head": text_head,
            "text_d_model": 32,
            "text_decoder_layers": 1,
            "text_decoder_heads": 4,
            "text_roi_size": [8, 32],
            "text_feature_stride": 4,
        },
        "export": {
            "opset": 17,
            "fuse_rep_blocks": True,
            "strip_deep_supervision": True,
            "ort_parity_tol": 1e-4,
        },
    }


def _file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_convert_onnx_to_fp16_keep_io_types_on_tiny_v7(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(42)
    cfg = _tiny_v7_config(text_head=True, geom_head=True)
    model = build_model_from_config(cfg)

    vision_fp32 = tmp_path / "tiny_vision_fp32.onnx"
    vision_fp16 = tmp_path / "tiny_vision_fp16.onnx"
    export_vision_onnx(
        model,
        vision_fp32,
        opset=17,
        fuse=True,
        verify_shapes=((1, 1, 64, 64),),
        atol=1e-4,
    )

    res = convert_onnx_to_fp16(vision_fp32, vision_fp16, keep_io_types=True)

    assert vision_fp16.exists()
    assert res["passed"] is True
    assert res["keep_io_types"] is True
    assert res["fp16_size_bytes"] < res["fp32_size_bytes"]
    assert res["size_reduction_ratio"] > 0.3
    assert res["max_abs_diff"] < 5e-2
    assert res["mean_abs_diff"] < 1e-2

    # Verify ONNX checker passes and float32 I/O contract is preserved for Go onnxruntime_go
    onnx.checker.check_model(str(vision_fp16))
    sess = ort.InferenceSession(str(vision_fp16), providers=["CPUExecutionProvider"])
    assert all(inp.type == "tensor(float)" for inp in sess.get_inputs())
    assert all(out.type == "tensor(float)" for out in sess.get_outputs())

    # Verify internal weights are actually converted to float16
    fp16_proto = onnx.load(str(vision_fp16))
    assert any(init.data_type == onnx.TensorProto.FLOAT16 for init in fp16_proto.graph.initializer)

    # Execute on a fresh dynamic shape
    x = np.random.default_rng(7).standard_normal((1, 1, 96, 128)).astype(np.float32)
    outs = sess.run(None, {"input": x})
    assert outs[0].shape == (1, 32, 96, 128)
    assert outs[0].dtype == np.float32

    # Also verify TextHead FP16 conversion + keep_io_types=True
    assert model.text_head is not None
    text_fp32 = tmp_path / "tiny_text_fp32.onnx"
    text_fp16 = tmp_path / "tiny_text_fp16.onnx"
    export_text_onnx(model.text_head, text_fp32, f4_channels=model.vision.f4_channels, opset=17)

    text_res = convert_onnx_to_fp16(text_fp32, text_fp16, keep_io_types=True)
    assert text_res["passed"] is True
    assert text_res["fp16_size_bytes"] < text_res["fp32_size_bytes"]
    assert text_res["input_types"] == {"roi": "tensor(float)", "key_padding_mask": "tensor(bool)"}
    assert text_res["output_types"] == {"char_logits": "tensor(float)"}
    assert text_res["max_abs_diff"] < 5e-2


def test_quantize_onnx_int8_dynamic_and_benchmark(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(99)
    cfg = _tiny_v7_config(text_head=False, geom_head=False)
    model = build_model_from_config(cfg)

    vision_fp32 = tmp_path / "tiny_v7_dropin_fp32.onnx"
    vision_int8 = tmp_path / "tiny_v7_dropin_int8.onnx"
    export_vision_onnx(
        model,
        vision_fp32,
        opset=17,
        fuse=True,
        verify_shapes=((1, 1, 64, 64),),
        atol=1e-4,
    )

    sample = {"input": np.random.default_rng(13).standard_normal((1, 1, 64, 64)).astype(np.float32)}
    q_res = quantize_onnx_int8_dynamic(vision_fp32, vision_int8, sample_inputs=sample)

    assert vision_int8.exists()
    assert q_res["passed"] is True
    assert q_res["weight_type"] == "QUInt8"
    assert q_res["int8_size_bytes"] < q_res["fp32_size_bytes"]
    assert q_res["size_reduction_ratio"] > 0.3
    assert np.isfinite(q_res["max_abs_diff"])
    assert np.isfinite(q_res["mean_abs_diff"])
    assert q_res["max_abs_diff"] >= q_res["mean_abs_diff"] >= 0.0

    # Verify ORT executes INT8 model cleanly on dynamic shape
    sess = ort.InferenceSession(str(vision_int8), providers=["CPUExecutionProvider"])
    out = sess.run(["logits"], {"input": np.random.randn(1, 1, 96, 96).astype(np.float32)})[0]
    assert out.shape == (1, 24, 96, 96)
    assert np.all(np.isfinite(out))

    # Benchmark both FP32 and INT8
    bench_fp32 = benchmark_onnx_model(vision_fp32, sample, warmup=1, runs=3)
    bench_int8 = benchmark_onnx_model(vision_int8, sample, warmup=1, runs=3)
    for bench in (bench_fp32, bench_int8):
        assert bench["runs"] == 3
        assert len(bench["latencies_ms"]) == 3
        assert bench["median_ms"] > 0.0
        assert bench["mean_ms"] > 0.0
        assert bench["file_size_mb"] > 0.0
        assert "CPUExecutionProvider" in bench["providers"]
    assert bench_int8["file_size_mb"] < bench_fp32["file_size_mb"]


def test_quantize_onnx_int8_static_qdq_and_sensitive_nodes(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(101)
    cfg = _tiny_v7_config(text_head=False, geom_head=False)
    model = build_model_from_config(cfg)

    vision_fp32 = tmp_path / "tiny_static_fp32.onnx"
    vision_int8 = tmp_path / "tiny_static_int8_qdq.onnx"
    export_vision_onnx(
        model,
        vision_fp32,
        opset=17,
        fuse=True,
        verify_shapes=((1, 1, 64, 64),),
        atol=1e-4,
    )

    # Sensitive nodes must come strictly from real node names present in the graph (U-21)
    sensitive = collect_sensitive_nodes(vision_fp32)
    graph_node_names = {n.name for n in onnx.load(str(vision_fp32)).graph.node if n.name}
    assert len(sensitive) > 0
    assert set(sensitive).issubset(graph_node_names)

    rng = np.random.default_rng(77)
    calib_feeds = [
        {"input": rng.uniform(0.0, 1.0, size=(1, 1, 64, 64)).astype(np.float32)}
        for _ in range(4)
    ]
    q_res = quantize_onnx_int8_static(
        vision_fp32,
        vision_int8,
        calib_feeds=calib_feeds,
        tile_size=64,
        sample_inputs=calib_feeds[0],
        op_types_to_quantize=("Conv",),
        check_speed=True,
        max_latency_ratio=10.0,  # generous threshold for tiny 64x64 test; real gate records ratio
        benchmark_warmup=1,
        benchmark_runs=2,
    )
    assert vision_int8.exists()
    assert q_res["quant_mode"] == "static_qdq"
    assert q_res["per_channel"] is True
    assert q_res["op_types_to_quantize"] == ["Conv"]
    assert q_res["excluded_nodes_count"] == len(sensitive)
    assert q_res["calib_samples"] == 4
    assert q_res["quality_gate_passed"] is True
    assert "latency_ratio" in q_res["speed_gate"]
    assert q_res["passed"] is True
    assert np.isfinite(q_res["max_abs_diff"])

    # Verify QDQ graph contains QuantizeLinear/DequantizeLinear and runs on dynamic shape
    q_ops = {n.op_type for n in onnx.load(str(vision_int8)).graph.node}
    assert "QuantizeLinear" in q_ops and "DequantizeLinear" in q_ops
    sess = ort.InferenceSession(str(vision_int8), providers=["CPUExecutionProvider"])
    out = sess.run(["logits"], {"input": rng.uniform(0.0, 1.0, size=(1, 1, 96, 96)).astype(np.float32)})[0]
    assert out.shape == (1, 24, 96, 96)
    assert np.all(np.isfinite(out))


def test_export_model_cli_end_to_end(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(123)
    cfg = _tiny_v7_config(text_head=True, geom_head=True)
    cfg_path = tmp_path / "tiny_v7.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Build a synthetic checkpoint containing both raw model weights and slightly updated EMA weights
    model = build_model_from_config(cfg)
    ema = ModelEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    ema.update(model)

    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "epoch": 1,
            "global_step": 10,
            "best_score": 0.75,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "config": cfg,
        },
        ckpt_path,
    )

    out_dir = tmp_path / "exported"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "export_model.py"),
        "--config",
        str(cfg_path),
        "--checkpoint",
        str(ckpt_path),
        "--out-dir",
        str(out_dir),
        "--name-prefix",
        "dieza-v7-test",
        "--fp16",
        "--int8",
        "--benchmark",
        "--benchmark-warmup",
        "1",
        "--benchmark-runs",
        "2",
        "--benchmark-size",
        "64",
        "--atol",
        "1e-4",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    report_path = out_dir / "export_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["name_prefix"] == "dieza-v7-test"
    assert report["weights_source"] == "ema"
    assert report["opset"] == 17
    assert report["atol"] == pytest.approx(1e-4)
    assert report["fused_rep_blocks"] > 0
    assert report["deep_supervision_stripped"] is True
    assert report["has_geom_head"] is True
    assert report["has_text_head"] is True

    expected_files = {
        "vision_fp32": "dieza-v7-test-vision.onnx",
        "vision_fp16": "dieza-v7-test-vision_fp16.onnx",
        "vision_int8": "dieza-v7-test-vision_int8.onnx",
        "text_fp32": "dieza-v7-test-text.onnx",
        "text_fp16": "dieza-v7-test-text_fp16.onnx",
        "text_int8": "dieza-v7-test-text_int8.onnx",
    }
    assert set(report["artifacts"].keys()) == set(expected_files.keys())

    for key, filename in expected_files.items():
        art = report["artifacts"][key]
        fpath = out_dir / filename
        assert fpath.exists(), f"Missing exported artifact {fpath}"
        assert art["filename"] == filename
        assert art["file_size_bytes"] == fpath.stat().st_size
        assert art["sha256"] == _file_sha256(fpath)
        assert len(art["sha256"]) == 64
        assert "benchmark" in art
        assert art["benchmark"]["median_ms"] > 0.0
        assert art["benchmark"]["mean_ms"] > 0.0

    # Mandatory ORT parity < atol verified for both FP32 vision and text models
    assert report["artifacts"]["vision_fp32"]["ort_parity"]["passed"] is True
    assert report["artifacts"]["vision_fp32"]["ort_parity"]["max_abs_diff"] < 1e-4
    assert report["artifacts"]["text_fp32"]["ort_parity"]["passed"] is True
    assert report["artifacts"]["text_fp32"]["ort_parity"]["max_abs_diff"] < 1e-4

    # Quantized variants are strictly smaller than FP32
    v_fp32_size = report["artifacts"]["vision_fp32"]["file_size_bytes"]
    assert report["artifacts"]["vision_fp16"]["file_size_bytes"] < v_fp32_size
    assert report["artifacts"]["vision_int8"]["file_size_bytes"] < v_fp32_size

    t_fp32_size = report["artifacts"]["text_fp32"]["file_size_bytes"]
    assert report["artifacts"]["text_fp16"]["file_size_bytes"] < t_fp32_size
    assert report["artifacts"]["text_int8"]["file_size_bytes"] < t_fp32_size
