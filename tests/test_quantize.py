"""Unit and end-to-end CLI tests for FP16/INT8 quantization, benchmarking, and export_model.py."""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import yaml
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dieza_unet_v7.data.masks import compress_u32_mask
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
from dieza_unet_v7.models.blocks import GRN, LayerNorm2d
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


def _write_synth_calib_shard(calib_dir: pathlib.Path, size: int = 64, count: int = 2) -> None:
    calib_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    shard_path = calib_dir / "shard_0000.tar"
    with tarfile.open(shard_path, "w") as tf:
        for idx in range(count):
            key = f"{idx:06d}"
            img = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img, mode="L").save(buf, format="PNG")
            img_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{key}.gray.png")
            ti.size = len(img_bytes)
            tf.addfile(ti, io.BytesIO(img_bytes))

            # Include rare class bits (Sharp=9, Dot=18, Slur=24) so mIoU_rare gate executes.
            mask = np.ones((size, size), dtype=np.uint32)
            mask[4:12, 4:12] |= np.uint32(1 << 9)
            mask[16:24, 16:24] |= np.uint32(1 << 18)
            mask[28:36, 28:36] |= np.uint32(1 << 24)
            mask_bytes = compress_u32_mask(mask)
            tm = tarfile.TarInfo(name=f"{key}.mask.u32.zlib")
            tm.size = len(mask_bytes)
            tf.addfile(tm, io.BytesIO(mask_bytes))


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
            p.add_(0.001)  # larger uniform shifts blow logits up to 1e5, beyond any absolute tolerance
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

    calib_dir = tmp_path / "calib"
    _write_synth_calib_shard(calib_dir, size=64, count=2)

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
        "--calib-dir",
        str(calib_dir),
        "--max-latency-ratio",
        "10.0",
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
    assert report["passed"] is True
    assert report["failed_artifacts"] == []
    assert report["int8_mode"] == "static"
    assert report["text_int8_mode"] == "dynamic"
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

    # Static QDQ + mIoU_rare ran for vision_int8; text_int8 explicitly marks dynamic
    assert report["artifacts"]["vision_int8"]["quantization"]["quant_mode"] == "static_qdq"
    assert report["artifacts"]["vision_int8"]["quantization"]["miou_rare_checked"] is True
    assert report["artifacts"]["vision_int8"]["quantization"]["speed_checked"] is True
    assert report["artifacts"]["text_int8"]["quantization"]["quant_mode"] == "dynamic"
    assert "dynamic" in report["artifacts"]["text_int8"]["note"]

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


def test_layernorm2d_fp16_extreme_values() -> None:
    ln = LayerNorm2d(4).eval()
    x = torch.tensor([256.0, -256.0, 256.0, -256.0], dtype=torch.float32).view(1, 4, 1, 1)
    with torch.no_grad():
        y32 = ln(x)
        y16 = ln.half()(x.half())

    assert y16.dtype == torch.float16
    assert torch.all(torch.isfinite(y16))
    assert torch.allclose(y16.float(), y32, atol=1e-2, rtol=1e-2)
    assert torch.allclose(y32.view(-1), torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-4)

    # Also check non-trivial affine weight/bias in FP16
    ln2 = LayerNorm2d(4).eval()
    with torch.no_grad():
        ln2.weight.copy_(torch.tensor([2.0, -3.0, 0.5, 4.0]).view(1, 4, 1, 1))
        ln2.bias.copy_(torch.tensor([1.0, 2.0, -1.0, 0.25]).view(1, 4, 1, 1))
        y2_32 = ln2(x)
        y2_16 = ln2.half()(x.half())
    assert torch.all(torch.isfinite(y2_16))
    assert torch.allclose(y2_16.float(), y2_32, atol=1e-2, rtol=1e-2)


def test_grn_fp16_extreme_values() -> None:
    # Case 1: x * nx overflows FP16 (1000 * 113.6 > 65504), final output fits in FP16 (gamma=0.1)
    grn = GRN(128).eval()
    with torch.no_grad():
        grn.gamma.fill_(0.1)
        x = torch.ones((1, 128, 4, 4), dtype=torch.float32)
        x[:, 0] = 1000.0
        y32 = grn(x)
        y16 = grn.half()(x.half())
    assert y16.dtype == torch.float16
    assert torch.all(torch.isfinite(y16))
    assert torch.allclose(y16.float(), y32, atol=16.0, rtol=1e-2)

    # Case 2: gamma=0 previously produced 0 * inf = NaN in FP16
    grn_zero = GRN(128).eval()
    with torch.no_grad():
        y0_32 = grn_zero(x)
        y0_16 = grn_zero.half()(x.half())
    assert torch.all(torch.isfinite(y0_16))
    assert torch.allclose(y0_16.float(), y0_32, atol=1.0, rtol=1e-3)

    # Case 3: gamma=1.0 where true FP32 output (~57388) fits within FP16 range (< 65504)
    grn_one = GRN(128).eval()
    with torch.no_grad():
        grn_one.gamma.fill_(1.0)
        x_bg = torch.full((1, 128, 4, 4), 10.0, dtype=torch.float32)
        x_bg[:, 0] = 1000.0
        y1_32 = grn_one(x_bg)
        y1_16 = grn_one.half()(x_bg.half())
    assert torch.all(torch.isfinite(y1_16))
    assert torch.allclose(y1_16.float(), y1_32, atol=64.0, rtol=1e-2)


def test_fp16_onnx_preserves_grn_and_layernorm2d_fp32(tmp_path: pathlib.Path) -> None:
    # Standalone LayerNorm2d ONNX -> FP16 on [256, -256, 256, -256]
    ln = LayerNorm2d(4).float().eval()
    x_ln = torch.tensor([256.0, -256.0, 256.0, -256.0], dtype=torch.float32).view(1, 4, 1, 1)
    ln32 = tmp_path / "ln_fp32.onnx"
    ln16 = tmp_path / "ln_fp16.onnx"
    torch.onnx.export(ln, (x_ln,), str(ln32), opset_version=17, dynamo=False, input_names=["x"], output_names=["y"])
    ln_res = convert_onnx_to_fp16(ln32, ln16, keep_io_types=True, sample_inputs={"x": x_ln.numpy()})
    assert ln_res["passed"] is True
    assert ln_res["all_finite"] is True
    assert ln_res["max_abs_diff"] < 1e-3
    ln_proto = onnx.load(str(ln16))
    ln_casts = [n for n in ln_proto.graph.node if n.op_type == "Cast" and not n.name.endswith("_output_cast0")]
    assert len(ln_casts) >= 1
    assert all(
        next((a.i for a in n.attribute if a.name == "to"), None) == onnx.TensorProto.FLOAT
        for n in ln_casts
    )

    # Standalone GRN ONNX -> FP16 on |x|=1000 where intermediate x*nx exceeds FP16 max
    grn = GRN(128).float().eval()
    with torch.no_grad():
        grn.gamma.fill_(0.1)
    x_grn = torch.ones((1, 128, 4, 4), dtype=torch.float32)
    x_grn[:, 0] = 1000.0
    g32 = tmp_path / "grn_fp32.onnx"
    g16 = tmp_path / "grn_fp16.onnx"
    torch.onnx.export(grn, (x_grn,), str(g32), opset_version=17, dynamo=False, input_names=["x"], output_names=["y"])
    g_res = convert_onnx_to_fp16(
        g32, g16, keep_io_types=True, sample_inputs={"x": x_grn.numpy()}, max_abs_diff_tol=None
    )
    assert g_res["passed"] is True
    assert g_res["all_finite"] is True
    assert g_res["max_abs_diff"] < 16.0
    g_proto = onnx.load(str(g16))
    g_casts = [n for n in g_proto.graph.node if n.op_type == "Cast" and not n.name.endswith("_output_cast0")]
    assert len(g_casts) >= 1
    assert all(
        next((a.i for a in n.attribute if a.name == "to"), None) == onnx.TensorProto.FLOAT
        for n in g_casts
    )

    # Full tiny DiezaUNetV7 Vision & Text ONNX -> FP16 keeps GRN & LayerNorm2d subgraphs in FP32
    torch.manual_seed(17)
    model = build_model_from_config(_tiny_v7_config(text_head=True, geom_head=True))
    v32, v16 = tmp_path / "v_fp32.onnx", tmp_path / "v_fp16.onnx"
    t32, t16 = tmp_path / "t_fp32.onnx", tmp_path / "t_fp16.onnx"
    export_vision_onnx(model, v32, opset=17, fuse=True, verify_shapes=((1, 1, 64, 64),), atol=1e-4)
    export_text_onnx(model.text_head, t32, f4_channels=model.vision.f4_channels, opset=17)
    assert convert_onnx_to_fp16(v32, v16, keep_io_types=True)["passed"] is True
    assert convert_onnx_to_fp16(t32, t16, keep_io_types=True)["passed"] is True

    v_proto = onnx.load(str(v16))
    v_casts = [
        n
        for n in v_proto.graph.node
        if n.op_type == "Cast"
        and ("/grn/" in n.name or "/norm/" in n.name)
        and not n.name.endswith("_output_cast0")
    ]
    assert len(v_casts) > 0
    assert all(
        next((a.i for a in n.attribute if a.name == "to"), None) == onnx.TensorProto.FLOAT
        for n in v_casts
    )
    vi_v = {vi.name: vi.type.tensor_type.elem_type for vi in v_proto.graph.value_info}
    assert all(
        vi_v.get(n.output[0]) != onnx.TensorProto.FLOAT16
        for n in v_proto.graph.node
        if ("/grn/" in n.name or "/norm/" in n.name) and not n.name.endswith("_output_cast0")
    )

    t_proto = onnx.load(str(t16))
    t_casts = [
        n
        for n in t_proto.graph.node
        if n.op_type == "Cast" and "conv_encoder." in n.name and not n.name.endswith("_output_cast0")
    ]
    assert len(t_casts) > 0
    assert all(
        next((a.i for a in n.attribute if a.name == "to"), None) == onnx.TensorProto.FLOAT
        for n in t_casts
    )


def test_collect_sensitive_nodes_protects_f4_conv(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(55)
    model = build_model_from_config(_tiny_v7_config(text_head=True, geom_head=True))
    v32 = tmp_path / "v_f4_fp32.onnx"
    v8 = tmp_path / "v_f4_int8.onnx"
    export_vision_onnx(model, v32, opset=17, fuse=True, verify_shapes=((1, 1, 64, 64),), atol=1e-4)

    sensitive = collect_sensitive_nodes(v32)
    assert any("omr_head/classifier/Conv" in s for s in sensitive)
    assert any("geom_head/proj/Conv" in s for s in sensitive)
    assert any("up_f4/fuse_conv2/fused_conv/Conv" in s for s in sensitive)

    rng = np.random.default_rng(19)
    feeds = [{"input": rng.uniform(0.0, 1.0, size=(1, 1, 64, 64)).astype(np.float32)} for _ in range(3)]
    q_res = quantize_onnx_int8_static(
        v32, v8, calib_feeds=feeds, tile_size=64, sample_inputs=feeds[0], check_speed=False
    )
    assert q_res["speed_checked"] is False
    assert q_res["speed_gate_passed"] is None
    assert q_res["speed_gate"]["speed_checked"] is False

    # Confirm final f4 Conv has no DequantizeLinear input while interior Conv nodes are quantized
    q_proto = onnx.load(str(v8))
    producers = {o: n for n in q_proto.graph.node for o in n.output}
    qdq_convs = [
        n.name
        for n in q_proto.graph.node
        if n.op_type == "Conv" and any(producers.get(i) is not None and producers[i].op_type == "DequantizeLinear" for i in n.input)
    ]
    assert len(qdq_convs) > 0
    assert not any("up_f4/fuse_conv2/fused_conv/Conv" in name for name in qdq_convs)


def test_quantize_gates_and_cli_fail_cleanly(tmp_path: pathlib.Path) -> None:
    # 1. FP16 gate fails cleanly on non-finite overflow (internal x * x at x=1000 overflows FP16)
    inp = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4])
    out = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4])
    zero_init = onnx.helper.make_tensor("zero", onnx.TensorProto.FLOAT, [1], [0.0])
    node1 = onnx.helper.make_node("Mul", ["x", "x"], ["z"], name="square")
    node2 = onnx.helper.make_node("Add", ["z", "zero"], ["y"], name="out_add")
    graph = onnx.helper.make_graph([node1, node2], "sq_graph", [inp], [out], initializer=[zero_init])
    sq_model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    sq32 = tmp_path / "sq32.onnx"
    sq16 = tmp_path / "sq16.onnx"
    onnx.save(sq_model, str(sq32))
    sq_res = convert_onnx_to_fp16(
        sq32,
        sq16,
        keep_io_types=False,
        sample_inputs={"x": np.full((1, 4), 1000.0, dtype=np.float32)},
    )
    assert sq_res["passed"] is False
    assert sq_res["all_finite"] is False

    # 2. FP16 & static INT8 gates fail cleanly when max_abs_diff_tol or max_miou_rare_drop fails
    torch.manual_seed(21)
    cfg = _tiny_v7_config(text_head=False, geom_head=False)
    cfg_path = tmp_path / "tiny_gate.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    model = build_model_from_config(cfg)
    v32 = tmp_path / "gate_v32.onnx"
    v16 = tmp_path / "gate_v16.onnx"
    v8 = tmp_path / "gate_v8.onnx"
    export_vision_onnx(model, v32, opset=17, fuse=True, verify_shapes=((1, 1, 64, 64),), atol=1e-4)

    fp16_tight = convert_onnx_to_fp16(v32, v16, keep_io_types=True, max_abs_diff_tol=1e-9)
    assert fp16_tight["passed"] is False
    assert fp16_tight["quality_gate_passed"] is False

    rng = np.random.default_rng(31)
    feeds = [{"input": rng.uniform(0.0, 1.0, size=(1, 1, 64, 64)).astype(np.float32)} for _ in range(2)]
    eval_mask = np.ones((64, 64), dtype=np.uint32)
    eval_mask[8:20, 8:20] |= np.uint32(1 << 9)  # Sharp
    i8_tight = quantize_onnx_int8_static(
        v32, v8, calib_feeds=feeds, tile_size=64, max_abs_diff_tol=1e-9, check_speed=False
    )
    assert i8_tight["passed"] is False
    assert i8_tight["quality_gate_passed"] is False

    i8_miou = quantize_onnx_int8_static(
        v32,
        v8,
        calib_feeds=feeds,
        eval_feeds=feeds[:1],
        eval_masks=[eval_mask],
        tile_size=64,
        max_abs_diff_tol=10.0,
        max_miou_rare_drop=-1e-6,
        check_speed=False,
    )
    assert i8_miou["miou_rare_checked"] is True
    assert i8_miou["miou_rare_gate_passed"] is False
    assert i8_miou["passed"] is False

    # 3. CLI --int8 without --calib-dir must fail loudly instead of falling back to dynamic
    out_missing_calib = tmp_path / "out_missing_calib"
    proc_missing = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_model.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_missing_calib),
            "--int8",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode != 0
    assert "calib-dir" in proc_missing.stderr

    # 4. CLI explicit --int8-mode dynamic works and documents dynamic mode
    out_dyn = tmp_path / "out_dyn"
    proc_dyn = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_model.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dyn),
            "--int8",
            "--int8-mode",
            "dynamic",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dyn.returncode == 0, f"STDERR:\n{proc_dyn.stderr}"
    dyn_report = json.loads((out_dyn / "export_report.json").read_text(encoding="utf-8"))
    assert dyn_report["int8_mode"] == "dynamic"
    assert dyn_report["artifacts"]["vision_int8"]["quantization"]["speed_checked"] is False

    # 5. CLI failing FP16 gate exits non-zero and removes unaccepted artifact
    out_fail_gate = tmp_path / "out_fail_gate"
    proc_fail = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_model.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_fail_gate),
            "--name-prefix",
            "gate-fail",
            "--fp16",
            "--fp16-atol",
            "1e-9",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode != 0
    fail_report = json.loads((out_fail_gate / "export_report.json").read_text(encoding="utf-8"))
    assert fail_report["passed"] is False
    assert "vision_fp16" in fail_report["failed_artifacts"]
    assert fail_report["artifacts"]["vision_fp16"]["accepted"] is False
    assert not (out_fail_gate / "gate-fail-vision_fp16.onnx").exists()


def test_export_model_cli_verify_shapes(tmp_path: pathlib.Path) -> None:
    cfg = _tiny_v7_config(text_head=False, geom_head=False)
    cfg_path = tmp_path / "tiny_shapes.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    out_ok = tmp_path / "out_ok"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_model.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_ok),
            "--verify-shapes",
            "96x128,1x1x64x96",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"STDERR:\n{proc_ok.stderr}"
    report = json.loads((out_ok / "export_report.json").read_text(encoding="utf-8"))
    by_shape = report["artifacts"]["vision_fp32"]["ort_parity"]["by_shape"]
    assert set(by_shape.keys()) == {"1x1x96x128", "1x1x64x96"}
    assert all(entry["passed"] for entry in by_shape.values())

    for bad_spec in ("", "64x64x64", "1x3x64x64", "foo"):
        proc_bad = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "export_model.py"),
                "--config",
                str(cfg_path),
                "--out-dir",
                str(tmp_path / "out_bad"),
                "--verify-shapes",
                bad_spec,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 2, f"Expected exit 2 for {bad_spec!r}, got {proc_bad.returncode}"


def test_quantize_onnx_int8_static_uses_calib_feeds_shape(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(102)
    cfg = _tiny_v7_config(text_head=False, geom_head=False)
    model = build_model_from_config(cfg)

    vision_fp32 = tmp_path / "tiny_fp32_96.onnx"
    vision_int8 = tmp_path / "tiny_int8_96.onnx"
    export_vision_onnx(
        model,
        vision_fp32,
        opset=17,
        fuse=True,
        verify_shapes=((1, 1, 96, 96),),
        atol=1e-4,
    )

    rng = np.random.default_rng(78)
    calib_feeds = [
        {"input": rng.uniform(0.0, 1.0, size=(1, 1, 96, 96)).astype(np.float32)}
        for _ in range(2)
    ]
    q_res = quantize_onnx_int8_static(
        vision_fp32,
        vision_int8,
        calib_feeds=calib_feeds,
        tile_size=96,
        sample_inputs=None,
        check_speed=False,
    )
    assert q_res["outputs"]["logits"]["shape"][2:] == [96, 96]


