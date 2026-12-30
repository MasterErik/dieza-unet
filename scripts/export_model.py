#!/usr/bin/env python3
"""Unified production ONNX export, FP16/INT8 quantization & benchmark CLI for dieza-unet-v7+.

Usage:
    python scripts/export_model.py \
        --config configs/v7_0_base_dropin.yaml \
        [--checkpoint runs/v7_0/best.pt] \
        --out-dir runs/export_v7_0 \
        [--name-prefix dieza-v7] \
        [--fp16] \
        [--int8] \
        [--benchmark] \
        [--atol 1e-4]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dieza_unet_v7.export import (
    benchmark_onnx_model,
    compute_sha256,
    convert_onnx_to_fp16,
    export_text_onnx,
    export_vision_onnx,
    quantize_onnx_int8_dynamic,
    quantize_onnx_int8_static,
)
from dieza_unet_v7.models import RepConvBlock, build_model_from_config, load_config


def _extract_state_dict(
    ckpt_obj: Any,
    prefer_ema: bool = True,
) -> tuple[dict[str, torch.Tensor], str]:
    """Extract EMA or raw model state_dict from a DiezaTrainer or bare PyTorch checkpoint."""
    if not isinstance(ckpt_obj, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(ckpt_obj)!r}")

    if prefer_ema and "ema" in ckpt_obj and ckpt_obj["ema"] is not None:
        ema_obj = ckpt_obj["ema"]
        if isinstance(ema_obj, dict) and "module" in ema_obj and isinstance(ema_obj["module"], dict):
            return ema_obj["module"], "ema"
        if isinstance(ema_obj, dict):
            return ema_obj, "ema"

    if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        return ckpt_obj["model"], "model"

    if "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
        return ckpt_obj["state_dict"], "state_dict"

    if all(isinstance(v, torch.Tensor) for v in ckpt_obj.values()):
        return ckpt_obj, "state_dict"

    raise KeyError(
        f"Could not locate model weights in checkpoint keys={sorted(ckpt_obj.keys())}"
    )


def _load_checkpoint_into_model(
    model: torch.nn.Module,
    checkpoint_path: Path,
    prefer_ema: bool = True,
) -> str:
    """Load EMA (preferred) or raw weights from checkpoint into model."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict, source = _extract_state_dict(ckpt, prefer_ema=prefer_ema)
    model.load_state_dict(state_dict, strict=True)
    return source


def _make_vision_sample_inputs(
    in_channels: int,
    tile_size: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "input": rng.standard_normal((1, int(in_channels), int(tile_size), int(tile_size))).astype(
            np.float32
        )
    }


def _make_text_sample_inputs(
    f4_channels: int,
    h4: int = 32,
    w4: int = 48,
    seed: int = 43,
    mode: str = "roi",
    roi_h: int = 16,
    roi_w: int = 96,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    if mode == "roi":
        t_len = max(1, int(roi_w) // 4)
        kpm = np.zeros((2, t_len), dtype=np.bool_)
        if t_len > 4:
            kpm[0, (t_len * 2) // 3 :] = True
        return {
            "roi": rng.standard_normal((2, int(f4_channels), int(roi_h), int(roi_w))).astype(np.float32),
            "key_padding_mask": kpm,
        }
    return {
        "f4": rng.standard_normal((1, int(f4_channels), int(h4), int(w4))).astype(np.float32),
        "boxes": np.array(
            [
                [0.0, 4.0, 4.0, 120.0, 40.0],
                [0.0, 12.0, 48.0, 160.0, 96.0],
            ],
            dtype=np.float32,
        ),
    }


def _artifact_base_record(
    path: Path,
    component: str,
    precision: str,
) -> dict[str, Any]:
    size_bytes = int(path.stat().st_size)
    return {
        "path": str(path),
        "filename": path.name,
        "component": component,
        "precision": precision,
        "sha256": compute_sha256(path),
        "file_size_bytes": size_bytes,
        "file_size_mb": float(size_bytes / (1024.0 * 1024.0)),
    }


def export_pipeline(
    config_path: str | Path,
    out_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    name_prefix: str = "dieza-v7",
    fp16: bool = False,
    int8: bool = False,
    int8_mode: str = "auto",
    calib_dir: str | Path | None = None,
    calib_samples: int = 64,
    benchmark: bool = False,
    atol: float = 1e-4,
    opset: int | None = None,
    prefer_ema: bool = True,
    benchmark_warmup: int = 2,
    benchmark_runs: int = 5,
    benchmark_size: int | None = None,
) -> dict[str, Any]:
    """Run full production ONNX export, parity check, optional FP16/INT8, and benchmarking."""
    cfg_path = Path(config_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = load_config(cfg_path)
    export_cfg = cfg.get("export", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    resolved_bench_size = int(
        benchmark_size if benchmark_size is not None else data_cfg.get("tile_size", 768)
    )
    resolved_opset = int(opset if opset is not None else export_cfg.get("opset", 17))
    model = build_model_from_config(cfg)

    weights_source = "random_init"
    ckpt_resolved: str | None = None
    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
        weights_source = _load_checkpoint_into_model(model, ckpt_file, prefer_ema=prefer_ema)
        ckpt_resolved = str(ckpt_file)

    # Fuse all RepConvBlocks and permanently strip DeepSupervision heads before export
    model.eval()
    model.fuse_for_export()
    fused_rep_blocks = sum(
        1 for m in model.modules() if isinstance(m, RepConvBlock) and m.fused
    )
    unfused_rep_blocks = sum(
        1 for m in model.modules() if isinstance(m, RepConvBlock) and not m.fused
    )
    if unfused_rep_blocks != 0:
        raise RuntimeError(f"Found {unfused_rep_blocks} unfused RepConvBlocks after fuse_for_export()")
    if model.vision.ds_heads is not None or model.vision.deep_supervision:
        raise RuntimeError("DeepSupervision was not stripped before ONNX export")

    artifacts: dict[str, dict[str, Any]] = {}
    in_channels = int(model_cfg.get("in_channels", model.vision.in_channels))

    # 1. Vision FP32 export + mandatory ORT parity check (< atol)
    vision_fp32_path = out_path / f"{name_prefix}-vision.onnx"
    vision_verify_shapes = (
        (1, in_channels, 64, 64),
        (1, in_channels, 128, 160),
    )
    vision_export_info = export_vision_onnx(
        model,
        vision_fp32_path,
        opset=resolved_opset,
        fuse=True,
        verify_shapes=vision_verify_shapes,
        atol=atol,
    )
    vision_bench_inputs = _make_vision_sample_inputs(in_channels, tile_size=resolved_bench_size)

    vision_fp32_rec = _artifact_base_record(vision_fp32_path, component="vision", precision="fp32")
    vision_fp32_rec.update(
        {
            "opset": vision_export_info["opset"],
            "input_names": vision_export_info["input_names"],
            "output_names": vision_export_info["output_names"],
            "ort_parity": {
                "passed": True,
                "atol": float(atol),
                "max_abs_diff": vision_export_info["max_abs_diff"],
                "by_shape": vision_export_info["parity"],
            },
        }
    )
    if benchmark:
        vision_fp32_rec["benchmark"] = benchmark_onnx_model(
            vision_fp32_path,
            vision_bench_inputs,
            warmup=benchmark_warmup,
            runs=benchmark_runs,
        )
    artifacts["vision_fp32"] = vision_fp32_rec

    # Optional Vision FP16
    if fp16:
        vision_fp16_path = out_path / f"{name_prefix}-vision_fp16.onnx"
        fp16_info = convert_onnx_to_fp16(
            vision_fp32_path,
            vision_fp16_path,
            keep_io_types=True,
            sample_inputs=vision_bench_inputs,
        )
        vision_fp16_rec = _artifact_base_record(vision_fp16_path, component="vision", precision="fp16")
        vision_fp16_rec["quantization"] = fp16_info
        if benchmark:
            vision_fp16_rec["benchmark"] = benchmark_onnx_model(
                vision_fp16_path,
                vision_bench_inputs,
                warmup=benchmark_warmup,
                runs=benchmark_runs,
            )
        artifacts["vision_fp16"] = vision_fp16_rec

    # Optional Vision INT8 (Static QDQ when --calib-dir provided, dynamic fallback otherwise, U-21)
    if int8:
        vision_int8_path = out_path / f"{name_prefix}-vision_int8.onnx"
        use_static = (int8_mode == "static") or (int8_mode == "auto" and calib_dir is not None)
        if use_static:
            if calib_dir is None:
                raise ValueError("--int8-mode static requires --calib-dir with validation .tar shards")
            int8_info = quantize_onnx_int8_static(
                vision_fp32_path,
                vision_int8_path,
                calib_dir=calib_dir,
                tile_size=resolved_bench_size,
                max_calib_samples=calib_samples,
                sample_inputs=vision_bench_inputs,
                check_speed=benchmark,
                benchmark_warmup=benchmark_warmup,
                benchmark_runs=benchmark_runs,
            )
        else:
            int8_info = quantize_onnx_int8_dynamic(
                vision_fp32_path,
                vision_int8_path,
                sample_inputs=vision_bench_inputs,
                check_speed=False,
            )
        vision_int8_rec = _artifact_base_record(vision_int8_path, component="vision", precision="int8")
        vision_int8_rec["quantization"] = int8_info
        if benchmark:
            vision_int8_rec["benchmark"] = benchmark_onnx_model(
                vision_int8_path,
                vision_bench_inputs,
                warmup=benchmark_warmup,
                runs=benchmark_runs,
            )
        artifacts["vision_int8"] = vision_int8_rec

    # 2. Optional TextHead export + mandatory ORT parity check (< atol)
    if model.text_head is not None:
        text_fp32_path = out_path / f"{name_prefix}-text.onnx"
        text_export_info = export_text_onnx(
            model.text_head,
            text_fp32_path,
            f4_channels=model.vision.f4_channels,
            opset=resolved_opset,
            atol=atol,
        )
        text_bench_inputs = _make_text_sample_inputs(
            f4_channels=model.vision.f4_channels,
            mode=str(text_export_info.get("mode", "roi")),
            roi_h=int(getattr(model.text_head, "roi_h", 16)),
            roi_w=96,
        )

        text_fp32_rec = _artifact_base_record(text_fp32_path, component="text", precision="fp32")
        text_fp32_rec.update(
            {
                "opset": text_export_info["opset"],
                "input_names": text_export_info["input_names"],
                "output_names": text_export_info["output_names"],
                "ort_parity": {
                    "passed": True,
                    "atol": float(atol),
                    "max_abs_diff": text_export_info["max_abs_diff"],
                    "by_case": text_export_info["parity"],
                },
            }
        )
        if benchmark:
            text_fp32_rec["benchmark"] = benchmark_onnx_model(
                text_fp32_path,
                text_bench_inputs,
                warmup=benchmark_warmup,
                runs=benchmark_runs,
            )
        artifacts["text_fp32"] = text_fp32_rec

        if fp16:
            text_fp16_path = out_path / f"{name_prefix}-text_fp16.onnx"
            text_fp16_info = convert_onnx_to_fp16(
                text_fp32_path,
                text_fp16_path,
                keep_io_types=True,
                sample_inputs=text_bench_inputs,
            )
            text_fp16_rec = _artifact_base_record(text_fp16_path, component="text", precision="fp16")
            text_fp16_rec["quantization"] = text_fp16_info
            if benchmark:
                text_fp16_rec["benchmark"] = benchmark_onnx_model(
                    text_fp16_path,
                    text_bench_inputs,
                    warmup=benchmark_warmup,
                    runs=benchmark_runs,
                )
            artifacts["text_fp16"] = text_fp16_rec

        if int8:
            text_int8_path = out_path / f"{name_prefix}-text_int8.onnx"
            text_int8_info = quantize_onnx_int8_dynamic(
                text_fp32_path,
                text_int8_path,
                sample_inputs=text_bench_inputs,
            )
            text_int8_rec = _artifact_base_record(text_int8_path, component="text", precision="int8")
            text_int8_rec["quantization"] = text_int8_info
            if benchmark:
                text_int8_rec["benchmark"] = benchmark_onnx_model(
                    text_int8_path,
                    text_bench_inputs,
                    warmup=benchmark_warmup,
                    runs=benchmark_runs,
                )
            artifacts["text_int8"] = text_int8_rec

    report: dict[str, Any] = {
        "name_prefix": name_prefix,
        "experiment": cfg.get("experiment", ""),
        "config_path": str(cfg_path),
        "checkpoint_path": ckpt_resolved,
        "weights_source": weights_source,
        "opset": resolved_opset,
        "atol": float(atol),
        "fused_rep_blocks": fused_rep_blocks,
        "deep_supervision_stripped": True,
        "has_geom_head": model.vision.geom_head is not None,
        "has_text_head": model.text_head is not None,
        "artifacts": artifacts,
    }

    report_path = out_path / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export dieza-unet-v7+ models to ONNX opset 17 with FP16/INT8 & ORT benchmarks"
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML model config")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint (.pt); prefers EMA weights if present",
    )
    parser.add_argument(
        "--use-raw-weights",
        action="store_true",
        help="Load raw model weights instead of EMA weights from checkpoint",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for .onnx artifacts and export_report.json",
    )
    parser.add_argument(
        "--name-prefix",
        type=str,
        default="dieza-v7",
        help="Filename prefix for exported models (default: dieza-v7)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=None,
        help="ONNX opset version override (default: config export.opset or 17)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Emit FP16 ONNX models with keep_io_types=True (*_fp16.onnx)",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Emit INT8 ONNX models (*_int8.onnx); uses static QDQ when --calib-dir is provided",
    )
    parser.add_argument(
        "--int8-mode",
        choices=("auto", "static", "dynamic"),
        default="auto",
        help="INT8 quantization strategy (default: auto = static QDQ if --calib-dir else dynamic)",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory with validation .tar shards for static INT8 QDQ calibration (U-21)",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=64,
        help="Number of calibration tiles for static INT8 QDQ (default: 64)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run ORT latency benchmarks on all emitted ONNX models",
    )
    parser.add_argument(
        "--benchmark-warmup",
        type=int,
        default=2,
        help="Number of warmup runs for ORT benchmark (default: 2)",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=5,
        help="Number of timed runs for ORT benchmark (default: 5)",
    )
    parser.add_argument(
        "--benchmark-size",
        type=int,
        default=None,
        help="Spatial H=W size for vision ORT benchmark input (default: config data.tile_size)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Mandatory PyTorch vs ORT max_abs_diff tolerance (default: 1e-4)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = export_pipeline(
        config_path=args.config,
        out_dir=args.out_dir,
        checkpoint_path=args.checkpoint,
        name_prefix=args.name_prefix,
        fp16=args.fp16,
        int8=args.int8,
        int8_mode=args.int8_mode,
        calib_dir=args.calib_dir,
        calib_samples=args.calib_samples,
        benchmark=args.benchmark,
        atol=args.atol,
        opset=args.opset,
        prefer_ema=not args.use_raw_weights,
        benchmark_warmup=args.benchmark_warmup,
        benchmark_runs=args.benchmark_runs,
        benchmark_size=args.benchmark_size,
    )
    summary_lines = [
        (
            f"[dieza-v7 export] prefix={report['name_prefix']} | weights={report['weights_source']} | "
            f"opset={report['opset']} | fused_rep_blocks={report['fused_rep_blocks']}"
        )
    ]
    for key, art in report["artifacts"].items():
        bench = art.get("benchmark")
        bench_str = f" | median={bench['median_ms']:.2f}ms" if bench else ""
        summary_lines.append(
            f"  - {key}: {art['filename']} ({art['file_size_mb']:.2f} MB, sha256={art['sha256'][:12]}...){bench_str}"
        )
    print("\n".join(summary_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
