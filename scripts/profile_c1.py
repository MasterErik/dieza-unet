#!/usr/bin/env python3
"""Profile stage C1 cleanup candidates: size, MACs, ONNX parity, latency and weight transfer.

Quality is not measured here: it needs a short training run per variant, and
``--write-configs DIR`` creates the configs for those runs.

    python scripts/profile_c1.py --config configs/v7_0_base_dropin.yaml \
        --checkpoint runs/v7_0_base/best.pt --out runs/c1_profile.json
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml
from torch import nn

from dieza_unet_v7.export.onnx_export import export_vision_onnx
from dieza_unet_v7.models.blocks import AxialAttentionBlock
from dieza_unet_v7.models.unet_v7 import build_model_from_config, load_config


def variant_config(
    base: dict[str, Any], overrides: dict[str, Any], train: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return a copy of ``base`` with ``overrides`` applied to ``model`` and ``train`` to ``train``."""
    cfg = copy.deepcopy(base)
    cfg["model"].update(overrides)
    cfg.setdefault("train", {}).update(train or {})
    return cfg


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, tile: int) -> int:
    """Multiply-accumulates of convolutions and axial attention for one ``tile x tile`` input."""
    total = 0

    def conv_hook(mod: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total
        kh, kw = mod.kernel_size
        total += out.numel() * kh * kw * (mod.in_channels // mod.groups)

    def attn_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        nonlocal total
        _, c, h, w = inp[0].shape
        total += 2 * c * h * w * (h + w)  # scores and context, along rows and along columns

    hooks = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hooks += [m.register_forward_hook(attn_hook) for m in model.modules() if isinstance(m, AxialAttentionBlock)]
    try:
        with torch.no_grad():
            model(torch.zeros(1, 1, tile, tile))
    finally:
        for hook in hooks:
            hook.remove()
    return total


def transfer_share(model: nn.Module, source: dict[str, torch.Tensor]) -> tuple[float, dict[str, int]]:
    """Share of values that ``--init-from`` can copy by name and shape, and misses per block."""
    copied = total = 0
    missed: dict[str, int] = {}
    for key, value in model.state_dict().items():
        total += value.numel()
        if key in source and source[key].shape == value.shape:
            copied += value.numel()
        else:
            block = ".".join(key.split(".")[:3])
            missed[block] = missed.get(block, 0) + value.numel()
    return copied / max(total, 1), missed


def checkpoint_weights(path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ema = ckpt.get("ema")
    if isinstance(ema, dict):
        return ema["module"] if isinstance(ema.get("module"), dict) else ema
    return ckpt["model"]


def measure_latency(paths: dict[str, Path], tile: int, runs: int, threads: int) -> dict[str, dict[str, float]]:
    """p50/p95 per tile. Variants take turns, so background load hits all of them alike."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    x = np.random.default_rng(0).random((1, 1, tile, tile), dtype=np.float32)
    sessions = {n: ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"]) for n, p in paths.items()}
    times: dict[str, list[float]] = {n: [] for n in paths}
    for i in range(runs + 1):
        for name, sess in sessions.items():
            t0 = time.perf_counter()
            sess.run(None, {sess.get_inputs()[0].name: x})
            if i > 0:  # the first pass only warms up
                times[name].append((time.perf_counter() - t0) * 1000.0)
    return {
        n: {"p50_ms": round(statistics.median(t), 1), "p95_ms": round(float(np.percentile(t, 95)), 1)}
        for n, t in times.items()
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--variants", type=Path, default=Path("configs/ablations/c1.yaml"))
    ap.add_argument("--only", nargs="*", help="variant names; all by default")
    ap.add_argument("--checkpoint", type=Path, help="baseline checkpoint, to report the transferable share")
    ap.add_argument("--tile", type=int, default=None, help="tile size (defaults to config data.tile_size, else 768)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-onnx", action="store_true", help="only parameters, MACs and weight transfer")
    ap.add_argument("--no-latency", action="store_true", help="export and check parity, but do not time")
    ap.add_argument("--write-configs", type=Path, help="write one training config per variant here and exit")
    ap.add_argument("--note", default="", help="measurement conditions, stored in the report")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    base = load_config(args.config)
    tile = int(args.tile if args.tile is not None else base.get("data", {}).get("tile_size", 768))
    plan = yaml.safe_load(args.variants.read_text(encoding="utf-8"))
    variants: dict[str, dict[str, Any]] = plan["variants"]
    if args.only:
        unknown = sorted(set(args.only) - set(variants))
        if unknown:
            ap.error(f"unknown variants: {', '.join(unknown)}")
        variants = {n: variants[n] for n in args.only}

    if args.write_configs:
        args.write_configs.mkdir(parents=True, exist_ok=True)
        for name, overrides in variants.items():
            cfg = variant_config(base, overrides, plan.get("protocol", {}).get("train"))
            cfg["experiment"] = f"{base['experiment']}_c1_{name}"
            path = args.write_configs / f"{args.config.stem}_c1_{name}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(path)
        return 0

    source = checkpoint_weights(args.checkpoint) if args.checkpoint else None
    rows: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        onnx_paths: dict[str, Path] = {}
        for name, overrides in variants.items():
            torch.manual_seed(0)
            model = build_model_from_config(variant_config(base, overrides))
            row: dict[str, Any] = {"overrides": overrides, "params_train": count_params(model)}
            if source is not None:
                share, missed = transfer_share(model, source)
                row["transfer_share"] = round(share, 4)
                row["not_transferred"] = missed
            model.fuse_for_export()
            row["params_fused"] = count_params(model)
            row["gmacs"] = round(count_macs(model.vision, tile) / 1e9, 2)
            if not args.no_onnx:
                path = Path(tmp) / f"{name}.onnx"
                report = export_vision_onnx(model, path)
                row["parity_max_abs_diff"] = float(report["max_abs_diff"])
                row["onnx_mib"] = round(path.stat().st_size / 2**20, 2)
                onnx_paths[name] = path
            rows[name] = row
            print(name, {k: v for k, v in row.items() if k not in ("overrides", "not_transferred")}, flush=True)
        if onnx_paths and not args.no_latency:
            for name, lat in measure_latency(onnx_paths, tile, args.runs, args.threads).items():
                rows[name].update(lat)
                print(name, lat, flush=True)

    if args.out:
        report = {
            "kind": "c1_profile",
            "config": args.config.name,
            "tile": tile,
            "ort_threads": args.threads,
            "runs": args.runs,
            "note": args.note,
            "variants": rows,
        }
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
