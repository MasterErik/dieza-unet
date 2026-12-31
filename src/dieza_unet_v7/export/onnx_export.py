"""ONNX opset 17 export and ONNX Runtime parity verification for dieza-unet-v7+."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


def _normalize_inputs(
    sample_inputs: torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
    input_names: Sequence[str],
) -> tuple[torch.Tensor, ...]:
    if isinstance(sample_inputs, torch.Tensor):
        tensors = (sample_inputs,)
    elif isinstance(sample_inputs, Mapping):
        tensors = tuple(sample_inputs[name] for name in input_names)
    else:
        tensors = tuple(sample_inputs)

    if len(tensors) != len(input_names):
        raise ValueError(
            f"Expected {len(input_names)} input tensors for {list(input_names)}, got {len(tensors)}"
        )
    return tuple(t.detach().cpu() for t in tensors)


def _normalize_pt_outputs(
    pt_out: Any,
    output_names: Sequence[str],
) -> list[np.ndarray]:
    if isinstance(pt_out, torch.Tensor):
        tensors = [pt_out]
    elif isinstance(pt_out, Mapping):
        tensors = [pt_out[name] for name in output_names]
    elif isinstance(pt_out, (tuple, list)):
        tensors = list(pt_out)
    else:
        raise TypeError(f"Unsupported PyTorch output type for ONNX verification: {type(pt_out)!r}")

    if len(tensors) != len(output_names):
        raise ValueError(
            f"Expected {len(output_names)} outputs ({list(output_names)}), got {len(tensors)}"
        )
    return [t.detach().cpu().numpy() for t in tensors]


def _infer_vision_output_spec(
    work_model: nn.Module,
    export_mod: nn.Module,
    probe_x: torch.Tensor,
) -> tuple[list[str], dict[str, dict[int, str]]]:
    """Infer canonical ONNX output names and dynamic axes matching v6/v7 contracts."""
    with torch.no_grad():
        probe_out = export_mod(probe_x)

    if isinstance(probe_out, torch.Tensor):
        out_tensors = [probe_out]
    elif isinstance(probe_out, (tuple, list)):
        out_tensors = list(probe_out)
    else:
        raise TypeError(
            f"Vision export module must return a Tensor or tuple/list of Tensors, got {type(probe_out)!r}"
        )

    explicit_names = getattr(export_mod, "output_names", None)
    if explicit_names is not None and len(explicit_names) == len(out_tensors):
        output_names = list(explicit_names)
    else:
        n_out = len(out_tensors)
        has_geom = bool(
            getattr(work_model, "geom_head", False)
            or getattr(work_model, "has_geom", False)
            or getattr(work_model, "use_geom_head", False)
            or getattr(export_mod, "geom_head", False)
            or getattr(export_mod, "has_geom", False)
        )
        has_text = bool(
            getattr(work_model, "text_head", False)
            or getattr(work_model, "has_text_head", False)
            or getattr(work_model, "has_text", False)
            or getattr(work_model, "use_text_head", False)
            or getattr(work_model, "return_f4", False)
            or getattr(export_mod, "text_head", False)
            or getattr(export_mod, "has_text", False)
            or getattr(export_mod, "return_f4", False)
        )

        if n_out == 1:
            output_names = ["logits"]
        elif n_out == 2:
            if has_text and not has_geom:
                output_names = ["logits", "f4"]
            elif has_geom and not has_text:
                output_names = ["logits", "geom"]
            else:
                in_hw = tuple(probe_x.shape[-2:])
                second_hw = tuple(out_tensors[1].shape[-2:]) if out_tensors[1].ndim >= 2 else in_hw
                output_names = ["logits", "f4"] if second_hw != in_hw else ["logits", "geom"]
        elif n_out == 3:
            output_names = ["logits", "geom", "f4"]
        else:
            output_names = ["logits"] + [f"output_{i}" for i in range(1, n_out)]

    in_hw = tuple(probe_x.shape[-2:])
    dynamic_axes: dict[str, dict[int, str]] = {
        "input": {0: "b", 2: "h", 3: "w"},
    }
    for name, tensor in zip(output_names, out_tensors):
        if tensor.ndim == 4:
            if name == "f4" or tuple(tensor.shape[-2:]) != in_hw:
                dynamic_axes[name] = {0: "b", 2: "h4", 3: "w4"}
            else:
                dynamic_axes[name] = {0: "b", 2: "h", 3: "w"}
        elif tensor.ndim >= 1:
            dynamic_axes[name] = {0: "b"}

    return output_names, dynamic_axes


def verify_ort_parity(
    pt_module: nn.Module,
    onnx_path: str | Path,
    sample_inputs: torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
    input_names: Sequence[str],
    output_names: Sequence[str],
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare PyTorch module outputs against ONNX Runtime CPUExecutionProvider outputs.

    Raises AssertionError if any output shape mismatches or max_abs_diff >= atol.
    """
    onnx_path = Path(onnx_path)
    tensors = _normalize_inputs(sample_inputs, input_names)

    was_training = pt_module.training
    try:
        pt_module.eval()
        try:
            param_device = next(pt_module.parameters()).device
        except StopIteration:
            param_device = torch.device("cpu")
        pt_inputs = tuple(t.to(param_device) for t in tensors)
        with torch.no_grad():
            pt_raw = pt_module(*pt_inputs)
    finally:
        if was_training:
            pt_module.train()

    pt_arrays = _normalize_pt_outputs(pt_raw, output_names)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_feed = {name: t.numpy() for name, t in zip(input_names, tensors)}
    ort_arrays = sess.run(list(output_names), ort_feed)

    per_output: dict[str, dict[str, Any]] = {}
    overall_max_diff = 0.0

    for name, pt_arr, ort_arr in zip(output_names, pt_arrays, ort_arrays):
        assert tuple(pt_arr.shape) == tuple(ort_arr.shape), (
            f"Shape mismatch for output {name!r}: PyTorch={tuple(pt_arr.shape)} vs ORT={tuple(ort_arr.shape)}"
        )
        diff = np.abs(pt_arr.astype(np.float64) - ort_arr.astype(np.float64))
        max_diff = float(diff.max()) if diff.size > 0 else 0.0
        mean_diff = float(diff.mean()) if diff.size > 0 else 0.0
        overall_max_diff = max(overall_max_diff, max_diff)
        per_output[name] = {
            "shape": list(ort_arr.shape),
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
        }
        assert max_diff < atol, (
            f"ORT parity check failed for output {name!r}: max_abs_diff={max_diff:.3e} >= atol={atol:.3e}"
        )

    return {
        "passed": True,
        "atol": float(atol),
        "max_abs_diff": overall_max_diff,
        "outputs": per_output,
    }


def export_vision_onnx(
    model: nn.Module,
    output_path: str | Path,
    opset: int = 17,
    fuse: bool = True,
    verify_shapes: Sequence[tuple[int, int, int, int]] = ((1, 1, 64, 64), (1, 1, 128, 160)),
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Export DiezaUNetV7Vision (or DiezaUNetV7.vision) to ONNX opset 17 and verify ORT parity.

    Operates on a deepcopy of the model so the original training/eval module is never mutated.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vision_src = model.vision if hasattr(model, "vision") and isinstance(model.vision, nn.Module) else model
    work_model = copy.deepcopy(vision_src).cpu().eval()

    did_fuse = False
    if fuse and hasattr(work_model, "fuse_for_export"):
        work_model.fuse_for_export()
        work_model.eval()
        did_fuse = True

    export_mod = work_model.export_wrapper() if hasattr(work_model, "export_wrapper") else work_model
    export_mod = export_mod.cpu().eval()

    shapes = list(verify_shapes) if verify_shapes else [(1, 1, 64, 64)]
    gen = torch.Generator().manual_seed(42)
    probe_x = torch.randn(*shapes[0], dtype=torch.float32, generator=gen)

    output_names, dynamic_axes = _infer_vision_output_spec(work_model, export_mod, probe_x)
    input_names = ["input"]

    torch.onnx.export(
        export_mod,
        (probe_x,),
        str(output_path),
        opset_version=opset,
        dynamo=False,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    onnx.checker.check_model(str(output_path))

    parity_by_shape: dict[str, dict[str, Any]] = {}
    overall_max_diff = 0.0
    for idx, shape in enumerate(shapes):
        shape_gen = torch.Generator().manual_seed(100 + idx)
        sample_x = torch.randn(*shape, dtype=torch.float32, generator=shape_gen)
        shape_key = "x".join(str(d) for d in shape)
        res = verify_ort_parity(
            pt_module=export_mod,
            onnx_path=output_path,
            sample_inputs=sample_x,
            input_names=input_names,
            output_names=output_names,
            atol=atol,
        )
        parity_by_shape[shape_key] = res
        overall_max_diff = max(overall_max_diff, res["max_abs_diff"])

    return {
        "output_path": str(output_path),
        "opset": int(opset),
        "fused": did_fuse,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "file_size_bytes": int(output_path.stat().st_size),
        "atol": float(atol),
        "max_abs_diff": overall_max_diff,
        "parity": parity_by_shape,
    }


def export_text_onnx(
    text_head: nn.Module,
    output_path: str | Path,
    f4_channels: int,
    opset: int = 17,
    atol: float = 1e-4,
    mode: str = "auto",
) -> dict[str, Any]:
    """Export DiezaUNetV7TextHead to ONNX opset 17 with ORT parity verification.

    Modes (U-15):
      - ``"roi"`` (default when ``text_head`` exposes ``export_roi_wrapper``): exports the
        canonical external-RoI contract ``(roi [N, C_f4, H_roi, W_roi], key_padding_mask [N, T]) -> char_logits [N, T, V]``
        with dynamic ``num_boxes``, ``w_roi``, and ``seq_len``, verified across multiple width buckets.
      - ``"f4_boxes"``: legacy embedded-RoIAlign contract ``(f4, boxes) -> char_logits`` with dynamic ``num_boxes`` & ``seq_len``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    work_head = copy.deepcopy(text_head).cpu().eval()
    if hasattr(work_head, "fuse_for_export"):
        work_head.fuse_for_export()
        work_head.eval()

    resolved_mode = mode.lower().strip()
    if resolved_mode == "auto":
        resolved_mode = "roi" if hasattr(work_head, "export_roi_wrapper") else "f4_boxes"
    if resolved_mode not in ("roi", "f4_boxes"):
        raise ValueError(f"Unsupported text ONNX export mode: {mode!r}")

    if resolved_mode == "roi":
        export_mod = work_head.export_roi_wrapper().cpu().eval()
        roi_h = int(getattr(work_head, "roi_h", 16))
        gen = torch.Generator().manual_seed(42)

        sample_roi = torch.randn(2, int(f4_channels), roi_h, 96, dtype=torch.float32, generator=gen)
        sample_kpm = torch.zeros((2, 24), dtype=torch.bool)
        sample_kpm[0, 16:] = True  # right-padded short syllable inside 96px bucket

        input_names = ["roi", "key_padding_mask"]
        output_names = ["char_logits"]
        dynamic_axes: dict[str, dict[int, str]] = {
            "roi": {0: "num_boxes", 3: "w_roi"},
            "key_padding_mask": {0: "num_boxes", 1: "seq_len"},
            "char_logits": {0: "num_boxes", 1: "seq_len"},
        }

        torch.onnx.export(
            export_mod,
            (sample_roi, sample_kpm),
            str(output_path),
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

        onnx.checker.check_model(str(output_path))

        # Verify every width bucket of this head, including the widest one. Each batch mixes the shortest
        # possible text (one timestep), a half-filled row and a full row without padding.
        verify_cases: list[tuple[str, torch.Tensor, torch.Tensor]] = [("trace_sample", sample_roi, sample_kpm)]
        for bucket_w in getattr(work_head, "roi_buckets", (48, 96, 192, 384)):
            seq_len = int(bucket_w) // 4
            valid_steps = (1, max(1, seq_len // 2), seq_len)
            kpm_t = torch.zeros((len(valid_steps), seq_len), dtype=torch.bool)
            for row, steps in enumerate(valid_steps):
                kpm_t[row, steps:] = True
            roi_gen = torch.Generator().manual_seed(100 + int(bucket_w))
            roi_t = torch.randn(len(valid_steps), int(f4_channels), roi_h, seq_len * 4, generator=roi_gen)
            verify_cases.append((f"bucket{int(bucket_w)}_n{len(valid_steps)}", roi_t, kpm_t))

        parity_by_case: dict[str, dict[str, Any]] = {}
        overall_max_diff = 0.0
        for case_key, roi_t, kpm_t in verify_cases:
            res = verify_ort_parity(
                pt_module=export_mod,
                onnx_path=output_path,
                sample_inputs=(roi_t, kpm_t),
                input_names=input_names,
                output_names=output_names,
                atol=atol,
            )
            parity_by_case[case_key] = res
            overall_max_diff = max(overall_max_diff, res["max_abs_diff"])

        return {
            "output_path": str(output_path),
            "opset": int(opset),
            "mode": "roi",
            "input_names": input_names,
            "output_names": output_names,
            "dynamic_axes": dynamic_axes,
            "file_size_bytes": int(output_path.stat().st_size),
            "atol": float(atol),
            "max_abs_diff": overall_max_diff,
            "parity": parity_by_case,
        }

    # Legacy embedded-RoIAlign (f4, boxes) contract
    if hasattr(work_head, "use_width_bucketing"):
        work_head.use_width_bucketing = False

    gen = torch.Generator().manual_seed(42)
    sample_f4 = torch.randn(1, int(f4_channels), 32, 48, dtype=torch.float32, generator=gen)
    sample_boxes = torch.tensor(
        [
            [0.0, 4.0, 4.0, 120.0, 40.0],
            [0.0, 12.0, 48.0, 160.0, 96.0],
        ],
        dtype=torch.float32,
    )

    input_names = ["f4", "boxes"]
    output_names = ["char_logits"]
    dynamic_axes = {
        "f4": {0: "b", 2: "h4", 3: "w4"},
        "boxes": {0: "num_boxes"},
        "char_logits": {0: "num_boxes", 1: "seq_len"},
    }

    torch.onnx.export(
        work_head,
        (sample_f4, sample_boxes),
        str(output_path),
        opset_version=opset,
        dynamo=False,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    onnx.checker.check_model(str(output_path))

    verify_cases = [
        (
            "b1_32x48_n2",
            sample_f4,
            sample_boxes,
        ),
        (
            "b2_40x64_n3",
            torch.randn(2, int(f4_channels), 40, 64, dtype=torch.float32, generator=torch.Generator().manual_seed(101)),
            torch.tensor(
                [
                    [0.0, 8.0, 8.0, 100.0, 48.0],
                    [1.0, 16.0, 20.0, 180.0, 72.0],
                    [1.0, 4.0, 80.0, 140.0, 128.0],
                ],
                dtype=torch.float32,
            ),
        ),
    ]

    parity_by_case = {}
    overall_max_diff = 0.0
    for case_key, f4_t, boxes_t in verify_cases:
        res = verify_ort_parity(
            pt_module=work_head,
            onnx_path=output_path,
            sample_inputs=(f4_t, boxes_t),
            input_names=input_names,
            output_names=output_names,
            atol=atol,
        )
        parity_by_case[case_key] = res
        overall_max_diff = max(overall_max_diff, res["max_abs_diff"])

    return {
        "output_path": str(output_path),
        "opset": int(opset),
        "mode": "f4_boxes",
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "file_size_bytes": int(output_path.stat().st_size),
        "atol": float(atol),
        "max_abs_diff": overall_max_diff,
        "parity": parity_by_case,
    }
