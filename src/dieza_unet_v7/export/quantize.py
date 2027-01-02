"""FP16 conversion, INT8 static QDQ / dynamic quantization, and ORT benchmarking for dieza-unet-v7+."""

from __future__ import annotations

import hashlib
import io
import tarfile
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from PIL import Image

from dieza_unet_v7.constants import (
    RARE_TRACKED_CLASSES,
    V6_CLASSES,
    V6_CORE_RARE_CLASSES,
    V7_CLASSES,
)
from dieza_unet_v7.data.masks import decompress_u32_mask, project_u32_to_v6_u8

_V6_RARE_IDS: tuple[int, ...] = tuple(V6_CLASSES.index(name) for name in V6_CORE_RARE_CLASSES)
_V7_RARE_IDS: tuple[int, ...] = tuple(V7_CLASSES.index(name) for name in RARE_TRACKED_CLASSES)

_BACKWARD_TRACE_OPS: frozenset[str] = frozenset(
    {
        "Cast",
        "Identity",
        "Reshape",
        "Transpose",
        "Unsqueeze",
        "Squeeze",
        "Flatten",
        "Mul",
        "Add",
        "Sub",
        "Div",
        "Pow",
        "Sqrt",
        "ReduceMean",
        "Clip",
        "Relu",
        "Sigmoid",
        "Tanh",
        "Erf",
        "Gelu",
        "SiLU",
        "HardSigmoid",
        "Softmax",
        "LayerNormalization",
        "Resize",
        "Upsample",
        "Pad",
        "Concat",
        "Slice",
    }
)

_ORT_TYPE_TO_NUMPY: dict[str, np.dtype[Any]] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(int16)": np.dtype(np.int16),
    "tensor(int8)": np.dtype(np.int8),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(bool)": np.dtype(np.bool_),
}


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_ort_dtype(ort_type: str) -> np.dtype[Any]:
    return _ORT_TYPE_TO_NUMPY.get(ort_type, np.dtype(np.float32))


def _resolve_dynamic_shape(input_meta: Any) -> tuple[int, ...]:
    """Resolve symbolic/None ONNX input dimensions to safe concrete smoke dimensions."""
    name = str(input_meta.name).lower()
    raw_shape = list(input_meta.shape)
    resolved: list[int] = []

    for axis, dim in enumerate(raw_shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
            continue

        sym = str(dim).lower() if dim is not None else ""
        if name in {"boxes", "roi", "key_padding_mask"} and axis == 0:
            resolved.append(2)
        elif name == "roi" and axis == 3:
            resolved.append(96)
        elif name == "key_padding_mask" and axis == 1:
            resolved.append(24)
        elif sym in {"w_roi"}:
            resolved.append(96)
        elif sym in {"seq_len", "t"}:
            resolved.append(24)
        elif axis == 0 or sym in {"b", "batch", "batch_size", "n", "num_boxes"}:
            resolved.append(1)
        elif sym in {"h4", "w4"} or (name == "f4" and axis in {2, 3}):
            resolved.append(16 if axis == 2 else 24)
        elif axis in {2, 3} or sym in {"h", "w", "height", "width"}:
            resolved.append(64)
        else:
            resolved.append(16)

    return tuple(resolved)


def build_sample_inputs_for_session(
    sess: ort.InferenceSession,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Build deterministic valid sample inputs matching an ONNX session's input signatures."""
    rng = np.random.default_rng(seed)
    inputs: dict[str, np.ndarray] = {}

    for meta in sess.get_inputs():
        dtype = _resolve_ort_dtype(meta.type)
        shape = _resolve_dynamic_shape(meta)
        lower_name = meta.name.lower()

        if lower_name == "boxes" and len(shape) == 2 and shape[1] == 5:
            num_boxes = shape[0]
            rows = []
            for idx in range(num_boxes):
                y1 = float(4 + idx * 8)
                x1 = float(4 + idx * 6)
                rows.append([0.0, x1, y1, x1 + 40.0, y1 + 20.0])
            inputs[meta.name] = np.asarray(rows, dtype=dtype)
        elif np.issubdtype(dtype, np.floating):
            inputs[meta.name] = rng.standard_normal(size=shape).astype(dtype)
        elif np.issubdtype(dtype, np.integer):
            inputs[meta.name] = rng.integers(0, 4, size=shape, dtype=dtype)
        elif dtype == np.dtype(np.bool_):
            if lower_name == "key_padding_mask":
                kpm = np.zeros(shape, dtype=np.bool_)
                if len(shape) == 2 and shape[1] > 4:
                    kpm[0, (shape[1] * 2) // 3 :] = True
                inputs[meta.name] = kpm
            else:
                inputs[meta.name] = np.ones(shape, dtype=np.bool_)
        else:
            inputs[meta.name] = np.zeros(shape, dtype=dtype)

    return inputs


def _cast_feed_for_session(
    sess: ort.InferenceSession,
    sample_inputs: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Cast input arrays to match each ONNX session input's expected element type."""
    feed: dict[str, np.ndarray] = {}
    for meta in sess.get_inputs():
        if meta.name not in sample_inputs:
            raise KeyError(
                f"Missing required ONNX input {meta.name!r}; provided keys={sorted(sample_inputs.keys())}"
            )
        target_dtype = _resolve_ort_dtype(meta.type)
        arr = np.asarray(sample_inputs[meta.name])
        if arr.dtype != target_dtype:
            arr = arr.astype(target_dtype)
        feed[meta.name] = np.ascontiguousarray(arr)
    return feed


def _compare_ort_sessions(
    ref_sess: ort.InferenceSession,
    cand_sess: ort.InferenceSession,
    sample_inputs: Mapping[str, np.ndarray],
    *,
    raise_on_nonfinite: bool = True,
) -> dict[str, Any]:
    """Run two ORT sessions on the same inputs and compute per-output abs diff statistics."""
    ref_outputs_meta = ref_sess.get_outputs()
    cand_outputs_meta = cand_sess.get_outputs()
    ref_out_names = [o.name for o in ref_outputs_meta]
    cand_out_names = [o.name for o in cand_outputs_meta]

    if ref_out_names != cand_out_names:
        raise AssertionError(
            f"Output name mismatch: ref={ref_out_names} vs candidate={cand_out_names}"
        )

    ref_feed = _cast_feed_for_session(ref_sess, sample_inputs)
    cand_feed = _cast_feed_for_session(cand_sess, sample_inputs)

    ref_arrays = ref_sess.run(ref_out_names, ref_feed)
    cand_arrays = cand_sess.run(cand_out_names, cand_feed)

    per_output: dict[str, dict[str, Any]] = {}
    overall_max_diff = 0.0
    total_abs_diff = 0.0
    total_elements = 0
    all_finite = True

    for name, ref_arr, cand_arr in zip(ref_out_names, ref_arrays, cand_arrays):
        if tuple(ref_arr.shape) != tuple(cand_arr.shape):
            raise AssertionError(
                f"Output shape mismatch for {name!r}: ref={tuple(ref_arr.shape)} vs "
                f"candidate={tuple(cand_arr.shape)}"
            )
        out_finite = bool(np.all(np.isfinite(cand_arr)))
        if not out_finite:
            all_finite = False
            if raise_on_nonfinite:
                raise AssertionError(f"Non-finite values detected in quantized output {name!r}")

        diff = np.abs(ref_arr.astype(np.float64) - cand_arr.astype(np.float64))
        if diff.size == 0:
            max_diff = 0.0
            mean_diff = 0.0
        elif not np.all(np.isfinite(diff)):
            max_diff = float("inf") if not np.any(np.isnan(diff)) else float("nan")
            mean_diff = max_diff
        else:
            max_diff = float(diff.max())
            mean_diff = float(diff.mean())
        if np.isnan(max_diff) or np.isnan(overall_max_diff):
            overall_max_diff = float("nan")
        else:
            overall_max_diff = max(overall_max_diff, max_diff)
        total_abs_diff += float(diff.sum())
        total_elements += int(diff.size)
        per_output[name] = {
            "shape": list(cand_arr.shape),
            "all_finite": out_finite,
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
        }

    overall_mean_diff = total_abs_diff / total_elements if total_elements > 0 else 0.0
    return {
        "all_finite": all_finite,
        "max_abs_diff": overall_max_diff,
        "mean_abs_diff": overall_mean_diff,
        "outputs": per_output,
        "input_types": {i.name: i.type for i in cand_sess.get_inputs()},
        "output_types": {o.name: o.type for o in cand_outputs_meta},
    }


def _has_path_segment(node_name: str, segment: str) -> bool:
    if not node_name:
        return False
    return segment.lower() in node_name.lower().split("/")


def _find_fp32_norm_and_grn_nodes(model: onnx.ModelProto) -> set[str]:
    """Identify GRN and LayerNorm2d subgraph nodes (including FP32 Casts & exclusive Constants)."""
    graph = model.graph
    producer_of: dict[str, onnx.NodeProto] = {}
    consumers_of: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for out_name in node.output:
            if out_name:
                producer_of[out_name] = node
        for in_name in node.input:
            if in_name:
                consumers_of.setdefault(in_name, []).append(node)

    blocked_objs: list[onnx.NodeProto] = []
    blocked_ids: set[int] = set()

    def _add(node: onnx.NodeProto | None) -> None:
        if node is not None and id(node) not in blocked_ids:
            blocked_ids.add(id(node))
            blocked_objs.append(node)

    def _add_optional_entry_cast(tensor_name: str) -> None:
        prod = producer_of.get(tensor_name)
        if prod is not None and prod.op_type == "Cast":
            for attr in prod.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    _add(prod)
                    break

    def _add_optional_exit_cast(tensor_name: str) -> None:
        for cons in consumers_of.get(tensor_name, ()):
            if cons.op_type == "Cast":
                _add(cons)

    # 1. Name-based match for GRN modules (catches /grn/Cast, /grn/Mul, /grn/Cast_1, etc.).
    for node in graph.node:
        if _has_path_segment(node.name, "grn"):
            _add(node)

    # 2. Structural match for GRN (covers standalone exports without '/grn/' in node names).
    for div_node in graph.node:
        if div_node.op_type != "Div" or len(div_node.input) < 2 or not div_node.output:
            continue
        gx_name, denom_name = div_node.input[0], div_node.input[1]
        sqrt_n = producer_of.get(gx_name)
        denom_add = producer_of.get(denom_name)
        if sqrt_n is None or sqrt_n.op_type != "Sqrt" or not sqrt_n.input:
            continue
        if denom_add is None or denom_add.op_type != "Add":
            continue
        rm_gx = next(
            (
                producer_of.get(inp)
                for inp in denom_add.input
                if (p := producer_of.get(inp)) is not None
                and p.op_type == "ReduceMean"
                and gx_name in p.input
            ),
            None,
        )
        if rm_gx is None:
            continue
        add_rms = producer_of.get(sqrt_n.input[0])
        if add_rms is None or add_rms.op_type != "Add":
            continue
        rm_sq = next(
            (
                producer_of.get(inp)
                for inp in add_rms.input
                if (p := producer_of.get(inp)) is not None and p.op_type == "ReduceMean"
            ),
            None,
        )
        if rm_sq is None or not rm_sq.input:
            continue
        pow_n = producer_of.get(rm_sq.input[0])
        if pow_n is None or pow_n.op_type != "Pow" or not pow_n.input:
            continue
        x_f_name = pow_n.input[0]
        nx_name = div_node.output[0]
        mul_x_nx = next(
            (
                c
                for c in consumers_of.get(nx_name, ())
                if c.op_type == "Mul" and x_f_name in c.input
            ),
            None,
        )
        if mul_x_nx is None:
            continue
        for part in (pow_n, rm_sq, add_rms, sqrt_n, rm_gx, denom_add, div_node, mul_x_nx):
            _add(part)
        _add_optional_entry_cast(x_f_name)
        # Follow gamma * (x_f * nx) + beta + x_f (+ optional trailing Cast).
        for mul_gamma in consumers_of.get(mul_x_nx.output[0], ()):
            if mul_gamma.op_type != "Mul":
                continue
            _add(mul_gamma)
            for add_beta in consumers_of.get(mul_gamma.output[0], ()):
                if add_beta.op_type != "Add":
                    continue
                _add(add_beta)
                for add_res in consumers_of.get(add_beta.output[0], ()):
                    if add_res.op_type == "Add" and x_f_name in add_res.input:
                        _add(add_res)
                        _add_optional_exit_cast(add_res.output[0])

    # 3. Structural match for LayerNorm2d (covers both /norm/ and TextHead conv_encoder.{1,4,7,10}).
    for div_node in graph.node:
        if div_node.op_type != "Div" or len(div_node.input) < 2 or not div_node.output:
            continue
        diff_name, std_name = div_node.input[0], div_node.input[1]
        sub_n = producer_of.get(diff_name)
        sqrt_n = producer_of.get(std_name)
        if sub_n is None or sub_n.op_type != "Sub" or len(sub_n.input) < 2:
            continue
        if sqrt_n is None or sqrt_n.op_type != "Sqrt" or not sqrt_n.input:
            continue
        mean_n = producer_of.get(sub_n.input[1])
        if mean_n is None or mean_n.op_type != "ReduceMean" or not mean_n.input:
            continue
        x_f_name = sub_n.input[0]
        if mean_n.input[0] != x_f_name:
            continue
        add_var = producer_of.get(sqrt_n.input[0])
        if add_var is None or add_var.op_type != "Add":
            continue
        rm_var = next(
            (
                producer_of.get(inp)
                for inp in add_var.input
                if (p := producer_of.get(inp)) is not None and p.op_type == "ReduceMean"
            ),
            None,
        )
        if rm_var is None or not rm_var.input:
            continue
        pow_n = producer_of.get(rm_var.input[0])
        if pow_n is None or pow_n.op_type != "Pow" or not pow_n.input or pow_n.input[0] != diff_name:
            continue
        for part in (mean_n, sub_n, pow_n, rm_var, add_var, sqrt_n, div_node):
            _add(part)
        _add_optional_entry_cast(x_f_name)
        # Follow optional affine weight * x_norm + bias (+ optional trailing Cast).
        _add_optional_exit_cast(div_node.output[0])
        for mul_w in consumers_of.get(div_node.output[0], ()):
            if mul_w.op_type == "Mul":
                _add(mul_w)
                _add_optional_exit_cast(mul_w.output[0])
                for add_b in consumers_of.get(mul_w.output[0], ()):
                    if add_b.op_type == "Add":
                        _add(add_b)
                        _add_optional_exit_cast(add_b.output[0])

    # 4. Keep Constant/Identity nodes that exclusively feed blocked GRN/LayerNorm2d nodes in FP32
    #    (PyTorch emits Identity wrappers for .float() on parameters like GRN.beta).
    idx = 0
    while idx < len(blocked_objs):
        node = blocked_objs[idx]
        idx += 1
        for in_name in node.input:
            prod = producer_of.get(in_name)
            if prod is None or prod.op_type not in {"Constant", "Identity"} or id(prod) in blocked_ids:
                continue
            all_blocked = True
            for out_name in prod.output:
                for cons in consumers_of.get(out_name, ()):
                    if id(cons) not in blocked_ids:
                        all_blocked = False
                        break
                if not all_blocked:
                    break
            if all_blocked:
                _add(prod)

    return {node.name for node in blocked_objs if node.name}


def _cast_to_attr(node: onnx.NodeProto) -> int | None:
    if node.op_type != "Cast":
        return None
    for attr in node.attribute:
        if attr.name == "to":
            return int(attr.i)
    return None


def _collapse_cast16_to_cast32_pairs(graph: onnx.GraphProto) -> None:
    """Bypass redundant FP32 -> Cast(FP16) -> Cast(FP32) round-trips, including fan-out edges.

    ``onnxconverter_common==1.16.0`` skips fan-out cleanup due to a ``16/32`` vs ``10/1``
    TensorProto enum bug, which otherwise truncates intermediate GRN/LayerNorm2d tensors to FP16.
    """
    elem_types: dict[str, int] = {}
    for vi in graph.input:
        elem_types[vi.name] = vi.type.tensor_type.elem_type
    for vi in graph.value_info:
        elem_types[vi.name] = vi.type.tensor_type.elem_type
    for vi in graph.output:
        elem_types[vi.name] = vi.type.tensor_type.elem_type

    graph_outputs = {o.name for o in graph.output}
    producer_of: dict[str, onnx.NodeProto] = {}
    consumers_of: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for out_name in node.output:
            if out_name:
                producer_of[out_name] = node
        for in_name in node.input:
            if in_name:
                consumers_of.setdefault(in_name, []).append(node)

    removed_ids: set[int] = set()
    candidate_c16: list[onnx.NodeProto] = []
    for node in list(graph.node):
        if _cast_to_attr(node) != TensorProto.FLOAT or not node.input or not node.output:
            continue
        out_name = node.output[0]
        if out_name in graph_outputs:
            continue
        prod = producer_of.get(node.input[0])
        if prod is None or _cast_to_attr(prod) != TensorProto.FLOAT16 or not prod.input:
            continue
        orig_fp32 = prod.input[0]
        if elem_types.get(orig_fp32) != TensorProto.FLOAT:
            continue
        for cons in consumers_of.get(out_name, ()):
            for idx, inp in enumerate(cons.input):
                if inp == out_name:
                    cons.input[idx] = orig_fp32
        removed_ids.add(id(node))
        candidate_c16.append(prod)

    if not removed_ids:
        return

    surviving_nodes = [n for n in graph.node if id(n) not in removed_ids]
    live_inputs: set[str] = set()
    for node in surviving_nodes:
        live_inputs.update(inp for inp in node.input if inp)

    for c16 in candidate_c16:
        if id(c16) in removed_ids or not c16.output:
            continue
        out_name = c16.output[0]
        if out_name not in graph_outputs and out_name not in live_inputs:
            removed_ids.add(id(c16))

    final_nodes = [n for n in graph.node if id(n) not in removed_ids]
    del graph.node[:]
    graph.node.extend(final_nodes)


def _safe_convert_float_to_float16(
    model: onnx.ModelProto,
    keep_io_types: bool = True,
) -> onnx.ModelProto:
    """Run onnxconverter_common FP16 conversion while keeping RoiAlign, GRN, and LayerNorm2d in FP32.

    Handles known quirks in ``onnxconverter_common==1.16.0``:
      1. ``remove_unnecessary_cast_node`` raises ``AttributeError`` on fan-out ``Cast`` nodes and
         uses wrong enum checks (16/32 instead of 10/1) when collapsing fan-out Cast16->Cast32 pairs.
      2. Pre-existing ``Cast(to=FLOAT)`` nodes outside FP32-blocked subgraphs keep ``to=FLOAT``
         even when ``convert_float_to_float16`` rewrites their output ``value_info`` to ``FLOAT16``.
      3. ``GRN`` (U-29) and ``LayerNorm2d`` (U-08/U-15) subgraphs must stay strictly in ``FLOAT32``
         (including their entry ``Cast(to=FLOAT)`` and exclusive constants/initializers).
    """
    fp32_blocked_nodes = _find_fp32_norm_and_grn_nodes(model)

    orig_float_cast_names: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "Cast" and node.name not in fp32_blocked_nodes:
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    orig_float_cast_names.add(node.name)

    orig_remove_fn = float16.remove_unnecessary_cast_node

    def _guarded_remove_unnecessary_cast_node(graph_proto: Any) -> None:
        try:
            orig_remove_fn(graph_proto)
        except AttributeError:
            # Skip redundant-cast cleanup when a Cast fans out to multiple nodes.
            return

    float16.remove_unnecessary_cast_node = _guarded_remove_unnecessary_cast_node
    try:
        # Keep RoiAlign strictly in FP32 to avoid box coordinate rounding / NaN issues (U-16)
        block_list = list(float16.DEFAULT_OP_BLOCK_LIST)
        if "RoiAlign" not in block_list:
            block_list.append("RoiAlign")
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=bool(keep_io_types),
            op_block_list=block_list,
            node_block_list=sorted(fp32_blocked_nodes),
        )
    finally:
        float16.remove_unnecessary_cast_node = orig_remove_fn

    _collapse_cast16_to_cast32_pairs(model_fp16.graph)

    vi_types = {vi.name: vi.type.tensor_type.elem_type for vi in model_fp16.graph.value_info}
    out_types = {o.name: o.type.tensor_type.elem_type for o in model_fp16.graph.output}
    for node in model_fp16.graph.node:
        if (
            node.op_type == "Cast"
            and node.name in orig_float_cast_names
            and node.name not in fp32_blocked_nodes
        ):
            out_name = node.output[0] if node.output else ""
            expected_type = out_types.get(out_name, vi_types.get(out_name))
            if expected_type == TensorProto.FLOAT16:
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == TensorProto.FLOAT:
                        attr.i = TensorProto.FLOAT16

    return model_fp16


def convert_onnx_to_fp16(
    fp32_onnx_path: str | Path,
    fp16_onnx_path: str | Path,
    keep_io_types: bool = True,
    sample_inputs: Mapping[str, np.ndarray] | None = None,
    max_abs_diff_tol: float | None = 5e-2,
) -> dict[str, Any]:
    """Convert an FP32 ONNX model to FP16 while keeping RoiAlign/GRN/LayerNorm2d in FP32.

    Validates ONNX graph integrity, ORT output finiteness, finite diff metrics, and optional
    ``max_abs_diff_tol`` (U-21).

    Args:
        fp32_onnx_path: Source FP32 ``.onnx`` model path.
        fp16_onnx_path: Destination FP16 ``.onnx`` model path.
        keep_io_types: Keep graph input/output tensors as ``float32`` for drop-in Go
            ``onnxruntime_go`` compatibility while executing internal layers in FP16.
        sample_inputs: Optional mapping of input name to numpy array for parity evaluation.
        max_abs_diff_tol: Optional maximum allowed ``max_abs_diff`` (default ``5e-2``; pass
            ``None`` to validate finiteness only, e.g. on extreme-magnitude stress probes).

    Returns:
        Dictionary with file sizes, size reduction ratios, I/O types, ORT CPU diff metrics,
        and real ``passed`` / ``all_finite`` gate status.
    """
    src_path = Path(fp32_onnx_path)
    dst_path = Path(fp16_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    fp32_model = onnx.load(str(src_path))
    fp16_model = _safe_convert_float_to_float16(fp32_model, keep_io_types=keep_io_types)
    onnx.save(fp16_model, str(dst_path))

    onnx.checker.check_model(str(dst_path))

    fp32_sess = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    fp16_sess = ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])

    inputs = (
        dict(sample_inputs)
        if sample_inputs is not None
        else build_sample_inputs_for_session(fp32_sess)
    )
    parity = _compare_ort_sessions(fp32_sess, fp16_sess, inputs, raise_on_nonfinite=False)

    outputs_finite = bool(parity["all_finite"])
    diff_finite = bool(
        np.isfinite(parity["max_abs_diff"]) and np.isfinite(parity["mean_abs_diff"])
    )
    tol_ok = (
        True
        if max_abs_diff_tol is None
        else bool(diff_finite and parity["max_abs_diff"] <= float(max_abs_diff_tol))
    )
    passed = bool(outputs_finite and diff_finite and tol_ok)

    fp32_bytes = int(src_path.stat().st_size)
    fp16_bytes = int(dst_path.stat().st_size)
    size_ratio = fp16_bytes / fp32_bytes if fp32_bytes > 0 else 1.0
    size_reduction_ratio = 1.0 - size_ratio
    compression_ratio = fp32_bytes / fp16_bytes if fp16_bytes > 0 else 0.0

    return {
        "passed": passed,
        "quality_gate_passed": passed,
        "all_finite": outputs_finite,
        "max_abs_diff_tol": float(max_abs_diff_tol) if max_abs_diff_tol is not None else None,
        "fp32_onnx_path": str(src_path),
        "fp16_onnx_path": str(dst_path),
        "keep_io_types": bool(keep_io_types),
        "fp32_size_bytes": fp32_bytes,
        "fp16_size_bytes": fp16_bytes,
        "size_ratio": float(size_ratio),
        "size_reduction_ratio": float(size_reduction_ratio),
        "compression_ratio": float(compression_ratio),
        "max_abs_diff": parity["max_abs_diff"],
        "mean_abs_diff": parity["mean_abs_diff"],
        "input_types": parity["input_types"],
        "output_types": parity["output_types"],
        "outputs": parity["outputs"],
    }


def collect_sensitive_nodes(onnx_path: str | Path, max_output_trace_depth: int = 8) -> list[str]:
    """Inspect an actual ONNX graph and collect FP32-sensitive node names for static INT8 QDQ (U-21).

    Excludes:
      - First Conv consuming graph inputs (stem preserves thin 1-2px staff lines & dots).
      - Final Conv nodes feeding graph outputs (logits / geom / f4 heads), tracing backwards
        through elementwise, activation, attention, normalization, and resize ops (e.g.
        ``coord_att/Mul_1 -> fuse_conv2/act/Mul -> up_f4/fuse_conv2/fused_conv/Conv``).
      - Any nodes belonging to AxialAttention, Transformer attention, RoiAlign, GRN, or LayerNorm2d.
    """
    model = onnx.load(str(onnx_path))
    graph = model.graph
    graph_inputs = {inp.name for inp in graph.input}
    graph_outputs = {out.name for out in graph.output}

    output_producers: dict[str, onnx.NodeProto] = {}
    consumers_of: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for out_name in node.output:
            if out_name:
                output_producers[out_name] = node
        for in_name in node.input:
            if in_name:
                consumers_of.setdefault(in_name, []).append(node)

    sensitive: set[str] = set()

    # 1. Input stem Conv (direct consumer of graph input, or up to 2 hops via Cast/Pad/Identity).
    first_conv_found = False
    for node in graph.node:
        if node.op_type == "Conv" and not first_conv_found and any(inp in graph_inputs for inp in node.input):
            if node.name:
                sensitive.add(node.name)
            first_conv_found = True
    if not first_conv_found:
        queue: deque[tuple[str, int]] = deque((inp, 0) for inp in graph_inputs)
        seen_in: set[str] = set()
        while queue and not first_conv_found:
            tname, depth = queue.popleft()
            if tname in seen_in or depth > 2:
                continue
            seen_in.add(tname)
            for cons in consumers_of.get(tname, ()):
                if cons.op_type == "Conv":
                    if cons.name:
                        sensitive.add(cons.name)
                    first_conv_found = True
                    break
                if cons.op_type in {"Cast", "Pad", "Identity"}:
                    for out_name in cons.output:
                        queue.append((out_name, depth + 1))

    # 2. Final output Conv(s) feeding every graph output (BFS across elementwise/attention/norm/resize ops).
    for out_name in graph_outputs:
        queue_bwd: deque[tuple[str, int]] = deque([(out_name, 0)])
        seen_out: set[str] = set()
        while queue_bwd:
            tname, depth = queue_bwd.popleft()
            if tname in seen_out or depth > max_output_trace_depth:
                continue
            seen_out.add(tname)
            prod = output_producers.get(tname)
            if prod is None:
                continue
            if prod.op_type == "Conv":
                if prod.name:
                    sensitive.add(prod.name)
                continue
            if prod.op_type in _BACKWARD_TRACE_OPS:
                for inp in prod.input:
                    if inp and inp in output_producers:
                        queue_bwd.append((inp, depth + 1))

    # 3. Attention / AxialAttention / RoiAlign / Norm / GRN nodes by graph name, op_type, or structure.
    for node in graph.node:
        lname = (node.name or "").lower()
        if node.name and (
            node.op_type == "RoiAlign"
            or any(tok in lname for tok in ("axial", "attn", "attention", "roi_align", "roialign", "norm", "grn"))
        ):
            sensitive.add(node.name)
    sensitive.update(_find_fp32_norm_and_grn_nodes(model))

    return sorted(sensitive)


def _crop_pad_2d(arr: np.ndarray, tile_size: int, fill_value: Any) -> np.ndarray:
    """Center-crop or pad a 2D array to ``(tile_size, tile_size)`` with ``fill_value``."""
    h, w = arr.shape
    tile = np.full((tile_size, tile_size), fill_value, dtype=arr.dtype)
    y0 = max(0, (h - tile_size) // 2)
    x0 = max(0, (w - tile_size) // 2)
    ch = min(h, tile_size)
    cw = min(w, tile_size)
    tile[:ch, :cw] = arr[y0 : y0 + ch, x0 : x0 + cw]
    return tile


def _split_shard_member(member_name: str) -> tuple[str, str] | None:
    """Split a tar member name into ``(sample_key, suffix)`` for known OMR shard assets."""
    if member_name.endswith(".mask.u32.zlib"):
        return member_name[: -len(".mask.u32.zlib")], "mask.u32.zlib"
    if member_name.endswith(".gray.png"):
        return member_name[: -len(".gray.png")], "gray.png"
    if member_name.endswith(("stem_dir.png", "valid_mask.png", "mask.png")):
        return None
    if member_name.endswith(".png"):
        return member_name[: -len(".png")], "png"
    return None


def _load_shard_feeds_and_masks(
    calib_dir: Path,
    *,
    input_name: str,
    tile_size: int,
    max_samples: int,
) -> tuple[list[dict[str, np.ndarray]], list[np.ndarray] | None]:
    """Load grayscale calibration feeds (and aligned ``mask_u32`` arrays when present) from shards."""
    tar_paths = sorted(calib_dir.glob("*.tar")) if calib_dir.is_dir() else [calib_dir]
    feeds: list[dict[str, np.ndarray]] = []
    masks: list[np.ndarray] = []
    all_have_masks = True

    for tar_path in tar_paths:
        if not tar_path.is_file():
            continue
        with tarfile.open(tar_path, "r") as tf:
            grouped: dict[str, dict[str, tarfile.TarInfo]] = {}
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parsed = _split_shard_member(member.name)
                if parsed is None:
                    continue
                key, suffix = parsed
                grouped.setdefault(key, {})[suffix] = member

            for key in sorted(grouped):
                parts = grouped[key]
                img_member = parts.get("gray.png") or parts.get("png")
                if img_member is None:
                    continue
                fh = tf.extractfile(img_member)
                if fh is None:
                    continue
                im = Image.open(io.BytesIO(fh.read())).convert("L")
                arr = np.asarray(im, dtype=np.float32) / 255.0
                tile = _crop_pad_2d(arr, tile_size=tile_size, fill_value=1.0)
                feeds.append({input_name: tile[None, None, :, :]})

                mask_member = parts.get("mask.u32.zlib")
                if mask_member is not None:
                    mfh = tf.extractfile(mask_member)
                    if mfh is not None:
                        mask_u32 = decompress_u32_mask(mfh.read(), shape=arr.shape)
                        masks.append(_crop_pad_2d(mask_u32, tile_size=tile_size, fill_value=np.uint32(1)))
                    else:
                        all_have_masks = False
                else:
                    all_have_masks = False

                if len(feeds) >= max_samples:
                    return feeds, (masks if all_have_masks and len(masks) == len(feeds) else None)

    return feeds, (masks if feeds and all_have_masks and len(masks) == len(feeds) else None)


def _compute_miou_rare_comparison(
    fp32_sess: ort.InferenceSession,
    int8_sess: ort.InferenceSession,
    eval_feeds: Sequence[Mapping[str, np.ndarray]],
    eval_masks: Sequence[np.ndarray],
    *,
    rare_class_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute ``mIoU_rare`` for FP32 vs INT8 sessions over aligned ``(feed, mask)`` pairs."""
    if len(eval_feeds) != len(eval_masks):
        raise ValueError(
            f"eval_feeds ({len(eval_feeds)}) and eval_masks ({len(eval_masks)}) lengths must match"
        )
    if not eval_feeds:
        return {"miou_rare_checked": False, "reason": "no_eval_samples"}

    out_name = fp32_sess.get_outputs()[0].name
    if out_name not in {o.name for o in int8_sess.get_outputs()}:
        return {"miou_rare_checked": False, "reason": f"missing_output_{out_name}"}

    # Inspect first output channel count to pick 24-class softmax vs 32-class multi-label sigmoid.
    first_fp32_logits = fp32_sess.run([out_name], _cast_feed_for_session(fp32_sess, eval_feeds[0]))[0]
    num_classes = int(first_fp32_logits.shape[1]) if first_fp32_logits.ndim == 4 else 0
    if num_classes == len(V7_CLASSES):
        mode = "sigmoid"
        cids = tuple(int(c) for c in (rare_class_ids if rare_class_ids is not None else _V7_RARE_IDS))
    elif num_classes == len(V6_CLASSES):
        mode = "softmax"
        cids = tuple(int(c) for c in (rare_class_ids if rare_class_ids is not None else _V6_RARE_IDS))
    else:
        return {"miou_rare_checked": False, "reason": f"unsupported_num_classes_{num_classes}"}

    tp_fp32 = np.zeros(len(cids), dtype=np.float64)
    un_fp32 = np.zeros(len(cids), dtype=np.float64)
    tp_int8 = np.zeros(len(cids), dtype=np.float64)
    un_int8 = np.zeros(len(cids), dtype=np.float64)

    for idx, (feed, raw_mask) in enumerate(zip(eval_feeds, eval_masks)):
        logits_fp32 = (
            first_fp32_logits
            if idx == 0
            else fp32_sess.run([out_name], _cast_feed_for_session(fp32_sess, feed))[0]
        )
        logits_int8 = int8_sess.run([out_name], _cast_feed_for_session(int8_sess, feed))[0]
        mask = np.asarray(raw_mask)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]

        if mode == "sigmoid":
            if mask.dtype != np.uint32:
                raise ValueError(f"32-class mIoU_rare expects uint32 bitmasks, got {mask.dtype}")
            for pos, cid in enumerate(cids):
                gt = ((mask >> np.uint32(cid)) & np.uint32(1)) != 0
                p32 = logits_fp32[0, cid] >= 0.0
                p8 = logits_int8[0, cid] >= 0.0
                tp_fp32[pos] += float(np.logical_and(gt, p32).sum())
                un_fp32[pos] += float(np.logical_or(gt, p32).sum())
                tp_int8[pos] += float(np.logical_and(gt, p8).sum())
                un_int8[pos] += float(np.logical_or(gt, p8).sum())
        else:
            gt_cls = project_u32_to_v6_u8(mask) if mask.dtype == np.uint32 else mask.astype(np.int64)
            p32_cls = np.argmax(logits_fp32[0], axis=0)
            p8_cls = np.argmax(logits_int8[0], axis=0)
            for pos, cid in enumerate(cids):
                gt = gt_cls == cid
                p32 = p32_cls == cid
                p8 = p8_cls == cid
                tp_fp32[pos] += float(np.logical_and(gt, p32).sum())
                un_fp32[pos] += float(np.logical_or(gt, p32).sum())
                tp_int8[pos] += float(np.logical_and(gt, p8).sum())
                un_int8[pos] += float(np.logical_or(gt, p8).sum())

    valid = (un_fp32 > 0.0) | (un_int8 > 0.0)
    if not np.any(valid):
        return {"miou_rare_checked": False, "reason": "no_rare_pixels"}

    iou_fp32 = np.where(un_fp32 > 0.0, tp_fp32 / np.maximum(un_fp32, 1.0), 0.0)
    iou_int8 = np.where(un_int8 > 0.0, tp_int8 / np.maximum(un_int8, 1.0), 0.0)
    miou_fp32 = float(iou_fp32[valid].mean())
    miou_int8 = float(iou_int8[valid].mean())
    return {
        "miou_rare_checked": True,
        "mode": mode,
        "rare_class_ids": list(cids),
        "miou_rare_fp32": miou_fp32,
        "miou_rare_int8": miou_int8,
        "miou_rare_drop": float(miou_fp32 - miou_int8),
        "samples": len(eval_feeds),
    }


def _evaluate_speed_gate(
    src_path: Path,
    dst_path: Path,
    inputs: Mapping[str, np.ndarray],
    *,
    check_speed: bool,
    max_latency_ratio: float,
    warmup: int,
    runs: int,
) -> tuple[bool | None, dict[str, Any]]:
    if not check_speed:
        return None, {
            "speed_checked": False,
            "speed_gate_passed": None,
        }
    b_fp32 = benchmark_onnx_model(src_path, inputs, warmup=warmup, runs=runs)
    b_int8 = benchmark_onnx_model(dst_path, inputs, warmup=warmup, runs=runs)
    latency_ratio = (
        b_int8["median_ms"] / b_fp32["median_ms"] if b_fp32["median_ms"] > 0 else float("inf")
    )
    speed_ok = bool(latency_ratio <= float(max_latency_ratio))
    return speed_ok, {
        "speed_checked": True,
        "fp32_median_ms": b_fp32["median_ms"],
        "int8_median_ms": b_int8["median_ms"],
        "latency_ratio": float(latency_ratio),
        "max_latency_ratio": float(max_latency_ratio),
        "speed_gate_passed": speed_ok,
    }


class ShardCalibrationDataReader(CalibrationDataReader):
    """CalibrationDataReader reading real OMR tiles from WebDataset ``.tar`` shards or sample feeds."""

    def __init__(
        self,
        input_name: str,
        *,
        calib_dir: str | Path | None = None,
        sample_feeds: Sequence[Mapping[str, np.ndarray]] | None = None,
        tile_size: int = 768,
        max_samples: int = 64,
    ) -> None:
        self.input_name = str(input_name)
        self._feeds: list[dict[str, np.ndarray]] = []

        if sample_feeds is not None:
            for feed in list(sample_feeds)[:max_samples]:
                self._feeds.append({k: np.ascontiguousarray(v) for k, v in feed.items()})
        elif calib_dir is not None:
            self._feeds = self._load_from_shards(
                Path(calib_dir),
                input_name=self.input_name,
                tile_size=int(tile_size),
                max_samples=int(max_samples),
            )
        else:
            raise ValueError("ShardCalibrationDataReader requires either calib_dir or sample_feeds")

        if not self._feeds:
            raise ValueError(f"No calibration samples loaded (calib_dir={calib_dir})")
        self._iter = iter(self._feeds)

    @staticmethod
    def _load_from_shards(
        calib_dir: Path,
        *,
        input_name: str,
        tile_size: int,
        max_samples: int,
    ) -> list[dict[str, np.ndarray]]:
        feeds, _ = _load_shard_feeds_and_masks(
            calib_dir,
            input_name=input_name,
            tile_size=tile_size,
            max_samples=max_samples,
        )
        return feeds

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._feeds)

    def __len__(self) -> int:
        return len(self._feeds)


def quantize_onnx_int8_static(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    *,
    calib_dir: str | Path | None = None,
    calib_feeds: Sequence[Mapping[str, np.ndarray]] | None = None,
    eval_feeds: Sequence[Mapping[str, np.ndarray]] | None = None,
    eval_masks: Sequence[np.ndarray] | None = None,
    tile_size: int = 768,
    max_calib_samples: int = 64,
    sample_inputs: Mapping[str, np.ndarray] | None = None,
    op_types_to_quantize: Sequence[str] = ("Conv",),
    nodes_to_exclude: Sequence[str] | None = None,
    max_abs_diff_tol: float | None = 0.5,
    max_miou_rare_drop: float = 0.005,
    rare_class_ids: Sequence[int] | None = None,
    max_latency_ratio: float = 1.0,
    check_speed: bool = True,
    benchmark_warmup: int = 1,
    benchmark_runs: int = 3,
) -> dict[str, Any]:
    """Static INT8 QDQ quantization (per-channel Conv weights) with genuine quality & speed gates (U-21).

    Uses ``op_types_to_quantize=("Conv",)`` by default so unfolded normalization/activation/attention
    subgraphs (``ReduceMean/Pow/Sqrt/Div/Erf/Sigmoid/Mul/MatMul/RoiAlign``) stay strictly in FP32.
    Enforces finiteness, ``max_abs_diff_tol``, optional ``mIoU_rare`` drop ``<= max_miou_rare_drop``
    (0.5% default when masks are available in ``eval_masks`` or ``calib_dir`` shards), and latency
    ratio when ``check_speed=True`` (explicitly reporting ``speed_checked=False`` otherwise).
    """
    src_path = Path(fp32_onnx_path)
    dst_path = Path(int8_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    fp32_sess = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    input_name = fp32_sess.get_inputs()[0].name

    shard_masks: list[np.ndarray] | None = None
    loaded_calib_feeds: list[dict[str, np.ndarray]] | None = None
    if calib_feeds is not None:
        loaded_calib_feeds = [
            {k: np.ascontiguousarray(v) for k, v in feed.items()}
            for feed in list(calib_feeds)[:max_calib_samples]
        ]
        reader = ShardCalibrationDataReader(
            input_name,
            sample_feeds=loaded_calib_feeds,
            tile_size=tile_size,
            max_samples=max_calib_samples,
        )
    elif calib_dir is not None:
        loaded_calib_feeds, shard_masks = _load_shard_feeds_and_masks(
            Path(calib_dir),
            input_name=input_name,
            tile_size=int(tile_size),
            max_samples=int(max_calib_samples),
        )
        reader = ShardCalibrationDataReader(
            input_name,
            sample_feeds=loaded_calib_feeds,
            tile_size=tile_size,
            max_samples=max_calib_samples,
        )
    else:
        raise ValueError("quantize_onnx_int8_static requires calib_dir or calib_feeds")

    excluded = (
        list(nodes_to_exclude)
        if nodes_to_exclude is not None
        else collect_sensitive_nodes(src_path)
    )

    quantize_static(
        model_input=str(src_path),
        model_output=str(dst_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=list(op_types_to_quantize),
        nodes_to_exclude=excluded,
    )

    int8_sess = ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])

    inputs = (
        dict(sample_inputs)
        if sample_inputs is not None
        else (
            dict(loaded_calib_feeds[0])
            if loaded_calib_feeds
            else build_sample_inputs_for_session(fp32_sess)
        )
    )
    parity = _compare_ort_sessions(fp32_sess, int8_sess, inputs, raise_on_nonfinite=False)

    fp32_bytes = int(src_path.stat().st_size)
    int8_bytes = int(dst_path.stat().st_size)
    size_ratio = int8_bytes / fp32_bytes if fp32_bytes > 0 else 1.0
    size_reduction_ratio = 1.0 - size_ratio
    compression_ratio = fp32_bytes / int8_bytes if int8_bytes > 0 else 0.0

    outputs_finite = bool(parity["all_finite"])
    diff_finite = bool(
        np.isfinite(parity["max_abs_diff"]) and np.isfinite(parity["mean_abs_diff"])
    )
    tol_ok = (
        True
        if max_abs_diff_tol is None
        else bool(diff_finite and parity["max_abs_diff"] <= float(max_abs_diff_tol))
    )

    resolved_eval_feeds: Sequence[Mapping[str, np.ndarray]] | None = None
    resolved_eval_masks: Sequence[np.ndarray] | None = None
    if eval_masks is not None:
        resolved_eval_masks = eval_masks
        if eval_feeds is not None:
            resolved_eval_feeds = eval_feeds
        elif calib_feeds is not None:
            resolved_eval_feeds = list(calib_feeds)[: len(eval_masks)]
        elif loaded_calib_feeds is not None:
            resolved_eval_feeds = loaded_calib_feeds[: len(eval_masks)]
    elif shard_masks is not None and loaded_calib_feeds is not None:
        resolved_eval_feeds = loaded_calib_feeds
        resolved_eval_masks = shard_masks

    miou_info: dict[str, Any] = {"miou_rare_checked": False, "reason": "no_eval_masks"}
    miou_gate_passed: bool | None = None
    if resolved_eval_feeds is not None and resolved_eval_masks is not None:
        miou_info = _compute_miou_rare_comparison(
            fp32_sess,
            int8_sess,
            resolved_eval_feeds,
            resolved_eval_masks,
            rare_class_ids=rare_class_ids,
        )
        if miou_info.get("miou_rare_checked"):
            miou_gate_passed = bool(miou_info["miou_rare_drop"] <= float(max_miou_rare_drop))
            miou_info["max_miou_rare_drop"] = float(max_miou_rare_drop)
            miou_info["miou_rare_gate_passed"] = miou_gate_passed

    quality_ok = bool(
        outputs_finite
        and diff_finite
        and tol_ok
        and (True if miou_gate_passed is None else miou_gate_passed)
    )

    speed_gate_passed, speed_info = _evaluate_speed_gate(
        src_path,
        dst_path,
        inputs,
        check_speed=check_speed,
        max_latency_ratio=max_latency_ratio,
        warmup=benchmark_warmup,
        runs=benchmark_runs,
    )
    overall_passed = bool(quality_ok and (True if speed_gate_passed is None else speed_gate_passed))

    return {
        "passed": overall_passed,
        "quality_gate_passed": quality_ok,
        "all_finite": outputs_finite,
        "max_abs_diff_tol": float(max_abs_diff_tol) if max_abs_diff_tol is not None else None,
        "miou_rare_checked": bool(miou_info.get("miou_rare_checked", False)),
        "miou_rare_gate_passed": miou_gate_passed,
        "miou_rare": miou_info,
        "speed_checked": bool(check_speed),
        "speed_gate_passed": speed_gate_passed,
        "quant_mode": "static_qdq",
        "fp32_onnx_path": str(src_path),
        "int8_onnx_path": str(dst_path),
        "weight_type": "QInt8",
        "activation_type": "QUInt8",
        "per_channel": True,
        "op_types_to_quantize": list(op_types_to_quantize),
        "excluded_nodes_count": len(excluded),
        "calib_samples": len(reader),
        "fp32_size_bytes": fp32_bytes,
        "int8_size_bytes": int8_bytes,
        "size_ratio": float(size_ratio),
        "size_reduction_ratio": float(size_reduction_ratio),
        "compression_ratio": float(compression_ratio),
        "max_abs_diff": parity["max_abs_diff"],
        "mean_abs_diff": parity["mean_abs_diff"],
        "input_types": parity["input_types"],
        "output_types": parity["output_types"],
        "outputs": parity["outputs"],
        "speed_gate": speed_info,
    }


def quantize_onnx_int8_dynamic(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    sample_inputs: Mapping[str, np.ndarray] | None = None,
    op_types_to_quantize: Sequence[str] | None = None,
    max_abs_diff_tol: float | None = 0.5,
    check_speed: bool = False,
    max_latency_ratio: float = 1.0,
) -> dict[str, Any]:
    """Quantize an FP32 ONNX model using dynamic QUInt8 weights for CPU fallback inference.

    Note: Dynamic ConvInteger on CPU is frequently slower than FP32; prefer
    ``quantize_onnx_int8_static`` (QDQ) whenever calibration shards are available (U-21).
    """
    src_path = Path(fp32_onnx_path)
    dst_path = Path(int8_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(
        model_input=str(src_path),
        model_output=str(dst_path),
        op_types_to_quantize=list(op_types_to_quantize) if op_types_to_quantize is not None else None,
        weight_type=QuantType.QUInt8,
    )

    fp32_sess = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])

    inputs = (
        dict(sample_inputs)
        if sample_inputs is not None
        else build_sample_inputs_for_session(fp32_sess)
    )
    parity = _compare_ort_sessions(fp32_sess, int8_sess, inputs, raise_on_nonfinite=False)

    fp32_bytes = int(src_path.stat().st_size)
    int8_bytes = int(dst_path.stat().st_size)
    size_ratio = int8_bytes / fp32_bytes if fp32_bytes > 0 else 1.0
    size_reduction_ratio = 1.0 - size_ratio
    compression_ratio = fp32_bytes / int8_bytes if int8_bytes > 0 else 0.0

    outputs_finite = bool(parity["all_finite"])
    diff_finite = bool(
        np.isfinite(parity["max_abs_diff"]) and np.isfinite(parity["mean_abs_diff"])
    )
    tol_ok = (
        True
        if max_abs_diff_tol is None
        else bool(diff_finite and parity["max_abs_diff"] <= float(max_abs_diff_tol))
    )
    quality_ok = bool(outputs_finite and diff_finite and tol_ok)

    speed_gate_passed, speed_info = _evaluate_speed_gate(
        src_path,
        dst_path,
        inputs,
        check_speed=check_speed,
        max_latency_ratio=max_latency_ratio,
        warmup=1,
        runs=3,
    )
    overall_passed = bool(quality_ok and (True if speed_gate_passed is None else speed_gate_passed))

    return {
        "passed": overall_passed,
        "quality_gate_passed": quality_ok,
        "all_finite": outputs_finite,
        "max_abs_diff_tol": float(max_abs_diff_tol) if max_abs_diff_tol is not None else None,
        "speed_checked": bool(check_speed),
        "speed_gate_passed": speed_gate_passed,
        "quant_mode": "dynamic",
        "fp32_onnx_path": str(src_path),
        "int8_onnx_path": str(dst_path),
        "weight_type": "QUInt8",
        "fp32_size_bytes": fp32_bytes,
        "int8_size_bytes": int8_bytes,
        "size_ratio": float(size_ratio),
        "size_reduction_ratio": float(size_reduction_ratio),
        "compression_ratio": float(compression_ratio),
        "max_abs_diff": parity["max_abs_diff"],
        "mean_abs_diff": parity["mean_abs_diff"],
        "input_types": parity["input_types"],
        "output_types": parity["output_types"],
        "outputs": parity["outputs"],
        "speed_gate": speed_info,
    }


def benchmark_onnx_model(
    onnx_path: str | Path,
    sample_inputs: Mapping[str, np.ndarray],
    warmup: int = 2,
    runs: int = 5,
    providers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Benchmark an ONNX model's inference latency, file size, and execution providers on ORT.

    Args:
        onnx_path: Path to the ``.onnx`` model file.
        sample_inputs: Mapping from ONNX input name to ``np.ndarray``.
        warmup: Number of unmeasured warmup runs before timing.
        runs: Number of timed inference runs (minimum 1).
        providers: Optional explicit ORT execution provider list (defaults to ``CPUExecutionProvider``).

    Returns:
        Dictionary containing median/mean/min/max/std latency in ms, file size in MB/bytes,
        input shapes, and active/available ORT execution providers.
    """
    model_path = Path(onnx_path)
    selected_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), providers=selected_providers)

    feed = _cast_feed_for_session(sess, sample_inputs)
    output_names = [o.name for o in sess.get_outputs()]

    n_warmup = max(0, int(warmup))
    n_runs = max(1, int(runs))

    for _ in range(n_warmup):
        sess.run(output_names, feed)

    latencies_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(output_names, feed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(float(elapsed_ms))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    file_size_bytes = int(model_path.stat().st_size)
    file_size_mb = file_size_bytes / (1024.0 * 1024.0)

    return {
        "onnx_path": str(model_path),
        "file_size_bytes": file_size_bytes,
        "file_size_mb": float(file_size_mb),
        "warmup": n_warmup,
        "runs": n_runs,
        "latencies_ms": latencies_ms,
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "std_ms": float(np.std(arr)),
        "providers": list(sess.get_providers()),
        "available_providers": list(ort.get_available_providers()),
        "input_shapes": {k: list(v.shape) for k, v in feed.items()},
    }
