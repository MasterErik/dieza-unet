"""FP16 conversion, INT8 dynamic quantization, and ORT benchmarking for dieza-unet-v7+."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic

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
        if name == "boxes" and axis == 0:
            resolved.append(2)
        elif axis == 0 or sym in {"b", "batch", "batch_size", "n"}:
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

    for name, ref_arr, cand_arr in zip(ref_out_names, ref_arrays, cand_arrays):
        if tuple(ref_arr.shape) != tuple(cand_arr.shape):
            raise AssertionError(
                f"Output shape mismatch for {name!r}: ref={tuple(ref_arr.shape)} vs "
                f"candidate={tuple(cand_arr.shape)}"
            )
        if not np.all(np.isfinite(cand_arr)):
            raise AssertionError(f"Non-finite values detected in quantized output {name!r}")

        diff = np.abs(ref_arr.astype(np.float64) - cand_arr.astype(np.float64))
        max_diff = float(diff.max()) if diff.size > 0 else 0.0
        mean_diff = float(diff.mean()) if diff.size > 0 else 0.0
        overall_max_diff = max(overall_max_diff, max_diff)
        total_abs_diff += float(diff.sum())
        total_elements += int(diff.size)
        per_output[name] = {
            "shape": list(cand_arr.shape),
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
        }

    overall_mean_diff = total_abs_diff / total_elements if total_elements > 0 else 0.0
    return {
        "max_abs_diff": overall_max_diff,
        "mean_abs_diff": overall_mean_diff,
        "outputs": per_output,
        "input_types": {i.name: i.type for i in cand_sess.get_inputs()},
        "output_types": {o.name: o.type for o in cand_outputs_meta},
    }


def _safe_convert_float_to_float16(
    model: onnx.ModelProto,
    keep_io_types: bool = True,
) -> onnx.ModelProto:
    """Run onnxconverter_common FP16 conversion with guards for known upstream graph quirks.

    Handles two known issues in ``onnxconverter_common==1.16.0``:
      1. ``remove_unnecessary_cast_node`` raises ``AttributeError`` when a ``Cast`` feeds multiple
         downstream consumers (represented as a ``list`` instead of a single ``NodeProto``).
      2. Pre-existing ``Cast(to=FLOAT)`` nodes from PyTorch exports keep ``to=FLOAT`` even when
         ``convert_float_to_float16`` rewrites their output ``value_info`` to ``FLOAT16``.
    """
    orig_float_cast_names: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "Cast":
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
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=bool(keep_io_types),
        )
    finally:
        float16.remove_unnecessary_cast_node = orig_remove_fn

    vi_types = {vi.name: vi.type.tensor_type.elem_type for vi in model_fp16.graph.value_info}
    out_types = {o.name: o.type.tensor_type.elem_type for o in model_fp16.graph.output}
    for node in model_fp16.graph.node:
        if node.op_type == "Cast" and node.name in orig_float_cast_names:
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
) -> dict[str, Any]:
    """Convert an FP32 ONNX model to FP16 while optionally preserving FP32 I/O tensors.

    Args:
        fp32_onnx_path: Source FP32 ``.onnx`` model path.
        fp16_onnx_path: Destination FP16 ``.onnx`` model path.
        keep_io_types: Keep graph input/output tensors as ``float32`` for drop-in Go
            ``onnxruntime_go`` compatibility while executing internal layers in FP16.
        sample_inputs: Optional mapping of input name to numpy array for parity evaluation.

    Returns:
        Dictionary with file sizes, size reduction ratios, I/O types, and ORT CPU diff metrics.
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
    parity = _compare_ort_sessions(fp32_sess, fp16_sess, inputs)

    fp32_bytes = int(src_path.stat().st_size)
    fp16_bytes = int(dst_path.stat().st_size)
    size_ratio = fp16_bytes / fp32_bytes if fp32_bytes > 0 else 1.0
    size_reduction_ratio = 1.0 - size_ratio
    compression_ratio = fp32_bytes / fp16_bytes if fp16_bytes > 0 else 0.0

    return {
        "passed": True,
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


def quantize_onnx_int8_dynamic(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    sample_inputs: Mapping[str, np.ndarray] | None = None,
    op_types_to_quantize: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Quantize an FP32 ONNX model using dynamic QUInt8 weights for CPU fallback inference.

    Args:
        fp32_onnx_path: Source FP32 ``.onnx`` model path.
        int8_onnx_path: Destination INT8 dynamic ``.onnx`` model path.
        sample_inputs: Optional mapping of input name to numpy array for ORT verification.
        op_types_to_quantize: Optional list of ONNX op types to quantize (defaults to ORT defaults).

    Returns:
        Dictionary with file sizes, size reduction ratios, and ORT CPU diff metrics vs FP32.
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
    parity = _compare_ort_sessions(fp32_sess, int8_sess, inputs)

    fp32_bytes = int(src_path.stat().st_size)
    int8_bytes = int(dst_path.stat().st_size)
    size_ratio = int8_bytes / fp32_bytes if fp32_bytes > 0 else 1.0
    size_reduction_ratio = 1.0 - size_ratio
    compression_ratio = fp32_bytes / int8_bytes if int8_bytes > 0 else 0.0

    return {
        "passed": True,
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
