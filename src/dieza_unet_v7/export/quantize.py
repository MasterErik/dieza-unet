"""FP16 conversion, INT8 static QDQ / dynamic quantization, and ORT benchmarking for dieza-unet-v7+."""

from __future__ import annotations

import hashlib
import io
import tarfile
import time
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
        # Keep RoiAlign strictly in FP32 to avoid box coordinate rounding / NaN issues (U-16)
        block_list = list(float16.DEFAULT_OP_BLOCK_LIST)
        if "RoiAlign" not in block_list:
            block_list.append("RoiAlign")
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=bool(keep_io_types),
            op_block_list=block_list,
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


def collect_sensitive_nodes(onnx_path: str | Path) -> list[str]:
    """Inspect an actual ONNX graph and collect FP32-sensitive node names for static INT8 QDQ (U-21).

    Excludes:
      - First Conv consuming graph inputs (stem preserves thin 1-2px staff lines & dots).
      - Final Conv nodes feeding graph outputs (logits / geom / f4 heads).
      - Any nodes belonging to AxialAttention, Transformer attention, or RoiAlign subgraphs.
    """
    model = onnx.load(str(onnx_path))
    graph = model.graph
    graph_inputs = {inp.name for inp in graph.input}
    graph_outputs = {out.name for out in graph.output}

    # Build lightweight consumer/producer maps to trace first & last Conv nodes cleanly
    output_producers: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for out_name in node.output:
            output_producers[out_name] = node

    sensitive: set[str] = set()

    # 1. Input stem Conv (direct consumer of graph input, or 1 hop through Cast/Pad)
    first_conv_found = False
    for node in graph.node:
        if node.op_type == "Conv" and not first_conv_found and any(inp in graph_inputs for inp in node.input):
            if node.name:
                sensitive.add(node.name)
            first_conv_found = True

    # 2. Final output Conv(s) feeding graph outputs (directly or via Cast/Identity)
    for out_name in graph_outputs:
        cur = output_producers.get(out_name)
        hops = 0
        while cur is not None and hops < 4:
            if cur.op_type == "Conv":
                if cur.name:
                    sensitive.add(cur.name)
                break
            if cur.op_type in {"Cast", "Identity", "Reshape", "Transpose"} and cur.input:
                cur = output_producers.get(cur.input[0])
                hops += 1
            else:
                break

    # 3. Attention / AxialAttention / RoiAlign nodes by actual graph node name or op_type
    for node in graph.node:
        lname = (node.name or "").lower()
        if node.name and (
            node.op_type == "RoiAlign"
            or any(tok in lname for tok in ("axial", "attn", "attention", "roi_align", "roialign", "norm", "grn"))
        ):
            sensitive.add(node.name)

    return sorted(sensitive)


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
        tar_paths = sorted(calib_dir.glob("*.tar")) if calib_dir.is_dir() else [calib_dir]
        feeds: list[dict[str, np.ndarray]] = []
        for tar_path in tar_paths:
            if not tar_path.is_file():
                continue
            with tarfile.open(tar_path, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or not member.name.endswith((".gray.png", ".png")):
                        continue
                    if member.name.endswith(("stem_dir.png", "valid_mask.png", "mask.png")):
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    im = Image.open(io.BytesIO(fh.read())).convert("L")
                    arr = np.asarray(im, dtype=np.float32) / 255.0
                    h, w = arr.shape
                    # Center crop or white-pad to tile_size
                    tile = np.ones((tile_size, tile_size), dtype=np.float32)
                    y0 = max(0, (h - tile_size) // 2)
                    x0 = max(0, (w - tile_size) // 2)
                    ch = min(h, tile_size)
                    cw = min(w, tile_size)
                    tile[:ch, :cw] = arr[y0 : y0 + ch, x0 : x0 + cw]
                    feeds.append({input_name: tile[None, None, :, :]})
                    if len(feeds) >= max_samples:
                        return feeds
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
    tile_size: int = 768,
    max_calib_samples: int = 64,
    sample_inputs: Mapping[str, np.ndarray] | None = None,
    op_types_to_quantize: Sequence[str] = ("Conv",),
    nodes_to_exclude: Sequence[str] | None = None,
    max_abs_diff_tol: float | None = None,
    max_latency_ratio: float = 1.0,
    check_speed: bool = True,
    benchmark_warmup: int = 1,
    benchmark_runs: int = 3,
) -> dict[str, Any]:
    """Static INT8 QDQ quantization (per-channel Conv weights) with genuine quality & speed gates (U-21).

    Uses ``op_types_to_quantize=("Conv",)`` by default so unfolded normalization/activation/attention
    subgraphs (``ReduceMean/Pow/Sqrt/Div/Erf/Sigmoid/Mul/MatMul/RoiAlign``) stay strictly in FP32.
    """
    src_path = Path(fp32_onnx_path)
    dst_path = Path(int8_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    fp32_sess = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    input_name = fp32_sess.get_inputs()[0].name

    if calib_feeds is not None:
        reader = ShardCalibrationDataReader(
            input_name,
            sample_feeds=calib_feeds,
            tile_size=tile_size,
            max_samples=max_calib_samples,
        )
    elif calib_dir is not None:
        reader = ShardCalibrationDataReader(
            input_name,
            calib_dir=calib_dir,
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
        else build_sample_inputs_for_session(fp32_sess)
    )
    parity = _compare_ort_sessions(fp32_sess, int8_sess, inputs)

    fp32_bytes = int(src_path.stat().st_size)
    int8_bytes = int(dst_path.stat().st_size)
    size_ratio = int8_bytes / fp32_bytes if fp32_bytes > 0 else 1.0
    size_reduction_ratio = 1.0 - size_ratio
    compression_ratio = fp32_bytes / int8_bytes if int8_bytes > 0 else 0.0

    quality_ok = bool(np.isfinite(parity["max_abs_diff"]))
    if max_abs_diff_tol is not None:
        quality_ok = quality_ok and (parity["max_abs_diff"] <= float(max_abs_diff_tol))

    speed_info: dict[str, Any] = {}
    speed_ok = True
    if check_speed:
        b_fp32 = benchmark_onnx_model(src_path, inputs, warmup=benchmark_warmup, runs=benchmark_runs)
        b_int8 = benchmark_onnx_model(dst_path, inputs, warmup=benchmark_warmup, runs=benchmark_runs)
        latency_ratio = (
            b_int8["median_ms"] / b_fp32["median_ms"] if b_fp32["median_ms"] > 0 else float("inf")
        )
        speed_ok = bool(latency_ratio <= float(max_latency_ratio))
        speed_info = {
            "fp32_median_ms": b_fp32["median_ms"],
            "int8_median_ms": b_int8["median_ms"],
            "latency_ratio": float(latency_ratio),
            "max_latency_ratio": float(max_latency_ratio),
            "speed_gate_passed": speed_ok,
        }

    return {
        "passed": bool(quality_ok and speed_ok),
        "quality_gate_passed": quality_ok,
        "speed_gate_passed": speed_ok,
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
    parity = _compare_ort_sessions(fp32_sess, int8_sess, inputs)

    fp32_bytes = int(src_path.stat().st_size)
    int8_bytes = int(dst_path.stat().st_size)
    size_ratio = int8_bytes / fp32_bytes if fp32_bytes > 0 else 1.0
    size_reduction_ratio = 1.0 - size_ratio
    compression_ratio = fp32_bytes / int8_bytes if int8_bytes > 0 else 0.0

    quality_ok = bool(np.isfinite(parity["max_abs_diff"]))
    speed_ok = True
    speed_info: dict[str, Any] = {}
    if check_speed:
        b_fp32 = benchmark_onnx_model(src_path, inputs, warmup=1, runs=3)
        b_int8 = benchmark_onnx_model(dst_path, inputs, warmup=1, runs=3)
        latency_ratio = (
            b_int8["median_ms"] / b_fp32["median_ms"] if b_fp32["median_ms"] > 0 else float("inf")
        )
        speed_ok = bool(latency_ratio <= float(max_latency_ratio))
        speed_info = {
            "fp32_median_ms": b_fp32["median_ms"],
            "int8_median_ms": b_int8["median_ms"],
            "latency_ratio": float(latency_ratio),
            "max_latency_ratio": float(max_latency_ratio),
            "speed_gate_passed": speed_ok,
        }

    return {
        "passed": bool(quality_ok and speed_ok),
        "quality_gate_passed": quality_ok,
        "speed_gate_passed": speed_ok,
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
