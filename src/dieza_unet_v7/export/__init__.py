"""ONNX opset 17 export, FP16/INT8 quantization, ORT parity checks, and tiled evaluation."""

from dieza_unet_v7.export.baseline_eval import (
    CLASS_PALETTE,
    TiledOnnxSegmenter,
    compute_seam_diff_metrics,
    make_hann_window_2d,
    render_pdf_pages,
    save_class_overlay,
)
from dieza_unet_v7.export.onnx_export import (
    export_text_onnx,
    export_vision_onnx,
    verify_ort_parity,
)
from dieza_unet_v7.export.quantize import (
    benchmark_onnx_model,
    build_sample_inputs_for_session,
    compute_sha256,
    convert_onnx_to_fp16,
    quantize_onnx_int8_dynamic,
)

__all__ = [
    "CLASS_PALETTE",
    "TiledOnnxSegmenter",
    "benchmark_onnx_model",
    "build_sample_inputs_for_session",
    "compute_seam_diff_metrics",
    "compute_sha256",
    "convert_onnx_to_fp16",
    "export_text_onnx",
    "export_vision_onnx",
    "make_hann_window_2d",
    "quantize_onnx_int8_dynamic",
    "render_pdf_pages",
    "save_class_overlay",
    "verify_ort_parity",
]
