"""ONNX opset 17 export, ORT parity checks, and tiled baseline evaluation for dieza-unet-v7+."""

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

__all__ = [
    "CLASS_PALETTE",
    "TiledOnnxSegmenter",
    "compute_seam_diff_metrics",
    "export_text_onnx",
    "export_vision_onnx",
    "make_hann_window_2d",
    "render_pdf_pages",
    "save_class_overlay",
    "verify_ort_parity",
]
