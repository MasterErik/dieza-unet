"""Multi-label uint32 bitmask encoding, V6 priority projection, overlap weighting, and CenterNet geometry targets."""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence

import numpy as np

from dieza_unet_v7.constants import GEOM_CHANNELS, V6_CLASSES, V7_CLASSES

NUM_V7_CLASSES = len(V7_CLASSES)  # 32
NUM_V6_CLASSES = len(V6_CLASSES)  # 24
NUM_GEOM_CHANNELS = len(GEOM_CHANNELS)  # 6

# Lowest-to-highest priority order when projecting multi-label uint32 masks onto
# single-label Phase 1 V6_CLASSES (0..23). Small/rare symbols sit at the end so they
# win over background structures like Staff, Ledger, Barline, Stem.
V6_PRIORITY_ORDER: tuple[int, ...] = (
    23,  # Other
    1,   # Staff
    2,   # Ledger
    17,  # Barline
    7,   # Beam
    6,   # Stem
    22,  # Text
    21,  # Timesig
    15,  # ClefG
    16,  # ClefF
    19,  # KeySharp
    20,  # KeyFlat
    12,  # RestLong
    13,  # RestQuarter
    14,  # RestShort
    5,   # HeadWhole
    4,   # HeadHalf
    3,   # HeadBlack
    8,   # Flag
    9,   # Sharp
    10,  # Flat
    11,  # Natural
    18,  # Dot
)

_V7_ID: dict[str, int] = {name: idx for idx, name in enumerate(V7_CLASSES)}

# Folding of v7-only classes 24..30 onto their V6 parent class for the 24-class
# drop-in projection. Mirrors C:\go\dieza-omr\go\internal\ml\synthsvg.go, where
# "dynam"/"mNum"/"reh" render as Text and slur/tie/hairpin/artic/fermata/C-clef
# fall through to Other. Without this fold these pixels would become BG (0).
# TextDiacritic (31) is intentionally not folded: it is stamped on top of text ink
# that already carries the Text (22) bit.
V7_TO_V6_FOLD: dict[int, int] = {
    _V7_ID["Slur"]: _V7_ID["Other"],
    _V7_ID["Tie"]: _V7_ID["Other"],
    _V7_ID["Hairpin"]: _V7_ID["Other"],
    _V7_ID["Dynamic"]: _V7_ID["Text"],
    _V7_ID["Accent"]: _V7_ID["Other"],
    _V7_ID["BarNumber"]: _V7_ID["Text"],
    _V7_ID["ClefC"]: _V7_ID["Other"],
}


def encode_multilabel_u32(
    layer_dict: Mapping[int, np.ndarray],
    shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Pack per-class binary layers into a single uint32 [H, W] bitmask (bit i = class i)."""
    if not layer_dict:
        if shape is None:
            raise ValueError("shape must be provided when layer_dict is empty")
        return np.zeros(shape, dtype=np.uint32)

    if shape is None:
        first_arr = next(iter(layer_dict.values()))
        shape = (int(first_arr.shape[0]), int(first_arr.shape[1]))

    mask = np.zeros(shape, dtype=np.uint32)
    for class_id, layer in layer_dict.items():
        cid = int(class_id)
        if not (0 <= cid < 32):
            raise ValueError(f"Class ID {cid} out of uint32 bitmask range [0, 31]")
        arr = np.asarray(layer)
        if arr.shape != shape:
            raise ValueError(f"Layer {cid} has shape {arr.shape}, expected {shape}")
        active = arr != 0
        if np.any(active):
            mask[active] |= np.uint32(1) << np.uint32(cid)

    return mask


def decode_multilabel_u32(
    mask_u32: np.ndarray,
    num_classes: int = NUM_V7_CLASSES,
) -> np.ndarray:
    """Unpack uint32 [H, W] bitmask into float32 [num_classes, H, W] with values in {0.0, 1.0}."""
    if not (1 <= num_classes <= 32):
        raise ValueError(f"num_classes must be in [1, 32], got {num_classes}")
    arr = np.asarray(mask_u32, dtype=np.uint32)
    if arr.ndim != 2:
        raise ValueError(f"mask_u32 must be 2D [H, W], got shape {arr.shape}")
    shifts = np.arange(num_classes, dtype=np.uint32)[:, None, None]
    return ((arr[None, :, :] >> shifts) & np.uint32(1)).astype(np.float32)


def project_u32_to_v6_u8(mask_u32: np.ndarray) -> np.ndarray:
    """Priority-ordered projection of uint32 multi-label bitmask onto uint8 [H, W] in 0..23.

    v7-only classes 24..30 are first folded onto their V6 parent (see ``V7_TO_V6_FOLD``):
    Dynamic/BarNumber -> Text (22); Slur/Tie/Hairpin/Accent/ClefC -> Other (23).
    The regular V6 priority order then resolves overlaps (e.g. Stem beats a folded Slur).
    """
    arr = np.asarray(mask_u32, dtype=np.uint32)
    if arr.ndim != 2:
        raise ValueError(f"mask_u32 must be 2D [H, W], got shape {arr.shape}")
    folded = arr.copy()
    for src, dst in V7_TO_V6_FOLD.items():
        src_hit = (arr & (np.uint32(1) << np.uint32(src))) != 0
        folded[src_hit] |= np.uint32(1) << np.uint32(dst)
    out = np.zeros(arr.shape, dtype=np.uint8)
    for cid in V6_PRIORITY_ORDER:
        bit = np.uint32(1) << np.uint32(cid)
        out[(folded & bit) != 0] = np.uint8(cid)
    return out


def _popcount_u32(arr: np.ndarray) -> np.ndarray:
    """Vectorized Hamming weight (bit count) for uint32 arrays in pure NumPy."""
    x = arr.astype(np.uint32, copy=True)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    x = x + (x >> np.uint32(8))
    x = x + (x >> np.uint32(16))
    return x & np.uint32(0x3F)


def compute_overlap_weights(
    mask_u32: np.ndarray,
    overlap_weight: float = 3.0,
) -> np.ndarray:
    """Compute per-pixel overlap weighting map [H, W] float32.

    Pixels with >= 2 active foreground bits (bits 1..31, excluding bit 0 BG)
    receive ``overlap_weight``; all other pixels receive 1.0.
    """
    arr = np.asarray(mask_u32, dtype=np.uint32)
    if arr.ndim != 2:
        raise ValueError(f"mask_u32 must be 2D [H, W], got shape {arr.shape}")
    fg_bits = arr & np.uint32(0xFFFFFFFE)
    counts = _popcount_u32(fg_bits)
    weights = np.ones(arr.shape, dtype=np.float32)
    weights[counts >= 2] = np.float32(overlap_weight)
    return weights


def _draw_gaussian_2d(
    heatmap: np.ndarray,
    cx: float,
    cy: float,
    sigma: float,
) -> None:
    """In-place CenterNet-style 2D Gaussian peak (max-blended) centered at (cx, cy)."""
    h, w = heatmap.shape
    radius = max(1, int(np.ceil(3.0 * sigma)))
    ix, iy = round(cx), round(cy)
    if ix + radius < 0 or ix - radius >= w or iy + radius < 0 or iy - radius >= h:
        return

    x0 = max(0, ix - radius)
    x1 = min(w, ix + radius + 1)
    y0 = max(0, iy - radius)
    y1 = min(h, iy + radius + 1)

    xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx)
    ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy)
    g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * float(sigma) ** 2)).astype(np.float32)
    np.maximum(heatmap[y0:y1, x0:x1], g, out=heatmap[y0:y1, x0:x1])


def _extract_xy(slur: Mapping, key: str, x_key: str, y_key: str) -> tuple[float, float] | None:
    if key in slur and slur[key] is not None:
        pt = slur[key]
        return float(pt[0]), float(pt[1])
    if x_key in slur and y_key in slur:
        return float(slur[x_key]), float(slur[y_key])
    return None


def build_geom_targets(
    h: int,
    w: int,
    slurs: Sequence[Mapping],
    stem_up_mask: np.ndarray | None = None,
    stem_down_mask: np.ndarray | None = None,
    sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Head 2 geometry targets [6, H, W] float32 and offset_valid_mask [H, W] float32.

    Channels (matching GEOM_CHANNELS):
      0: slur_start    — Gaussian heatmap of slur/tie start endpoints
      1: slur_end      — Gaussian heatmap of slur/tie end endpoints
      2: slur_offset_x — normalized dx = (target_x - endpoint_x) / w
      3: slur_offset_y — normalized dy = (target_y - endpoint_y) / h
      4: stem_up       — upward-stem binary membership
      5: stem_down     — downward-stem binary membership

    Each slur dict supports:
      - 'start': (x1, y1) or 'x1', 'y1'
      - 'end':   (x2, y2) or 'x2', 'y2'
      - optional 'start_note' / 'start_target': (tx1, ty1) (defaults to 'end')
      - optional 'end_note'   / 'end_target':   (tx2, ty2) (defaults to 'start')
    """
    geom = np.zeros((NUM_GEOM_CHANNELS, h, w), dtype=np.float32)
    offset_valid_mask = np.zeros((h, w), dtype=np.float32)

    scale_x = float(max(w, 1))
    scale_y = float(max(h, 1))
    off_radius = max(1, round(sigma * 0.75))

    def _stamp_offset(px: float, py: float, tx: float, ty: float) -> None:
        ix, iy = round(px), round(py)
        if not (0 <= ix < w and 0 <= iy < h):
            return
        dx = np.float32((tx - px) / scale_x)
        dy = np.float32((ty - py) / scale_y)
        x0 = max(0, ix - off_radius)
        x1 = min(w, ix + off_radius + 1)
        y0 = max(0, iy - off_radius)
        y1 = min(h, iy + off_radius + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (xx - ix) ** 2 + (yy - iy) ** 2 <= off_radius ** 2
        geom[2, y0:y1, x0:x1][disk] = dx
        geom[3, y0:y1, x0:x1][disk] = dy
        offset_valid_mask[y0:y1, x0:x1][disk] = np.float32(1.0)

    for slur in slurs:
        start = _extract_xy(slur, "start", "x1", "y1")
        end = _extract_xy(slur, "end", "x2", "y2")
        if start is None and end is None:
            continue

        start_target = (
            _extract_xy(slur, "start_note", "start_note_x", "start_note_y")
            or _extract_xy(slur, "start_target", "start_target_x", "start_target_y")
            or end
        )
        end_target = (
            _extract_xy(slur, "end_note", "end_note_x", "end_note_y")
            or _extract_xy(slur, "end_target", "end_target_x", "end_target_y")
            or start
        )

        if start is not None:
            sx, sy = start
            if 0.0 <= sx < w and 0.0 <= sy < h:
                _draw_gaussian_2d(geom[0], sx, sy, sigma)
                if start_target is not None:
                    _stamp_offset(sx, sy, start_target[0], start_target[1])

        if end is not None:
            ex, ey = end
            if 0.0 <= ex < w and 0.0 <= ey < h:
                _draw_gaussian_2d(geom[1], ex, ey, sigma)
                if end_target is not None:
                    _stamp_offset(ex, ey, end_target[0], end_target[1])

    if stem_up_mask is not None:
        su = np.asarray(stem_up_mask)
        if su.shape != (h, w):
            raise ValueError(f"stem_up_mask shape {su.shape} != {(h, w)}")
        geom[4] = (su != 0).astype(np.float32)

    if stem_down_mask is not None:
        sd = np.asarray(stem_down_mask)
        if sd.shape != (h, w):
            raise ValueError(f"stem_down_mask shape {sd.shape} != {(h, w)}")
        geom[5] = (sd != 0).astype(np.float32)

    return geom, offset_valid_mask


def compress_u32_mask(mask_u32: np.ndarray, level: int = 6) -> bytes:
    """Compress uint32 [H, W] bitmask to zlib-compressed little-endian raw bytes."""
    arr = np.ascontiguousarray(mask_u32, dtype="<u4")
    if arr.ndim != 2:
        raise ValueError(f"mask_u32 must be 2D [H, W], got shape {arr.shape}")
    return zlib.compress(arr.tobytes(), level=level)


def decompress_u32_mask(data: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Decompress zlib little-endian uint32 bytes back into uint32 [H, W] ndarray."""
    h, w = int(shape[0]), int(shape[1])
    raw = zlib.decompress(data)
    expected = h * w * 4
    if len(raw) != expected:
        raise ValueError(
            f"Decompressed byte length {len(raw)} does not match shape {(h, w)} ({expected} bytes)"
        )
    return np.frombuffer(raw, dtype="<u4").reshape((h, w)).astype(np.uint32, copy=True)
