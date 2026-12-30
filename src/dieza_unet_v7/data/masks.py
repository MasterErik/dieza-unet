"""Multi-label uint32 bitmask encoding, V6 priority projection, overlap weighting, and CenterNet geometry targets."""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence

import numpy as np

from dieza_unet_v7.constants import GEOM_CHANNELS, TARGET_INTERLINE, V6_CLASSES, V7_CLASSES

NUM_V7_CLASSES = len(V7_CLASSES)  # 32
NUM_V6_CLASSES = len(V6_CLASSES)  # 24
NUM_GEOM_CHANNELS = len(GEOM_CHANNELS)  # 8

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
) -> tuple[int, int] | None:
    """In-place CenterNet-style 2D Gaussian peak (max-blended) with integer peak == 1.0 (U-12).

    Centers the Gaussian on integer pixel ``(ix, iy) = (clip(round(cx), 0, w-1), clip(round(cy), 0, h-1))``
    so ``heatmap[iy, ix] == 1.0`` strictly satisfies ``gt >= 0.999`` in CenterNet focal loss even for
    sub-pixel endpoint coordinates and border coordinates like ``cx = w - 0.3``.
    """
    h, w = heatmap.shape
    if not (0.0 <= cx < w and 0.0 <= cy < h):
        return None
    ix = int(np.clip(round(cx), 0, w - 1))
    iy = int(np.clip(round(cy), 0, h - 1))

    radius = max(1, int(np.ceil(3.0 * sigma)))
    x0 = max(0, ix - radius)
    x1 = min(w, ix + radius + 1)
    y0 = max(0, iy - radius)
    y1 = min(h, iy + radius + 1)

    xs = np.arange(x0, x1, dtype=np.float32) - np.float32(ix)
    ys = np.arange(y0, y1, dtype=np.float32) - np.float32(iy)
    g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * float(sigma) ** 2)).astype(np.float32)
    np.maximum(heatmap[y0:y1, x0:x1], g, out=heatmap[y0:y1, x0:x1])
    return ix, iy


def _extract_xy(slur: Mapping, key: str, x_key: str, y_key: str) -> tuple[float, float] | None:
    if key in slur and slur[key] is not None:
        pt = slur[key]
        return float(pt[0]), float(pt[1])
    if x_key in slur and y_key in slur:
        return float(slur[x_key]), float(slur[y_key])
    return None


def _slur_priority_sort_key(slur: Mapping) -> tuple[int, float]:
    """Deterministic ordering for same-notehead collisions (U-14): stamp long slurs first, ties/short last."""
    kind = str(slur.get("kind", "slur")).lower()
    is_tie = 1 if kind == "tie" else 0
    start = _extract_xy(slur, "start", "x1", "y1") or _extract_xy(slur, "start_xy", "x1", "y1")
    end = _extract_xy(slur, "end", "x2", "y2") or _extract_xy(slur, "end_xy", "x2", "y2")
    if start is not None and end is not None:
        span = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    else:
        span = 1e6
    # Longer phrasing slurs first (overwritten by shorter local arcs & ties on exact pixel collision)
    return (is_tie, -span)


def build_geom_targets(
    h: int,
    w: int,
    slurs: Sequence[Mapping],
    stem_up_mask: np.ndarray | None = None,
    stem_down_mask: np.ndarray | None = None,
    sigma: float = 3.0,
    interline: float = TARGET_INTERLINE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Head 2 geometry targets [8, H, W] float32 and offset_valid_mask [2, H, W] float32 (U-12/U-14).

    Channels (matching GEOM_CHANNELS):
      0: slur_start    — integer-centered Gaussian heatmap (peak == 1.0) of slur/tie start endpoints
      1: slur_end      — integer-centered Gaussian heatmap (peak == 1.0) of slur/tie end endpoints
      2: slur_start_dx — dx = (target_start_x - start_x) / TARGET_INTERLINE
      3: slur_start_dy — dy = (target_start_y - start_y) / TARGET_INTERLINE
      4: slur_end_dx   — dx = (target_end_x - end_x) / TARGET_INTERLINE
      5: slur_end_dy   — dy = (target_end_y - end_y) / TARGET_INTERLINE
      6: stem_up       — upward-stem binary membership
      7: stem_down     — downward-stem binary membership

    ``offset_valid_mask`` has shape ``[2, H, W]``: channel 0 masks ``start`` offsets (2:4),
    channel 1 masks ``end`` offsets (4:6), cleanly separating adjacent start+end junctions
    and masking spanning/unpaired endpoints where ``start_valid`` / ``end_valid`` is False.
    """
    geom = np.zeros((NUM_GEOM_CHANNELS, h, w), dtype=np.float32)
    offset_valid_mask = np.zeros((2, h, w), dtype=np.float32)

    norm_scale = float(interline) if float(interline) > 0.0 else float(TARGET_INTERLINE)
    off_radius = max(1, round(sigma * 0.75))

    def _stamp_offset(
        slot: int,
        px: float,
        py: float,
        tx: float,
        ty: float,
    ) -> None:
        if not (0.0 <= px < w and 0.0 <= py < h):
            return
        ix = int(np.clip(round(px), 0, w - 1))
        iy = int(np.clip(round(py), 0, h - 1))
        dx = np.float32((tx - px) / norm_scale)
        dy = np.float32((ty - py) / norm_scale)
        x0 = max(0, ix - off_radius)
        x1 = min(w, ix + off_radius + 1)
        y0 = max(0, iy - off_radius)
        y1 = min(h, iy + off_radius + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (xx - ix) ** 2 + (yy - iy) ** 2 <= off_radius ** 2
        ch_dx = 2 if slot == 0 else 4
        ch_dy = 3 if slot == 0 else 5
        geom[ch_dx, y0:y1, x0:x1][disk] = dx
        geom[ch_dy, y0:y1, x0:x1][disk] = dy
        offset_valid_mask[slot, y0:y1, x0:x1][disk] = np.float32(1.0)

    ordered_slurs = sorted(slurs, key=_slur_priority_sort_key)
    for slur in ordered_slurs:
        start = _extract_xy(slur, "start", "x1", "y1") or _extract_xy(slur, "start_xy", "x1", "y1")
        end = _extract_xy(slur, "end", "x2", "y2") or _extract_xy(slur, "end_xy", "x2", "y2")
        if start is None and end is None:
            continue

        start_valid = bool(slur.get("start_valid", True))
        end_valid = bool(slur.get("end_valid", True))

        start_target = (
            _extract_xy(slur, "start_note", "start_note_x", "start_note_y")
            or _extract_xy(slur, "target_start_xy", "start_note_x", "start_note_y")
            or _extract_xy(slur, "start_target", "start_target_x", "start_target_y")
            or (end if start_valid else None)
        )
        end_target = (
            _extract_xy(slur, "end_note", "end_note_x", "end_note_y")
            or _extract_xy(slur, "target_end_xy", "end_note_x", "end_note_y")
            or _extract_xy(slur, "end_target", "end_target_x", "end_target_y")
            or (start if end_valid else None)
        )

        if start is not None:
            sx, sy = start
            if 0.0 <= sx < w and 0.0 <= sy < h:
                _draw_gaussian_2d(geom[0], sx, sy, sigma)
                if start_valid and start_target is not None:
                    _stamp_offset(0, sx, sy, start_target[0], start_target[1])

        if end is not None:
            ex, ey = end
            if 0.0 <= ex < w and 0.0 <= ey < h:
                _draw_gaussian_2d(geom[1], ex, ey, sigma)
                if end_valid and end_target is not None:
                    _stamp_offset(1, ex, ey, end_target[0], end_target[1])

    if stem_up_mask is not None:
        su = np.asarray(stem_up_mask)
        if su.shape != (h, w):
            raise ValueError(f"stem_up_mask shape {su.shape} != {(h, w)}")
        geom[6] = (su != 0).astype(np.float32)

    if stem_down_mask is not None:
        sd = np.asarray(stem_down_mask)
        if sd.shape != (h, w):
            raise ValueError(f"stem_down_mask shape {sd.shape} != {(h, w)}")
        geom[7] = (sd != 0).astype(np.float32)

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
