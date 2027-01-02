"""Pure NumPy/SciPy/PIL realistic scan & photo augmentations for OMR multi-label masks.

Guarantees STRICT nearest-neighbor resampling for uint32 bitmasks via direct integer
coordinate indexing (never casts bitmasks through float interpolation, preventing any
bit corruption across all 32 channels).
"""

from __future__ import annotations

import copy
import io
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from dieza_unet_v7.constants import V7_CLASSES

_BG_BIT = np.uint32(1)
_STAFF_BIT = np.uint32(1 << V7_CLASSES.index("Staff"))
_DOT_BIT = np.uint32(1 << V7_CLASSES.index("Dot"))
_ARTIC_BIT = np.uint32(1 << V7_CLASSES.index("Accent"))  # staccato dots live in this class


def _transform_points_affine(
    pts: np.ndarray,
    angle_rad: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Forward rotate 2D points [N, 2] around (cx, cy) by +angle_rad (CCW in image coords)."""
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = cx + cos_a * dx - sin_a * dy
    out[:, 1] = cy + sin_a * dx + cos_a * dy
    return out


def _solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve 3x3 projective homography H such that dst ~ H @ src (4 point pairs)."""
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros((8,), dtype=np.float64)
    for i in range(4):
        x, y = src[i, 0], src[i, 1]
        u, v = dst[i, 0], dst[i, 1]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i + 1] = v
    h = np.linalg.solve(A, b)
    return np.array(
        [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]],
        dtype=np.float64,
    )


def _apply_homography(H: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    denom = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    nx = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / denom
    ny = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / denom
    return nx, ny


def _warp_image_bilinear(image: np.ndarray, src_y: np.ndarray, src_x: np.ndarray, cval: float = 255.0) -> np.ndarray:
    coords = np.stack([src_y, src_x], axis=0)
    warped = ndimage.map_coordinates(
        image.astype(np.float32),
        coords,
        order=1,
        mode="constant",
        cval=float(cval),
    )
    return np.clip(warped, 0.0, 255.0).astype(np.float32)


def _warp_mask_nearest_exact(mask: np.ndarray, src_y: np.ndarray, src_x: np.ndarray, fill: int = 0) -> np.ndarray:
    """Bit-exact nearest-neighbor warp via direct integer lookup (zero float cast of mask values)."""
    h, w = mask.shape
    iy = np.rint(src_y).astype(np.intp)
    ix = np.rint(src_x).astype(np.intp)
    valid = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    out = np.full((h, w), fill, dtype=mask.dtype)
    out[valid] = mask[iy[valid], ix[valid]]
    return out


class ScanAugmentor:
    """Realistic choral score scan/photo augmentor in pure NumPy/SciPy/PIL.

    Applies synchronized geometric warps (bilinear on grayscale image, exact integer
    nearest-neighbor on uint32 bitmask, consistent forward transform on text_boxes and
    slur endpoints) followed by scan/photo photometric degradations.
    """

    def __init__(
        self,
        max_rotate_deg: float = 2.5,
        p_rotate: float = 0.7,
        p_wave: float = 0.5,
        wave_amp_range: tuple[float, float] = (0.5, 2.2),
        p_perspective: float = 0.4,
        perspective_scale: float = 0.018,
        p_morph: float = 0.5,
        p_blur: float = 0.4,
        blur_sigma_range: tuple[float, float] = (0.3, 1.1),
        p_jpeg: float = 0.5,
        jpeg_quality_range: tuple[int, int] = (38, 85),
        p_vignette: float = 0.6,
        p_bleed: float = 0.4,
        p_lowres: float = 0.35,
        lowres_scale_range: tuple[float, float] = (0.4, 0.8),
        p_dot_size: float = 1.0,
        dot_scale_range: tuple[float, float] = (0.6, 1.2),
        staccato_scale_range: tuple[float, float] = (0.7, 1.3),
        p_staff_thick: float = 0.4,
        staff_extra_px: tuple[int, int] = (1, 2),
        seed: int | None = None,
    ) -> None:
        self.max_rotate_deg = float(max_rotate_deg)
        self.p_rotate = float(p_rotate)
        self.p_wave = float(p_wave)
        self.wave_amp_range = wave_amp_range
        self.p_perspective = float(p_perspective)
        self.perspective_scale = float(perspective_scale)
        self.p_morph = float(p_morph)
        self.p_blur = float(p_blur)
        self.blur_sigma_range = blur_sigma_range
        self.p_jpeg = float(p_jpeg)
        self.jpeg_quality_range = jpeg_quality_range
        self.p_vignette = float(p_vignette)
        self.p_bleed = float(p_bleed)
        self.p_lowres = float(p_lowres)
        self.lowres_scale_range = lowres_scale_range
        self.p_dot_size = float(p_dot_size)
        self.dot_scale_range = dot_scale_range
        self.staccato_scale_range = staccato_scale_range
        self.p_staff_thick = float(p_staff_thick)
        self.staff_extra_px = staff_extra_px
        self._rng = np.random.default_rng(seed)

    def _vary_engraving(
        self, img: np.ndarray, mask_u32: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Redraw augmentation dots at another diameter and thicken staff lines, labels included (U-34).

        Rendered pages always have 8 px dots, 7 px staccato dots and hairline staves, printed scores do not.
        Staccato dots get their own scale, so size never tells the two apart: only the position does.
        One scale per dot kind and one line thickness are used for the whole tile, as in a real edition.
        """
        do_dots = rng.random() < self.p_dot_size
        do_staff = rng.random() < self.p_staff_thick
        dot_scale = float(rng.uniform(*self.dot_scale_range))
        staccato_scale = float(rng.uniform(*self.staccato_scale_range))
        extra = int(rng.integers(self.staff_extra_px[0], self.staff_extra_px[1] + 1))
        if not (do_dots or do_staff):
            return img, mask_u32
        out, mask = img.copy(), mask_u32.copy()
        h, w = out.shape
        bg = _BG_BIT if np.any(mask & _BG_BIT) else np.uint32(0)

        for bit, scale in ((_DOT_BIT, dot_scale), (_ARTIC_BIT, staccato_scale)) if do_dots else ():
            labels, _ = ndimage.label((mask & bit) != 0)
            for i, (sy, sx) in enumerate(ndimage.find_objects(labels), start=1):
                dh, dw = sy.stop - sy.start, sx.stop - sx.start
                # Dots cut by the tile edge or merged with a neighbour are not single discs: leave them alone
                if sy.start < 3 or sx.start < 3 or sy.stop > h - 3 or sx.stop > w - 3 or abs(dh - dw) > 2:
                    continue
                win = (slice(sy.start - 3, sy.stop + 3), slice(sx.start - 3, sx.stop + 3))
                comp = labels[win] == i
                # Accents, tenuto and fermata marks share the class with staccato dots but are not discs
                if bit == _ARTIC_BIT and (max(dh, dw) > 12 or not 0.68 <= comp.sum() / (dh * dw) <= 0.95):
                    continue
                old = mask[win]
                others = (old & ~(_BG_BIT | bit)) != 0
                free = ~others & ~((labels[win] != 0) & ~comp)
                ink = float(out[win][comp].min())
                yy, xx = np.mgrid[win[0], win[1]].astype(np.float32)
                dist = np.hypot(yy - (sy.start + sy.stop - 1) / 2, xx - (sx.start + sx.stop - 1) / 2)
                halo = ndimage.binary_dilation(comp, iterations=1) & free
                # Labels also cover the anti-aliased rim, so the printed radius is taken from the ink itself
                radius = float(np.sqrt((255.0 - out[win][halo]).sum() / max(255.0 - ink, 1.0) / np.pi)) * scale
                out[win][halo] = 255.0
                cover = np.clip(radius - dist + 0.5, 0.0, 1.0)
                drawn = 255.0 - cover * (255.0 - ink)
                out[win][free] = np.minimum(out[win], drawn)[free]
                old[comp] &= ~bit
                old[comp & (old == 0)] = bg
                disc = (cover > 0.05) & free
                old[disc] = (old[disc] & ~_BG_BIT) | bit

        if do_staff:
            staff = (mask & _STAFF_BIT) != 0
            if staff.any():
                # Darkness of the line itself, so that faint staves stay faint
                ink = float(np.percentile(out[staff], 25))
                thick = staff.copy()
                for k in range(1, extra + 1):
                    # 1 px below, then 1 px above
                    shift = (k + 1) // 2
                    if k % 2:
                        thick[shift:] |= staff[:-shift]
                    else:
                        thick[:-shift] |= staff[shift:]
                added = thick & ((mask & ~_BG_BIT) == 0)
                out[added] = np.minimum(out[added], ink)
                mask[added] = _STAFF_BIT
        return out, mask

    def _apply_geometric(
        self,
        img: np.ndarray,
        mask_u32: np.ndarray | None,
        aux_masks: Sequence[np.ndarray | None],
        text_boxes: np.ndarray,
        slurs: list[dict],
        rng: np.random.Generator,
        confidence: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray, np.ndarray | None, list[np.ndarray | None], np.ndarray, list[int], list[dict], np.ndarray | None
    ]:
        h, w = img.shape
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

        do_rot = rng.random() < self.p_rotate and self.max_rotate_deg > 0.0
        do_persp = rng.random() < self.p_perspective and self.perspective_scale > 0.0
        do_wave = rng.random() < self.p_wave and self.wave_amp_range[1] > 0.0

        if not (do_rot or do_persp or do_wave):
            kept_idx = list(range(len(text_boxes)))
            return img, mask_u32, list(aux_masks), text_boxes.copy(), kept_idx, copy.deepcopy(slurs), confidence

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        src_x = xx.copy()
        src_y = yy.copy()

        # Compose inverse mapping (output -> input) and corresponding forward point mapping
        # Order of forward operations: rotation -> perspective -> wave
        # Therefore inverse mapping order: inv_wave -> inv_perspective -> inv_rotation

        wave_params = None
        if do_wave:
            amp_x = float(rng.uniform(*self.wave_amp_range))
            amp_y = float(rng.uniform(*self.wave_amp_range))
            freq_x = float(rng.uniform(0.5, 1.8)) * 2.0 * np.pi / max(h, 1)
            freq_y = float(rng.uniform(0.5, 1.8)) * 2.0 * np.pi / max(w, 1)
            phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
            phase_y = float(rng.uniform(0.0, 2.0 * np.pi))
            wave_params = (amp_x, amp_y, freq_x, freq_y, phase_x, phase_y)
            # Inverse wave: output (x, y) reads from (x - dx, y - dy)
            dx_w = amp_x * np.sin(freq_x * src_y + phase_x)
            dy_w = amp_y * np.sin(freq_y * src_x + phase_y)
            src_x = src_x - dx_w
            src_y = src_y - dy_w

        H_fwd = None
        if do_persp:
            corners = np.array(
                [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
                dtype=np.float64,
            )
            jitter = rng.uniform(-self.perspective_scale, self.perspective_scale, size=(4, 2))
            dst_corners = corners.copy()
            dst_corners[:, 0] += jitter[:, 0] * w
            dst_corners[:, 1] += jitter[:, 1] * h
            H_fwd = _solve_homography(corners, dst_corners)
            H_inv = np.linalg.inv(H_fwd)
            src_x, src_y = _apply_homography(H_inv, src_x, src_y)

        angle_rad = 0.0
        if do_rot:
            angle_deg = float(rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
            angle_rad = np.deg2rad(angle_deg)
            # Inverse rotation by -angle_rad
            cos_a = np.cos(-angle_rad)
            sin_a = np.sin(-angle_rad)
            rx = src_x - cx
            ry = src_y - cy
            src_x = cx + cos_a * rx - sin_a * ry
            src_y = cy + sin_a * rx + cos_a * ry

        # Warp image (bilinear) and masks (strict integer nearest-neighbor)
        warped_img = _warp_image_bilinear(img, src_y, src_x, cval=255.0)
        if mask_u32 is not None:
            uses_bg_bit = bool(np.any((mask_u32 & np.uint32(1)) != 0))
            warped_mask = _warp_mask_nearest_exact(mask_u32, src_y, src_x, fill=0)
            if uses_bg_bit:
                # Restore BG bit (bit 0) on warped white margins with no active FG bits (U-04)
                warped_mask[(warped_mask & np.uint32(0xFFFFFFFE)) == 0] |= np.uint32(1)
        else:
            warped_mask = None
        warped_aux = [
            _warp_mask_nearest_exact(m, src_y, src_x, fill=0) if m is not None else None
            for m in aux_masks
        ]
        warped_conf = (
            _warp_mask_nearest_exact(confidence, src_y, src_x, fill=1) if confidence is not None else None
        )

        def _map_forward_points(pts: np.ndarray) -> np.ndarray:
            p = pts.astype(np.float64, copy=True)
            if do_rot:
                p = _transform_points_affine(p, angle_rad, cx, cy)
            if H_fwd is not None:
                nx, ny = _apply_homography(H_fwd, p[:, 0], p[:, 1])
                p[:, 0] = nx
                p[:, 1] = ny
            if wave_params is not None:
                amp_x, amp_y, freq_x, freq_y, phase_x, phase_y = wave_params
                p[:, 0] = p[:, 0] + amp_x * np.sin(freq_x * p[:, 1] + phase_x)
                p[:, 1] = p[:, 1] + amp_y * np.sin(freq_y * p[:, 0] + phase_y)
            return p

        # Forward-transform text_boxes (via 4 corners -> clipped AABB)
        new_boxes: list[list[float]] = []
        kept_indices: list[int] = []
        for idx in range(len(text_boxes)):
            x1, y1, x2, y2 = [float(v) for v in text_boxes[idx]]
            corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
            mapped = _map_forward_points(corners)
            nx1 = float(np.clip(np.min(mapped[:, 0]), 0.0, w))
            ny1 = float(np.clip(np.min(mapped[:, 1]), 0.0, h))
            nx2 = float(np.clip(np.max(mapped[:, 0]), 0.0, w))
            ny2 = float(np.clip(np.max(mapped[:, 1]), 0.0, h))
            if (nx2 - nx1) >= 2.0 and (ny2 - ny1) >= 2.0:
                new_boxes.append([nx1, ny1, nx2, ny2])
                kept_indices.append(idx)

        boxes_arr = (
            np.asarray(new_boxes, dtype=np.float32)
            if new_boxes
            else np.zeros((0, 4), dtype=np.float32)
        )

        # Forward-transform slur endpoints & note targets (including *_xy aliases)
        new_slurs: list[dict] = []
        for slur in slurs:
            sc = copy.deepcopy(slur)
            for key in (
                "start",
                "end",
                "start_note",
                "end_note",
                "start_target",
                "end_target",
                "start_xy",
                "end_xy",
                "target_start_xy",
                "target_end_xy",
            ):
                if key in sc and sc[key] is not None:
                    pt = np.array([[float(sc[key][0]), float(sc[key][1])]], dtype=np.float64)
                    mp = _map_forward_points(pt)[0]
                    sc[key] = [float(mp[0]), float(mp[1])]
            new_slurs.append(sc)

        return warped_img, warped_mask, warped_aux, boxes_arr, kept_indices, new_slurs, warped_conf

    def _apply_photometric(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = img.astype(np.float32, copy=True)
        h, w = out.shape

        # 1. Morphological ink thicken (grey_erosion) or thin (grey_dilation)
        if rng.random() < self.p_morph:
            alpha = float(rng.uniform(0.35, 0.90))
            if rng.random() < 0.5:
                # Thicken dark ink on white paper
                morphed = ndimage.grey_erosion(out, size=(2, 2))
            else:
                # Thin dark ink on white paper
                morphed = ndimage.grey_dilation(out, size=(2, 2))
            out = (1.0 - alpha) * out + alpha * morphed

        # 2. Faint reverse-side bleed-through
        if rng.random() < self.p_bleed:
            bleed_src = np.fliplr(out)
            shift_y = int(rng.integers(-8, 9))
            shift_x = int(rng.integers(-8, 9))
            bleed_src = ndimage.shift(bleed_src, shift=(shift_y, shift_x), order=1, mode="constant", cval=255.0)
            bleed_src = ndimage.gaussian_filter(bleed_src, sigma=float(rng.uniform(0.8, 1.8)))
            opacity = float(rng.uniform(0.03, 0.11))
            ink_strength = np.clip(255.0 - bleed_src, 0.0, 255.0)
            out = np.clip(out - opacity * ink_strength, 0.0, 255.0)

        # 3. Gaussian blur
        if rng.random() < self.p_blur:
            sigma = float(rng.uniform(*self.blur_sigma_range))
            out = ndimage.gaussian_filter(out, sigma=sigma)

        # 3b. Low-resolution scan enlarged to the working interline (dots and thin lines lose sharp edges)
        if rng.random() < self.p_lowres:
            scale = float(rng.uniform(*self.lowres_scale_range))
            small = (max(1, round(w * scale)), max(1, round(h * scale)))
            pil_f = Image.fromarray(out, mode="F").resize(small, Image.Resampling.BOX)
            out = np.clip(np.asarray(pil_f.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32), 0.0, 255.0)

        # 4. Uneven illumination vignette / paper shading
        if rng.random() < self.p_vignette:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx = float(rng.uniform(0.25, 0.75)) * w
            cy = float(rng.uniform(0.25, 0.75)) * h
            dist2 = ((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2
            strength = float(rng.uniform(0.08, 0.28))
            grad_x = float(rng.uniform(-0.08, 0.08)) * (xx / max(w, 1) - 0.5)
            grad_y = float(rng.uniform(-0.08, 0.08)) * (yy / max(h, 1) - 0.5)
            illum = np.clip(1.0 - strength * dist2 + grad_x + grad_y, 0.65, 1.08)
            out = np.clip(out * illum, 0.0, 255.0)

        # 5. JPEG compression artifacts via PIL
        if rng.random() < self.p_jpeg:
            quality = int(rng.integers(self.jpeg_quality_range[0], self.jpeg_quality_range[1] + 1))
            pil_img = Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="L")
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            out = np.asarray(Image.open(buf).convert("L"), dtype=np.float32)

        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def __call__(
        self,
        image: np.ndarray,
        mask_u32: np.ndarray | None = None,
        text_boxes: Sequence[Sequence[float]] | np.ndarray | None = None,
        slurs: Sequence[Mapping] | None = None,
        stem_up_mask: np.ndarray | None = None,
        stem_down_mask: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        confidence: np.ndarray | None = None,
    ) -> dict:
        """Apply synchronized geometric + scan degradations.

        Returns a dict with keys:
            image (uint8 [H, W]), mask_u32 (uint32 [H, W] or None),
            text_boxes (float32 [K, 4]), kept_box_indices (list[int]),
            slurs (list[dict]), stem_up_mask, stem_down_mask,
            confidence (float32 [H, W] or None; synthetic white margins count as confident 1.0).
        """
        gen = rng if rng is not None else self._rng

        img_arr = np.asarray(image)
        if img_arr.ndim != 2:
            raise ValueError(f"Expected 2D grayscale image [H, W], got shape {img_arr.shape}")

        mask_arr = None
        if mask_u32 is not None:
            mask_arr = np.asarray(mask_u32, dtype=np.uint32)
            if mask_arr.shape != img_arr.shape:
                raise ValueError(f"mask_u32 shape {mask_arr.shape} != image shape {img_arr.shape}")

        if text_boxes is None or len(text_boxes) == 0:
            boxes_arr = np.zeros((0, 4), dtype=np.float32)
        else:
            boxes_arr = np.asarray(text_boxes, dtype=np.float32).reshape(-1, 4)

        slur_list = [dict(s) for s in slurs] if slurs else []

        src_img = img_arr.astype(np.float32)
        if mask_arr is not None:
            src_img, mask_arr = self._vary_engraving(src_img, mask_arr, gen)

        w_img, w_mask, w_aux, w_boxes, kept_idx, w_slurs, w_conf = self._apply_geometric(
            img=src_img,
            mask_u32=mask_arr,
            aux_masks=[stem_up_mask, stem_down_mask],
            confidence=None if confidence is None else np.asarray(confidence, dtype=np.float32),
            text_boxes=boxes_arr,
            slurs=slur_list,
            rng=gen,
        )

        final_img = self._apply_photometric(w_img, gen)
        return {
            "image": final_img,
            "mask_u32": w_mask,
            "text_boxes": w_boxes,
            "kept_box_indices": kept_idx,
            "slurs": w_slurs,
            "stem_up_mask": w_aux[0],
            "stem_down_mask": w_aux[1],
            "confidence": w_conf,
        }


_PROB_KEYS = frozenset(
    {
        "p_rotate",
        "p_wave",
        "p_perspective",
        "p_morph",
        "p_blur",
        "p_jpeg",
        "p_vignette",
        "p_bleed",
        "p_lowres",
        "p_dot_size",
        "p_staff_thick",
    }
)
_NON_NEG_FLOAT_KEYS = frozenset({"max_rotate_deg", "perspective_scale"})
_FLOAT_RANGE_BOUNDS: dict[str, tuple[float, float | None, bool]] = {
    "wave_amp_range": (0.0, None, False),
    "blur_sigma_range": (0.0, None, True),
    "lowres_scale_range": (0.0, 1.0, True),
    "dot_scale_range": (0.0, None, True),
    "staccato_scale_range": (0.0, None, True),
}
_INT_RANGE_BOUNDS: dict[str, tuple[int, int | None]] = {
    "jpeg_quality_range": (1, 100),
    "staff_extra_px": (0, None),
}
_ALLOWED_AUGMENT_KEYS = (
    _PROB_KEYS | _NON_NEG_FLOAT_KEYS | frozenset(_FLOAT_RANGE_BOUNDS) | frozenset(_INT_RANGE_BOUNDS)
)


def _validate_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"data.augment.{name} must be a finite number, got {value!r}")  # noqa: TRY004
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"data.augment.{name} must be a finite number, got {value!r}")
    return out


def _validate_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"data.augment.{name} must be an integer, got {value!r}")  # noqa: TRY004
    return value


def _validate_pair(name: str, value: Any) -> tuple[Any, Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"data.augment.{name} must be a 2-element list/tuple, got {value!r}")
    return value[0], value[1]


def build_scan_augmentor(data_cfg: Mapping[str, Any] | None = None) -> ScanAugmentor:
    """Build a ScanAugmentor from a YAML `data` section (`data.augment`).

    When `data_cfg`, `data_cfg["augment"]` is omitted, `None`, or empty, returns
    `ScanAugmentor()` with its default parameters. `seed` is disallowed here
    because `train.seed` owns dataset and augmentation RNG in `ChoralOmrDataset`.
    """
    if data_cfg is None:
        return ScanAugmentor()
    if not isinstance(data_cfg, Mapping):
        raise ValueError(f"Expected 'data' config to be a mapping, got {type(data_cfg).__name__}")  # noqa: TRY004

    raw = data_cfg.get("augment")
    if raw is None:
        return ScanAugmentor()
    if not isinstance(raw, Mapping):
        raise ValueError(f"data.augment must be a mapping, got {type(raw).__name__}")  # noqa: TRY004

    if "seed" in raw:
        raise ValueError("data.augment does not accept 'seed'; configure train.seed instead")
    unknown = sorted((k for k in raw if k not in _ALLOWED_AUGMENT_KEYS), key=str)
    if unknown:
        raise ValueError(f"Unknown data.augment parameter(s): {unknown}")

    kwargs: dict[str, Any] = {}
    for key, val in raw.items():
        if key in _PROB_KEYS:
            f = _validate_float(key, val)
            if not 0.0 <= f <= 1.0:
                raise ValueError(f"data.augment.{key} must be in [0.0, 1.0], got {val!r}")
            kwargs[key] = f
        elif key in _NON_NEG_FLOAT_KEYS:
            f = _validate_float(key, val)
            if f < 0.0:
                raise ValueError(f"data.augment.{key} must be >= 0.0, got {val!r}")
            kwargs[key] = f
        elif key in _FLOAT_RANGE_BOUNDS:
            raw_lo, raw_hi = _validate_pair(key, val)
            lo = _validate_float(key, raw_lo)
            hi = _validate_float(key, raw_hi)
            min_val, max_val, strict_min = _FLOAT_RANGE_BOUNDS[key]
            too_low = lo <= min_val if strict_min else lo < min_val
            if too_low or (max_val is not None and hi > max_val) or lo > hi:
                op = "<" if strict_min else "<="
                upper = f" <= {max_val}" if max_val is not None else ""
                raise ValueError(
                    f"data.augment.{key} must satisfy {min_val} {op} lo <= hi{upper}, got {val!r}"
                )
            kwargs[key] = (lo, hi)
        else:
            raw_lo, raw_hi = _validate_pair(key, val)
            lo = _validate_int(key, raw_lo)
            hi = _validate_int(key, raw_hi)
            min_val, max_val = _INT_RANGE_BOUNDS[key]
            if lo < min_val or (max_val is not None and hi > max_val) or lo > hi:
                upper = f" <= {max_val}" if max_val is not None else ""
                raise ValueError(
                    f"data.augment.{key} must satisfy {min_val} <= lo <= hi{upper}, got {val!r}"
                )
            kwargs[key] = (lo, hi)

    return ScanAugmentor(**kwargs)
