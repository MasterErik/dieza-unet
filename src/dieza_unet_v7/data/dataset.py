"""WebDataset .tar shard I/O, rare-class-centered ChoralOmrDataset, and CTC-ready collate function."""

from __future__ import annotations

import io
import json
import pathlib
import tarfile
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from dieza_unet_v7.constants import (
    CHAR_TO_ID,
    CTC_BLANK,
    ID_TO_CHAR,
    RARE_CROP_CLASSES,
    TARGET_INTERLINE,
    TEXT_UNK,
    V7_CLASSES,
)
from dieza_unet_v7.data.augmentations import ScanAugmentor
from dieza_unet_v7.data.masks import (
    build_geom_targets,
    compress_u32_mask,
    compute_overlap_weights,
    decode_multilabel_u32,
    decompress_u32_mask,
    project_u32_to_v6_u8,
)

# Precomputed uint32 bitmask covering RARE_CROP_CLASSES (includes Text so ordinary syllables are sampled, U-05)
RARE_CLASS_BITMASK: np.uint32 = np.uint32(
    sum(1 << V7_CLASSES.index(name) for name in RARE_CROP_CLASSES)
)


def encode_text_ctc(text: str) -> list[int]:
    """Encode a choral text string into CHORAL_ALPHABET token IDs (0 is CTC blank)."""
    unk_id = CHAR_TO_ID[TEXT_UNK]
    return [CHAR_TO_ID.get(ch, unk_id) for ch in text]


def decode_text_ctc(token_ids: Sequence[int]) -> str:
    """Greedy CTC collapse: merge consecutive repeats and strip CTC blank (id 0).

    Maps TEXT_UNK to single-character U+FFFD (never 5-char '<unk>', U-17).
    """
    blank_id = CHAR_TO_ID[CTC_BLANK]
    unk_id = CHAR_TO_ID[TEXT_UNK]
    out: list[str] = []
    prev = -1
    for tid in token_ids:
        t = int(tid)
        if t != prev and t != blank_id:
            if t == unk_id:
                out.append("\ufffd")
            else:
                ch = ID_TO_CHAR.get(t, "\ufffd")
                if ch != CTC_BLANK:
                    out.append(ch)
        prev = t
    return "".join(out)


def _add_tar_bytes(tf: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


def write_webdataset_shard(
    tar_path: str | pathlib.Path,
    samples: Iterable[Mapping],
) -> pathlib.Path:
    """Write samples to a WebDataset-compatible .tar shard.

    For each sample with key ``{key}``, writes:
      - ``{key}.gray.png``      (8-bit grayscale image)
      - ``{key}.mask.u32.zlib`` (zlib-compressed uint32 bitmask)
      - ``{key}.meta.json``     (height, width, interline, text_boxes, text_strings, slurs, ...)
      - optional ``{key}.stem_dir.png`` (bit 0 = stem_up, bit 1 = stem_down) if stem masks are provided
    """
    dst = pathlib.Path(tar_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(dst, "w") as tf:
        for idx, sample in enumerate(samples):
            key = str(sample.get("key") or f"{idx:06d}")

            img = np.asarray(sample["image"], dtype=np.uint8)
            if img.ndim != 2:
                raise ValueError(f"Sample {key}: image must be 2D [H, W], got {img.shape}")
            h, w = img.shape

            mask_u32 = np.asarray(sample["mask_u32"], dtype=np.uint32)
            if mask_u32.shape != (h, w):
                raise ValueError(f"Sample {key}: mask_u32 shape {mask_u32.shape} != {(h, w)}")

            # Encode grayscale PNG
            png_buf = io.BytesIO()
            Image.fromarray(img, mode="L").save(png_buf, format="PNG")
            _add_tar_bytes(tf, f"{key}.gray.png", png_buf.getvalue())

            # Encode zlib uint32 mask
            _add_tar_bytes(tf, f"{key}.mask.u32.zlib", compress_u32_mask(mask_u32))

            # Optional stem direction map
            su = sample.get("stem_up_mask")
            sd = sample.get("stem_down_mask")
            if su is not None or sd is not None:
                stem_dir = np.zeros((h, w), dtype=np.uint8)
                if su is not None:
                    stem_dir[np.asarray(su) != 0] |= np.uint8(1)
                if sd is not None:
                    stem_dir[np.asarray(sd) != 0] |= np.uint8(2)
                sbuf = io.BytesIO()
                Image.fromarray(stem_dir, mode="L").save(sbuf, format="PNG")
                _add_tar_bytes(tf, f"{key}.stem_dir.png", sbuf.getvalue())

            # Optional Phase 4 confidence mask (valid_mask.png: 255 = confident, 0 = uncertain/masked)
            vm = sample.get("valid_mask")
            if vm is None:
                vm = sample.get("confidence_weight")
            if vm is not None:
                vm_arr = np.asarray(vm)
                if vm_arr.dtype != np.uint8:
                    vm_u8 = np.clip(np.rint(vm_arr.astype(np.float32) * 255.0), 0.0, 255.0).astype(np.uint8)
                else:
                    vm_u8 = vm_arr
                vbuf = io.BytesIO()
                Image.fromarray(vm_u8, mode="L").save(vbuf, format="PNG")
                _add_tar_bytes(tf, f"{key}.valid_mask.png", vbuf.getvalue())

            # Assemble metadata JSON
            meta = dict(sample.get("meta") or {})
            meta["height"] = int(h)
            meta["width"] = int(w)
            meta.setdefault("interline", float(sample.get("interline", TARGET_INTERLINE)))
            if "text_boxes" in sample:
                meta["text_boxes"] = [
                    [float(v) for v in box] for box in sample["text_boxes"]
                ]
            else:
                meta.setdefault("text_boxes", [])
            if "text_strings" in sample:
                meta["text_strings"] = [str(s) for s in sample["text_strings"]]
            else:
                meta.setdefault("text_strings", [])
            if "slurs" in sample:
                meta["slurs"] = list(sample["slurs"])
            else:
                meta.setdefault("slurs", [])

            meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
            _add_tar_bytes(tf, f"{key}.meta.json", meta_bytes)

    return dst


def _split_wds_member_name(name: str) -> tuple[str, str]:
    """Split '000001.mask.u32.zlib' -> ('000001', 'mask.u32.zlib')."""
    base = name.rsplit("/", 1)[-1]
    for suffix in (".gray.png", ".mask.u32.zlib", ".meta.json", ".stem_dir.png", ".valid_mask.png"):
        if base.endswith(suffix):
            return base[: -len(suffix)], suffix[1:]
    if "." in base:
        k, ext = base.split(".", 1)
        return k, ext
    return base, ""


def read_webdataset_shard(tar_path: str | pathlib.Path) -> list[dict]:
    """Read all samples from a WebDataset .tar shard into a list of dicts."""
    src = pathlib.Path(tar_path)
    grouped: dict[str, dict[str, bytes]] = {}
    key_order: list[str] = []

    with tarfile.open(src, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            key, ext = _split_wds_member_name(member.name)
            if key not in grouped:
                grouped[key] = {}
                key_order.append(key)
            fh = tf.extractfile(member)
            if fh is not None:
                grouped[key][ext] = fh.read()

    samples: list[dict] = []
    for key in key_order:
        parts = grouped[key]
        if "gray.png" not in parts or "mask.u32.zlib" not in parts or "meta.json" not in parts:
            continue

        img = np.asarray(Image.open(io.BytesIO(parts["gray.png"])).convert("L"), dtype=np.uint8)
        meta = json.loads(parts["meta.json"].decode("utf-8"))
        h = int(meta.get("height", img.shape[0]))
        w = int(meta.get("width", img.shape[1]))
        mask_u32 = decompress_u32_mask(parts["mask.u32.zlib"], shape=(h, w))

        stem_up_mask = None
        stem_down_mask = None
        if "stem_dir.png" in parts:
            stem_dir = np.asarray(Image.open(io.BytesIO(parts["stem_dir.png"])).convert("L"), dtype=np.uint8)
            stem_up_mask = ((stem_dir & np.uint8(1)) != 0).astype(np.uint8)
            stem_down_mask = ((stem_dir & np.uint8(2)) != 0).astype(np.uint8)

        valid_mask = None
        if "valid_mask.png" in parts:
            valid_mask = (
                np.asarray(Image.open(io.BytesIO(parts["valid_mask.png"])).convert("L"), dtype=np.float32)
                / 255.0
            )

        samples.append(
            {
                "key": key,
                "image": img,
                "mask_u32": mask_u32,
                "meta": meta,
                "stem_up_mask": stem_up_mask,
                "stem_down_mask": stem_down_mask,
                "valid_mask": valid_mask,
            }
        )

    return samples


class ChoralOmrDataset(Dataset):
    """Multi-task PyTorch Dataset over WebDataset .tar shards for dieza-unet-v7+.

    Features:
      - O(1) indexed tar member reading (safe for multi-worker DataLoaders and huge shards).
      - Rare-class-centered cropping (default 65% centered on RARE_TRACKED_CLASSES pixels).
      - Clean padding of smaller pages to ``tile_size``.
      - Text box tile projection with ``+0.45 * interline`` top padding for 'ё'/'й'/diacritics.
      - Optional synchronized ScanAugmentor (strict nearest-neighbor uint32 masks).
    """

    def __init__(
        self,
        tar_paths: str | pathlib.Path | Sequence[str | pathlib.Path],
        tile_size: int = 768,
        rare_crop_prob: float = 0.65,
        multilabel: bool = True,
        augment: bool = True,
        seed: int = 42,
        overlap_weight: float = 3.0,
        text_top_pad_il: float = 0.45,
        geom_sigma: float = 3.0,
        augmentor: ScanAugmentor | None = None,
        crops_per_page: int = 1,
        page_cache_size: int | None = None,
    ) -> None:
        super().__init__()
        if isinstance(tar_paths, (str, pathlib.Path)):
            paths = [pathlib.Path(tar_paths)]
        else:
            paths = [pathlib.Path(p) for p in tar_paths]

        self.tar_paths = paths
        self.tile_size = int(tile_size)
        self.rare_crop_prob = float(rare_crop_prob)
        self.multilabel = bool(multilabel)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.overlap_weight = float(overlap_weight)
        self.text_top_pad_il = float(text_top_pad_il)
        self.geom_sigma = float(geom_sigma)
        self.augmentor = augmentor if augmentor is not None else ScanAugmentor()
        self.crops_per_page = max(1, int(crops_per_page))
        # With one crop per page a shuffled loader never revisits a page soon enough to hit the cache,
        # so by default pages are only cached when several crops are drawn from each of them.
        if page_cache_size is None:
            page_cache_size = 4 if self.crops_per_page > 1 else 0
        self.page_cache_size = max(0, int(page_cache_size))
        self._page_cache: OrderedDict[int, dict] = OrderedDict()

        # Index member byte offsets across all tar shards for O(1) random access
        self._index: list[tuple[pathlib.Path, str, dict[str, tuple[int, int]]]] = []
        for tp in self.tar_paths:
            grouped: dict[str, dict[str, tuple[int, int]]] = {}
            order: list[str] = []
            with tarfile.open(tp, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    key, ext = _split_wds_member_name(member.name)
                    if key not in grouped:
                        grouped[key] = {}
                        order.append(key)
                    grouped[key][ext] = (int(member.offset_data), int(member.size))
            for key in order:
                entries = grouped[key]
                if "gray.png" in entries and "mask.u32.zlib" in entries and "meta.json" in entries:
                    self._index.append((tp, key, entries))

        self._call_counter = 0

    def __len__(self) -> int:
        return len(self._index) * self.crops_per_page

    def __getstate__(self) -> dict:
        """Never ship cached pages to DataLoader workers; each worker process fills its own cache."""
        state = self.__dict__.copy()
        state["_page_cache"] = OrderedDict()
        return state

    def _load_raw_sample(self, page_idx: int) -> dict:
        if self.page_cache_size > 0 and page_idx in self._page_cache:
            self._page_cache.move_to_end(page_idx)
            return self._page_cache[page_idx]

        tar_path, key, entries = self._index[page_idx]
        with open(tar_path, "rb") as fh:
            def _read(ext: str) -> bytes:
                offset, size = entries[ext]
                fh.seek(offset)
                return fh.read(size)

            img_bytes = _read("gray.png")
            mask_bytes = _read("mask.u32.zlib")
            meta_bytes = _read("meta.json")
            stem_bytes = _read("stem_dir.png") if "stem_dir.png" in entries else None
            valid_bytes = _read("valid_mask.png") if "valid_mask.png" in entries else None

        img = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("L"), dtype=np.uint8)
        meta = json.loads(meta_bytes.decode("utf-8"))
        h = int(meta.get("height", img.shape[0]))
        w = int(meta.get("width", img.shape[1]))
        mask_u32 = decompress_u32_mask(mask_bytes, shape=(h, w))

        stem_up_mask = None
        stem_down_mask = None
        if stem_bytes is not None:
            stem_dir = np.asarray(Image.open(io.BytesIO(stem_bytes)).convert("L"), dtype=np.uint8)
            stem_up_mask = ((stem_dir & np.uint8(1)) != 0).astype(np.uint8)
            stem_down_mask = ((stem_dir & np.uint8(2)) != 0).astype(np.uint8)

        valid_mask = None
        if valid_bytes is not None:
            valid_mask = (
                np.asarray(Image.open(io.BytesIO(valid_bytes)).convert("L"), dtype=np.float32) / 255.0
            )

        loaded = {
            "key": key,
            "image": img,
            "mask_u32": mask_u32,
            "meta": meta,
            "stem_up_mask": stem_up_mask,
            "stem_down_mask": stem_down_mask,
            "valid_mask": valid_mask,
        }
        if self.page_cache_size > 0:
            self._page_cache[page_idx] = loaded
            while len(self._page_cache) > self.page_cache_size:
                self._page_cache.popitem(last=False)
        return loaded

    def _choose_crop_origin(
        self,
        mask_u32: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        h, w = mask_u32.shape
        ts = self.tile_size
        max_y = max(0, h - ts)
        max_x = max(0, w - ts)
        if max_y == 0 and max_x == 0:
            return 0, 0

        if rng.random() < self.rare_crop_prob:
            ys, xs = np.nonzero((mask_u32 & RARE_CLASS_BITMASK) != 0)
            if len(ys) > 0:
                pick = int(rng.integers(0, len(ys)))
                cy, cx = int(ys[pick]), int(xs[pick])
                jitter = max(1, ts // 6)
                cy += int(rng.integers(-jitter, jitter + 1))
                cx += int(rng.integers(-jitter, jitter + 1))
                y0 = int(np.clip(cy - ts // 2, 0, max_y))
                x0 = int(np.clip(cx - ts // 2, 0, max_x))
                return y0, x0

        y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        return y0, x0

    def _grid_crop_origin(self, mask_u32: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
        """One of 3x3 fixed positions over the printed part of the page.

        A page-centre crop never sees the left margin, i.e. clefs, key and time signatures.
        """
        h, w = mask_u32.shape
        ts = self.tile_size
        rows = np.flatnonzero(np.any(mask_u32 > 1, axis=1))
        top, bottom = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, h)
        max_y, max_x = max(0, h - ts), max(0, w - ts)
        y_lo = min(max(0, top - ts // 16), max_y)
        y_hi = max(y_lo, min(max_y, bottom + ts // 16 - ts))
        row, col = (int(v) for v in rng.integers(0, 3, size=2))
        return y_lo + (y_hi - y_lo) * row // 2, max_x * col // 2

    def _crop_and_pad(
        self,
        img: np.ndarray,
        mask_u32: np.ndarray,
        stem_up: np.ndarray | None,
        stem_down: np.ndarray | None,
        y0: int,
        x0: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        ts = self.tile_size
        h, w = img.shape
        y1 = min(h, y0 + ts)
        x1 = min(w, x0 + ts)
        ch, cw = y1 - y0, x1 - x0

        tile_img = np.full((ts, ts), 255, dtype=np.uint8)
        tile_img[:ch, :cw] = img[y0:y1, x0:x1]

        bg_fill = np.uint32(1) if bool(np.any((mask_u32 & np.uint32(1)) != 0)) else np.uint32(0)
        tile_mask = np.full((ts, ts), bg_fill, dtype=np.uint32)
        tile_mask[:ch, :cw] = mask_u32[y0:y1, x0:x1]

        tile_su = None
        if stem_up is not None:
            tile_su = np.zeros((ts, ts), dtype=np.uint8)
            tile_su[:ch, :cw] = stem_up[y0:y1, x0:x1]

        tile_sd = None
        if stem_down is not None:
            tile_sd = np.zeros((ts, ts), dtype=np.uint8)
            tile_sd[:ch, :cw] = stem_down[y0:y1, x0:x1]

        return tile_img, tile_mask, tile_su, tile_sd

    def _transform_text_boxes(
        self,
        boxes_raw: Sequence[Sequence[float]],
        strings_raw: Sequence[str],
        y0: int,
        x0: int,
        interline: float,
    ) -> tuple[np.ndarray, list[str]]:
        ts = float(self.tile_size)
        top_pad = self.text_top_pad_il * float(interline)
        kept_boxes: list[list[float]] = []
        kept_strings: list[str] = []

        for box, text in zip(boxes_raw, strings_raw):
            s = str(text)
            if not s:
                continue
            bx1, by1, bx2, by2 = [float(v) for v in box]
            # Apply top buffer for Cyrillic 'ё'/'й' and superscript diacritics
            by1_pad = by1 - top_pad
            orig_w = max(bx2 - bx1, 1e-6)
            orig_h = max(by2 - by1_pad, 1e-6)
            orig_area = orig_w * orig_h

            tx1 = float(np.clip(bx1 - x0, 0.0, ts))
            ty1 = float(np.clip(by1_pad - y0, 0.0, ts))
            tx2 = float(np.clip(bx2 - x0, 0.0, ts))
            ty2 = float(np.clip(by2 - y0, 0.0, ts))

            cw = tx2 - tx1
            ch = ty2 - ty1
            if cw >= 4.0 and ch >= 4.0 and (cw * ch) / orig_area >= 0.40:
                kept_boxes.append([tx1, ty1, tx2, ty2])
                kept_strings.append(s)

        if not kept_boxes:
            return np.zeros((0, 4), dtype=np.float32), []
        return np.asarray(kept_boxes, dtype=np.float32), kept_strings

    def _transform_slurs(
        self,
        slurs_raw: Sequence[Mapping],
        y0: int,
        x0: int,
    ) -> list[dict]:
        ts = float(self.tile_size)
        out: list[dict] = []
        coord_keys = (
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
        )
        for s in slurs_raw:
            shifted: dict = {}
            for k, v in s.items():
                if k in coord_keys and v is not None:
                    shifted[k] = [float(v[0]) - x0, float(v[1]) - y0]
                else:
                    shifted[k] = v

            in_bounds = False
            for ep_key in ("start", "end", "start_xy", "end_xy"):
                if ep_key in shifted and shifted[ep_key] is not None:
                    px, py = shifted[ep_key]
                    if 0.0 <= px < ts and 0.0 <= py < ts:
                        in_bounds = True
            if in_bounds:
                out.append(shifted)
        return out

    def __getitem__(self, idx: int) -> dict:
        page_idx = idx // self.crops_per_page
        crop_slot = idx % self.crops_per_page
        sample = self._load_raw_sample(page_idx)

        if self.augment:
            self._call_counter += 1
            rng = np.random.default_rng(self.seed + idx * 100_003 + self._call_counter * 1_009)
        else:
            # Strictly deterministic validation cropping across epochs (no _call_counter drift, U-05)
            rng = np.random.default_rng(self.seed + page_idx * 100_003 + crop_slot * 7_919)

        img = sample["image"]
        mask_u32 = sample["mask_u32"]
        meta = sample["meta"]
        su = sample["stem_up_mask"]
        sd = sample["stem_down_mask"]
        valid_mask = sample.get("valid_mask")

        if self.augment or self.rare_crop_prob > 0.0:
            y0, x0 = self._choose_crop_origin(mask_u32, rng)
        else:
            # Deterministic validation crop (rare_crop_prob == 0.0)
            if self.crops_per_page == 1:
                y0, x0 = self._grid_crop_origin(mask_u32, rng)
            else:
                y0, x0 = self._choose_crop_origin(mask_u32, rng)

        tile_img, tile_mask, tile_su, tile_sd = self._crop_and_pad(img, mask_u32, su, sd, y0, x0)
        tile_conf = None
        if valid_mask is not None:
            ts = self.tile_size
            h_v, w_v = valid_mask.shape
            y1_v, x1_v = min(h_v, y0 + ts), min(w_v, x0 + ts)
            tile_conf = np.ones((ts, ts), dtype=np.float32)
            tile_conf[: y1_v - y0, : x1_v - x0] = valid_mask[y0:y1_v, x0:x1_v]

        interline = float(meta.get("interline", TARGET_INTERLINE))
        boxes, strings = self._transform_text_boxes(
            meta.get("text_boxes", []),
            meta.get("text_strings", []),
            y0=y0,
            x0=x0,
            interline=interline,
        )
        slurs = self._transform_slurs(meta.get("slurs", []), y0=y0, x0=x0)

        if self.augment:
            aug = self.augmentor(
                image=tile_img,
                mask_u32=tile_mask,
                text_boxes=boxes,
                slurs=slurs,
                stem_up_mask=tile_su,
                stem_down_mask=tile_sd,
                rng=rng,
                confidence=tile_conf,
            )
            tile_img = aug["image"]
            tile_mask = aug["mask_u32"]
            boxes = aug["text_boxes"]
            strings = [strings[i] for i in aug["kept_box_indices"]]
            slurs = aug["slurs"]
            tile_su = aug["stem_up_mask"]
            tile_sd = aug["stem_down_mask"]
            tile_conf = aug["confidence"]

        image_t = torch.from_numpy(tile_img.astype(np.float32) / 255.0).unsqueeze(0)

        if self.multilabel:
            mask_np = decode_multilabel_u32(tile_mask, num_classes=len(V7_CLASSES))
            mask_t = torch.from_numpy(mask_np)  # float32 [32, H, W]
        else:
            mask_np = project_u32_to_v6_u8(tile_mask).astype(np.int64)
            mask_t = torch.from_numpy(mask_np)  # int64 [H, W]

        overlap_w = compute_overlap_weights(tile_mask, overlap_weight=self.overlap_weight)
        geom_np, geom_mask_np = build_geom_targets(
            self.tile_size,
            self.tile_size,
            slurs=slurs,
            stem_up_mask=tile_su,
            stem_down_mask=tile_sd,
            sigma=self.geom_sigma,
        )

        item = {
            "image": image_t,
            "mask": mask_t,
            "overlap_weight": torch.from_numpy(overlap_w),
            "geom": torch.from_numpy(geom_np),
            "geom_mask": torch.from_numpy(geom_mask_np),
            "has_geom_gt": bool(meta.get("has_geom_gt", True)),
            "text_boxes": torch.from_numpy(boxes.astype(np.float32)).reshape(-1, 4),
            "text_strings": strings,
            "stratum": str(meta.get("stratum") or "unknown"),
        }
        if tile_conf is not None:
            item["confidence_weight"] = torch.from_numpy(tile_conf)
        return item


class PageGroupedSampler(Sampler[int]):
    """Shuffle pages, but keep all crops of a page next to each other so the page cache is hit."""

    def __init__(self, dataset: ChoralOmrDataset, generator: torch.Generator | None = None) -> None:
        self.crops_per_page = int(dataset.crops_per_page)
        self.num_pages = len(dataset) // self.crops_per_page
        self.generator = generator

    def __len__(self) -> int:
        return self.num_pages * self.crops_per_page

    def __iter__(self) -> Iterator[int]:
        for page in torch.randperm(self.num_pages, generator=self.generator).tolist():
            for slot in range(self.crops_per_page):
                yield page * self.crops_per_page + slot


def choral_collate_fn(batch: Sequence[Mapping]) -> dict:
    """Collate batch of ChoralOmrDataset items for Multi-Task training & RoIAlign TextHead."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    masks = torch.stack([item["mask"] for item in batch], dim=0)
    overlap_weights = torch.stack([item["overlap_weight"] for item in batch], dim=0)
    geoms = torch.stack([item["geom"] for item in batch], dim=0)
    geom_masks = torch.stack([item["geom_mask"] for item in batch], dim=0)
    has_geom_gt = torch.tensor([bool(item.get("has_geom_gt", True)) for item in batch], dtype=torch.bool)

    has_any_conf = any(item.get("confidence_weight") is not None for item in batch)
    confidence_weights = (
        torch.stack(
            [
                item["confidence_weight"]
                if item.get("confidence_weight") is not None
                else torch.ones_like(item["overlap_weight"])
                for item in batch
            ],
            dim=0,
        )
        if has_any_conf
        else None
    )

    batched_boxes: list[torch.Tensor] = []
    flat_strings: list[str] = []
    flat_targets: list[int] = []
    target_lengths: list[int] = []

    for batch_idx, item in enumerate(batch):
        boxes = item["text_boxes"]
        strings = item["text_strings"]
        if boxes.numel() == 0 or not strings:
            continue
        for b_row, text in zip(boxes, strings):
            encoded = encode_text_ctc(text)
            if not encoded:
                continue
            row5 = torch.tensor(
                [float(batch_idx), float(b_row[0]), float(b_row[1]), float(b_row[2]), float(b_row[3])],
                dtype=torch.float32,
            )
            batched_boxes.append(row5)
            flat_strings.append(text)
            flat_targets.extend(encoded)
            target_lengths.append(len(encoded))

    if batched_boxes:
        boxes_t = torch.stack(batched_boxes, dim=0)
        targets_t = torch.tensor(flat_targets, dtype=torch.long)
        lengths_t = torch.tensor(target_lengths, dtype=torch.long)
    else:
        boxes_t = torch.zeros((0, 5), dtype=torch.float32)
        targets_t = torch.zeros((0,), dtype=torch.long)
        lengths_t = torch.zeros((0,), dtype=torch.long)

    collated: dict = {
        "image": images,
        "mask": masks,
        "overlap_weight": overlap_weights,
        "geom": geoms,
        "geom_mask": geom_masks,
        "has_geom_gt": has_geom_gt,
        "text_boxes": boxes_t,
        "text_strings": flat_strings,
        "texts": flat_strings,
        "text_targets": targets_t,
        "text_target_lengths": lengths_t,
        "strata": [str(item.get("stratum") or "unknown") for item in batch],
    }
    if confidence_weights is not None:
        collated["confidence_weight"] = confidence_weights
    return collated
