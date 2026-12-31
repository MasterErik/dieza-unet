"""PDMX metadata filtering, stratified sampling, and leak-free train/val/test splitting.

Implements the dataset curation protocol from docs/DIEZA_UNET_V7_PLAN.md:
1. Hard quality & license filters:
   - subset:no_license_conflict == True
   - subset:all_valid == True (or real PDMX.csv column subset:valid_mxl_pdf == True)
   - non-null mxl path (when 'mxl' column is present)
   - Priority tiering: subset:rated_deduplicated == True first, with optional backfill
     from subset:deduplicated == True when a stratum's quota exceeds rated_deduplicated
2. Stratified sampling (equal shares, the model must handle any kind of score):
   - 25% choral / vocal scores (has_lyrics == True)
   - 25% polyphonic keyboard / organ scores
   - 25% complex time-signature / multi-voice / high-complexity scores
   - 25% other (single-line melodies, lead sheets, other instruments)
3. Leak-free train/val/test split grouped by BOTH song/arrangement ID AND normalized
   composer_name (via connected components), with an explicit holdout blocklist for
   reference scores so benchmark compositions never enter train or val.
"""

from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from collections.abc import Iterable

import numpy as np
import pandas as pd

# Required PDMX boolean quality/license gates
HARD_FILTER_COLUMNS: tuple[str, ...] = (
    "subset:no_license_conflict",
    "subset:all_valid",
    "subset:rated_deduplicated",
)

# Column aliases allowing seamless support for both synthetic schemas and real PDMX.csv
_FILTER_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "subset:all_valid": ("subset:valid_mxl_pdf",),
}

# Reference composers and titles that MUST NEVER enter train/val (forced to test holdout)
HOLDOUT_BLOCKLIST_PATTERNS: tuple[str, ...] = (
    # Sergei Taneyev — "Сосна"
    "taneyev",
    "taneiev",
    "taneieff",
    "танеев",
    "сосна",
    "sosna",
    # Pavel Chesnokov — "Ныне отпущаеши"
    "chesnokov",
    "tchesnokov",
    "tchesnokoff",
    "tschesnokov",
    "tschesnokoff",
    "tsjesnokov",
    "tjesnokov",
    "чесноков",
    "ныне отпущаеши",
    "nyne otpushchaeshi",
    # Anton Viskov — "Херувимская песнь"
    "viskov",
    "висков",
    "херувимская",
    "kheruvimskaya",
    # Alexander Arkhangelsky
    "arkhangelsky",
    "arkhangelskii",
    "archangelsky",
    "архангельский",
    # Urmas Sisask
    "sisask",
    "сисаск",
    # "You Raise Me Up"
    "you raise me up",
)

# 26 closed OpenScore Lieder MuseScore IDs from ddkolja/dieza-omr/testsets/closed.json (U-24)
OPENSCORE_LIEDER_HOLDOUT_IDS: tuple[str, ...] = (
    "4945676",
    "4981984",
    "4982465",
    "4999332",
    "5001684",
    "5001810",
    "5079512",
    "5103323",
    "5660581",
    "5667967",
    "5669853",
    "5799023",
    "5946872",
    "5979580",
    "6009759",
    "6258870",
    "6258930",
    "6264562",
    "6592539",
    "6592662",
    "6613436",
    "6614760",
    "6620454",
    "6634152",
    "6669339",
    "6772888",
)

DEFAULT_HOLDOUT_JSON_PATH: pathlib.Path = (
    pathlib.Path(__file__).resolve().parents[3] / "configs" / "holdout_closed.json"
)


def load_holdout_spec(
    json_path: str | pathlib.Path | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Load holdout IDs and text patterns from a standalone JSON file.

    Supports both:
      - dict schema: ``{"openscore_lieder_musescore_ids" | "ids": [...], "patterns": [...]}``
      - list-of-dicts schema (``closed.json``): ``[{"id": "4945676", ...}, ...]``
    """
    path = pathlib.Path(json_path) if json_path is not None else DEFAULT_HOLDOUT_JSON_PATH
    if not path.exists():
        return OPENSCORE_LIEDER_HOLDOUT_IDS, ()

    payload = json.loads(path.read_text(encoding="utf-8"))
    ids: list[str] = list(OPENSCORE_LIEDER_HOLDOUT_IDS)
    patterns: list[str] = []

    if isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, dict):
                raw_id = str(entry.get("id", "")).strip()
                if raw_id:
                    if raw_id.isdigit():
                        ids.append(raw_id)
                    else:
                        patterns.append(raw_id)
            elif isinstance(entry, (str, int)):
                s = str(entry).strip()
                if s.isdigit():
                    ids.append(s)
                elif s:
                    patterns.append(s)
    elif isinstance(payload, dict):
        for key in ("openscore_lieder_musescore_ids", "ids", "musescore_ids"):
            vals = payload.get(key)
            if isinstance(vals, list):
                for v in vals:
                    s = str(v).strip()
                    if s:
                        ids.append(s)
        vals = payload.get("patterns")
        if isinstance(vals, list):
            for v in vals:
                s = str(v).strip()
                if s:
                    patterns.append(s)

    return tuple(dict.fromkeys(ids)), tuple(dict.fromkeys(patterns))

# Default stratification shares for stratified_sample_pdmx / curate_pdmx
DEFAULT_STRATA_RATIOS: dict[str, float] = {
    "choral": 0.25,
    "keyboard": 0.25,
    "complex": 0.25,
    "other": 0.25,
}

_KEYBOARD_KEYWORDS: tuple[str, ...] = (
    "piano",
    "organ",
    "harpsichord",
    "keyboard",
    "clavichord",
    "celesta",
    "accordion",
    "klavier",
    "orgel",
    "fortepiano",
    "cembalo",
)

_COMPLEX_TIME_RE = re.compile(
    r"(?:^|[^0-9])(?:5/4|5/8|6/4|6/8|7/4|7/8|9/8|12/8|3/2|2/2|3/8|11/8|15/8)(?:$|[^0-9])"
)

_GENERIC_COMPOSERS: frozenset[str] = frozenset(
    {
        "",
        "unknown",
        "anonymous",
        "anon",
        "traditional",
        "trad",
        "tradicional",
        "traditionnel",
        "folk",
        "various",
        "composer",
        "arranger",
        "misc tunes",
        "n a",
        "na",
        "none",
        "nan",
        "null",
        "public domain",
    }
)

# General MIDI program numbers (0-indexed) for keyboard/organ instruments in real PDMX `tracks`
_GM_PIANO_PROGRAMS: frozenset[int] = frozenset(range(8))
_GM_ORGAN_HARPSICHORD_PROGRAMS: frozenset[int] = frozenset({6, 7, 16, 17, 18, 19, 20, 21, 22, 23})


_MISSING_ID_SENTINELS: frozenset[str] = frozenset(
    {"", "<na>", "<nat>", "nan", "none", "null"}
)
_INT_STR_RE = re.compile(r"[+-]?\d+")
_INT_FLOAT_STR_RE = re.compile(r"([+-]?\d+)\.0+")


def _is_missing_value(value: object) -> bool:
    """Return True for scalar missing values (None, NaN, pd.NA, pd.NaT)."""
    if value is None:
        return True
    if isinstance(value, (pd.Series, pd.DataFrame, np.ndarray, list, tuple, set, dict)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_song_id(value: object) -> str:
    """Canonicalize a song/arrangement ID for grouping; returns '' for missing/sentinel values.

    Normalizes integer-like floats and strings (e.g. ``12345.0``, ``"12345.00"``)
    to canonical integer strings (``"12345"``) so equivalent IDs link across columns.
    """
    if _is_missing_value(value) or isinstance(value, (bool, np.bool_)):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        if float(value).is_integer():
            return str(int(value))
        return str(value).strip()
    text = str(value).strip()
    if text.lower() in _MISSING_ID_SENTINELS:
        return ""
    m = _INT_FLOAT_STR_RE.fullmatch(text)
    if m is not None:
        return str(int(m.group(1)))
    if _INT_STR_RE.fullmatch(text):
        return str(int(text))
    return text


def _to_bool_series(series: pd.Series) -> pd.Series:
    """Coerce boolean / numeric / string column to strict boolean Series."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float) != 0.0
    lowered = series.fillna("").astype(str).str.strip().str.lower()
    return lowered.isin({"true", "1", "1.0", "yes", "y", "t"})


def normalize_text_key(value: object) -> str:
    """Normalize composer or title string for leak-free grouping and blocklist matching."""
    if _is_missing_value(value):
        return ""
    text = str(value).strip().lower()
    text = text.replace("ё", "е")
    # Decompose Latin diacritics while preserving Cyrillic letters (e.g. й -> и + combining)
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^\w\s]+", " ", stripped, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_composer_name(value: object) -> str:
    """Normalize composer name; returns empty string for generic/unknown placeholders."""
    norm = normalize_text_key(value)
    if norm in _GENERIC_COMPOSERS:
        return ""
    # PDMX artist_name uses catch-all buckets ("Misc Traditional", "Misc Cartoons", ...) that
    # cover hundreds of unrelated authors and must never link rows together.
    if "misc" in norm.split():
        return ""
    # Canonicalize "Last, First" -> sorted token form? Wait: keep order-insensitive token set
    # for multi-token names so "Sergei Taneyev" and "Taneyev, Sergei" group together.
    tokens = [tok for tok in norm.split() if len(tok) > 1]
    if not tokens:
        return norm
    return " ".join(sorted(tokens))


def _matches_holdout_id(raw_text: str, holdout_ids: Iterable[str]) -> bool:
    """Return True if any numeric/token holdout ID appears with non-digit boundaries in ``raw_text``."""
    if not raw_text:
        return False
    for hid in holdout_ids:
        sid = str(hid).strip()
        if not sid:
            continue
        if sid.isdigit():
            if re.search(rf"(?<!\d){re.escape(sid)}(?!\d)", raw_text):
                return True
        else:
            if normalize_text_key(sid) in normalize_text_key(raw_text):
                return True
    return False


def is_blocklisted_row(
    composer: object = None,
    title: object = None,
    path: object = None,
    extra_patterns: Iterable[str] = (),
    song_id: object = None,
    holdout_ids: Iterable[str] | None = OPENSCORE_LIEDER_HOLDOUT_IDS,
) -> bool:
    """Return True if any metadata field matches the reference holdout blocklist or closed holdout IDs."""
    raw_id_haystack = " ".join(
        str(v)
        for v in (song_id, path, title, composer)
        if not _is_missing_value(v) and str(v).strip().lower() not in _MISSING_ID_SENTINELS
    )
    if holdout_ids is not None and _matches_holdout_id(raw_id_haystack, holdout_ids):
        return True

    haystack = " ".join(
        normalize_text_key(v)
        for v in (composer, title, path, song_id)
        if not _is_missing_value(v)
    )
    if not haystack:
        return False
    patterns = tuple(HOLDOUT_BLOCKLIST_PATTERNS) + tuple(extra_patterns)
    for pat in patterns:
        norm_pat = normalize_text_key(pat)
        if norm_pat and norm_pat in haystack:
            return True
    return False


def _resolve_filter_column(df: pd.DataFrame, col: str) -> str | None:
    if col in df.columns:
        return col
    for alias in _FILTER_COLUMN_ALIASES.get(col, ()):
        if alias in df.columns:
            return alias
    return None


def filter_pdmx_dataframe(
    df: pd.DataFrame,
    required_columns: Iterable[str] = HARD_FILTER_COLUMNS,
    *,
    allow_dedup_backfill: bool = False,
    require_mxl: bool = True,
) -> pd.DataFrame:
    """Apply hard PDMX quality and license filters.

    Seamlessly supports both synthetic schemas (``subset:all_valid``) and real
    ``PDMX.csv`` (``subset:valid_mxl_pdf``). When ``allow_dedup_backfill=True`` and
    ``subset:deduplicated`` is present alongside ``subset:rated_deduplicated``,
    keeps both tiers and tags each row with ``quality_tier``
    (``'rated_deduplicated'`` vs ``'deduplicated'``) so stratified sampling can
    prioritize rated scores first and backfill any shortfall from deduplicated.

    Raises KeyError if any required filter column (and its schema alias) is missing.
    """
    req_list = list(required_columns)
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for col in req_list:
        actual = _resolve_filter_column(df, col)
        if actual is None:
            missing.append(col)
        else:
            resolved[col] = actual
    if missing:
        raise KeyError(f"PDMX DataFrame missing required filter columns: {missing}")

    use_backfill = (
        allow_dedup_backfill
        and "subset:rated_deduplicated" in resolved
        and "subset:deduplicated" in df.columns
    )

    mask = pd.Series(True, index=df.index, dtype=bool)
    for col in req_list:
        actual = resolved[col]
        if use_backfill and col == "subset:rated_deduplicated":
            rated_mask = _to_bool_series(df[actual])
            dedup_mask = _to_bool_series(df["subset:deduplicated"])
            mask &= rated_mask | dedup_mask
        else:
            mask &= _to_bool_series(df[actual])

    if require_mxl and "mxl" in df.columns:
        mxl_ok = df["mxl"].notna() & (df["mxl"].astype(str).str.strip() != "")
        mask &= mxl_ok

    filtered = df.loc[mask].copy()
    if use_backfill:
        rated_col = resolved["subset:rated_deduplicated"]
        is_rated = _to_bool_series(filtered[rated_col])
        filtered["quality_tier"] = np.where(is_rated, "rated_deduplicated", "deduplicated")
    return filtered


def _detect_choral_mask(df: pd.DataFrame) -> pd.Series:
    if "has_lyrics" in df.columns:
        return _to_bool_series(df["has_lyrics"])
    for col in ("is_choral", "vocal"):
        if col in df.columns:
            return _to_bool_series(df[col])
    return pd.Series(False, index=df.index, dtype=bool)


def _is_midi_keyboard_tracks(value: object) -> bool:
    """Detect keyboard/organ ensembles from real PDMX hyphenated GM program strings (e.g. '0-0', '19')."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    parts = [p for p in str(value).strip().split("-") if p.isdigit()]
    if not parts:
        return False
    progs = [int(p) for p in parts]
    # Pure organ / harpsichord / clavinet / accordion scores (even single-track)
    if all(p in _GM_ORGAN_HARPSICHORD_PROGRAMS for p in progs):
        return True
    # Multi-track piano / keyboard scores (excludes single '0' which MuseScore assigns to generic melodies)
    return len(progs) >= 2 and all(p in _GM_PIANO_PROGRAMS for p in progs)


def _detect_keyboard_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=df.index, dtype=bool)
    for col in ("is_keyboard", "has_piano", "is_piano"):
        if col in df.columns:
            mask |= _to_bool_series(df[col])

    pattern = "|".join(_KEYBOARD_KEYWORDS)
    for col in (
        "instruments",
        "instrument_names",
        "instrumentation",
        "groups",
        "genres",
        "tags",
        "title",
        "song_name",
    ):
        if col in df.columns:
            text = df[col].fillna("").astype(str).str.lower()
            mask |= text.str.contains(pattern, regex=True)

    # In real PDMX.csv, 'tracks' holds hyphen-delimited GM MIDI program IDs (alongside integer 'n_tracks')
    if "tracks" in df.columns and "n_tracks" in df.columns:
        mask |= df["tracks"].map(_is_midi_keyboard_tracks).astype(bool)

    return mask


def _detect_complex_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=df.index, dtype=bool)
    for col in ("has_complex_time", "is_complex"):
        if col in df.columns:
            mask |= _to_bool_series(df[col])

    for col in ("time_signatures", "time_signature", "meters"):
        if col in df.columns:
            text = df[col].fillna("").astype(str)
            mask |= text.str.contains(_COMPLEX_TIME_RE)

    for col in ("n_time_signatures", "n_key_signatures", "complexity"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0)
            mask |= vals >= 2

    track_count_cols: tuple[str, ...] = ("n_voices", "n_tracks") if "n_tracks" in df.columns else ("n_voices", "tracks")
    for col in track_count_cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0)
            mask |= vals >= 3

    return mask


def assign_pdmx_strata(df: pd.DataFrame) -> pd.Series:
    """Assign each row to one of: 'choral', 'keyboard', 'complex', or 'other'.

    Priority:
      1. 'choral' if has_lyrics == True
      2. 'keyboard' if polyphonic keyboard/organ
      3. 'complex' if complex time signatures / key changes / multi-voice (>=3)
      4. 'other' otherwise
    """
    choral = _detect_choral_mask(df)
    keyboard = _detect_keyboard_mask(df) & ~choral
    complex_m = _detect_complex_mask(df) & ~choral & ~keyboard

    strata = pd.Series("other", index=df.index, dtype=object)
    strata.loc[complex_m] = "complex"
    strata.loc[keyboard] = "keyboard"
    strata.loc[choral] = "choral"
    return strata


def stratified_sample_pdmx(
    df: pd.DataFrame,
    target_count: int | None = None,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample PDMX scores with equal 25% choral / keyboard / complex / other stratification.

    Adds a 'stratum' column to the returned DataFrame.
    If ``target_count`` is None, selects the maximum balanced total achievable under
    the target ratios (bounded by the tightest non-empty stratum).
    """
    if ratios is None:
        ratios = dict(DEFAULT_STRATA_RATIOS)

    ratio_sum = sum(ratios.values())
    if ratio_sum <= 0:
        raise ValueError("Stratification ratios must sum to a positive number.")
    norm_ratios = {k: v / ratio_sum for k, v in ratios.items()}

    work = df.copy()
    if "stratum" not in work.columns:
        work["stratum"] = assign_pdmx_strata(work)

    rng = np.random.default_rng(seed)
    pools: dict[str, np.ndarray] = {
        name: work.index[work["stratum"] == name].to_numpy()
        for name in norm_ratios
    }

    if target_count is None:
        # Largest balanced total supported by all non-empty strata
        limits = [
            int(len(pools[name]) / frac)
            for name, frac in norm_ratios.items()
            if frac > 0 and len(pools[name]) > 0
        ]
        if not limits:
            return work.iloc[0:0].copy()
        target_count = min(limits)
        if target_count <= 0:
            target_count = sum(len(v) for v in pools.values())

    # Compute exact integer quotas summing to target_count
    names = list(norm_ratios.keys())
    raw_quotas = {name: target_count * norm_ratios[name] for name in names}
    quotas = {name: int(np.floor(raw_quotas[name])) for name in names}
    remainder = target_count - sum(quotas.values())
    if remainder > 0:
        order = sorted(names, key=lambda k: raw_quotas[k] - quotas[k], reverse=True)
        for name in order[:remainder]:
            quotas[name] += 1

    chosen_indices: list = []
    chosen_set: set = set()
    shortfall = 0

    has_tiers = "quality_tier" in work.columns
    is_tier1 = (work["quality_tier"] == "rated_deduplicated") if has_tiers else None

    for name in names:
        pool = pools[name]
        quota = quotas[name]
        if has_tiers and is_tier1 is not None and len(pool) > 0:
            tier1_mask = is_tier1.loc[pool].to_numpy(dtype=bool)
            tier1_pool = pool[tier1_mask]
            tier2_pool = pool[~tier1_mask]

            take1 = min(quota, len(tier1_pool))
            if take1 > 0:
                picked1 = rng.choice(tier1_pool, size=take1, replace=False)
                chosen_indices.extend(picked1.tolist())
                chosen_set.update(picked1.tolist())

            rem = quota - take1
            take2 = min(rem, len(tier2_pool))
            if take2 > 0:
                picked2 = rng.choice(tier2_pool, size=take2, replace=False)
                chosen_indices.extend(picked2.tolist())
                chosen_set.update(picked2.tolist())

            shortfall += quota - (take1 + take2)
        else:
            take = min(quota, len(pool))
            shortfall += quota - take
            if take > 0:
                picked = rng.choice(pool, size=take, replace=False)
                chosen_indices.extend(picked.tolist())
                chosen_set.update(picked.tolist())

    # If any stratum had fewer items than its quota, top up from remaining eligible rows (Tier 1 first)
    if shortfall > 0:
        if has_tiers and is_tier1 is not None:
            cand_groups = [
                [idx for idx in work.index if idx not in chosen_set and bool(is_tier1.at[idx]) and work.at[idx, "stratum"] in norm_ratios],
                [idx for idx in work.index if idx not in chosen_set and not bool(is_tier1.at[idx]) and work.at[idx, "stratum"] in norm_ratios],
                [idx for idx in work.index if idx not in chosen_set and bool(is_tier1.at[idx])],
                [idx for idx in work.index if idx not in chosen_set and not bool(is_tier1.at[idx])],
            ]
            for cands in cand_groups:
                if shortfall <= 0:
                    break
                cands = [idx for idx in cands if idx not in chosen_set]
                if not cands:
                    continue
                extra_take = min(shortfall, len(cands))
                extra = rng.choice(np.asarray(cands), size=extra_take, replace=False)
                chosen_indices.extend(extra.tolist())
                chosen_set.update(extra.tolist())
                shortfall -= extra_take
        else:
            remaining = [idx for idx in work.index if idx not in chosen_set and work.at[idx, "stratum"] in norm_ratios]
            if not remaining:
                remaining = [idx for idx in work.index if idx not in chosen_set]
            if remaining:
                extra_take = min(shortfall, len(remaining))
                extra = rng.choice(np.asarray(remaining), size=extra_take, replace=False)
                chosen_indices.extend(extra.tolist())

    result = work.loc[chosen_indices].copy()
    return result


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def split_train_val_test(
    df: pd.DataFrame,
    val_frac: float = 0.08,
    test_frac: float = 0.07,
    seed: int = 42,
    extra_blocklist: Iterable[str] = (),
    holdout_ids: Iterable[str] | None = None,
    holdout_json: str | pathlib.Path | None = None,
) -> pd.DataFrame:
    """Leak-free train/val/test split grouped by song_id, best_arrangement, best_path, and normalized composer/artist.

    Guarantees:
    - No song_id, best_arrangement, or best_path (including integer-like float/string
      equivalents such as ``12345`` vs ``"12345.0"``) ever appears in more than one split.
    - Missing/sentinel IDs (``pd.NA``, ``None``, ``NaN``, ``""``, ``"<NA>"``, ``"nan"``,
      ``"None"``, ``"null"``) are ignored during grouping so unrelated rows never merge.
    - Any row matching HOLDOUT_BLOCKLIST_PATTERNS or closed OpenScore Lieder holdout IDs, and every
      row sharing a song/arrangement ID with it, is forced into 'test' and strictly excluded from
      'train' and 'val'.
    - No non-generic normalized composer_name or artist_name ever appears in more than one split,
      except next to forced holdout rows: other works linked to them only by composer/artist name
      go to 'train' (never 'val'), so a few closed scores cannot drag thousands of rows into 'test'.
    - A group larger than half of the val/test target goes to 'train' instead of flooding that split
      (unless no smaller group exists).

    Returns a copy of ``df`` with a 'split' column ('train' | 'val' | 'test').
    """
    if not (0.0 <= val_frac < 1.0 and 0.0 <= test_frac < 1.0 and val_frac + test_frac < 1.0):
        raise ValueError(f"Invalid split fractions: val_frac={val_frac}, test_frac={test_frac}")

    out = df.copy()
    n = len(out)
    if n == 0:
        out["split"] = pd.Series(dtype=object)
        return out

    loaded_ids, loaded_patterns = load_holdout_spec(holdout_json)
    merged_holdout_ids = tuple(
        dict.fromkeys((*loaded_ids, *(tuple(holdout_ids) if holdout_ids is not None else ())))
    )
    merged_extra_patterns = tuple(dict.fromkeys((*loaded_patterns, *tuple(extra_blocklist))))

    # Union on song_id, best_arrangement, and best_path when present (falls back to path/mxl/id)
    primary_song_cols = [c for c in ("song_id", "best_arrangement", "best_path") if c in out.columns]
    if not primary_song_cols:
        fallback_song = next((c for c in ("path", "mxl", "id") if c in out.columns), None)
        primary_song_cols = [fallback_song] if fallback_song is not None else []

    composer_group_cols = [
        c for c in ("composer_name", "composer", "metadata:composer", "artist_name") if c in out.columns
    ]
    blocklist_comp_cols = composer_group_cols
    blocklist_title_cols = [c for c in ("title", "song_name", "metadata:title", "name", "subtitle") if c in out.columns]
    blocklist_path_cols = [
        c
        for c in (
            "mxl",
            "mxl_path",
            "musicxml",
            "path",
            "file_path",
            "filename",
            "best_path",
            "best_arrangement",
            "pdf",
            "mid",
            "metadata",
            "url",
            "metadata:url",
            "musescore_url",
        )
        if c in out.columns
    ]
    blocklist_id_cols = [
        c
        for c in ("song_id", "id", "score_id", "musescore_id", "metadata:id", "arrangement_id")
        if c in out.columns
    ]

    uf = _UnionFind(n)
    # Same-work groups only (IDs, no names): decides what a blocklisted row forces into 'test'.
    work_uf = _UnionFind(n)
    # Shared canonical ID namespace across song_id, best_arrangement, and best_path
    # (kept separate from composer_first so IDs never collide with normalized names).
    song_first: dict[str, int] = {}
    composer_first: dict[str, int] = {}
    row_blocklisted = np.zeros(n, dtype=bool)

    for pos in range(n):
        row = out.iloc[pos]

        for scol in primary_song_cols:
            song_key = normalize_song_id(row[scol])
            if song_key:
                if song_key in song_first:
                    uf.union(pos, song_first[song_key])
                    work_uf.union(pos, song_first[song_key])
                else:
                    song_first[song_key] = pos

        for ccol in composer_group_cols:
            comp_key = normalize_composer_name(row[ccol])
            if comp_key:
                if comp_key in composer_first:
                    uf.union(pos, composer_first[comp_key])
                else:
                    composer_first[comp_key] = pos

        comp_joined = " ".join(
            str(row[c])
            for c in blocklist_comp_cols
            if not _is_missing_value(row[c]) and str(row[c]).strip().lower() not in _MISSING_ID_SENTINELS
        )
        title_joined = " ".join(
            str(row[c])
            for c in blocklist_title_cols
            if not _is_missing_value(row[c]) and str(row[c]).strip().lower() not in _MISSING_ID_SENTINELS
        )
        path_joined = " ".join(
            str(row[c])
            for c in blocklist_path_cols
            if not _is_missing_value(row[c]) and str(row[c]).strip().lower() not in _MISSING_ID_SENTINELS
        )
        id_joined = " ".join(
            str(row[c])
            for c in blocklist_id_cols
            if not _is_missing_value(row[c]) and str(row[c]).strip().lower() not in _MISSING_ID_SENTINELS
        )
        if is_blocklisted_row(
            comp_joined,
            title_joined,
            path_joined,
            extra_patterns=merged_extra_patterns,
            song_id=id_joined,
            holdout_ids=merged_holdout_ids,
        ):
            row_blocklisted[pos] = True

    # Collect connected components
    comp_members: dict[int, list[int]] = {}
    comp_is_blocklisted: dict[int, bool] = {}
    for pos in range(n):
        root = uf.find(pos)
        comp_members.setdefault(root, []).append(pos)
        if row_blocklisted[pos]:
            comp_is_blocklisted[root] = True

    splits = np.full(n, "train", dtype=object)

    # 1. Force blocklisted works into 'test'; rows linked to them only by name stay in 'train'
    blocked_works = {work_uf.find(pos) for pos in range(n) if row_blocklisted[pos]}
    test_count = 0
    free_roots: list[int] = []
    for root, members in comp_members.items():
        if comp_is_blocklisted.get(root, False):
            for pos in members:
                if work_uf.find(pos) in blocked_works:
                    splits[pos] = "test"
                    test_count += 1
        else:
            free_roots.append(root)

    # 2. Shuffle remaining independent groups and assign to test, val, train
    rng = np.random.default_rng(seed)
    free_roots_arr = np.asarray(free_roots, dtype=np.int64)
    rng.shuffle(free_roots_arr)

    target_test = round(n * test_frac)
    target_val = round(n * val_frac)
    val_count = 0
    remaining_free = len(free_roots_arr)
    smallest_group = min((len(comp_members[r]) for r in free_roots), default=0)
    max_test_group = max(smallest_group, target_test // 2)
    max_val_group = max(smallest_group, target_val // 2)

    for idx, root in enumerate(free_roots_arr):
        members = comp_members[int(root)]
        groups_left_after = remaining_free - idx - 1

        # Always preserve at least one non-blocklisted group for train when possible
        if test_count < target_test and len(members) <= max_test_group and groups_left_after >= 1:
            for pos in members:
                splits[pos] = "test"
            test_count += len(members)
        elif val_count < target_val and len(members) <= max_val_group and groups_left_after >= 1:
            for pos in members:
                splits[pos] = "val"
            val_count += len(members)
        else:
            for pos in members:
                splits[pos] = "train"

    out["split"] = splits
    return out


def curate_pdmx(
    df: pd.DataFrame,
    target_count: int | None = None,
    val_frac: float = 0.08,
    test_frac: float = 0.07,
    seed: int = 42,
    allow_dedup_backfill: bool = True,
    ratios: dict[str, float] | None = None,
    extra_blocklist: Iterable[str] = (),
    holdout_ids: Iterable[str] | None = None,
    holdout_json: str | pathlib.Path | None = None,
) -> pd.DataFrame:
    """Run full PDMX curation: hard filters -> tiered stratified sampling -> leak-free split."""
    filtered = filter_pdmx_dataframe(
        df,
        allow_dedup_backfill=allow_dedup_backfill and (target_count is not None),
    )
    sampled = stratified_sample_pdmx(filtered, target_count=target_count, ratios=ratios, seed=seed)
    return split_train_val_test(
        sampled,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        extra_blocklist=extra_blocklist,
        holdout_ids=holdout_ids,
        holdout_json=holdout_json,
    )
