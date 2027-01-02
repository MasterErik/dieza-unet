"""Comprehensive unit & integration tests for the dieza-unet-v7+ PDMX & Multi-Label data pipeline."""

from __future__ import annotations

import io
import pathlib
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from lxml import etree
from torch.utils.data import DataLoader

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dieza_unet_v7.constants import (
    CHAR_TO_ID,
    CHORAL_ALPHABET,
    CTC_BLANK,
    RARE_TRACKED_CLASSES,
    TEXT_UNK,
    V6_CLASSES,
    V7_CLASSES,
)
from dieza_unet_v7.data import (
    CHORAL_REMARKS,
    CHURCH_SLAVONIC_WORDS,
    EUROPEAN_LATIN_WORDS,
    GREEK_CHORAL_WORDS,
    RUSSIAN_MODERN_WORDS,
    ChoralOmrDataset,
    ScanAugmentor,
    build_geom_targets,
    build_scan_augmentor,
    choral_collate_fn,
    compress_u32_mask,
    compute_overlap_weights,
    curate_pdmx,
    decode_multilabel_u32,
    decode_text_ctc,
    decompress_u32_mask,
    encode_multilabel_u32,
    encode_text_ctc,
    filter_pdmx_dataframe,
    inject_lyrics_into_musicxml,
    is_blocklisted_row,
    normalize_composer_name,
    project_u32_to_v6_u8,
    read_webdataset_shard,
    split_train_val_test,
    stratified_sample_pdmx,
    validate_choral_text,
    write_webdataset_shard,
)

# ---------------------------------------------------------------------------
# 1. PDMX filtering, stratification & leak-free splitting
# ---------------------------------------------------------------------------


def _make_synthetic_pdmx_df(
    n_choral: int = 120, n_keyboard: int = 60, n_complex: int = 40, n_other: int = 0
) -> pd.DataFrame:
    rows = []
    idx = 0

    for i in range(n_choral):
        rows.append(
            {
                "song_id": f"song_choral_{i // 2}",  # 2 arrangements per song_id
                "composer_name": f"Composer Choral {i // 4}",
                "title": f"Choral Work {i}",
                "mxl": f"choral/{i}.mxl",
                "subset:no_license_conflict": True,
                "subset:all_valid": True,
                "subset:rated_deduplicated": True,
                "has_lyrics": True,
                "instruments": "Soprano, Alto, Tenor, Bass",
                "time_signatures": "4/4",
                "n_voices": 4,
            }
        )
        idx += 1

    for i in range(n_keyboard):
        rows.append(
            {
                "song_id": f"song_kb_{i}",
                "composer_name": f"Composer Keyboard {i // 2}",
                "title": f"Piano Fugue {i}",
                "mxl": f"kb/{i}.mxl",
                "subset:no_license_conflict": "True",
                "subset:all_valid": 1,
                "subset:rated_deduplicated": True,
                "has_lyrics": False,
                "instruments": "Piano, Organ",
                "time_signatures": "4/4",
                "n_voices": 2,
            }
        )
        idx += 1

    for i in range(n_complex):
        rows.append(
            {
                "song_id": f"song_cx_{i}",
                "composer_name": f"Composer Complex {i}",
                "title": f"Polyphonic Piece {i}",
                "mxl": f"cx/{i}.mxl",
                "subset:no_license_conflict": True,
                "subset:all_valid": True,
                "subset:rated_deduplicated": True,
                "has_lyrics": False,
                "instruments": "Strings",
                "time_signatures": "6/8, 3/2",
                "n_voices": 4,
            }
        )
        idx += 1

    for i in range(n_other):
        rows.append(
            {
                "song_id": f"song_other_{i}",
                "composer_name": f"Composer Other {i}",
                "title": f"Melody {i}",
                "mxl": f"other/{i}.mxl",
                "subset:no_license_conflict": True,
                "subset:all_valid": True,
                "subset:rated_deduplicated": True,
                "has_lyrics": False,
                "instruments": "Flute",
                "time_signatures": "4/4",
                "n_voices": 1,
            }
        )
        idx += 1

    # Invalid rows that MUST be dropped by hard filters
    for bad_col in ("subset:no_license_conflict", "subset:all_valid", "subset:rated_deduplicated"):
        bad = {
            "song_id": f"bad_{bad_col}",
            "composer_name": "Bad Composer",
            "title": "Bad Score",
            "mxl": "bad.mxl",
            "subset:no_license_conflict": True,
            "subset:all_valid": True,
            "subset:rated_deduplicated": True,
            "has_lyrics": True,
            "instruments": "Choir",
            "time_signatures": "4/4",
            "n_voices": 4,
        }
        bad[bad_col] = False
        rows.append(bad)

    # Reference holdout blocklist scores (must NEVER enter train or val!)
    blocklist_cases = [
        ("s_tan1", "Sergei Taneyev", "Сосна"),
        ("s_tan2", "Танеев С. И.", "Другое сочинение"),
        ("s_ches1", "Павел Чесноков", "Ныне отпущаеши"),
        ("s_ches2", "Chesnokov, Pavel", "Op. 40"),
        ("s_vis1", "Антон Висков", "Херувимская песнь"),
        ("s_vis2", "Unknown", "Kheruvimskaya"),
        ("s_sos1", "Anonymous", "Sosna"),
    ]
    for sid, comp, title in blocklist_cases:
        rows.append(
            {
                "song_id": sid,
                "composer_name": comp,
                "title": title,
                "mxl": f"ref/{sid}.mxl",
                "subset:no_license_conflict": True,
                "subset:all_valid": True,
                "subset:rated_deduplicated": True,
                "has_lyrics": True,
                "instruments": "Choir",
                "time_signatures": "4/4",
                "n_voices": 4,
            }
        )

    return pd.DataFrame(rows)


def test_pdmx_hard_filters_and_stratification():
    df = _make_synthetic_pdmx_df(n_other=40)
    filtered = filter_pdmx_dataframe(df)
    assert len(filtered) == len(df) - 3
    assert not filtered["song_id"].str.startswith("bad_").any()

    # Default stratification: equal 25% shares for choral / keyboard / complex / other
    sampled = stratified_sample_pdmx(filtered, target_count=100, seed=42)
    assert len(sampled) == 100
    counts = sampled["stratum"].value_counts().to_dict()
    assert counts == {"choral": 25, "keyboard": 25, "complex": 25, "other": 25}

    # Custom ratios are still honoured
    legacy = stratified_sample_pdmx(
        filtered, target_count=100, ratios={"choral": 0.60, "keyboard": 0.25, "complex": 0.15}, seed=42
    )
    legacy_counts = legacy["stratum"].value_counts().to_dict()
    assert legacy_counts == {"choral": 60, "keyboard": 25, "complex": 15}


@pytest.mark.parametrize(
    ("composer", "title"),
    [
        ("Alexander Arkhangelsky", "Pomyshlyayu den strashnyy"),
        ("A. Arkhangelskii", "Concerto"),
        ("Archangelsky, A.", "Vespers"),
        ("Александр Архангельский", "Помышляю день страшный"),
        ("Urmas Sisask", "Benedictio"),
        ("Урмас Сисаск", "Gloria Patri"),
        ("Rolf Løvland", "You Raise Me Up (SATB)"),
    ],
)
def test_pdmx_blocklist_reference_scores(composer, title):
    assert is_blocklisted_row(composer=composer, title=title)

    df = pd.DataFrame(
        [
            {
                "song_id": f"plain_{i}",
                "composer_name": f"Plain Composer {i}",
                "title": f"Plain Work {i}",
                "mxl": f"plain/{i}.mxl",
            }
            for i in range(20)
        ]
        + [{"song_id": "ref", "composer_name": composer, "title": title, "mxl": "ref/ref.mxl"}]
    )
    split_df = split_train_val_test(df, val_frac=0.10, test_frac=0.10, seed=42)
    assert split_df.loc[split_df["song_id"] == "ref", "split"].item() == "test"


def test_pdmx_blocklist_does_not_flag_unrelated_scores():
    assert not is_blocklisted_row(composer="J. S. Bach", title="Jesu, meine Freude")
    assert not is_blocklisted_row(composer="Arkadelt", title="Il bianco e dolce cigno")


def test_pdmx_leak_free_split_and_blocklist():
    df = filter_pdmx_dataframe(_make_synthetic_pdmx_df())
    # Add composer name formatting variants to verify normalized grouping
    extra = pd.DataFrame(
        [
            {
                "song_id": "variant_song_1",
                "composer_name": "Rachmaninoff, Sergei",
                "title": "Vespers 1",
                "mxl": "r1.mxl",
                "subset:no_license_conflict": True,
                "subset:all_valid": True,
                "subset:rated_deduplicated": True,
                "has_lyrics": True,
                "instruments": "Choir",
                "time_signatures": "4/4",
                "n_voices": 4,
            },
            {
                "song_id": "variant_song_2",
                "composer_name": "Sergei Rachmaninoff",
                "title": "Vespers 2",
                "mxl": "r2.mxl",
                "subset:no_license_conflict": True,
                "subset:all_valid": True,
                "subset:rated_deduplicated": True,
                "has_lyrics": True,
                "instruments": "Choir",
                "time_signatures": "4/4",
                "n_voices": 4,
            },
        ]
    )
    df = pd.concat([df, extra], ignore_index=True)

    split_df = split_train_val_test(df, val_frac=0.10, test_frac=0.10, seed=42)
    assert set(split_df["split"].unique()).issubset({"train", "val", "test"})
    assert (split_df["split"] == "train").any()
    assert (split_df["split"] == "val").any()
    assert (split_df["split"] == "test").any()

    # 1. Zero song_id overlap across splits
    for sid, grp in split_df.groupby("song_id"):
        assert grp["split"].nunique() == 1, f"song_id {sid} leaked across splits!"

    # 2. Zero normalized composer_name overlap across splits
    split_df["_norm_comp"] = split_df["composer_name"].map(normalize_composer_name)
    non_empty = split_df[split_df["_norm_comp"] != ""]
    for comp, grp in non_empty.groupby("_norm_comp"):
        assert grp["split"].nunique() == 1, f"composer {comp!r} leaked across splits!"

    # 3. Variant formatting of Rachmaninoff must land in the exact same split
    rach_splits = split_df.loc[split_df["song_id"].isin(["variant_song_1", "variant_song_2"]), "split"]
    assert rach_splits.nunique() == 1

    # 4. ALL holdout blocklist rows must be in 'test' (strictly out of train and val)
    ref_rows = split_df[split_df["song_id"].isin(["s_tan1", "s_tan2", "s_ches1", "s_ches2", "s_vis1", "s_vis2", "s_sos1"])]
    assert len(ref_rows) == 7
    assert (ref_rows["split"] == "test").all(), f"Blocklist leaked: {ref_rows[['song_id', 'split']]}"

    # Full curate_pdmx helper
    curated = curate_pdmx(_make_synthetic_pdmx_df(), target_count=100, seed=7)
    assert len(curated) == 100
    assert "split" in curated.columns and "stratum" in curated.columns


def test_pdmx_openscore_lieder_holdout_and_union_find_keys():
    """Regression coverage for U-24: 26 OpenScore Lieder IDs + song_id/best_arrangement/artist_name union."""
    from dieza_unet_v7.data.pdmx_filter import (
        DEFAULT_HOLDOUT_JSON_PATH,
        OPENSCORE_LIEDER_HOLDOUT_IDS,
        load_holdout_spec,
    )

    assert len(OPENSCORE_LIEDER_HOLDOUT_IDS) == 26
    assert DEFAULT_HOLDOUT_JSON_PATH.exists()
    json_ids, _ = load_holdout_spec(DEFAULT_HOLDOUT_JSON_PATH)
    assert set(json_ids) == set(OPENSCORE_LIEDER_HOLDOUT_IDS)

    # Every single one of the 26 Lieder IDs must be blocklisted (whether in song_id or mxl path)
    for lid in OPENSCORE_LIEDER_HOLDOUT_IDS:
        assert is_blocklisted_row(pd.Series({"song_id": lid, "composer_name": "Schubert", "title": "Lied"}))
        assert is_blocklisted_row(pd.Series({"song_id": "other", "mxl": f"0/{lid}.mxl", "title": "Lied"}))

    # Connected component union across song_id, best_arrangement, and artist_name
    rows = []
    for i in range(40):
        rows.append(
            {
                "song_id": f"s_{i}",
                "best_arrangement": f"arr_{i}",
                "composer_name": f"Comp {i}",
                "artist_name": f"Artist {i}",
                "title": f"Work {i}",
                "mxl": f"{i}.mxl",
            }
        )
    # Chain 3 rows: row A shares best_arrangement with B, row B shares artist_name with C
    rows.extend(
        [
            {"song_id": "chain_a", "best_arrangement": "shared_arr", "composer_name": "C1", "artist_name": "A1", "title": "T1", "mxl": "a.mxl"},
            {"song_id": "chain_b", "best_arrangement": "shared_arr", "composer_name": "C2", "artist_name": "SharedArtist", "title": "T2", "mxl": "b.mxl"},
            {"song_id": "chain_c", "best_arrangement": "other_arr", "composer_name": "C3", "artist_name": "SharedArtist", "title": "T3", "mxl": "c.mxl"},
        ]
    )
    sp = split_train_val_test(pd.DataFrame(rows), val_frac=0.25, test_frac=0.25, seed=7)
    chain_splits = sp.loc[sp["song_id"].isin(["chain_a", "chain_b", "chain_c"]), "split"]
    assert chain_splits.nunique() == 1, f"Chain leaked across splits: {chain_splits.tolist()}"


def test_pdmx_blocklist_best_path_all_26_holdout_ids():
    """U-24 (M2): all 26 OpenScore Lieder IDs in holdout_closed.json are blocked via best_path alone."""
    import json

    from dieza_unet_v7.data.pdmx_filter import DEFAULT_HOLDOUT_JSON_PATH

    payload = json.loads(DEFAULT_HOLDOUT_JSON_PATH.read_text(encoding="utf-8"))
    holdout_ids = payload["openscore_lieder_musescore_ids"]
    assert len(holdout_ids) == 26

    rows = [
        {
            "song_id": f"free_{i}",
            "best_arrangement": f"free_arr_{i}",
            "best_path": f"./data/free/{i}.json",
            "composer_name": f"Unrelated Composer {i}",
            "title": f"Unrelated Piece {i}",
            "mxl": f"free/{i}.mxl",
        }
        for i in range(30)
    ]
    for i, lid in enumerate(holdout_ids):
        best_path_val = f"./data/0/{lid}.json" if i % 2 == 0 else (str(lid) if i % 4 == 1 else f"{lid}.0")
        rows.append(
            {
                "song_id": f"safe_song_{i}",
                "best_arrangement": f"safe_arr_{i}",
                "best_path": best_path_val,
                "composer_name": f"Safe Composer {i}",
                "title": f"Safe Work {i}",
                "mxl": f"safe/{i}.mxl",
            }
        )
        assert is_blocklisted_row(
            composer=f"Safe Composer {i}",
            title=f"Safe Work {i}",
            path=best_path_val,
            song_id=f"safe_song_{i}",
        )

    sp = split_train_val_test(pd.DataFrame(rows), val_frac=0.35, test_frac=0.05, seed=42)
    holdout_rows = sp[sp["song_id"].str.startswith("safe_song_")]
    assert len(holdout_rows) == 26
    assert (holdout_rows["split"] == "test").all(), (
        f"OpenScore Lieder holdout leaked via best_path: {holdout_rows[['song_id', 'best_path', 'split']]}"
    )

    free_rows = sp[sp["song_id"].str.startswith("free_")]
    assert (free_rows["split"] == "train").any()
    assert (free_rows["split"] == "val").any()

    # Additional real PDMX path columns (pdf / mid / metadata / mxl_path) are also screened
    extra_path_df = pd.DataFrame(
        rows[:20]
        + [
            {
                "song_id": "extra_pdf",
                "composer_name": "Safe P",
                "title": "Safe P",
                "pdf": f"./pdf/{holdout_ids[0]}.pdf",
                "mid": "",
                "metadata": "",
                "mxl_path": "safe/p.mxl",
            },
            {
                "song_id": "extra_mid",
                "composer_name": "Safe M",
                "title": "Safe M",
                "pdf": "",
                "mid": f"./mid/{holdout_ids[1]}.mid",
                "metadata": "",
                "mxl_path": "safe/m.mxl",
            },
            {
                "song_id": "extra_meta",
                "composer_name": "Safe Meta",
                "title": "Safe Meta",
                "pdf": "",
                "mid": "",
                "metadata": f"./metadata/{holdout_ids[2]}.json",
                "mxl_path": "safe/meta.mxl",
            },
            {
                "song_id": "extra_mxl_path",
                "composer_name": "Safe MxlPath",
                "title": "Safe MxlPath",
                "pdf": "",
                "mid": "",
                "metadata": "",
                "mxl_path": f"./mxl/{holdout_ids[3]}.mxl",
            },
        ]
    )
    sp_extra = split_train_val_test(extra_path_df, val_frac=0.30, test_frac=0.10, seed=42)
    extra_rows = sp_extra[sp_extra["song_id"].str.startswith("extra_")]
    assert (extra_rows["split"] == "test").all(), extra_rows[["song_id", "split"]]


def test_pdmx_missing_id_values_do_not_merge_components():
    """U-24 (M2): pd.NA / None / NaN / sentinel strings must not merge unrelated rows into one group."""
    from dieza_unet_v7.data.pdmx_filter import normalize_song_id

    for missing in (None, pd.NA, pd.NaT, float("nan"), np.nan, "", "   ", "<NA>", "<na>", "nan", "NaN", "None", "none", "null"):
        assert normalize_song_id(missing) == "", f"Expected '' for {missing!r}"
    for flag in (True, False, np.bool_(True), np.bool_(False)):
        assert normalize_song_id(flag) == ""

    assert not is_blocklisted_row(
        composer="J. S. Bach",
        title="Jesu, meine Freude",
        path=pd.NA,
        song_id=pd.NA,
    )

    # 1. Nullable Int64 column with pd.NA + one unrelated blocklisted pd.NA row
    int64_df = pd.DataFrame(
        {
            "song_id": pd.Series([pd.NA] * 21, dtype="Int64"),
            "best_arrangement": pd.Series([pd.NA] * 21, dtype="Int64"),
            "composer_name": [f"Int64 Composer {i}" for i in range(21)],
            "title": [f"Work {i}" for i in range(21)],
            "best_path": [f"./data/ok/{i}.json" for i in range(20)] + ["./data/0/4945676.json"],
            "mxl": [f"ok/{i}.mxl" for i in range(21)],
        }
    )
    sp_int64 = split_train_val_test(int64_df, val_frac=0.30, test_frac=0.20, seed=42)
    assert sp_int64.iloc[20]["split"] == "test"
    non_blocked_int64 = sp_int64.iloc[:20]["split"]
    assert set(non_blocked_int64.unique()) == {"train", "val", "test"}, (
        f"Int64 pd.NA rows collapsed into splits: {non_blocked_int64.value_counts().to_dict()}"
    )

    # 2. Object-dtype ID columns containing None, NaN, empty, and literal sentinel strings
    sentinels = [None, float("nan"), np.nan, "", "   ", "<NA>", "<na>", "nan", "NaN", "None", "none", "null"]
    obj_rows = [
        {
            "song_id": sentinels[i % len(sentinels)],
            "best_arrangement": sentinels[(i + 3) % len(sentinels)],
            "composer_name": f"Obj Composer {i}",
            "title": f"Obj Work {i}",
            "best_path": sentinels[(i + 5) % len(sentinels)],
            "mxl": f"obj/{i}.mxl",
        }
        for i in range(24)
    ]
    obj_rows.append(
        {
            "song_id": "<NA>",
            "best_arrangement": "None",
            "composer_name": "Obj Blocked",
            "title": "Blocked Lied",
            "best_path": "./data/0/4981984.json",
            "mxl": "obj/blocked.mxl",
        }
    )
    sp_obj = split_train_val_test(pd.DataFrame(obj_rows), val_frac=0.30, test_frac=0.20, seed=42)
    assert sp_obj.iloc[24]["split"] == "test"
    non_blocked_obj = sp_obj.iloc[:24]["split"]
    assert set(non_blocked_obj.unique()) == {"train", "val", "test"}, (
        f"Object missing/sentinel ID rows collapsed into splits: {non_blocked_obj.value_counts().to_dict()}"
    )


def test_pdmx_song_id_best_arrangement_and_numeric_normalization_linked():
    """U-24 (M2): song_id, best_arrangement, and best_path link canonically (12345 vs '12345.0')."""
    from dieza_unet_v7.data.pdmx_filter import normalize_song_id

    for equiv in (12345, np.int64(12345), 12345.0, np.float64(12345.0), "12345", "12345.0", "12345.00", " 0012345.0 "):
        assert normalize_song_id(equiv) == "12345", f"Unexpected normalization for {equiv!r}"
    assert normalize_song_id("12345.5") == "12345.5"
    assert normalize_song_id(12345.5) == "12345.5"
    assert normalize_song_id("12345678901234567890.0") == "12345678901234567890"

    base_rows = [
        {
            "row_tag": f"bg_{i}",
            "song_id": f"s_{i}",
            "best_arrangement": f"arr_{i}",
            "best_path": f"./data/bg/{i}.json",
            "composer_name": f"BG Composer {i}",
            "title": f"BG Work {i}",
            "mxl": f"bg/{i}.mxl",
        }
        for i in range(40)
    ]
    linked_rows = [
        # Group A: song_id=12345 <-> best_arrangement="12345.0" <-> best_path=12345.0
        {"row_tag": "grp_a1", "song_id": 12345, "best_arrangement": None, "best_path": None, "composer_name": "Alpha One", "title": "A1", "mxl": "a1.mxl"},
        {"row_tag": "grp_a2", "song_id": "99999", "best_arrangement": "12345.0", "best_path": None, "composer_name": "Beta Two", "title": "A2", "mxl": "a2.mxl"},
        {"row_tag": "grp_a3", "song_id": None, "best_arrangement": None, "best_path": 12345.0, "composer_name": "Gamma Three", "title": "A3", "mxl": "a3.mxl"},
        # Group B: holdout propagation across song_id <-> best_arrangement with .0 normalization
        {"row_tag": "grp_b1", "song_id": 4945676, "best_arrangement": None, "best_path": None, "composer_name": "Delta Four", "title": "B1", "mxl": "b1.mxl"},
        {"row_tag": "grp_b2", "song_id": "safe_b2", "best_arrangement": "4945676.0", "best_path": None, "composer_name": "Epsilon Five", "title": "B2", "mxl": "b2.mxl"},
        # Group C: mixed string/float/padded-zero forms across song_id and best_arrangement
        {"row_tag": "grp_c1", "song_id": "67890", "best_arrangement": None, "best_path": None, "composer_name": "Zeta Six", "title": "C1", "mxl": "c1.mxl"},
        {"row_tag": "grp_c2", "song_id": 67890.0, "best_arrangement": None, "best_path": None, "composer_name": "Eta Seven", "title": "C2", "mxl": "c2.mxl"},
        {"row_tag": "grp_c3", "song_id": None, "best_arrangement": "67890.00", "best_path": None, "composer_name": "Theta Eight", "title": "C3", "mxl": "c3.mxl"},
    ]
    df = pd.DataFrame(base_rows + linked_rows)

    for seed in (0, 1, 2, 7, 42):
        sp = split_train_val_test(df, val_frac=0.30, test_frac=0.30, seed=seed)
        grp_a = sp.loc[sp["row_tag"].isin(["grp_a1", "grp_a2", "grp_a3"]), "split"]
        assert grp_a.nunique() == 1, f"seed={seed}: group A split apart: {grp_a.tolist()}"

        grp_b = sp.loc[sp["row_tag"].isin(["grp_b1", "grp_b2"]), "split"]
        assert (grp_b == "test").all(), f"seed={seed}: holdout group B leaked: {grp_b.tolist()}"

        grp_c = sp.loc[sp["row_tag"].isin(["grp_c1", "grp_c2", "grp_c3"]), "split"]
        assert grp_c.nunique() == 1, f"seed={seed}: group C split apart: {grp_c.tolist()}"

        bg_splits = sp.loc[sp["row_tag"].str.startswith("bg_"), "split"]
        assert set(bg_splits.unique()) == {"train", "val", "test"}


def test_pdmx_real_schema_and_dedup_backfill():
    """Verify real PDMX.csv schema (subset:valid_mxl_pdf, path/song_name, tracks/n_tracks/complexity)
    and priority tiering from subset:rated_deduplicated -> subset:deduplicated backfill."""
    rows = []

    # 10 rated_deduplicated choral rows (short of 60% of 50 = 30 -> forces 20 backfill from deduplicated)
    for i in range(10):
        rows.append(
            {
                "path": f"./data/1/10/QmRatedChoral{i}.json",
                "best_arrangement": f"./data/1/10/QmRatedChoral{i // 2}.json",
                "mxl": f"./mxl/1/10/QmRatedChoral{i}.mxl",
                "song_name": f"Choral Rated {i}",
                "title": f"Choral Rated {i}",
                "composer_name": f"Rated Choral Composer {i}",
                "has_lyrics": True,
                "tracks": "52-52-52-52",
                "n_tracks": 4,
                "complexity": 1,
                "groups": "choirmusic",
                "subset:no_license_conflict": True,
                "subset:valid_mxl_pdf": True,
                "subset:rated_deduplicated": True,
                "subset:deduplicated": True,
            }
        )

    # 30 deduplicated-only choral rows (backfill pool)
    for i in range(30):
        rows.append(
            {
                "path": f"./data/2/20/QmDedupChoral{i}.json",
                "best_arrangement": f"./data/2/20/QmDedupChoral{i}.json",
                "mxl": f"./mxl/2/20/QmDedupChoral{i}.mxl",
                "song_name": f"Choral Dedup {i}",
                "title": f"Choral Dedup {i}",
                "composer_name": f"Dedup Choral Composer {i}",
                "has_lyrics": True,
                "tracks": "52-52-52-52",
                "n_tracks": 4,
                "complexity": 0,
                "groups": None,
                "subset:no_license_conflict": True,
                "subset:valid_mxl_pdf": True,
                "subset:rated_deduplicated": False,
                "subset:deduplicated": True,
            }
        )

    # 20 rated_deduplicated keyboard rows (detected via MIDI '0-0' / '19' and groups) -> satisfies 25% of 50 = 12..13
    for i in range(20):
        rows.append(
            {
                "path": f"./data/3/30/QmRatedKb{i}.json",
                "best_arrangement": f"./data/3/30/QmRatedKb{i}.json",
                "mxl": f"./mxl/3/30/QmRatedKb{i}.mxl",
                "song_name": f"Keyboard Work {i}",
                "title": f"Keyboard Work {i}",
                "composer_name": f"Keyboard Composer {i}",
                "has_lyrics": False,
                "tracks": "0-0" if i % 2 == 0 else "19",
                "n_tracks": 2 if i % 2 == 0 else 1,
                "complexity": 1,
                "groups": None,
                "subset:no_license_conflict": True,
                "subset:valid_mxl_pdf": True,
                "subset:rated_deduplicated": True,
                "subset:deduplicated": True,
            }
        )

    # 15 rated_deduplicated complex rows (n_tracks >= 3 or complexity >= 2) -> satisfies 15% of 50 = 7..8
    for i in range(15):
        rows.append(
            {
                "path": f"./data/4/40/QmRatedCx{i}.json",
                "best_arrangement": f"./data/4/40/QmRatedCx{i}.json",
                "mxl": f"./mxl/4/40/QmRatedCx{i}.mxl",
                "song_name": f"Quartet {i}",
                "title": f"Quartet {i}",
                "composer_name": f"Complex Composer {i}",
                "has_lyrics": False,
                "tracks": "40-40-41-42",
                "n_tracks": 4,
                "complexity": 2,
                "groups": None,
                "subset:no_license_conflict": True,
                "subset:valid_mxl_pdf": True,
                "subset:rated_deduplicated": True,
                "subset:deduplicated": True,
            }
        )

    # Real-world Chesnokov transliteration hit (must be forced to test if sampled)
    rows.append(
        {
            "path": "./data/5/50/QmChesnokov.json",
            "best_arrangement": "./data/5/50/QmChesnokov.json",
            "mxl": "./mxl/5/50/QmChesnokov.mxl",
            "song_name": "Spasenie sodelal",
            "title": "Spasenie sodelal (Tjesnokov)",
            "composer_name": "Pavel Tsjesnokov",
            "has_lyrics": True,
            "tracks": "52-52-52-52",
            "n_tracks": 4,
            "complexity": 1,
            "groups": "choirmusic",
            "subset:no_license_conflict": True,
            "subset:valid_mxl_pdf": True,
            "subset:rated_deduplicated": True,
            "subset:deduplicated": True,
        }
    )

    # Invalid rows that MUST be dropped (license conflict, invalid mxl/pdf, null mxl, neither rated nor dedup)
    for bad_idx, overrides in enumerate(
        [
            {"subset:no_license_conflict": False},
            {"subset:valid_mxl_pdf": False},
            {"mxl": None},
            {"subset:rated_deduplicated": False, "subset:deduplicated": False},
        ]
    ):
        bad = {
            "path": f"./data/bad/{bad_idx}.json",
            "best_arrangement": f"./data/bad/{bad_idx}.json",
            "mxl": f"./mxl/bad/{bad_idx}.mxl",
            "song_name": f"Bad {bad_idx}",
            "title": f"Bad {bad_idx}",
            "composer_name": "Bad Composer",
            "has_lyrics": True,
            "tracks": "52",
            "n_tracks": 1,
            "complexity": 0,
            "groups": None,
            "subset:no_license_conflict": True,
            "subset:valid_mxl_pdf": True,
            "subset:rated_deduplicated": True,
            "subset:deduplicated": True,
        }
        bad.update(overrides)
        rows.append(bad)

    real_df = pd.DataFrame(rows)
    assert "subset:all_valid" not in real_df.columns
    assert "song_id" not in real_df.columns

    # Strict mode (no backfill) keeps only rated_deduplicated & valid_mxl_pdf & non-null mxl
    strict_filtered = filter_pdmx_dataframe(real_df)
    assert len(strict_filtered) == 10 + 20 + 15 + 1

    # Curate 50 scores with priority tiering (legacy 60/25/15 ratios exercise the backfill path):
    # 30 choral (11 rated + 19 dedup backfill), 13/12 keyboard (all rated), 7/8 complex (all rated)
    curated = curate_pdmx(
        real_df,
        target_count=50,
        val_frac=0.10,
        test_frac=0.10,
        seed=42,
        ratios={"choral": 0.60, "keyboard": 0.25, "complex": 0.15},
    )
    assert len(curated) == 50
    assert not curated["path"].str.contains("/bad/").any()
    assert curated["mxl"].notna().all()

    strata_counts = curated["stratum"].value_counts().to_dict()
    assert strata_counts["choral"] == 30
    assert strata_counts["keyboard"] in (12, 13)
    assert strata_counts["complex"] in (7, 8)
    assert strata_counts["keyboard"] + strata_counts["complex"] == 20

    # Priority tiering verification: ALL 11 rated_deduplicated choral rows must be chosen before backfill!
    choral_rows = curated[curated["stratum"] == "choral"]
    assert (choral_rows["quality_tier"] == "rated_deduplicated").sum() == 11
    assert (choral_rows["quality_tier"] == "deduplicated").sum() == 19
    # Keyboard and complex had ample rated_deduplicated rows, so zero backfill needed
    non_choral = curated[curated["stratum"] != "choral"]
    assert (non_choral["quality_tier"] == "rated_deduplicated").all()

    # Chesnokov transliteration must be strictly forced into 'test'
    ches_rows = curated[curated["path"] == "./data/5/50/QmChesnokov.json"]
    assert len(ches_rows) == 1
    assert (ches_rows["split"] == "test").all()

    # Zero best_arrangement leakage across splits
    for arr, grp in curated.groupby("best_arrangement"):
        assert grp["split"].nunique() == 1, f"best_arrangement {arr} leaked across splits!"


def test_prepare_pdmx_proportional_split_quotas():
    scripts_dir = _REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import prepare_pdmx

    q = prepare_pdmx._compute_split_quotas({"train": 6800, "val": 640, "test": 560}, max_scores=40)
    assert sum(q.values()) == 40
    assert q["val"] >= 4
    assert q["test"] >= 4
    assert q["train"] >= 20

    q_all = prepare_pdmx._compute_split_quotas({"train": 10, "val": 2, "test": 2}, max_scores=None)
    assert q_all == {"train": 10, "val": 2, "test": 2}


# ---------------------------------------------------------------------------
# 2. MusicXML Cyrillic / Church Slavonic / European Diacritics injection
# ---------------------------------------------------------------------------


_SAMPLE_MUSICXML = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Soprano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <direction placement="above">
        <direction-type><words>Andante</words></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>1</duration><voice>1</voice>
        <lyric number="1"><syllabic>single</syllabic><text>La</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>1</duration><voice>1</voice>
        <lyric number="1"><syllabic>begin</syllabic><text>A</text></lyric>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>1</duration><voice>1</voice>
        <lyric number="1"><syllabic>middle</syllabic><text>le</text></lyric>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice>
        <lyric number="1"><syllabic>end</syllabic><text>lu</text><extend/></lyric>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>1</duration><voice>1</voice>
        <lyric number="1"><syllabic>begin</syllabic><text>Do</text></lyric>
      </note>
      <note>
        <pitch><step>A</step><octave>5</octave></pitch>
        <duration>1</duration><voice>1</voice>
        <lyric number="1"><syllabic>end</syllabic><text>mi</text><extend type="start"/></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def _make_mxl_bytes(xml_bytes: bytes) -> bytes:
    container = b"""<?xml version="1.0" encoding="UTF-8"?>
<container>
  <rootfiles>
    <rootfile full-path="score.xml"/>
  </rootfiles>
</container>
"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("score.xml", xml_bytes)
    return buf.getvalue()


def test_xml_banks_coverage_and_zero_unk():
    # Verify required script characters exist across the curated banks
    ru_text = "".join("".join(w) for w in RUSSIAN_MODERN_WORDS)
    for ch in "ёйъь":
        assert ch in ru_text, f"Missing modern Russian char {ch!r}"

    cs_text = "".join("".join(w) for w in CHURCH_SLAVONIC_WORDS)
    for ch in "ѣѢіІѳѲѵѴъҐґ":
        assert ch in cs_text, f"Missing Church Slavonic / East-Slavic char {ch!r}"

    eu_text = "".join("".join(w) for w in EUROPEAN_LATIN_WORDS)
    for ch in "éèùłščžżóöüäñßŒœŸĐđŐőŰűĀāĒēĪīŌōŪūĖėĮįŲųĢģĶķĻļŅņŖŗĂăȘșȚțĹĺĽľŔŕÐð¿¡·":
        assert ch in eu_text, f"Missing European diacritic char {ch!r}"

    grk_text = "".join("".join(w) for w in GREEK_CHORAL_WORDS)
    for ch in "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩαβγδεζηθικλμνξοπρσςτυφχψωΆΈΉΊΌΎΏάέήίόύώΐΰϊϋΪΫ":
        assert ch in grk_text, f"Missing Greek char {ch!r}"

    # Verify EVERY character in every bank and remark is in CHORAL_ALPHABET (zero <unk> leaks)
    for bank in (RUSSIAN_MODERN_WORDS, CHURCH_SLAVONIC_WORDS, EUROPEAN_LATIN_WORDS, GREEK_CHORAL_WORDS):
        for word in bank:
            for syl in word:
                assert validate_choral_text(syl), f"Invalid char in {syl!r}"
                ids = encode_text_ctc(syl)
                assert CHAR_TO_ID[TEXT_UNK] not in ids
                assert CHAR_TO_ID[CTC_BLANK] not in ids

    for rem in CHORAL_REMARKS:
        assert validate_choral_text(rem)
        assert CHAR_TO_ID[TEXT_UNK] not in encode_text_ctc(rem)


def test_xml_and_mxl_injection_preserves_syllabic_and_extend():
    for mode in ("russian", "slavonic", "european", "greek", "mixed"):
        out_xml, records = inject_lyrics_into_musicxml(_SAMPLE_MUSICXML, mode=mode, seed=123)
        assert len(records) == 7  # 6 lyrics + 1 direction remark
        for rec in records:
            assert validate_choral_text(rec["text"])
            assert CHAR_TO_ID[TEXT_UNK] not in encode_text_ctc(rec["text"])

        root = etree.fromstring(out_xml)
        lyrics = root.xpath("//lyric")
        assert len(lyrics) == 6

        syllabics = [el.findtext("syllabic") for el in lyrics]
        assert syllabics == ["single", "begin", "middle", "end", "begin", "end"]

        extends = [el.find("extend") is not None for el in lyrics]
        assert extends == [False, False, False, True, False, True]

    # Zipped .mxl roundtrip
    mxl_in = _make_mxl_bytes(_SAMPLE_MUSICXML)
    mxl_out, mxl_records = inject_lyrics_into_musicxml(mxl_in, mode="slavonic", seed=99)
    assert zipfile.is_zipfile(io.BytesIO(mxl_out))
    assert len(mxl_records) == 7
    with zipfile.ZipFile(io.BytesIO(mxl_out), "r") as zf:
        assert "META-INF/container.xml" in zf.namelist()
        assert "score.xml" in zf.namelist()
        root = etree.fromstring(zf.read("score.xml"))
        texts = [el.findtext("text") for el in root.xpath("//lyric")]
        assert texts != ["La", "A", "le", "lu", "Do", "mi"]
        for t in texts:
            assert validate_choral_text(t)


# ---------------------------------------------------------------------------
# 3. Multi-label uint32 masks, V6 projection, overlap weights & geom targets
# ---------------------------------------------------------------------------


def test_masks_u32_roundtrip_compression_and_v6_projection():
    h, w = 64, 80
    layers = {}
    for cid in (0, 1, 3, 6, 9, 18, 22, 24, 27, 31):
        arr = np.zeros((h, w), dtype=np.uint8)
        arr[cid : cid + 4, cid : cid + 6] = 1
        layers[cid] = arr

    # Explicit multi-class overlap region (Staff=1 + HeadBlack=3 + Dot=18 + Slur=24 + TextDiacritic=31)
    layers[1][40:46, 50:60] = 1
    layers[3][40:46, 50:60] = 1
    layers[18][42:44, 52:54] = 1
    layers[24][40:46, 50:60] = 1
    layers[31][40:46, 50:60] = 1

    u32 = encode_multilabel_u32(layers)
    assert u32.dtype == np.uint32
    assert u32.shape == (h, w)

    # Bit-exact decode roundtrip across all 32 channels (including bit 31)
    decoded = decode_multilabel_u32(u32, num_classes=32)
    assert decoded.dtype == np.float32
    assert decoded.shape == (32, h, w)
    for cid in range(32):
        expected = layers[cid].astype(np.float32) if cid in layers else np.zeros((h, w), dtype=np.float32)
        np.testing.assert_array_equal(decoded[cid], expected)

    # zlib roundtrip
    comp = compress_u32_mask(u32)
    decomp = decompress_u32_mask(comp, shape=(h, w))
    assert decomp.dtype == np.uint32
    np.testing.assert_array_equal(decomp, u32)

    # V6 priority projection (0..23)
    v6 = project_u32_to_v6_u8(u32)
    assert v6.dtype == np.uint8
    assert v6.max() < len(V6_CLASSES)
    # Dot (18) wins over HeadBlack (3) and Staff (1)
    assert int(v6[42, 52]) == 18
    # HeadBlack (3) wins over Staff (1) where Dot is absent
    assert int(v6[40, 50]) == 3
    # Pure V7 extra class (TextDiacritic=31 only at (32, 32)) projects to BG (0)
    assert int(v6[32, 32]) == 0
    # And at (24, 24) where Text(22) + Slur(24) overlap, V6 projects to Text(22)
    assert int(v6[24, 24]) == 22


def test_project_u32_to_v6_folds_v7_extra_classes():
    """v7-only classes 24..30 must fold onto Text/Other instead of vanishing into BG."""
    h, w = 16, 16
    expected_fold = {
        "Slur": "Other",
        "Tie": "Other",
        "Hairpin": "Other",
        "Dynamic": "Text",
        "Accent": "Other",
        "BarNumber": "Text",
        "ClefC": "Other",
    }
    for col, (src_name, dst_name) in enumerate(expected_fold.items()):
        src_id = V7_CLASSES.index(src_name)
        dst_id = V6_CLASSES.index(dst_name)
        layer = np.zeros((h, w), dtype=np.uint8)
        layer[2:4, col] = 1
        v6 = project_u32_to_v6_u8(encode_multilabel_u32({src_id: layer}))
        assert int(v6[2, col]) == dst_id, f"{src_name} ({src_id}) must project to {dst_name} ({dst_id})"
        assert int(v6[0, col]) == 0  # untouched pixels stay BG

    # Folded classes keep the V6 priority: real V6 symbols still win over them
    stem_id, slur_id = V7_CLASSES.index("Stem"), V7_CLASSES.index("Slur")
    head_id, dyn_id = V7_CLASSES.index("HeadBlack"), V7_CLASSES.index("Dynamic")
    staff_id = V7_CLASSES.index("Staff")
    stem = np.zeros((h, w), dtype=np.uint8)
    slur = np.zeros((h, w), dtype=np.uint8)
    head = np.zeros((h, w), dtype=np.uint8)
    dyn = np.zeros((h, w), dtype=np.uint8)
    staff = np.zeros((h, w), dtype=np.uint8)
    stem[8:12, 8] = 1
    slur[10, 4:12] = 1
    head[13:15, 4:6] = 1
    dyn[13:15, 4:10] = 1
    staff[14, :] = 1
    v6 = project_u32_to_v6_u8(
        encode_multilabel_u32({stem_id: stem, slur_id: slur, head_id: head, dyn_id: dyn, staff_id: staff})
    )
    assert int(v6[10, 8]) == V6_CLASSES.index("Stem")  # Stem beats Slur->Other
    assert int(v6[10, 5]) == V6_CLASSES.index("Other")  # bare Slur -> Other
    assert int(v6[14, 4]) == V6_CLASSES.index("HeadBlack")  # HeadBlack beats Dynamic->Text
    assert int(v6[14, 8]) == V6_CLASSES.index("Text")  # Dynamic->Text beats Staff
    assert int(v6[14, 12]) == V6_CLASSES.index("Staff")
    assert v6.max() < len(V6_CLASSES)


def test_masks_overlap_weights_and_geom_targets():
    h, w = 64, 64
    bg = np.ones((h, w), dtype=np.uint8)
    staff = np.zeros((h, w), dtype=np.uint8)
    slur = np.zeros((h, w), dtype=np.uint8)
    dyn = np.zeros((h, w), dtype=np.uint8)

    staff[20:22, :] = 1
    slur[18:24, 10:30] = 1
    dyn[19:23, 15:25] = 1

    u32 = encode_multilabel_u32({0: bg, 1: staff, 24: slur, 27: dyn})
    weights = compute_overlap_weights(u32, overlap_weight=3.0)
    assert weights.dtype == np.float32
    # Pure BG -> 1.0
    assert float(weights[0, 0]) == 1.0
    # Single foreground bit (BG + Staff only -> bit 0 is ignored) -> 1.0
    assert float(weights[20, 2]) == 1.0
    # Overlap of Staff + Slur -> 3.0
    assert float(weights[20, 12]) == 3.0
    # Overlap of Staff + Slur + Dynamic -> 3.0
    assert float(weights[20, 20]) == 3.0

    # CenterNet geometry targets (8 channels, TARGET_INTERLINE=20.0, integer peaks == 1.0, 2-ch mask)
    stem_up = np.zeros((h, w), dtype=np.uint8)
    stem_down = np.zeros((h, w), dtype=np.uint8)
    stem_up[10:25, 10] = 1
    stem_down[30:45, 40] = 1
    slurs = [
        {
            "kind": "slur",
            "start": [12.3, 20.4],  # sub-pixel -> integer peak MUST still be exactly 1.0 (U-12)
            "end": [44.0, 24.0],
            "start_note": [12.3, 28.4],
            "end_note": [44.0, 32.0],
        },
        {
            # Adjacent slur starting at the exact end of the first slur (start+end junction, U-14)
            "kind": "slur",
            "start": [44.0, 24.0],
            "end": [63.7, 24.0],  # border sx = w - 0.3 must clamp safely to w - 1 (#30)
            "start_note": [44.0, 34.0],
            "end_note": [63.7, 34.0],
            "end_valid": False,  # spanning endpoint -> offset_valid_mask[1] must stay 0 (#2)
        },
    ]
    geom, valid = build_geom_targets(h, w, slurs, stem_up_mask=stem_up, stem_down_mask=stem_down, sigma=3.0)
    assert geom.shape == (8, h, w) and geom.dtype == np.float32
    assert valid.shape == (2, h, w) and valid.dtype == np.float32
    # Integer-centered Gaussian peaks == 1.0 even for subpixel (12.3, 20.4) and border (63.7, 24.0)
    assert pytest.approx(float(geom[0, 20, 12]), abs=1e-5) == 1.0
    assert pytest.approx(float(geom[1, 24, 44]), abs=1e-5) == 1.0
    assert pytest.approx(float(geom[1, 24, 63]), abs=1e-5) == 1.0
    # Normalized offset by TARGET_INTERLINE=20.0 at start point: dx=0, dy=(28.4-20.4)/20.0 = 0.4
    assert float(valid[0, 20, 12]) == 1.0
    assert pytest.approx(float(geom[2, 20, 12]), abs=1e-5) == 0.0
    assert pytest.approx(float(geom[3, 20, 12]), abs=1e-5) == 8.0 / 20.0
    # Adjacent start+end junction at (44, 24) keeps BOTH start_dy (10/20) and end_dy (8/20) separate!
    assert float(valid[0, 24, 44]) == 1.0 and float(valid[1, 24, 44]) == 1.0
    assert pytest.approx(float(geom[3, 24, 44]), abs=1e-5) == 10.0 / 20.0
    assert pytest.approx(float(geom[5, 24, 44]), abs=1e-5) == 8.0 / 20.0
    # Spanning endpoint at (63, 24) has heatmap peak == 1.0, but end offset mask == 0.0
    assert float(valid[1, 24, 63]) == 0.0
    # Stem direction channels (6, 7)
    np.testing.assert_array_equal(geom[6], stem_up.astype(np.float32))
    np.testing.assert_array_equal(geom[7], stem_down.astype(np.float32))


# ---------------------------------------------------------------------------
# 4. ScanAugmentor strict nearest-neighbor uint32 bitmask preservation
# ---------------------------------------------------------------------------


def test_scan_augmentor_preserves_exact_u32_bits():
    h, w = 256, 256
    img = np.full((h, w), 255, dtype=np.uint8)
    img[60:64, 20:230] = 20
    img[120:160, 80:160] = 30

    # Include high bits (24, 27, 31) and multi-bit overlap combinations
    val_staff = np.uint32(1 << 1)
    val_overlap = np.uint32((1 << 1) | (1 << 6) | (1 << 24) | (1 << 27) | (1 << 31))
    val_diac = np.uint32(1 << 31)

    mask = np.zeros((h, w), dtype=np.uint32)
    mask[60:64, 20:230] = val_staff
    mask[100:150, 80:150] = val_overlap
    mask[170:195, 90:140] = val_diac

    orig_allowed = {0, int(val_staff), int(val_overlap), int(val_diac)}
    boxes = [[80.0, 165.0, 150.0, 195.0]]
    slurs = [{"start": [85.0, 105.0], "end": [145.0, 110.0], "start_note": [85.0, 120.0], "end_note": [145.0, 125.0]}]

    aug = ScanAugmentor(
        max_rotate_deg=2.5,
        p_rotate=1.0,
        p_wave=1.0,
        p_perspective=1.0,
        p_morph=1.0,
        p_blur=1.0,
        p_jpeg=1.0,
        p_vignette=1.0,
        p_bleed=1.0,
        seed=77,
    )
    out = aug(image=img, mask_u32=mask, text_boxes=boxes, slurs=slurs)

    assert out["image"].shape == (h, w) and out["image"].dtype == np.uint8
    assert out["mask_u32"].shape == (h, w) and out["mask_u32"].dtype == np.uint32

    # STRICT nearest-neighbor check: ZERO fabricated bit patterns!
    observed = {int(v) for v in np.unique(out["mask_u32"])}
    assert observed.issubset(orig_allowed), f"Bit corruption detected! Unexpected values: {observed - orig_allowed}"
    assert int(val_overlap) in observed
    assert int(val_diac) in observed

    # Boxes & slurs preserved and bounded
    assert out["text_boxes"].shape == (1, 4)
    x1, y1, x2, y2 = out["text_boxes"][0]
    assert 0.0 <= x1 < x2 <= w
    assert 0.0 <= y1 < y2 <= h
    assert len(out["slurs"]) == 1


# ---------------------------------------------------------------------------
# 5. WebDataset .tar write/read + ChoralOmrDataset + choral_collate_fn + CLI
# ---------------------------------------------------------------------------


def test_webdataset_dataset_and_collate_end_to_end(tmp_path: pathlib.Path):
    # Import synthetic generator from scripts/prepare_pdmx.py
    scripts_dir = _REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import prepare_pdmx

    # 1. Generate synthetic WebDataset shard via CLI
    smoke_dir = tmp_path / "smoke_out"
    rc = prepare_pdmx.main(["--smoke-synthetic", "--out-dir", str(smoke_dir), "--num-samples", "4", "--tile-size", "832", "--seed", "11"])
    assert rc == 0
    tar_path = smoke_dir / "smoke-000000.tar"
    assert tar_path.exists()

    # 2. Verify WebDataset read roundtrip
    raw_samples = read_webdataset_shard(tar_path)
    assert len(raw_samples) == 4
    for s in raw_samples:
        assert s["image"].shape == (832, 832) and s["image"].dtype == np.uint8
        assert s["mask_u32"].shape == (832, 832) and s["mask_u32"].dtype == np.uint32
        assert len(s["meta"]["text_boxes"]) == len(s["meta"]["text_strings"])
        assert len(s["meta"]["text_strings"]) > 0
        assert len(s["meta"]["slurs"]) > 0
        # Verify synthetic page actually contains overlapping pixels (weight == 3.0)
        wmap = compute_overlap_weights(s["mask_u32"], overlap_weight=3.0)
        assert float(wmap.max()) == 3.0

    # 3. Phase 2/3 Multi-Label Dataset + DataLoader + choral_collate_fn + CTCLoss compatibility
    ds_ml = ChoralOmrDataset(tar_path, tile_size=512, rare_crop_prob=0.65, multilabel=True, augment=True, seed=42)
    assert len(ds_ml) == 4

    loader = DataLoader(ds_ml, batch_size=2, shuffle=False, collate_fn=choral_collate_fn)
    batch = next(iter(loader))

    assert batch["image"].shape == (2, 1, 512, 512) and batch["image"].dtype == torch.float32
    assert 0.0 <= float(batch["image"].min()) and float(batch["image"].max()) <= 1.0
    assert batch["mask"].shape == (2, 32, 512, 512) and batch["mask"].dtype == torch.float32
    assert batch["overlap_weight"].shape == (2, 512, 512) and batch["overlap_weight"].dtype == torch.float32
    assert batch["geom"].shape == (2, 8, 512, 512) and batch["geom"].dtype == torch.float32
    assert batch["geom_mask"].shape == (2, 2, 512, 512) and batch["geom_mask"].dtype == torch.float32

    n_boxes = batch["text_boxes"].shape[0]
    assert n_boxes > 0
    assert batch["text_boxes"].shape == (n_boxes, 5) and batch["text_boxes"].dtype == torch.float32
    assert set(batch["text_boxes"][:, 0].tolist()).issubset({0.0, 1.0})
    assert len(batch["text_strings"]) == n_boxes
    assert batch["text_target_lengths"].shape == (n_boxes,)
    assert int(batch["text_target_lengths"].sum().item()) == int(batch["text_targets"].shape[0])

    # Verify CTC targets pass cleanly through torch.nn.CTCLoss (zero <unk>, zero blank in targets)
    assert (batch["text_targets"] > 0).all()
    assert (batch["text_targets"] != CHAR_TO_ID[TEXT_UNK]).all()
    T = 40
    dummy_logits = torch.randn(T, n_boxes, len(CHORAL_ALPHABET), requires_grad=True)
    log_probs = torch.log_softmax(dummy_logits, dim=-1)
    input_lengths = torch.full((n_boxes,), T, dtype=torch.long)
    ctc_loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        log_probs, batch["text_targets"], input_lengths, batch["text_target_lengths"]
    )
    assert torch.isfinite(ctc_loss)

    # Verify encode/decode CTC roundtrip
    sample_str = "хлѣбъ"
    assert decode_text_ctc(encode_text_ctc(sample_str)) == sample_str

    # 4. Phase 1 Drop-in mode (multilabel=False -> [H, W] int64 in 0..23)
    ds_v6 = ChoralOmrDataset(tar_path, tile_size=512, multilabel=False, augment=False, seed=42)
    item_v6 = ds_v6[0]
    assert item_v6["mask"].shape == (512, 512) and item_v6["mask"].dtype == torch.int64
    assert 0 <= int(item_v6["mask"].min()) and int(item_v6["mask"].max()) < len(V6_CLASSES)


def test_dataset_padding_small_pages_and_rare_crop(tmp_path: pathlib.Path):
    # A) Smaller page (200x240) padded cleanly to tile_size=384 + top pad +0.45*IL
    small_img = np.full((200, 240), 240, dtype=np.uint8)
    small_mask = np.zeros((200, 240), dtype=np.uint32)
    small_mask[50:60, 50:100] = np.uint32(1 << V7_CLASSES.index("Sharp"))

    small_tar = tmp_path / "small.tar"
    write_webdataset_shard(
        small_tar,
        [
            {
                "key": "tiny0",
                "image": small_img,
                "mask_u32": small_mask,
                "interline": 20.0,
                "text_boxes": [[40.0, 100.0, 120.0, 124.0]],
                "text_strings": ["слёзы"],
                "slurs": [],
            }
        ],
    )
    ds = ChoralOmrDataset(small_tar, tile_size=384, multilabel=True, augment=False, text_top_pad_il=0.45)
    item = ds[0]
    assert item["image"].shape == (1, 384, 384)
    assert item["mask"].shape == (32, 384, 384)
    # Padded bottom-right region should be white (1.0)
    assert float(item["image"][0, 350, 350]) == 1.0
    # Top padding of 0.45 * 20 = 9.0 px shifts y1 from 100.0 -> 91.0
    assert pytest.approx(float(item["text_boxes"][0, 1]), abs=1e-4) == 91.0

    # B) Large page with a single isolated rare-class cluster in bottom-right corner
    big_img = np.full((1024, 1024), 255, dtype=np.uint8)
    big_mask = np.zeros((1024, 1024), dtype=np.uint32)
    rare_bit = np.uint32(1 << V7_CLASSES.index(RARE_TRACKED_CLASSES[0]))
    big_mask[900:920, 900:920] = rare_bit

    big_tar = tmp_path / "big.tar"
    write_webdataset_shard(
        big_tar,
        [{"key": "big0", "image": big_img, "mask_u32": big_mask, "text_boxes": [], "text_strings": [], "slurs": []}],
    )
    ds_rare = ChoralOmrDataset(big_tar, tile_size=256, rare_crop_prob=1.0, multilabel=True, augment=False, seed=5)
    rare_idx = V7_CLASSES.index(RARE_TRACKED_CLASSES[0])
    # With rare_crop_prob=1.0, cropped tile MUST contain the rare cluster
    assert float(ds_rare[0]["mask"][rare_idx].sum()) > 0.0


def test_prepare_pdmx_cli_csv_and_mxl_modes(tmp_path: pathlib.Path):
    scripts_dir = _REPO_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import prepare_pdmx

    # --pdmx-csv mode
    csv_in = tmp_path / "PDMX.csv"
    manifest_out = tmp_path / "manifest.csv"
    _make_synthetic_pdmx_df().to_csv(csv_in, index=False)
    rc = prepare_pdmx.main(
        ["--pdmx-csv", str(csv_in), "--out-manifest", str(manifest_out), "--target-count", "80", "--seed", "42"]
    )
    assert rc == 0
    assert manifest_out.exists()
    out_df = pd.read_csv(manifest_out)
    assert len(out_df) == 80
    assert set(out_df["split"].unique()).issubset({"train", "val", "test"})

    # --inject-mxl mode
    mxl_in = tmp_path / "in.mxl"
    mxl_out = tmp_path / "out.mxl"
    mxl_in.write_bytes(_make_mxl_bytes(_SAMPLE_MUSICXML))
    rc2 = prepare_pdmx.main(["--inject-mxl", str(mxl_in), "--out-mxl", str(mxl_out), "--mode", "mixed", "--seed", "42"])
    assert rc2 == 0
    assert mxl_out.exists()
    assert zipfile.is_zipfile(mxl_out)


def test_pdmx_split_not_flooded_by_misc_buckets_or_holdout_chains():
    """"Misc ..." buckets never link rows, and closed works do not drag name-linked rows into test."""
    from dieza_unet_v7.data.pdmx_filter import normalize_composer_name

    for bucket in ("Misc Traditional", "Misc Cartoons", "Misc. Soundtrack", "misc"):
        assert normalize_composer_name(bucket) == ""
    assert normalize_composer_name("Miscellanea Smith") != ""

    def _row(i: int, **kw: str) -> dict[str, str]:
        base = {
            "song_id": f"s{i}",
            "best_path": f"./data/{i}.json",
            "composer_name": f"Composer {i}x",
            "artist_name": f"Artist {i}x",
            "title": f"Work {i}",
            "mxl": f"{i}.mxl",
        }
        return {**base, **kw}

    rows = [_row(i) for i in range(400)]
    rows += [_row(i, artist_name="Misc Traditional") for i in range(400, 600)]
    # One artist with 300 works, one of which is closed; its second arrangement has a neutral title.
    rows += [_row(i, artist_name="Big Artist") for i in range(600, 900)]
    rows[600].update(composer_name="Pavel Chesnokov", song_id="closed")
    rows[601].update(song_id="closed")
    # A free group bigger than either evaluation split.
    rows += [_row(i, artist_name="Huge Free Artist") for i in range(900, 1000)]

    for seed in range(5):
        sp = split_train_val_test(pd.DataFrame(rows), val_frac=0.08, test_frac=0.07, seed=seed)
        counts = sp["split"].value_counts()
        assert counts["val"] == pytest.approx(80, abs=5)
        assert counts["test"] == pytest.approx(70, abs=5)
        assert set(sp.loc[sp["song_id"] == "closed", "split"]) == {"test"}
        linked = sp[(sp["artist_name"] == "Big Artist") & (sp["song_id"] != "closed")]
        assert set(linked["split"]) == {"train"}
        assert set(sp.loc[sp["artist_name"] == "Huge Free Artist", "split"]) == {"train"}


def test_confidence_mask_warps_together_with_labels():
    """U-04 / U-20 (H1): unsure pixels stay unsure after rotation, perspective and wave."""
    rng = np.random.default_rng(3)
    mask = np.ones((160, 160), dtype=np.uint32)  # BG bit everywhere, as in real shards
    mask[50:100, 40:120] = np.uint32(1 << 22)
    conf = np.where(mask == 1, 1.0, 0.0).astype(np.float32)
    img = np.full((160, 160), 255, dtype=np.uint8)
    slur = {"start_xy": [40.0, 50.0], "end_xy": [119.0, 99.0]}
    aug = ScanAugmentor(p_rotate=1.0, p_wave=1.0, p_perspective=1.0)
    for _ in range(6):
        out = aug(image=img, mask_u32=mask, slurs=[slur], confidence=conf, rng=rng)
        assert out["confidence"].dtype == np.float32
        assert np.array_equal(out["confidence"] == 0.0, out["mask_u32"] == np.uint32(1 << 22))
        # BG bit is restored on empty paper, and *_xy aliases follow the drawing
        assert set(np.unique(out["mask_u32"])) == {1, 1 << 22}
        ys, xs = np.nonzero(out["mask_u32"] == np.uint32(1 << 22))
        for key in ("start_xy", "end_xy"):
            x, y = out["slurs"][0][key]
            assert np.hypot(xs - x, ys - y).min() < 2.0
    plain = ScanAugmentor(p_rotate=0.0, p_wave=0.0, p_perspective=0.0)
    assert np.array_equal(plain(image=img, mask_u32=mask, confidence=conf, rng=rng)["confidence"], conf)
    assert plain(image=img, mask_u32=mask, rng=rng)["confidence"] is None


def test_split_quotas_have_no_jump():
    """U-06 (L4): one more score in the cap never moves a split by more than a couple of scores."""
    from scripts.prepare_pdmx import _compute_split_quotas

    avail = {"train": 6800, "val": 640, "test": 560}
    prev = _compute_split_quotas(avail, 20)
    for cap in range(21, 1200):
        cur = _compute_split_quotas(avail, cap)
        assert sum(cur.values()) == cap
        assert all(abs(cur[k] - prev[k]) <= 3 for k in cur), (cap, prev, cur)
        prev = cur
    assert _compute_split_quotas(avail, 4000) == {"train": 3400, "val": 320, "test": 280}


def test_page_cache_and_grouped_sampler(tmp_path: pathlib.Path):
    """U-06 (M3): no useless cache for one crop per page; crops of one page come together otherwise."""
    import pickle

    from dieza_unet_v7.data import PageGroupedSampler

    samples = [
        {
            "key": f"p{i}",
            "image": np.full((64, 64), 255, dtype=np.uint8),
            "mask_u32": np.ones((64, 64), dtype=np.uint32),
            "interline": 20.0,
            "text_boxes": [],
            "text_strings": [],
            "slurs": [],
        }
        for i in range(5)
    ]
    tar = write_webdataset_shard(tmp_path / "a.tar", samples)
    assert ChoralOmrDataset(tar, tile_size=64).page_cache_size == 0
    ds = ChoralOmrDataset(tar, tile_size=64, crops_per_page=3)
    order = list(PageGroupedSampler(ds))
    assert sorted(order) == list(range(15))
    assert all(len({i // 3 for i in order[k : k + 3]}) == 1 for k in range(0, 15, 3))
    gen_a = torch.Generator().manual_seed(42)
    gen_b = torch.Generator().manual_seed(42)
    gen_c = torch.Generator().manual_seed(43)
    order_a = list(PageGroupedSampler(ds, generator=gen_a))
    order_b = list(PageGroupedSampler(ds, generator=gen_b))
    assert order_a == order_b
    orders_43 = [list(PageGroupedSampler(ds, generator=torch.Generator().manual_seed(43 + k))) for k in range(3)]
    assert any(o != order_a for o in orders_43)
    assert list(PageGroupedSampler(ds, generator=gen_c)) == orders_43[0]
    _ = ds[0]
    assert len(ds._page_cache) == 1
    assert len(pickle.loads(pickle.dumps(ds))._page_cache) == 0


def test_build_dataloaders_propagates_train_seed(tmp_path: pathlib.Path):
    """Stage C1: train.seed drives train dataset RNG, PageGroupedSampler, and smoke_synthetic loader."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_script", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train.py")
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    samples = [
        {
            "key": f"p{i}",
            "image": np.full((64, 64), 255, dtype=np.uint8),
            "mask_u32": np.ones((64, 64), dtype=np.uint32),
            "interline": 20.0,
            "text_boxes": [],
            "text_strings": [],
            "slurs": [],
        }
        for i in range(6)
    ]
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()
    write_webdataset_shard(train_dir / "t.tar", samples)
    write_webdataset_shard(val_dir / "v.tar", samples[:2])

    cfg43 = {"model": {"num_classes": 24}, "data": {"tile_size": 64}, "train": {"seed": 43}}
    tr_loader, va_loader = train_mod._build_dataloaders(
        cfg=cfg43, train_dir=train_dir, val_dir=val_dir, batch_size=2, num_workers=0, smoke_synthetic=False, crops_per_page=2
    )
    assert tr_loader.dataset.seed == 43
    assert va_loader.dataset.seed == 42
    assert tr_loader.sampler is not None and tr_loader.sampler.generator is not None
    tr_loader2, _ = train_mod._build_dataloaders(
        cfg=cfg43, train_dir=train_dir, val_dir=val_dir, batch_size=2, num_workers=0, smoke_synthetic=False, crops_per_page=2
    )
    assert list(tr_loader.sampler) == list(tr_loader2.sampler)

    smoke_tr, _ = train_mod._build_dataloaders(
        cfg=cfg43, train_dir=None, val_dir=None, batch_size=2, num_workers=0, smoke_synthetic=True
    )
    assert smoke_tr.generator is not None


def test_out_of_alphabet_id_decodes_to_replacement_char():
    """U-17 (L3): both decoders agree on ids outside the alphabet."""
    from dieza_unet_v7.data.dataset import decode_text_ctc

    assert decode_text_ctc([9999]) == "\ufffd"


def test_validation_crops_cover_page_margins(tmp_path: pathlib.Path):
    """Validation must see the left margin (clefs, signatures), stay fixed, and avoid blank bottoms."""
    mask = np.ones((900, 700), dtype=np.uint32)
    mask[100:400] = 2  # music only in the upper part
    samples = [
        {
            "key": f"p{i}", "image": np.full(mask.shape, 255, dtype=np.uint8), "mask_u32": mask,
            "interline": 20.0, "text_boxes": [], "text_strings": [], "slurs": [],
        }
        for i in range(40)
    ]
    tar = write_webdataset_shard(tmp_path / "v.tar", samples)
    ds = ChoralOmrDataset(tar, tile_size=256, rare_crop_prob=0.0, augment=False)
    pos = [ds._grid_crop_origin(mask, np.random.default_rng(i)) for i in range(40)]
    assert {x for _, x in pos} == {0, 222, 444}
    assert min(y for y, _ in pos) == 84 and max(y for y, _ in pos) == 160
    assert all(torch.equal(ds[i]["mask"], ds[i]["mask"]) for i in range(5))


def test_lowres_augmentation_softens_ink_but_keeps_labels() -> None:
    from dieza_unet_v7.data.augmentations import ScanAugmentor

    off = dict.fromkeys(
        ("p_rotate", "p_wave", "p_perspective", "p_morph", "p_blur", "p_jpeg", "p_vignette", "p_bleed",
         "p_dot_size", "p_staff_thick"), 0.0
    )
    img = np.full((97, 131), 255, dtype=np.uint8)
    img[40:44, 60:64] = 0  # augmentation dot
    mask = np.where(img == 0, np.uint32(1 << 18), np.uint32(1)).astype(np.uint32)

    out = ScanAugmentor(**off, p_lowres=1.0, lowres_scale_range=(0.4, 0.4), seed=1)(img, mask_u32=mask)
    assert out["image"].shape == img.shape
    assert np.array_equal(out["mask_u32"], mask)
    assert ((out["image"] > 30) & (out["image"] < 225)).sum() > 0
    assert out["image"][40:44, 60:64].mean() < 160

    same = ScanAugmentor(**off, p_lowres=0.0, seed=1)(img, mask_u32=mask)
    assert np.array_equal(same["image"], img)


def test_dot_size_and_staff_thickness_vary_with_labels() -> None:
    """U-34: dots are redrawn at another diameter and staff lines get thicker; labels follow the ink."""
    off = dict.fromkeys(
        ("p_rotate", "p_wave", "p_perspective", "p_morph", "p_blur", "p_jpeg", "p_vignette", "p_bleed", "p_lowres"), 0.0
    )
    dot, staff, head = np.uint32(1 << 18), np.uint32(1 << 1), np.uint32(1 << 3)
    yy, xx = np.mgrid[:120, :160]
    mask = np.ones((120, 160), dtype=np.uint32)
    mask[[40, 41, 60, 61, 80, 81]] = staff
    mask[45:57, 50:65] = head
    mask[np.hypot(yy - 50.5, xx - 80.5) <= 5] = dot
    mask[np.hypot(yy - 50.5, xx - 1.5) <= 5] = dot  # cut by the tile edge
    img = np.where(mask == 1, 255, 0).astype(np.uint8)
    edge = mask[:, :10].copy()

    for scale in (0.6, 0.8, 1.1):
        aug = ScanAugmentor(**off, p_dot_size=1.0, dot_scale_range=(scale, scale), p_staff_thick=0.0, seed=1)
        out = aug(img, mask_u32=mask)
        new = out["mask_u32"]
        area = int((new[:, 10:] == dot).sum())
        ink = float((255 - out["image"][44:58, 74:88].astype(int)).sum()) / 255
        assert abs(ink - 80 * scale**2) < 8  # the source dot is 80 px of ink
        assert ink <= area < ink + 30
        assert np.array_equal(new[:, :10], edge)
        assert np.array_equal(new == staff, mask == staff) and np.array_equal(new == head, mask == head)
        assert set(np.unique(new).tolist()) == {1, int(dot), int(staff), int(head)}
        assert out["image"][new == 1].min() > 235

    out = ScanAugmentor(**off, p_dot_size=0.0, p_staff_thick=1.0, staff_extra_px=(2, 2), seed=1)(img, mask_u32=mask)
    assert (out["mask_u32"][:, 120] == staff).sum() == 12
    assert np.array_equal(out["mask_u32"] == head, mask == head) and np.array_equal(out["mask_u32"] == dot, mask == dot)
    assert np.array_equal(out["image"] == 0, out["mask_u32"] != 1)

    same = ScanAugmentor(**off, p_dot_size=0.0, p_staff_thick=0.0, seed=1)(img, mask_u32=mask)
    assert np.array_equal(same["image"], img) and np.array_equal(same["mask_u32"], mask)


def test_staccato_size_varies_apart_from_augmentation_dots() -> None:
    """U-34: staccato dots get their own diameter; accents of the same class are not touched."""
    off = dict.fromkeys(
        ("p_rotate", "p_wave", "p_perspective", "p_morph", "p_blur", "p_jpeg", "p_vignette", "p_bleed", "p_lowres"), 0.0
    )
    dot, accent = np.uint32(1 << 18), np.uint32(1 << 28)
    yy, xx = np.mgrid[:80, :120]
    mask = np.ones((80, 120), dtype=np.uint32)
    mask[np.hypot(yy - 40.5, xx - 90.5) <= 5] = dot
    mask[np.hypot(yy - 20, xx - 70) <= 3.5] = accent  # staccato
    mask[(abs(yy - 60) <= 1) & (abs(xx - 30) <= 7)] = accent  # tenuto
    img = np.where(mask == 1, 255, 0).astype(np.uint8)
    aug = ScanAugmentor(
        **off, p_dot_size=1.0, dot_scale_range=(0.6, 0.6), staccato_scale_range=(1.4, 1.4), p_staff_thick=0.0, seed=1
    )
    new = aug(img, mask_u32=mask)["mask_u32"]
    assert (new == dot).sum() < 50
    assert 60 < (new[:45] == accent).sum() < 110
    assert np.array_equal(new[50:], mask[50:])


_AUGMENT_ATTRS = (
    "max_rotate_deg",
    "p_rotate",
    "p_wave",
    "wave_amp_range",
    "p_perspective",
    "perspective_scale",
    "p_morph",
    "p_blur",
    "blur_sigma_range",
    "p_jpeg",
    "jpeg_quality_range",
    "p_vignette",
    "p_bleed",
    "p_lowres",
    "lowres_scale_range",
    "p_dot_size",
    "dot_scale_range",
    "staccato_scale_range",
    "p_staff_thick",
    "staff_extra_px",
)


def _augmentor_snapshot(aug: ScanAugmentor) -> dict[str, object]:
    return {name: getattr(aug, name) for name in _AUGMENT_ATTRS}


def test_build_scan_augmentor_defaults_and_overrides() -> None:
    expected = _augmentor_snapshot(ScanAugmentor())
    assert _augmentor_snapshot(build_scan_augmentor()) == expected
    assert _augmentor_snapshot(build_scan_augmentor({})) == expected
    assert _augmentor_snapshot(build_scan_augmentor({"augment": None})) == expected
    assert _augmentor_snapshot(build_scan_augmentor({"augment": {}})) == expected

    aug = build_scan_augmentor(
        {
            "augment": {
                "p_lowres": 0.2,
                "dot_scale_range": [0.5, 1.1],
                "staff_extra_px": [1, 3],
                "jpeg_quality_range": [40, 80],
                "p_dot_size": 1,
                "wave_amp_range": [0, 0],
            }
        }
    )
    assert aug.p_lowres == 0.2 and isinstance(aug.p_lowres, float)
    assert aug.p_dot_size == 1.0 and isinstance(aug.p_dot_size, float)
    assert aug.dot_scale_range == (0.5, 1.1) and isinstance(aug.dot_scale_range, tuple)
    assert all(isinstance(x, float) for x in aug.dot_scale_range)
    assert aug.wave_amp_range == (0.0, 0.0) and all(isinstance(x, float) for x in aug.wave_amp_range)
    assert aug.staff_extra_px == (1, 3) and isinstance(aug.staff_extra_px, tuple)
    assert all(type(x) is int for x in aug.staff_extra_px)
    assert aug.jpeg_quality_range == (40, 80) and isinstance(aug.jpeg_quality_range, tuple)
    assert all(type(x) is int for x in aug.jpeg_quality_range)
    for k, v in expected.items():
        if k not in {
            "p_lowres",
            "dot_scale_range",
            "staff_extra_px",
            "jpeg_quality_range",
            "p_dot_size",
            "wave_amp_range",
        }:
            assert getattr(aug, k) == v


@pytest.mark.parametrize(
    "data_cfg",
    [
        "not-a-mapping",
        {"augment": True},
        {"augment": ["p_lowres"]},
        {"augment": {"seed": 42}},
        {"augment": {"p_lowress": 0.2}},
        {"augment": {"p_blur": -0.1}},
        {"augment": {"p_blur": 1.1}},
        {"augment": {"p_blur": True}},
        {"augment": {"p_blur": float("nan")}},
        {"augment": {"max_rotate_deg": -1.0}},
        {"augment": {"perspective_scale": True}},
        {"augment": {"dot_scale_range": [0.5]}},
        {"augment": {"dot_scale_range": [0.5, 1.0, 1.2]}},
        {"augment": {"dot_scale_range": "0.5,1.0"}},
        {"augment": {"dot_scale_range": [1.2, 0.5]}},
        {"augment": {"dot_scale_range": [0.0, 1.0]}},
        {"augment": {"dot_scale_range": [True, 1.0]}},
        {"augment": {"lowres_scale_range": [0.0, 0.8]}},
        {"augment": {"lowres_scale_range": [0.4, 1.1]}},
        {"augment": {"blur_sigma_range": [0.0, 1.0]}},
        {"augment": {"staccato_scale_range": [-0.1, 1.0]}},
        {"augment": {"wave_amp_range": [-0.1, 1.0]}},
        {"augment": {"jpeg_quality_range": [38.5, 85]}},
        {"augment": {"jpeg_quality_range": [0, 85]}},
        {"augment": {"jpeg_quality_range": [38, 101]}},
        {"augment": {"staff_extra_px": [True, 2]}},
        {"augment": {"staff_extra_px": [-1, 2]}},
    ],
)
def test_build_scan_augmentor_rejects_invalid_config(data_cfg: object) -> None:
    with pytest.raises(ValueError):
        build_scan_augmentor(data_cfg)  # type: ignore[arg-type]


def test_build_dataloaders_forwards_yaml_augment_config(tmp_path: pathlib.Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_script", _REPO_ROOT / "scripts" / "train.py")
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    samples = [
        {
            "key": f"p{i}",
            "image": np.full((64, 64), 255, dtype=np.uint8),
            "mask_u32": np.ones((64, 64), dtype=np.uint32),
            "interline": 20.0,
            "text_boxes": [],
            "text_strings": [],
            "slurs": [],
        }
        for i in range(4)
    ]
    train_dir = tmp_path / "train"
    real_dir = tmp_path / "real"
    val_dir = tmp_path / "val"
    for d in (train_dir, real_dir, val_dir):
        d.mkdir()
    write_webdataset_shard(train_dir / "t.tar", samples)
    write_webdataset_shard(real_dir / "r.tar", samples[:2])
    write_webdataset_shard(val_dir / "v.tar", samples[:2])

    cfg = {
        "model": {"num_classes": 24},
        "data": {
            "tile_size": 64,
            "augment": {
                "p_lowres": 0.15,
                "dot_scale_range": [0.5, 1.1],
                "staccato_scale_range": [0.8, 1.25],
                "staff_extra_px": [1, 3],
            },
        },
        "train": {"seed": 7},
    }
    tr_loader, va_loader = train_mod._build_dataloaders(
        cfg=cfg,
        train_dir=train_dir,
        val_dir=val_dir,
        real_train_dir=real_dir,
        batch_size=2,
        num_workers=0,
        smoke_synthetic=False,
    )
    mixed = tr_loader.dataset
    assert mixed.synthetic_ds.augment is True
    assert mixed.real_ds.augment is True
    assert mixed.synthetic_ds.augmentor is not mixed.real_ds.augmentor
    for aug in (mixed.synthetic_ds.augmentor, mixed.real_ds.augmentor):
        assert aug.p_lowres == 0.15
        assert aug.dot_scale_range == (0.5, 1.1)
        assert aug.staccato_scale_range == (0.8, 1.25)
        assert aug.staff_extra_px == (1, 3)
        assert aug.p_staff_thick == ScanAugmentor().p_staff_thick
    assert va_loader.dataset.augment is False

    bad_cfg = {"model": {"num_classes": 24}, "data": {"tile_size": 64, "augment": {"bad_key": 1}}}
    with pytest.raises(ValueError, match="bad_key"):
        train_mod._build_dataloaders(
            cfg=bad_cfg,
            train_dir=train_dir,
            val_dir=val_dir,
            batch_size=2,
            num_workers=0,
            smoke_synthetic=False,
        )


def test_repo_yaml_configs_parse_with_build_scan_augmentor() -> None:
    import yaml

    cfg_dir = _REPO_ROOT / "configs"
    expected_defaults = _augmentor_snapshot(ScanAugmentor())
    explicit_configs = (
        "v7_5_multilabel_base.yaml",
        "v7_5_multilabel_large.yaml",
        "v7_8_multitask_large.yaml",
        "v8_0_realscan_large.yaml",
    )
    for name in explicit_configs:
        cfg = yaml.safe_load((cfg_dir / name).read_text(encoding="utf-8"))
        assert "augment" in cfg["data"], f"{name} missing data.augment"
        assert _augmentor_snapshot(build_scan_augmentor(cfg["data"])) == expected_defaults

    for name in ("v7_0_base_dropin.yaml", "v7_0_base_lowres.yaml", "v7_0_base_dots.yaml"):
        cfg = yaml.safe_load((cfg_dir / name).read_text(encoding="utf-8"))
        assert "augment" not in cfg["data"], f"historical {name} should stay untouched"
        assert _augmentor_snapshot(build_scan_augmentor(cfg["data"])) == expected_defaults
