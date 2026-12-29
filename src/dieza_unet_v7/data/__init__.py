"""Data pipeline for dieza-unet-v7+: PDMX curation, Cyrillic XML injection, multi-label masks, scan augmentations, and WebDataset loading."""

from dieza_unet_v7.data.augmentations import ScanAugmentor
from dieza_unet_v7.data.dataset import (
    RARE_CLASS_BITMASK,
    ChoralOmrDataset,
    choral_collate_fn,
    decode_text_ctc,
    encode_text_ctc,
    read_webdataset_shard,
    write_webdataset_shard,
)
from dieza_unet_v7.data.masks import (
    V6_PRIORITY_ORDER,
    build_geom_targets,
    compress_u32_mask,
    compute_overlap_weights,
    decode_multilabel_u32,
    decompress_u32_mask,
    encode_multilabel_u32,
    project_u32_to_v6_u8,
)
from dieza_unet_v7.data.pdmx_filter import (
    HARD_FILTER_COLUMNS,
    HOLDOUT_BLOCKLIST_PATTERNS,
    assign_pdmx_strata,
    curate_pdmx,
    filter_pdmx_dataframe,
    is_blocklisted_row,
    normalize_composer_name,
    split_train_val_test,
    stratified_sample_pdmx,
)
from dieza_unet_v7.data.xml_cyrillic import (
    CHORAL_REMARKS,
    CHURCH_SLAVONIC_WORDS,
    EUROPEAN_LATIN_WORDS,
    RUSSIAN_MODERN_WORDS,
    WORD_BANKS,
    assert_valid_choral_text,
    inject_lyrics_into_musicxml,
    inject_mxl_file,
    validate_choral_text,
)

__all__ = [
    # xml_cyrillic
    "CHORAL_REMARKS",
    "CHURCH_SLAVONIC_WORDS",
    "EUROPEAN_LATIN_WORDS",
    # pdmx_filter
    "HARD_FILTER_COLUMNS",
    "HOLDOUT_BLOCKLIST_PATTERNS",
    # dataset
    "RARE_CLASS_BITMASK",
    "RUSSIAN_MODERN_WORDS",
    # masks
    "V6_PRIORITY_ORDER",
    "WORD_BANKS",
    "ChoralOmrDataset",
    # augmentations
    "ScanAugmentor",
    "assert_valid_choral_text",
    "assign_pdmx_strata",
    "build_geom_targets",
    "choral_collate_fn",
    "compress_u32_mask",
    "compute_overlap_weights",
    "curate_pdmx",
    "decode_multilabel_u32",
    "decode_text_ctc",
    "decompress_u32_mask",
    "encode_multilabel_u32",
    "encode_text_ctc",
    "filter_pdmx_dataframe",
    "inject_lyrics_into_musicxml",
    "inject_mxl_file",
    "is_blocklisted_row",
    "normalize_composer_name",
    "project_u32_to_v6_u8",
    "read_webdataset_shard",
    "split_train_val_test",
    "stratified_sample_pdmx",
    "validate_choral_text",
    "write_webdataset_shard",
]
