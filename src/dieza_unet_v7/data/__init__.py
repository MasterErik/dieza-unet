"""Data pipeline for dieza-unet-v7+: PDMX curation, Cyrillic XML injection, Verovio SVG rendering, multi-label masks, scan augmentations, and WebDataset loading."""

from dieza_unet_v7.data.augmentations import ScanAugmentor, build_scan_augmentor
from dieza_unet_v7.data.dataset import (
    RARE_CLASS_BITMASK,
    ChoralOmrDataset,
    PageGroupedSampler,
    choral_collate_fn,
    decode_text_ctc,
    encode_text_ctc,
    read_webdataset_shard,
    write_webdataset_shard,
)
from dieza_unet_v7.data.masks import (
    V6_PRIORITY_ORDER,
    V7_TO_V6_FOLD,
    build_geom_targets,
    compress_u32_mask,
    compute_overlap_weights,
    decode_multilabel_u32,
    decompress_u32_mask,
    encode_multilabel_u32,
    project_u32_to_v6_u8,
)
from dieza_unet_v7.data.pdmx_filter import (
    DEFAULT_STRATA_RATIOS,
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
from dieza_unet_v7.data.svg_renderer import (
    BUNDLED_MUSIC_FONTS,
    MUSIC_FONTS,
    TEXT_FONT_PRESETS,
    rasterize_svg_to_multilabel,
    render_musicxml_to_svgs,
    render_mxl_bytes_to_samples,
)
from dieza_unet_v7.data.xml_cyrillic import (
    CHORAL_REMARKS,
    CHURCH_SLAVONIC_WORDS,
    EUROPEAN_LATIN_WORDS,
    GREEK_CHORAL_WORDS,
    RUSSIAN_MODERN_WORDS,
    WORD_BANKS,
    assert_valid_choral_text,
    inject_lyrics_into_musicxml,
    inject_mxl_file,
    validate_choral_text,
)

# Backwards-compatible alias for Cyrillic/Church Slavonic injection
inject_cyrillic_into_musicxml = inject_lyrics_into_musicxml

__all__ = [
    # svg_renderer
    "BUNDLED_MUSIC_FONTS",
    # xml_cyrillic
    "CHORAL_REMARKS",
    "CHURCH_SLAVONIC_WORDS",
    # pdmx_filter
    "DEFAULT_STRATA_RATIOS",
    "EUROPEAN_LATIN_WORDS",
    "GREEK_CHORAL_WORDS",
    "HARD_FILTER_COLUMNS",
    "HOLDOUT_BLOCKLIST_PATTERNS",
    "MUSIC_FONTS",
    # dataset
    "RARE_CLASS_BITMASK",
    "RUSSIAN_MODERN_WORDS",
    "TEXT_FONT_PRESETS",
    # masks
    "V6_PRIORITY_ORDER",
    "V7_TO_V6_FOLD",
    "WORD_BANKS",
    "ChoralOmrDataset",
    "PageGroupedSampler",
    # augmentations
    "ScanAugmentor",
    "assert_valid_choral_text",
    "assign_pdmx_strata",
    "build_geom_targets",
    "build_scan_augmentor",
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
    "inject_cyrillic_into_musicxml",
    "inject_lyrics_into_musicxml",
    "inject_mxl_file",
    "is_blocklisted_row",
    "normalize_composer_name",
    "project_u32_to_v6_u8",
    "rasterize_svg_to_multilabel",
    "read_webdataset_shard",
    "render_musicxml_to_svgs",
    "render_mxl_bytes_to_samples",
    "split_train_val_test",
    "stratified_sample_pdmx",
    "validate_choral_text",
    "write_webdataset_shard",
]
