r"""Class definitions and choral text alphabet for dieza-unet-v7+.

Indices 0..23 MUST remain 1:1 compatible with C:\go\dieza-omr\go\internal\ml\constants.go.
"""

from __future__ import annotations

# --- Phase 1 (v7.0 drop-in): exact 24 classes matching dieza-unet-v3/v6 ---
V6_CLASSES: tuple[str, ...] = (
    "BG",          # 0
    "Staff",       # 1
    "Ledger",      # 2
    "HeadBlack",   # 3
    "HeadHalf",    # 4
    "HeadWhole",   # 5
    "Stem",        # 6
    "Beam",        # 7
    "Flag",        # 8
    "Sharp",       # 9
    "Flat",        # 10
    "Natural",     # 11
    "RestLong",    # 12
    "RestQuarter", # 13
    "RestShort",   # 14
    "ClefG",       # 15
    "ClefF",       # 16
    "Barline",     # 17
    "Dot",         # 18
    "KeySharp",    # 19
    "KeyFlat",     # 20
    "Timesig",     # 21
    "Text",        # 22
    "Other",       # 23
)

# --- Phase 2+ (v7.5 Multi-Label Sigmoid): 24 base + 8 new musical/text classes ---
V7_EXTRA_CLASSES: tuple[str, ...] = (
    "Slur",          # 24 — fixes T-1, T-4, T-5, T-11, T-14, T-16, T-17, T-19, T-bass13
    "Tie",           # 25 — separates ties from phrasing slurs
    "Hairpin",       # 26 — cresc./dim. wedges
    "Dynamic",       # 27 — p, pp, mp, mf, f, ff, sf (fixes T-10, T-23)
    "Accent",        # 28 — >, ^, staccato, fermata (fixes T-6)
    "BarNumber",     # 29 — measure numbers & rehearsal marks
    "ClefC",         # 30 — alto/tenor C-clef
    "TextDiacritic", # 31 — dots/diacritics above text (fixes T-yo)
)

V7_CLASSES: tuple[str, ...] = V6_CLASSES + V7_EXTRA_CLASSES

# Rare / problem classes tracked in mIoU_rare checkpointing metric (BG always excluded)
RARE_TRACKED_CLASSES: tuple[str, ...] = (
    "Sharp",
    "Flat",
    "Natural",
    "Dot",
    "Flag",
    "Slur",
    "Tie",
    "Hairpin",
    "Dynamic",
    "Accent",
    "BarNumber",
    "ClefC",
    "TextDiacritic",
)

# Classes prioritized during 65% rare-class-centered cropping (includes Text so ordinary syllables are sampled, U-05)
RARE_CROP_CLASSES: tuple[str, ...] = RARE_TRACKED_CLASSES + ("Text",)

# --- Phase 2 (Head 2): Geometry & Association channels (8 ch, U-14) ---
GEOM_CHANNELS: tuple[str, ...] = (
    "slur_start",     # 0: gaussian heatmap of slur/tie start endpoints
    "slur_end",       # 1: gaussian heatmap of slur/tie end endpoints
    "slur_start_dx",  # 2: dx = (target_start_x - start_x) / TARGET_INTERLINE
    "slur_start_dy",  # 3: dy = (target_start_y - start_y) / TARGET_INTERLINE
    "slur_end_dx",    # 4: dx = (target_end_x - end_x) / TARGET_INTERLINE
    "slur_end_dy",    # 5: dy = (target_end_y - end_y) / TARGET_INTERLINE
    "stem_up",        # 6: upward-stem membership (fixes T-7, T-12, T-13)
    "stem_down",      # 7: downward-stem membership
)

# --- Phase 3 (Head 3): Dedicated choral OCR alphabet (no byte-fallback!) ---
# Index 0 is reserved for CTC blank (<blank>).
CTC_BLANK = "<blank>"
TEXT_UNK = "<unk>"

_CYRILLIC_MODERN = (
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
)
_CYRILLIC_ARCHAIC = "ѢѣІіѲѳѴѵЅѕЄєЇїЎў"
_LATIN_BASIC = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_LATIN_DIACRITICS = (
    "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØÙÚÛÜÝÞß"
    "àáâãäåæçèéêëìíîïñòóôõöøùúûüýþÿ"
    "ĄąĆćČčĎďĘęĚěŁłŃńŇňŘřŚśŠšŤťŮůŹźŻżŽž"
)
_DIGITS_AND_PUNCT = '0123456789 -–—.,;:!?()\'"«»/+=№[]#'

CHORAL_ALPHABET: tuple[str, ...] = (
    CTC_BLANK,
    TEXT_UNK,
    *dict.fromkeys(
        _CYRILLIC_MODERN + _CYRILLIC_ARCHAIC + _LATIN_BASIC + _LATIN_DIACRITICS + _DIGITS_AND_PUNCT
    ),
)

CHAR_TO_ID: dict[str, int] = {ch: idx for idx, ch in enumerate(CHORAL_ALPHABET)}
ID_TO_CHAR: dict[int, str] = {idx: ch for idx, ch in enumerate(CHORAL_ALPHABET)}

TARGET_INTERLINE = 20.0
