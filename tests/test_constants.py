"""Verify dieza_unet_v7 class IDs stay pinned to the v6 baseline table and alphabet integrity."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dieza_unet_v7.constants import (
    CHAR_TO_ID,
    CHORAL_ALPHABET,
    CTC_BLANK,
    GEOM_CHANNELS,
    V6_CLASSES,
    V7_CLASSES,
)

EXPECTED_V6_CLASSES: tuple[str, ...] = (
    "BG",
    "Staff",
    "Ledger",
    "HeadBlack",
    "HeadHalf",
    "HeadWhole",
    "Stem",
    "Beam",
    "Flag",
    "Sharp",
    "Flat",
    "Natural",
    "RestLong",
    "RestQuarter",
    "RestShort",
    "ClefG",
    "ClefF",
    "Barline",
    "Dot",
    "KeySharp",
    "KeyFlat",
    "Timesig",
    "Text",
    "Other",
)


def test_v6_classes_match_baseline():
    assert len(V6_CLASSES) == 24
    assert len(set(V6_CLASSES)) == 24
    assert V6_CLASSES == EXPECTED_V6_CLASSES
    assert V7_CLASSES[:24] == V6_CLASSES
    assert len(V7_CLASSES) == 32
    assert len(set(V7_CLASSES)) == 32


def test_choral_alphabet_coverage_and_uniqueness():
    assert CHORAL_ALPHABET[0] == CTC_BLANK
    assert len(CHORAL_ALPHABET) == len(set(CHORAL_ALPHABET))
    assert len(CHAR_TO_ID) == len(CHORAL_ALPHABET)
    for required in [
        "ё", "Ё", "й", "ъ", "ѣ", "Ѣ", "і", "І", "ѳ", "Ѳ", "ѵ", "Ѵ",
        "Ґ", "ґ", "é", "ł", "š", "č", "ż", "ù", "-",
        "Œ", "œ", "Ÿ", "Đ", "đ", "Ő", "ő", "Ű", "ű",
        "Ā", "ā", "Ē", "ē", "Ī", "ī", "Ō", "ō", "Ū", "ū",
        "Ė", "ė", "Į", "į", "Ų", "ų", "Ģ", "ģ", "Ķ", "ķ", "Ļ", "ļ", "Ņ", "ņ", "Ŗ", "ŗ",
        "Ă", "ă", "Ș", "ș", "Ț", "ț", "Ĺ", "ĺ", "Ľ", "ľ", "Ŕ", "ŕ", "Ð", "ð",
        "¿", "¡", "·",
        "Α", "Ω", "α", "ω", "ς", "Ά", "Ώ", "ά", "ώ", "ΐ", "ΰ", "ϊ", "ϋ", "Ϊ", "Ϋ",
    ]:
        assert required in CHAR_TO_ID, f"Missing required glyph {required!r} in CHORAL_ALPHABET"
    for excluded in ("Ŵ", "ŵ", "Ŷ", "ŷ"):
        assert excluded not in CHAR_TO_ID, f"Excluded Welsh glyph {excluded!r} must not be in CHORAL_ALPHABET"
    assert CHORAL_ALPHABET[262] == "#", "Existing token IDs 0..262 must remain stable"


def test_geom_channels():
    assert len(GEOM_CHANNELS) == 8
    assert len(set(GEOM_CHANNELS)) == 8
    assert GEOM_CHANNELS == (
        "slur_start",
        "slur_end",
        "slur_start_dx",
        "slur_start_dy",
        "slur_end_dx",
        "slur_end_dy",
        "stem_up",
        "stem_down",
    )


if __name__ == "__main__":
    test_v6_classes_match_baseline()
    test_choral_alphabet_coverage_and_uniqueness()
    test_geom_channels()
    print(
        f"OK: V6={len(V6_CLASSES)}, V7={len(V7_CLASSES)}, "
        f"GEOM={len(GEOM_CHANNELS)}, ALPHABET={len(CHORAL_ALPHABET)} chars"
    )
