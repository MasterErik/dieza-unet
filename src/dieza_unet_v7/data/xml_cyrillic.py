"""MusicXML (.xml / .mxl) lyric & remark injection for Russian, Church Slavonic, and European choral texts.

Preserves <syllabic> (single/begin/middle/end) and <extend/> melisma elements,
and validates every injected character against CHORAL_ALPHABET (zero <unk> leaks).
"""

from __future__ import annotations

import io
import pathlib
import zipfile
from collections.abc import Sequence

import numpy as np
from lxml import etree

from dieza_unet_v7.constants import CHAR_TO_ID, CTC_BLANK, TEXT_UNK

# ---------------------------------------------------------------------------
# Curated choral syllable banks (tuples of syllables forming authentic words)
# Every character is validated against CHORAL_ALPHABET at import time!
# ---------------------------------------------------------------------------

RUSSIAN_MODERN_WORDS: tuple[tuple[str, ...], ...] = (
    # 1-syllable words (with ё, й, ъ, ь)
    ("лёд",),
    ("мёд",),
    ("днём",),
    ("звёзд",),
    ("взлёт",),
    ("песнь",),
    ("день",),
    ("сень",),
    ("мир",),
    ("свет",),
    ("жизнь",),
    ("съезд",),
    ("май",),
    ("край",),
    ("пой",),
    ("вновь",),
    ("ночь",),
    ("тишь",),
    # 2-syllable words
    ("слё", "зы"),
    ("звёзд", "ный"),
    ("вёс", "ны"),
    ("по", "ёт"),
    ("мо", "ё"),
    ("жи", "вёт"),
    ("ти", "хий"),
    ("лёг", "кий"),
    ("тём", "ной"),
    ("но", "чью"),
    ("объ", "ять"),
    ("подъ", "ём"),
    ("льёт", "ся"),
    ("по", "ют"),
    ("сво", "ё"),
    ("зем", "лёй"),
    ("тёп", "лый"),
    ("ру", "чей"),
    ("люб", "ви"),
    ("вью", "га"),
    ("крыль", "я"),
    ("ружь", "ё"),
    ("ве", "тер"),
    ("серд", "це"),
    ("го", "лос"),
    ("сла", "ва"),
    ("Ёл", "ка"),
    ("Йо", "шкар"),
    # 3-syllable words
    ("ра", "до", "сти"),
    ("ве", "сё", "лый"),
    ("зе", "лё", "ный"),
    ("со", "ло", "вей"),
    ("ё", "лоч", "ка"),
    ("объ", "я", "тье"),
    ("разъ", "яс", "нить"),
    ("не", "бе", "са"),
    ("ро", "ди", "на"),
    ("у", "трен", "ний"),
    ("ве", "чер", "ний"),
    ("пе", "ни", "е"),
    ("слад", "ко", "е"),
    # 4-syllable words
    ("ра", "ду", "ет", "ся"),
    ("подъ", "ём", "ны", "е"),
    ("у", "те", "ше", "нье"),
    ("объ", "еди", "ни", "лись"),
    ("вдох", "но", "ве", "нье"),
)

CHURCH_SLAVONIC_WORDS: tuple[tuple[str, ...], ...] = (
    # Pre-1918 / Church Slavonic orthography covering ѣ, Ѣ, і, І, ѳ, Ѳ, ѵ, Ѵ, ъ
    # 1-syllable
    ("хлѣбъ",),
    ("свѣтъ",),
    ("пѣснь",),
    ("вѣкъ",),
    ("сѣнь",),
    ("міръ",),
    ("гласъ",),
    ("храмъ",),
    ("духъ",),
    ("Богъ",),
    ("царь",),
    ("да",),
    # 2-syllable
    ("мѵ", "ро"),
    ("вѣ", "ки"),
    ("вѣ", "ковъ"),
    ("свѣ", "тѣ"),
    ("рѣ", "ки"),
    ("цѣ", "лый"),
    ("дѣ", "ло"),
    ("свѣт", "лый"),
    ("Ѳо", "ма"),
    ("Ѳа", "воръ"),
    ("а", "ѳонъ"),
    ("сѵм", "волъ"),
    ("мі", "ромъ"),
    ("а", "минь"),
    ("сла", "ва"),
    ("Ѣсть", "ся"),
    ("Іо", "аннъ"),
    ("Ѵмнъ", "святъ"),
    # 3-syllable
    ("Вѣ", "ру", "ю"),
    ("Ѣ", "ди", "ный"),
    ("свѣ", "ти", "ся"),
    ("пѣ", "ні", "е"),
    ("ѳи", "мі", "амъ"),
    ("ка", "ѳи", "сма"),
    ("Гос", "по", "ди"),
    ("не", "бес", "нѣмъ"),
    ("Ѵ", "по", "стась"),
    ("І", "и", "сусъ"),
    ("Ѳе", "о", "доръ"),
    ("сі", "я", "ніе"),
    ("бла", "го", "дать"),
    # 4-syllable
    ("ми", "ло", "сті", "ю"),
    ("Ѳе", "о", "до", "ръ"),
    ("І", "и", "су", "се"),
    ("спа", "се", "ні", "я"),
    ("во", "скре", "се", "ніе"),
    ("мо", "ле", "ні", "емъ"),
    ("мѵ", "ро", "но", "сицъ"),
    ("благо", "слов", "ле", "ніе"),
    # Regional East-Slavic Cyrillic extension (Ґґ)
    ("ґрунтъ",),
    ("Ґре", "ки"),
)

EUROPEAN_LATIN_WORDS: tuple[tuple[str, ...], ...] = (
    # Covers é, è, ù, ł, š, č, ž, ż, ó, ö, ü, ä, ñ, ß
    # 1-syllable
    ("Più",),
    ("Łódź",),
    ("schön",),
    ("Fuß",),
    ("süß",),
    ("chór",),
    ("mère",),
    ("père",),
    ("nuit",),
    ("słup",),
    ("čest",),
    ("žár",),
    ("żal",),
    # 2-syllable
    ("dé", "jà"),
    ("ži", "vot"),
    ("čis", "tý"),
    ("šum", "ný"),
    ("ży", "cie"),
    ("rů", "že"),
    ("mó", "wi"),
    ("ü", "ber"),
    ("Nä", "he"),
    ("frè", "re"),
    ("sło", "wo"),
    ("pí", "seň"),
    ("hvěz", "da"),
    ("śpie", "wać"),
    ("l'é", "toile"),
    ("dol", "ce"),
    ("can", "to"),
    ("so", "ñó"),
    ("flü", "ster"),
    ("glän", "zen"),
    ("grö", "ßer"),
    ("où", "est"),
    # 3-syllable
    ("ma", "ña", "na"),
    ("é", "ter", "nel"),
    ("lu", "miè", "re"),
    ("šep", "ta", "ní"),
    ("člo", "vě", "če"),
    ("żo", "łnie", "rze"),
    ("fröh", "li", "che"),
    ("sü", "ße", "re"),
    ("gra", "zi", "a"),
    ("se", "ño", "ra"),
    ("mó", "wi", "my"),
    # 4-syllable
    ("can", "ta", "bi", "le"),
    ("es", "pres", "si", "vo"),
    ("ma", "ña", "ni", "ta"),
    ("é", "cla", "tan", "te"),
    ("fröh", "li", "che", "re"),
    # French (ŒœŸ), South Slavic (Đđ), Hungarian (ŐőŰű), Baltic (LV/LT),
    # Romanian (ĂăȘșȚț), Czech/Slovak (ĹĺĽľŔŕ), Icelandic/Faroese (Ðð), ES/CA (¿¡·)
    ("cœur",),
    ("Œu", "vre"),
    ("Ÿ", "ser"),
    ("đur", "đev"),
    ("Đa", "ko", "vo"),
    ("ő", "sz"),
    ("Ő", "si"),
    ("ű", "r"),
    ("Ű", "z"),
    ("Ā", "men"),
    ("ā", "rā"),
    ("Ē", "riks"),
    ("ē", "da"),
    ("Ī", "va"),
    ("ī", "ss"),
    ("Ō", "di"),
    ("ō", "la"),
    ("Ū", "de", "nis"),
    ("ū", "dens"),
    ("Ė", "jo"),
    ("ė", "d"),
    ("Į", "sta", "ta"),
    ("į", "e"),
    ("Ų", "kiai"),
    ("ų", "ū"),
    ("Ģ", "ir", "ts"),
    ("ģ", "i", "me", "ne"),
    ("Ķ", "er", "s"),
    ("ķ", "i", "rs"),
    ("Ļ", "au", "dis"),
    ("ļ", "o", "ti"),
    ("Ņ", "e", "m"),
    ("ņ", "e", "mt"),
    ("Ŗ", "a", "d"),
    ("ŗ", "i"),
    ("Ă", "s"),
    ("ă", "t"),
    ("Ș", "i"),
    ("ș", "i"),
    ("Ț", "a", "ră"),
    ("ț", "a"),
    ("Ĺ", "u", "bi"),
    ("ĺ", "n"),
    ("Ľ", "ud"),
    ("ľ", "u", "dia"),
    ("Ŕ", "u", "ta"),
    ("ŕ", "t"),
    ("Ð", "ó"),
    ("ð", "i"),
    ("¿Qué?",),
    ("¡Vi", "va!"),
    ("a·la",),
)

GREEK_CHORAL_WORDS: tuple[tuple[str, ...], ...] = (
    # Covers monotonic Greek Α..Ω, α..ω, ς, ΆΈΉΊΌΎΏ, άέήίόύώ, ΐΰϊϋΪΫ
    ("Κύ", "ρι", "ε"),
    ("ε", "λέ", "η", "σον"),
    ("Α", "μήν"),
    ("Δό", "ξα"),
    ("Ά", "γι", "ος"),
    ("Ω", "σαν", "νά"),
    ("Ι", "η", "σούς"),
    ("Χρι", "στός"),
    ("Πνεύ", "μα"),
    ("Θε", "ός"),
    ("Φως",),
    ("Ζω", "ή"),
    ("Σο", "φί", "α"),
    ("Ψαλ", "μός"),
    ("Χαί", "ρε"),
    ("Πα", "τήρ"),
    ("Μή", "τηρ"),
    ("Νυν",),
    ("Τι", "μή"),
    ("Λό", "γος"),
    ("Ύ", "μνος"),
    ("Έ", "λε", "ος"),
    ("Ή", "χος"),
    ("Ό", "ρθρος"),
    ("Ί", "δι", "ος"),
    ("Βα", "σι", "λεύς"),
    ("Γα", "λή", "νη"),
    ("Ξέ", "νος"),
    ("Ρή", "μα"),
    ("Ει", "ρή", "νη"),
    ("Α", "γά", "πη"),
    ("Ζέ", "σις"),
    ("ΐ", "α"),
    ("πρα", "ΰς"),
    ("ϊ", "δού"),
    ("ϋ", "μνος"),
    ("Ϊ", "δε"),
    ("Ϋ", "δα"),
    ("Ώ", "ρα"),
    ("Η", "μέ", "ρα"),
    ("Ο", "υ", "ρα", "νός"),
    ("Υ", "ι", "ός"),
    ("βα", "σι", "λεί", "α"),
    ("ζω", "ή"),
    ("κύ", "ρι", "ε"),
    ("ψυ", "χή"),
    ("α", "ιώ", "να"),
)

CHORAL_REMARKS: tuple[str, ...] = (
    "Lento",
    "Più mosso",
    "poco rit.",
    "leggiero",
    "a tempo",
    "Tutti",
    "Bar.",
    "op. 44 № 4",
    "12 B",
    "Andante",
    "Adagio",
    "Allegro ma non troppo",
    "dolce",
    "espressivo",
    "cresc.",
    "dim.",
    "molto rit.",
    "sempre p",
    "Сдержанно",
    "Протяжно",
    "Спокойно",
    "Не спеша",
    "Светло",
)

WORD_BANKS: dict[str, tuple[tuple[str, ...], ...]] = {
    "russian": RUSSIAN_MODERN_WORDS,
    "slavonic": CHURCH_SLAVONIC_WORDS,
    "european": EUROPEAN_LATIN_WORDS,
    "greek": GREEK_CHORAL_WORDS,
}

_FORBIDDEN_TOKENS: frozenset[str] = frozenset({CTC_BLANK, TEXT_UNK})


def validate_choral_text(text: str) -> bool:
    """Return True iff every character of ``text`` is a valid glyph in CHORAL_ALPHABET."""
    if not text:
        return True
    for ch in text:
        if ch in _FORBIDDEN_TOKENS or ch not in CHAR_TO_ID:
            return False
    return True


def assert_valid_choral_text(text: str) -> None:
    """Raise ValueError if ``text`` contains any character outside CHORAL_ALPHABET."""
    bad = [ch for ch in text if ch in _FORBIDDEN_TOKENS or ch not in CHAR_TO_ID]
    if bad:
        raise ValueError(f"Characters outside CHORAL_ALPHABET in {text!r}: {bad!r}")


def _validate_all_banks() -> None:
    for words in WORD_BANKS.values():
        for word in words:
            for syl in word:
                assert_valid_choral_text(syl)
    for remark in CHORAL_REMARKS:
        assert_valid_choral_text(remark)


_validate_all_banks()


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(elem: etree._Element, local: str) -> etree._Element | None:
    for child in elem:
        if isinstance(child.tag, str) and _local_name(child.tag) == local:
            return child
    return None


def _pick_syllables_for_span(
    span_len: int,
    bank_words: Sequence[tuple[str, ...]],
    rng: np.random.Generator,
) -> list[str]:
    """Select exactly ``span_len`` authentic syllables from ``bank_words``."""
    exact = [w for w in bank_words if len(w) == span_len]
    if exact:
        return list(exact[int(rng.integers(0, len(exact)))])

    # Assemble by concatenating words whose lengths sum to span_len
    result: list[str] = []
    remaining = span_len
    by_len: dict[int, list[tuple[str, ...]]] = {}
    for w in bank_words:
        by_len.setdefault(len(w), []).append(w)
    avail_lens = sorted(by_len.keys(), reverse=True)

    while remaining > 0:
        candidates = [l for l in avail_lens if l <= remaining]
        if candidates:
            chosen_len = candidates[int(rng.integers(0, len(candidates)))]
            pool = by_len[chosen_len]
            word = pool[int(rng.integers(0, len(pool)))]
            result.extend(word)
            remaining -= chosen_len
        else:
            # Fallback: slice longest word
            pool = by_len[avail_lens[-1]]
            word = pool[int(rng.integers(0, len(pool)))]
            result.extend(word[:remaining])
            remaining = 0

    return result[:span_len]


def _choose_bank_name(mode: str, rng: np.random.Generator) -> str:
    if mode in WORD_BANKS:
        return mode
    if mode == "mixed":
        # 45% modern Russian, 25% Church Slavonic, 20% European Latin, 10% Greek
        p = float(rng.random())
        if p < 0.45:
            return "russian"
        if p < 0.70:
            return "slavonic"
        if p < 0.90:
            return "european"
        return "greek"
    raise ValueError(
        f"Unknown injection mode {mode!r}; expected 'mixed', 'russian', 'slavonic', 'european', or 'greek'"
    )


def _inject_into_xml_tree(
    xml_bytes: bytes,
    mode: str = "mixed",
    seed: int = 42,
    inject_remarks: bool = True,
) -> tuple[bytes, list[dict]]:
    parser = etree.XMLParser(remove_blank_text=False, resolve_entities=False)
    root = etree.fromstring(xml_bytes, parser=parser)
    rng = np.random.default_rng(seed)

    # Collect lyric streams grouped by (part_id, voice_id, lyric_number)
    streams: dict[tuple[str, str, str], list[dict]] = {}
    remark_nodes: list[dict] = []

    for part in root:
        if not isinstance(part.tag, str) or _local_name(part.tag) != "part":
            continue
        part_id = part.get("id", "P1")
        for measure in part:
            if not isinstance(measure.tag, str) or _local_name(measure.tag) != "measure":
                continue
            measure_num = measure.get("number", "")
            for elem in measure:
                if not isinstance(elem.tag, str):
                    continue
                lname = _local_name(elem.tag)
                if lname == "note":
                    voice_el = _find_child(elem, "voice")
                    voice_id = (voice_el.text or "1").strip() if voice_el is not None else "1"
                    for child in elem:
                        if isinstance(child.tag, str) and _local_name(child.tag) == "lyric":
                            text_el = _find_child(child, "text")
                            if text_el is None:
                                continue
                            syl_el = _find_child(child, "syllabic")
                            syllabic = (syl_el.text or "single").strip().lower() if syl_el is not None else "single"
                            has_extend = _find_child(child, "extend") is not None
                            lyric_num = child.get("number", "1")
                            streams.setdefault((part_id, voice_id, lyric_num), []).append(
                                {
                                    "lyric_el": child,
                                    "text_el": text_el,
                                    "part_id": part_id,
                                    "measure": measure_num,
                                    "voice": voice_id,
                                    "lyric_number": lyric_num,
                                    "syllabic": syllabic,
                                    "has_extend": has_extend,
                                    "original_text": text_el.text or "",
                                }
                            )
                elif inject_remarks and lname == "direction":
                    # Never inject remarks into a <direction> that also holds <dynamics> or <wedge>
                    # because Verovio merges <words>+<dynamics> into one <g class="dynam"><text> with PUA glyphs.
                    has_dynamics = any(
                        isinstance(dt.tag, str)
                        and _local_name(dt.tag) == "direction-type"
                        and (_find_child(dt, "dynamics") is not None or _find_child(dt, "wedge") is not None)
                        for dt in elem
                    )
                    if has_dynamics:
                        continue
                    for dt in elem:
                        if isinstance(dt.tag, str) and _local_name(dt.tag) == "direction-type":
                            words_el = _find_child(dt, "words")
                            if words_el is not None and (words_el.text or "").strip():
                                remark_nodes.append(
                                    {
                                        "words_el": words_el,
                                        "part_id": part_id,
                                        "measure": measure_num,
                                        "original_text": words_el.text or "",
                                    }
                                )

    records: list[dict] = []

    # Inject lyrics span-by-span while preserving <syllabic> and <extend/>
    for items in streams.values():
        # Partition stream into word spans respecting begin -> middle* -> end and single
        spans: list[list[dict]] = []
        current_span: list[dict] = []
        for item in items:
            syl_type = item["syllabic"]
            if syl_type == "begin":
                if current_span:
                    spans.append(current_span)
                current_span = [item]
            elif syl_type == "middle":
                if current_span:
                    current_span.append(item)
                else:
                    current_span = [item]
            elif syl_type == "end":
                if current_span:
                    current_span.append(item)
                    spans.append(current_span)
                    current_span = []
                else:
                    spans.append([item])
            else:  # "single" or unknown
                if current_span:
                    spans.append(current_span)
                    current_span = []
                spans.append([item])
        if current_span:
            spans.append(current_span)

        for span in spans:
            bank_name = _choose_bank_name(mode, rng)
            syllables = _pick_syllables_for_span(len(span), WORD_BANKS[bank_name], rng)
            for item, new_text in zip(span, syllables):
                assert_valid_choral_text(new_text)
                item["text_el"].text = new_text
                records.append(
                    {
                        "kind": "lyric",
                        "part_id": item["part_id"],
                        "measure": item["measure"],
                        "voice": item["voice"],
                        "lyric_number": item["lyric_number"],
                        "syllabic": item["syllabic"],
                        "has_extend": item["has_extend"],
                        "original_text": item["original_text"],
                        "text": new_text,
                        "bank": bank_name,
                    }
                )

    # Inject choral remarks into <direction><direction-type><words>
    for rnode in remark_nodes:
        new_remark = CHORAL_REMARKS[int(rng.integers(0, len(CHORAL_REMARKS)))]
        assert_valid_choral_text(new_remark)
        rnode["words_el"].text = new_remark
        records.append(
            {
                "kind": "words",
                "part_id": rnode["part_id"],
                "measure": rnode["measure"],
                "voice": "",
                "lyric_number": "",
                "syllabic": "",
                "has_extend": False,
                "original_text": rnode["original_text"],
                "text": new_remark,
                "bank": "remarks",
            }
        )

    out_xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8")
    return out_xml, records


def _find_mxl_rootfile(zf: zipfile.ZipFile) -> str:
    """Locate the primary MusicXML file inside a compressed .mxl archive."""
    names = zf.namelist()
    if "META-INF/container.xml" in names:
        container_bytes = zf.read("META-INF/container.xml")
        root = etree.fromstring(container_bytes)
        for elem in root.iter():
            if isinstance(elem.tag, str) and _local_name(elem.tag) == "rootfile":
                full_path = elem.get("full-path")
                if full_path and full_path in names:
                    return full_path
    # Fallback: first non-META-INF .xml / .musicxml entry
    for name in names:
        lower = name.lower()
        if not lower.startswith("meta-inf/") and (lower.endswith((".xml", ".musicxml"))):
            return name
    raise ValueError("No MusicXML rootfile found in .mxl archive.")


def inject_lyrics_into_musicxml(
    data: bytes,
    mode: str = "mixed",
    seed: int = 42,
    inject_remarks: bool = True,
    is_mxl: bool | None = None,
) -> tuple[bytes, list[dict]]:
    """Inject authentic choral lyrics into raw MusicXML (.xml) or zipped (.mxl) bytes.

    Returns:
        (modified_bytes, injected_records)
        - modified_bytes preserves container format (.mxl zip stays .mxl zip; .xml stays .xml).
        - Every injected text string is guaranteed to contain only CHORAL_ALPHABET characters.
    """
    if is_mxl is None:
        is_mxl = zipfile.is_zipfile(io.BytesIO(data))

    if not is_mxl:
        return _inject_into_xml_tree(data, mode=mode, seed=seed, inject_remarks=inject_remarks)

    in_buf = io.BytesIO(data)
    out_buf = io.BytesIO()
    with zipfile.ZipFile(in_buf, "r") as zin:
        rootfile = _find_mxl_rootfile(zin)
        orig_xml = zin.read(rootfile)
        modified_xml, records = _inject_into_xml_tree(
            orig_xml, mode=mode, seed=seed, inject_remarks=inject_remarks
        )
        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                if info.filename == rootfile:
                    zout.writestr(info.filename, modified_xml)
                else:
                    zout.writestr(info, zin.read(info.filename))

    return out_buf.getvalue(), records


def inject_mxl_file(
    in_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    mode: str = "mixed",
    seed: int = 42,
    inject_remarks: bool = True,
) -> list[dict]:
    """Read an .xml or .mxl file, inject choral lyrics/remarks, and write the result."""
    src = pathlib.Path(in_path)
    dst = pathlib.Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    is_mxl = src.suffix.lower() == ".mxl" or zipfile.is_zipfile(io.BytesIO(raw))
    modified, records = inject_lyrics_into_musicxml(
        raw, mode=mode, seed=seed, inject_remarks=inject_remarks, is_mxl=is_mxl
    )
    dst.write_bytes(modified)
    return records
