"""Tests for the Verovio + resvg_py Multi-Label SVG renderer and PDMX shard builder."""

from __future__ import annotations

import io
import json
import pathlib
import sys
import tarfile
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from dieza_unet_v7.constants import (
    CHAR_TO_ID,
    CHORAL_ALPHABET,
    TARGET_INTERLINE,
    TEXT_UNK,
    V7_CLASSES,
)
from dieza_unet_v7.data import (
    ChoralOmrDataset,
    choral_collate_fn,
    compute_overlap_weights,
    inject_cyrillic_into_musicxml,
    rasterize_svg_to_multilabel,
    read_webdataset_shard,
    render_musicxml_to_svgs,
    render_mxl_bytes_to_samples,
    validate_choral_text,
    write_webdataset_shard,
)

CLASS_TO_ID = {name: idx for idx, name in enumerate(V7_CLASSES)}


def _build_rich_choral_musicxml(cyrillic_lyrics: bool = True) -> bytes:
    """Build a valid multi-voice MusicXML score exercising V6 + V7 classes & Cyrillic/Church Slavonic lyrics."""
    if cyrillic_lyrics:
        l1, l2, l3, l4, l5, l6, l7 = "слё", "зы", "хлѣбъ", "Ѳе", "о", "до", "ръ"
    else:
        l1, l2, l3, l4, l5, l6, l7 = "La", "la", "do", "mi", "ne", "de", "us"

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Alto</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>C</sign><line>3</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><words>Lento</words></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><dynamics><f/></dynamics></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><wedge type="crescendo"/></direction-type>
      </direction>
      <!-- Voice 1: stems UP -->
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>1</duration><voice>1</voice><type>eighth</type><stem>up</stem>
        <beam number="1">begin</beam>
        <notations>
          <slur type="start" number="1"/>
          <articulations><staccato/><accent/></articulations>
        </notations>
        <lyric number="1"><syllabic>begin</syllabic><text>{l1}</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><alter>1</alter><octave>4</octave></pitch>
        <duration>1</duration><voice>1</voice><type>eighth</type>
        <accidental>sharp</accidental><stem>up</stem>
        <beam number="1">end</beam>
        <notations><slur type="stop" number="1"/></notations>
        <lyric number="1"><syllabic>end</syllabic><text>{l2}</text></lyric>
      </note>
      <note>
        <pitch><step>E</step><alter>-1</alter><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>quarter</type>
        <accidental>flat</accidental><stem>up</stem>
        <notations><tied type="start"/><fermata/></notations>
        <lyric number="1"><syllabic>single</syllabic><text>{l3}</text></lyric>
      </note>
      <direction placement="below">
        <direction-type><wedge type="stop"/></direction-type>
      </direction>
      <note>
        <pitch><step>E</step><alter>-1</alter><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice><type>half</type><stem>up</stem>
        <notations><tied type="stop"/></notations>
      </note>
      <!-- Voice 2: stems DOWN -->
      <backup><duration>8</duration></backup>
      <note>
        <pitch><step>G</step><octave>3</octave></pitch>
        <duration>2</duration><voice>2</voice><type>quarter</type><stem>down</stem>
      </note>
      <note>
        <pitch><step>A</step><octave>3</octave></pitch>
        <duration>2</duration><voice>2</voice><type>quarter</type>
        <accidental>natural</accidental><stem>down</stem>
      </note>
      <note>
        <pitch><step>F</step><octave>3</octave></pitch>
        <duration>4</duration><voice>2</voice><type>half</type><stem>down</stem>
      </note>
    </measure>
    <measure number="2">
      <direction placement="below">
        <direction-type><dynamics><p/></dynamics></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>quarter</type><stem>up</stem>
        <lyric number="1"><syllabic>begin</syllabic><text>{l4}</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>quarter</type><stem>up</stem>
        <lyric number="1"><syllabic>middle</syllabic><text>{l5}</text></lyric>
      </note>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>quarter</type><stem>down</stem>
        <lyric number="1"><syllabic>middle</syllabic><text>{l6}</text></lyric>
      </note>
      <note>
        <pitch><step>F</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>quarter</type><stem>down</stem>
        <lyric number="1"><syllabic>end</syllabic><text>{l7}</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    return xml.encode("utf-8")


def _wrap_mxl(xml_bytes: bytes, root_name: str = "score.xml") -> bytes:
    container = f"""<?xml version="1.0" encoding="UTF-8"?>
<container>
  <rootfiles>
    <rootfile full-path="{root_name}"/>
  </rootfiles>
</container>
""".encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("META-INF/container.xml", container)
        zf.writestr(root_name, xml_bytes)
    return buf.getvalue()


def _bit_count(mask_u32: np.ndarray, class_name: str) -> int:
    bit = np.uint32(1) << np.uint32(CLASS_TO_ID[class_name])
    return int(np.count_nonzero((mask_u32 & bit) != 0))


@pytest.mark.parametrize(
    ("font", "text_font"),
    [
        ("Leipzig", "Times New Roman"),
        ("Bravura", "Georgia italic"),
    ],
)
def test_render_and_rasterize_multilabel_across_fonts(font: str, text_font: str):
    xml_bytes = _build_rich_choral_musicxml(cyrillic_lyrics=True)
    svgs = render_musicxml_to_svgs(
        xml_bytes,
        font=font,
        scale=100,
        spacing_staff=12,
        max_pages=2,
        text_font=text_font,
    )
    assert len(svgs) == 1
    assert b"<svg" in svgs[0]

    res = rasterize_svg_to_multilabel(svgs[0], dpi_scale=1.0, normalize_interline=True)
    img = res["image"]
    mask_u32 = res["mask_u32"]
    slurs = res["slurs"]
    stem_up = res["stem_up_mask"]
    stem_down = res["stem_down_mask"]
    text_boxes = res["text_boxes"]
    interline_px = res["interline_px"]

    assert img.ndim == 2 and img.dtype == np.uint8
    assert mask_u32.shape == img.shape and mask_u32.dtype == np.uint32
    assert stem_up.shape == img.shape and stem_up.dtype == np.bool_
    assert stem_down.shape == img.shape and stem_down.dtype == np.bool_

    # Interline normalization matches TargetIL = 20.0
    assert abs(interline_px - TARGET_INTERLINE) < 1.0, f"Expected interline ~20.0, got {interline_px}"

    # Verify non-zero pixels for required classes (V6 + V7)
    for cls_name in (
        "Staff",
        "HeadBlack",
        "HeadHalf",
        "Stem",
        "Beam",
        "Sharp",
        "Flat",
        "Natural",
        "Barline",
        "Timesig",
        "Slur",
        "Tie",
        "Hairpin",
        "Dynamic",
        "Accent",
        "ClefC",
        "Text",
        "TextDiacritic",
    ):
        assert _bit_count(mask_u32, cls_name) > 0, f"Expected non-zero pixels for {cls_name} (font={font})"

    # Verify Head 1 separates Dynamic (27) from Text (22)
    dyn_bit = np.uint32(1) << np.uint32(CLASS_TO_ID["Dynamic"])
    txt_bit = np.uint32(1) << np.uint32(CLASS_TO_ID["Text"])
    assert np.count_nonzero((mask_u32 & dyn_bit) != 0) > 0
    assert np.count_nonzero(((mask_u32 & dyn_bit) != 0) & ((mask_u32 & txt_bit) == 0)) > 0

    # Verify multi-label overlaps (popcount >= 2 on foreground bits 1..31)
    overlap_w = compute_overlap_weights(mask_u32, overlap_weight=3.0)
    assert int(np.count_nonzero(overlap_w > 1.5)) > 0, "Expected multi-label overlap pixels (popcount >= 2)"

    # Verify slur & tie endpoints + target notehead association
    assert len(slurs) >= 2
    kinds = {s["kind"] for s in slurs}
    assert "slur" in kinds and "tie" in kinds
    h, w = img.shape
    for s in slurs:
        for key in ("start_xy", "end_xy", "target_start_xy", "target_end_xy", "start", "end", "start_note", "end_note"):
            assert key in s
            px, py = s[key]
            assert 0.0 <= px < w and 0.0 <= py < h

    # Verify stem_up and stem_down separation
    assert int(stem_up.sum()) > 0
    assert int(stem_down.sum()) > 0
    assert not np.array_equal(stem_up, stem_down)
    # Every stem_up and stem_down pixel should belong to the Stem layer
    stem_bit = np.uint32(1) << np.uint32(CLASS_TO_ID["Stem"])
    stem_layer = (mask_u32 & stem_bit) != 0
    assert np.all(stem_layer[stem_up])
    assert np.all(stem_layer[stem_down])

    # Verify exact Cyrillic & Church Slavonic text boxes extracted from SVG DOM
    extracted_texts = {tb["text"] for tb in text_boxes}
    for expected in ("слё", "зы", "хлѣбъ", "Ѳе", "о", "до", "ръ"):
        assert expected in extracted_texts, f"Missing lyric {expected!r} in {extracted_texts}"
    # Verify dynamic strings also extracted
    dyn_texts = {tb["text"] for tb in text_boxes if tb["kind"] == "dynamic"}
    assert "f" in dyn_texts and "p" in dyn_texts


def test_cyrillic_injection_and_webdataset_roundtrip(tmp_path: pathlib.Path):
    base_xml = _build_rich_choral_musicxml(cyrillic_lyrics=False)
    injected_xml, records = inject_cyrillic_into_musicxml(base_xml, mode="mixed", seed=17)
    assert len(records) >= 7
    injected_texts = [r["text"] for r in records if r["kind"] == "lyric"]
    for t in injected_texts:
        assert validate_choral_text(t)

    # Render directly from injected MusicXML (and also zipped .mxl) into WebDataset samples
    mxl_bytes = _wrap_mxl(injected_xml)
    samples = render_mxl_bytes_to_samples(
        mxl_bytes,
        score_id="choral_test_001",
        rng=np.random.default_rng(123),
        inject_cyrillic_prob=0.0,  # already injected above
        max_pages=2,
    )
    assert len(samples) == 1
    sample = samples[0]
    assert sample["image"].dtype == np.uint8
    assert sample["mask_u32"].dtype == np.uint32
    assert len(sample["text_boxes"]) == len(sample["text_strings"]) > 0
    # Verify injected Cyrillic/Slavonic/European lyrics survived into sample text_strings
    assert any(t in sample["text_strings"] for t in injected_texts)

    # Also test inject_cyrillic_prob=1.0 inside render_mxl_bytes_to_samples
    samples2 = render_mxl_bytes_to_samples(
        _wrap_mxl(_build_rich_choral_musicxml(cyrillic_lyrics=False)),
        score_id="choral_test_002",
        rng=np.random.default_rng(99),
        inject_cyrillic_prob=1.0,
        max_pages=2,
    )
    assert len(samples2) == 1

    # Roundtrip into write_webdataset_shard -> ChoralOmrDataset -> choral_collate_fn
    tar_path = tmp_path / "verovio_roundtrip.tar"
    write_webdataset_shard(tar_path, samples + samples2)
    loaded = read_webdataset_shard(tar_path)
    assert len(loaded) == 2

    ds = ChoralOmrDataset(tar_path, tile_size=512, rare_crop_prob=0.65, multilabel=True, augment=True, seed=42)
    assert len(ds) == 2
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=choral_collate_fn)
    batch = next(iter(loader))

    assert batch["image"].shape == (2, 1, 512, 512)
    assert batch["mask"].shape == (2, 32, 512, 512)
    assert batch["overlap_weight"].shape == (2, 512, 512)
    assert batch["geom"].shape == (2, 8, 512, 512)
    assert batch["geom_mask"].shape == (2, 2, 512, 512)
    assert float(batch["overlap_weight"].max()) == 3.0

    # Verify CTC targets pass cleanly through torch.nn.CTCLoss (zero <unk>, zero blank in targets)
    n_boxes = batch["text_boxes"].shape[0]
    assert n_boxes > 0
    assert (batch["text_targets"] > 0).all()
    assert (batch["text_targets"] != CHAR_TO_ID[TEXT_UNK]).all()
    t_steps = 32
    logits = torch.randn(t_steps, n_boxes, len(CHORAL_ALPHABET), requires_grad=True)
    log_probs = torch.log_softmax(logits, dim=-1)
    in_lens = torch.full((n_boxes,), t_steps, dtype=torch.long)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        log_probs, batch["text_targets"], in_lens, batch["text_target_lengths"]
    )
    assert torch.isfinite(loss)


def test_prepare_pdmx_build_shards_mode(tmp_path: pathlib.Path):
    import prepare_pdmx

    mxl_good_1 = _wrap_mxl(_build_rich_choral_musicxml(cyrillic_lyrics=True))
    mxl_good_2 = _wrap_mxl(_build_rich_choral_musicxml(cyrillic_lyrics=False))
    mxl_bad = b"NOT A VALID MXL OR XML PAYLOAD <<<"

    # Create a compressed mxl.tar.gz with leading './mxl/' and 'mxl/' prefix variations
    tar_gz = tmp_path / "mxl.tar.gz"
    with tarfile.open(tar_gz, "w:gz") as tf:
        for name, payload in (
            ("./mxl/0/score_a.mxl", mxl_good_1),
            ("mxl/1/score_b.mxl", mxl_good_2),
            ("mxl/2/broken.mxl", mxl_bad),
            ("mxl/9/unlisted.mxl", mxl_good_1),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    manifest_csv = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {"song_id": "s1", "mxl": "0/score_a.mxl", "split": "train"},
            {"song_id": "s2", "mxl": "./mxl/1/score_b.mxl", "split": "val"},
            {"song_id": "s3", "mxl": "mxl/2/broken.mxl", "split": "test"},
        ]
    ).to_csv(manifest_csv, index=False)

    shards_out = tmp_path / "shards"
    rc = prepare_pdmx.main(
        [
            "--build-shards",
            "--manifest",
            str(manifest_csv),
            "--mxl-tar",
            str(tar_gz),
            "--out-dir",
            str(shards_out),
            "--max-pages-per-score",
            "2",
            "--shard-size",
            "10",
            "--workers",
            "1",
            "--cyrillic-prob",
            "0.5",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    summary_path = shards_out / "build_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["matched_scores"] == 3
    assert summary["succeeded_scores"] == 2
    assert summary["failed_scores"] == 1
    assert summary["pages_by_split"]["train"] >= 1
    assert summary["pages_by_split"]["val"] >= 1
    assert len(summary["errors"]) == 1

    train_shard = shards_out / "train" / "train-000000.tar"
    val_shard = shards_out / "val" / "val-000000.tar"
    assert train_shard.exists()
    assert val_shard.exists()

    ds = ChoralOmrDataset([train_shard, val_shard], tile_size=512, multilabel=True, augment=False, seed=7)
    assert len(ds) >= 2
    item = ds[0]
    assert item["image"].shape == (1, 512, 512)
    assert item["mask"].shape == (32, 512, 512)


def test_pdmx_gate_fonts_smufl_mixed_dynamics_and_diacritics(tmp_path: pathlib.Path):
    """Regression coverage for U-01, U-02, U-03, U-07, U-27."""
    from dieza_unet_v7.data.svg_renderer import resolve_font_dirs

    # U-01: Vendored open-license TTF/OTF fonts resolve cleanly
    font_dirs = resolve_font_dirs()
    assert len(font_dirs) >= 1

    # U-03: Unavailable SMuFL font raises ValueError instead of silent fallback to Leipzig
    xml_basic = _build_rich_choral_musicxml(cyrillic_lyrics=True)
    with pytest.raises(ValueError, match="not installed"):
        render_musicxml_to_svgs(xml_basic, font="Leland")

    # U-01: Fail-fast when rendering non-empty <text> with empty font_dirs & skip_system_fonts=True
    svgs_basic = render_musicxml_to_svgs(xml_basic, font="Leipzig", text_font="Tinos")
    empty_dir = tmp_path / "empty_fonts"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="0 text ink pixels"):
        rasterize_svg_to_multilabel(
            svgs_basic[0],
            dpi_scale=1.0,
            normalize_interline=True,
            font_dirs=[empty_dir],
            skip_system_fonts=True,
        )

    # U-02 + U-07 + U-27: Mixed <words>+<dynamics>, rehearsal mark 'Ё', wide Cyrillic 'щщшшжж'
    mixed_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><rehearsal enclosure="rectangle">Ё</rehearsal></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><words>Più mosso</words></direction-type>
        <direction-type><dynamics><mf/></dynamics></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>half</type><stem>down</stem>
        <notations><slur type="start" number="1"/></notations>
        <lyric number="1"><syllabic>single</syllabic><text>щщшшжж</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>half</type><stem>down</stem>
        <notations><slur type="stop" number="1"/></notations>
        <lyric number="1"><syllabic>single</syllabic><text>ёжъ</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>
""".encode()

    svgs = render_musicxml_to_svgs(mixed_xml, font="Leipzig", text_font="Tinos")
    assert b"data-startid=" in svgs[0] and b"data-endid=" in svgs[0]
    assert b'data-n="1"' in svgs[0]

    res = rasterize_svg_to_multilabel(
        svgs[0],
        dpi_scale=1.0,
        normalize_interline=True,
        font_dirs=font_dirs,
        skip_system_fonts=True,
    )
    mask_u32 = res["mask_u32"]
    texts = {tb["text"] for tb in res["text_boxes"]}

    # U-27: Mixed <words>Più mosso + <dynamics><mf/> preserves BOTH text and Leipzig dynamic ink
    assert "Più mosso" in texts, f"Mixed words dropped: {texts}"
    assert "щщшшжж" in texts
    assert _bit_count(mask_u32, "Dynamic") > 0, "SMuFL mf glyph lost ink under skip_system_fonts=True"

    # U-07: TextDiacritic MUST NEVER paint blank paper (every pixel overlaps Text | Dynamic | BarNumber)
    dia_mask = (mask_u32 & (np.uint32(1) << np.uint32(CLASS_TO_ID["TextDiacritic"]))) != 0
    txt_union = (
        ((mask_u32 & (np.uint32(1) << np.uint32(CLASS_TO_ID["Text"]))) != 0)
        | ((mask_u32 & (np.uint32(1) << np.uint32(CLASS_TO_ID["Dynamic"]))) != 0)
        | ((mask_u32 & (np.uint32(1) << np.uint32(CLASS_TO_ID["BarNumber"]))) != 0)
    )
    assert int(dia_mask.sum()) > 0
    assert int((dia_mask & ~txt_union).sum()) == 0, "TextDiacritic painted blank paper outside Text|Dynamic|BarNumber"

    # U-02: Slur linked via @startid/@endid produces valid start/end targets
    assert len(res["slurs"]) >= 1
    assert res["slurs"][0].get("start_valid", True) and res["slurs"][0].get("end_valid", True)


def test_build_shards_survives_native_renderer_crash(tmp_path: pathlib.Path):
    """A chord degree without a value aborts Verovio natively; only that score may be lost."""
    import prepare_pdmx

    good = _build_rich_choral_musicxml(cyrillic_lyrics=False)
    good_text = good.decode("utf-8") if isinstance(good, bytes) else good
    harmony = (
        "<harmony><root><root-step>C</root-step></root><kind>dominant</kind>"
        "<degree><degree-value></degree-value><degree-alter>0</degree-alter>"
        "<degree-type>add</degree-type></degree></harmony><note"
    )
    crashing = good_text.replace("<note", harmony, 1)
    if isinstance(good, bytes):
        crashing = crashing.encode("utf-8")

    names = ["a", "crash", "b", "c"]
    tar_gz = tmp_path / "mxl.tar.gz"
    with tarfile.open(tar_gz, "w:gz") as tf:
        for name in names:
            payload = _wrap_mxl(crashing if name == "crash" else good)
            info = tarfile.TarInfo(name=f"mxl/{name}.mxl")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([{"song_id": n, "mxl": f"mxl/{n}.mxl", "split": "train"} for n in names]).to_csv(
        manifest, index=False
    )

    summary = prepare_pdmx.build_pdmx_shards(
        manifest, tar_gz, tmp_path / "shards", max_pages_per_score=1, workers=2, cyrillic_prob=0.0
    )

    assert summary["succeeded_scores"] == 3
    assert summary["failed_scores"] == 1
    assert summary["errors"][0]["score_id"].startswith("crash")
    assert "crashed" in summary["errors"][0]["error"]


def test_european_and_greek_text_normalization_diacritics_and_font_guard():
    from lxml import etree

    from dieza_unet_v7.data.svg_renderer import (
        _has_upper_diacritic,
        _inject_text_font_css,
        _normalize_text_for_choral,
    )

    assert _normalize_text_for_choral("„Hallo“ ‚Welt’ Şi Ţară") == '"Hallo" \'Welt\' Și Țară'

    for below_ch in "ȘșȚțĢģĶķĻļŅņŖŗĮįŲųᾳῃῳ":
        assert not _has_upper_diacritic(below_ch), f"{below_ch!r} must not be marked as upper diacritic"
    for upper_ch in "ŸŐőŰűĀāĖėĂăĹĺĽľŔŕΆάΈέώΐ":
        assert _has_upper_diacritic(upper_ch), f"{upper_ch!r} must be marked as upper diacritic"

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" class="definition-scale">'
        '<g class="syl"><text id="t_grk">Κύριε</text><text id="t_lat">schön</text></g>'
        '</svg>'
    )
    for bad_font in ("PT Serif", "Charis SIL"):
        patched = _inject_text_font_css(svg, text_font=bad_font)
        root = etree.fromstring(patched.encode("utf-8"))
        t_grk = root.xpath("//*[@id='t_grk']")[0]
        t_lat = root.xpath("//*[@id='t_lat']")[0]
        assert t_grk.get("font-family") == "'Tinos', 'DejaVu Serif', serif"
        assert bad_font in (t_lat.get("font-family") or "")


def test_fail_on_empty_text_isolated_from_dynamic_use_glyphs(tmp_path: pathlib.Path):
    """U-01 (M1): <g class='dynam'><use> glyphs must neither cause false positives nor mask 0-ink <text>."""
    from lxml import etree

    empty_dir = tmp_path / "empty_fonts"
    empty_dir.mkdir()

    # Valid dynamic-only SVG (<use> path, NO <text> anywhere) must NOT falsely raise
    xml_dyn_use = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below">
        <direction-type><dynamics><f/></dynamics></direction-type>
      </direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
    svg_use_root = etree.fromstring(render_musicxml_to_svgs(xml_dyn_use, font="Leipzig", text_font="Tinos")[0])
    # Strip <g class="mNum"> and <g class="label"> so ONLY <g class="dynam"><use> remains as text-like class
    for el in list(svg_use_root.iter()):
        cls = set((el.get("class") or "").split())
        if cls & {"mNum", "label", "labelAbbr"}:
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)
    svg_use_only = etree.tostring(svg_use_root, encoding="utf-8")
    res_use_only = rasterize_svg_to_multilabel(
        svg_use_only,
        dpi_scale=1.0,
        normalize_interline=True,
        font_dirs=[empty_dir],
        skip_system_fonts=True,
        fail_on_empty_text=True,
    )
    assert _bit_count(res_use_only["mask_u32"], "Dynamic") > 0

    # Adding <g class="dynam"><text>cresc.</text></g> alongside <g class="dynam"><use> MUST raise
    xml_dyn_text = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below">
        <direction-type><dynamics><f/></dynamics></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><dynamics><other-dynamics>cresc.</other-dynamics></dynamics></direction-type>
      </direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
    svg_dyn_text_root = etree.fromstring(
        render_musicxml_to_svgs(xml_dyn_text, font="Leipzig", text_font="Tinos")[0]
    )
    for el in list(svg_dyn_text_root.iter()):
        cls = set((el.get("class") or "").split())
        if cls & {"mNum", "label", "labelAbbr"}:
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)
    with pytest.raises(RuntimeError, match="Dynamic"):
        rasterize_svg_to_multilabel(
            etree.tostring(svg_dyn_text_root, encoding="utf-8"),
            dpi_scale=1.0,
            normalize_interline=True,
            font_dirs=[empty_dir],
            skip_system_fonts=True,
            fail_on_empty_text=True,
        )

    # <g class="mNum"><text>1</text></g> alongside <g class="dynam"><use> MUST raise mentioning BarNumber
    svg_mnum_root = etree.fromstring(render_musicxml_to_svgs(xml_dyn_use, font="Leipzig", text_font="Tinos")[0])
    for el in list(svg_mnum_root.iter()):
        cls = set((el.get("class") or "").split())
        if cls & {"label", "labelAbbr"}:
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)
    with pytest.raises(RuntimeError, match="BarNumber"):
        rasterize_svg_to_multilabel(
            etree.tostring(svg_mnum_root, encoding="utf-8"),
            dpi_scale=1.0,
            normalize_interline=True,
            font_dirs=[empty_dir],
            skip_system_fonts=True,
            fail_on_empty_text=True,
        )


def test_spanning_slurs_and_ties_on_page1_invalidate_distant_endpoints():
    """U-02 (H5): distant cross-system slur/tie endpoints on Page 1 must get valid=False."""
    import math

    from lxml import etree

    measures = []
    for m in range(1, 17):
        tie_s = '<tied type="start"/>' if m in (1, 3, 5, 7, 9, 11, 13, 15) else ""
        tie_e = '<tied type="stop"/>' if m in (2, 4, 6, 8, 10, 12, 14, 16) else ""
        slur_s = '<slur type="start" number="1"/>' if m in (2, 6, 10, 14) else ""
        slur_e = '<slur type="stop" number="1"/>' if m in (3, 7, 11, 15) else ""
        attrs = (
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        if m % 2 == 1:
            measures.append(
                f'<measure number="{m}">{attrs}'
                f'<note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice>'
                f"<type>half</type><notations>{tie_e}{slur_e}</notations></note>"
                f'<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice>'
                f"<type>half</type><notations>{tie_s}</notations></note></measure>"
            )
        else:
            measures.append(
                f'<measure number="{m}">'
                f'<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice>'
                f"<type>half</type><notations>{tie_e}</notations></note>"
                f'<note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice>'
                f"<type>half</type><notations>{slur_s}</notations></note></measure>"
            )

    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(measures)}</part></score-partwise>'
    ).encode()

    svgs = render_musicxml_to_svgs(xml, font="Leipzig", scale=100, page_width=1050, page_height=1000, max_pages=2)
    assert len(svgs) >= 1
    root = etree.fromstring(svgs[0])
    dom_classes = [
        set((el.get("class") or "").split())
        for el in root.iter()
        if (el.tag.rsplit("}", 1)[-1] == "g") and (set((el.get("class") or "").split()) & {"slur", "tie"})
    ]
    assert any("spanning" in c and "slur" in c for c in dom_classes)
    assert any("spanning" in c and "tie" in c for c in dom_classes)

    res = rasterize_svg_to_multilabel(svgs[0], dpi_scale=1.0, normalize_interline=True)
    il = res["interline_px"]
    assert len(res["slurs"]) == len(dom_classes)

    # Every continuation spanning arc must have start_valid=False (distant startid on previous system)
    # and every distant cross-system endpoint must stay within the local threshold when marked valid.
    saw_invalid_spanning_start = False
    saw_invalid_first_half_end = False
    for cls, s in zip(dom_classes, res["slurs"], strict=True):
        ds = math.hypot(s["start_xy"][0] - s["target_start_xy"][0], s["start_xy"][1] - s["target_start_xy"][1])
        de = math.hypot(s["end_xy"][0] - s["target_end_xy"][0], s["end_xy"][1] - s["target_end_xy"][1])
        if s["start_valid"]:
            assert ds <= 8.0 * il, f"Valid start endpoint too far: {ds:.1f}px ({ds / il:.2f} IL), cls={cls}"
        else:
            assert ds == 0.0
        if s["end_valid"]:
            assert de <= 8.0 * il, f"Valid end endpoint too far: {de:.1f}px ({de / il:.2f} IL), cls={cls}"
        else:
            assert de == 0.0
        if "spanning" in cls and not s["start_valid"]:
            saw_invalid_spanning_start = True
        if "spanning" not in cls and not s["end_valid"]:
            saw_invalid_first_half_end = True

    assert saw_invalid_spanning_start
    assert saw_invalid_first_half_end

    # Legitimate steep 2-octave stem-side and cross-chord slurs on the same system must stay valid
    steep_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
      <clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type>
      <stem>up</stem><notations><slur type="start" number="1" placement="above"/></notations></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>2</duration><voice>1</voice><type>half</type>
      <stem>down</stem><notations><slur type="stop" number="1"/></notations></note>
    </measure>
  </part>
</score-partwise>"""
    steep_res = rasterize_svg_to_multilabel(
        render_musicxml_to_svgs(steep_xml, font="Leipzig", page_width=2100, max_pages=1)[0],
        normalize_interline=True,
    )
    assert len(steep_res["slurs"]) == 1
    assert steep_res["slurs"][0]["start_valid"] and steep_res["slurs"][0]["end_valid"]


@pytest.mark.parametrize("font", ["Leipzig", "Bravura"])
def test_mixed_words_and_dynamics_isolated_bboxes_and_classes(font: str):
    """U-27 (H6): prose in mixed <words>+<dynamics> goes to Text (22) and mf keeps full dynamic bbox."""
    mixed_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below">
        <direction-type><words>Più mosso</words></direction-type>
        <direction-type><dynamics><mf/></dynamics></direction-type>
      </direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <direction placement="below">
        <direction-type><words>poco</words></direction-type>
        <direction-type><dynamics><f/></dynamics></direction-type>
        <direction-type><words>espr.</words></direction-type>
      </direction>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>""".encode()

    svgs = render_musicxml_to_svgs(mixed_xml, font=font, text_font="Tinos")
    res = rasterize_svg_to_multilabel(
        svgs[0],
        dpi_scale=1.0,
        normalize_interline=True,
        skip_system_fonts=True,
    )
    by_text = {tb["text"]: tb for tb in res["text_boxes"]}

    assert "Più mosso" in by_text
    assert "mf" in by_text
    assert "poco" in by_text
    assert "f" in by_text
    assert "espr." in by_text

    piu = by_text["Più mosso"]
    mf = by_text["mf"]
    assert piu["kind"] == "other"
    assert mf["kind"] == "dynamic"

    piu_w = piu["bbox"][2] - piu["bbox"][0]
    piu_h = piu["bbox"][3] - piu["bbox"][1]
    mf_w = mf["bbox"][2] - mf["bbox"][0]
    mf_h = mf["bbox"][3] - mf["bbox"][1]
    # Real rasterized bboxes (previously mf collapsed to 3x5 on Leipzig and 12x20 on Bravura)
    assert 150.0 <= piu_w <= 220.0 and 25.0 <= piu_h <= 45.0, f"{font} Più mosso bbox={piu['bbox']}"
    assert 50.0 <= mf_w <= 80.0 and 40.0 <= mf_h <= 70.0, f"{font} mf bbox={mf['bbox']}"

    # Verify prose 'Più mosso' sits in Text (22) and NOT falsely in Dynamic (27)
    mask_u32 = res["mask_u32"]
    txt_bit = np.uint32(1) << np.uint32(CLASS_TO_ID["Text"])
    dyn_bit = np.uint32(1) << np.uint32(CLASS_TO_ID["Dynamic"])
    x1, y1, x2, y2 = (int(v) for v in piu["bbox"])
    safe_x2 = max(x1 + 1, x2 - 15)  # exclude minor natural glyph overlap right beside mf
    piu_crop = mask_u32[y1:y2, x1:safe_x2]
    assert int(np.count_nonzero((piu_crop & txt_bit) != 0)) > 500
    assert int(np.count_nonzero((piu_crop & dyn_bit) != 0)) == 0

    mx1, my1, mx2, my2 = (int(v) for v in mf["bbox"])
    safe_mx1 = min(mx2 - 1, mx1 + 10)  # exclude minor edge overlap with Più mosso on left
    safe_mx2 = max(safe_mx1 + 1, mx2 - 10)  # exclude descender edge overlap with 'poco' in bar 2 on right
    mf_crop = mask_u32[my1:my2, safe_mx1:safe_mx2]
    assert int(np.count_nonzero((mf_crop & dyn_bit) != 0)) > 500
    assert int(np.count_nonzero((mf_crop & txt_bit) != 0)) == 0

    # TextDiacritic (31) captures 'ù' in Più mosso without painting blank paper
    dia_mask = (mask_u32 & (np.uint32(1) << np.uint32(CLASS_TO_ID["TextDiacritic"]))) != 0
    txt_union = ((mask_u32 & txt_bit) != 0) | ((mask_u32 & dyn_bit) != 0) | (
        (mask_u32 & (np.uint32(1) << np.uint32(CLASS_TO_ID["BarNumber"]))) != 0
    )
    assert int(dia_mask.sum()) > 0
    assert int((dia_mask & ~txt_union).sum()) == 0


def test_header_title_and_composer_are_labelled_and_boxed():
    """U-28: header ink is Text, every line gets its own non-overlapping box, page 1 only."""
    from dieza_unet_v7.data.svg_renderer import rasterize_svg_to_multilabel, render_musicxml_to_svgs

    xml = _build_rich_choral_musicxml().decode("utf-8")
    credit = '<credit page="1"><credit-words justify="{}" valign="top">{}</credit-words></credit>'
    credits = credit.format("center", "Ныне отпущаеши") + credit.format("right", "Й. Композитор")
    head, sep, tail = xml.partition("<part-list>")
    svgs = render_musicxml_to_svgs((head + credits + sep + tail).encode("utf-8"), header=True)
    out = rasterize_svg_to_multilabel(svgs[0])
    titles = {tb["text"]: tb["bbox"] for tb in out["text_boxes"] if tb["kind"] == "title"}
    assert set(titles) == {"Ныне отпущаеши", "Й. Композитор"}
    text = (out["mask_u32"] >> np.uint32(CLASS_TO_ID["Text"])) & 1
    for x1, y1, x2, y2 in titles.values():
        assert text[int(y1) : int(y2), int(x1) : int(x2)].mean() > 0.1
        assert y2 - y1 < 3.0 * out["interline_px"]
    ink = out["image"] < 128
    assert not np.any(ink & ((out["mask_u32"] & ~np.uint32(1)) == 0))


def test_fonts_are_inside_the_package():
    """U-01 (L4): fonts ship with a normal (non-editable) install."""
    import dieza_unet_v7
    from dieza_unet_v7.data.svg_renderer import DEFAULT_FONT_DIR

    assert DEFAULT_FONT_DIR.parent == pathlib.Path(dieza_unet_v7.__file__).resolve().parent
    assert len(list(DEFAULT_FONT_DIR.glob("*.ttf"))) >= 17


def test_autogenerated_pghead_strips_title_metadata_and_repairs_mojibake():
    """U-28: stripping <title class='labelAttr'> prevents resvg_py centering clip & repairs Windows dashes."""
    m1 = (
        '<measure number="1"><attributes><divisions>1</divisions>'
        "<time><beats>4</beats><beat-type>4</beat-type></time>"
        "<clef><sign>G</sign><line>2</line></clef></attributes>"
        "<note><pitch><step>C</step><octave>5</octave></pitch>"
        "<duration>4</duration><voice>1</voice><type>whole</type></note></measure>"
    )
    measures = [m1] + [
        f'<measure number="{m}"><note><pitch><step>C</step><octave>5</octave></pitch>'
        "<duration>2</duration><voice>1</voice><type>half</type></note>"
        "<note><pitch><step>D</step><octave>5</octave></pitch>"
        "<duration>2</duration><voice>1</voice><type>half</type></note></measure>"
        for m in range(2, 45)
    ]
    xml_auto = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1">'
        "<work><work-number>Op. 12</work-number><work-title>Литургія святого Іоанна</work-title></work>"
        '<part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(measures)}</part></score-partwise>'
    ).encode()

    svgs = render_musicxml_to_svgs(
        xml_auto, font="Leipzig", text_font="Tinos", page_height=900, max_pages=2, header=True
    )
    assert len(svgs) == 2

    res_p1 = rasterize_svg_to_multilabel(svgs[0], normalize_interline=True, skip_system_fonts=True)
    p1_titles = {tb["text"]: tb["bbox"] for tb in res_p1["text_boxes"] if tb["kind"] == "title"}
    assert "Литургія святого Іоанна" in p1_titles
    assert "Op. 12" in p1_titles
    b1 = p1_titles["Литургія святого Іоанна"]
    img_w = res_p1["image"].shape[1]
    assert abs(0.5 * (b1[0] + b1[2]) - 0.5 * img_w) < 0.10 * img_w, f"Title clipped off-center: {b1}, w={img_w}"

    res_p2 = rasterize_svg_to_multilabel(svgs[1], normalize_interline=True, skip_system_fonts=True)
    p2_titles = [tb["text"] for tb in res_p2["text_boxes"] if tb["kind"] == "title"]
    assert "– 2 –" in p2_titles
    assert all("â€" not in t and "page" not in t.lower() for t in p2_titles)
