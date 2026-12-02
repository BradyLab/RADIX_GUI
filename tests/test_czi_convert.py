"""Tests for src/czi_convert.py. The czifile reader is faked, so no real .czi is needed."""

from contextlib import contextmanager

import numpy as np
import pytest
import tifffile

from src import czi_convert as cc
from src.config import set_channel_aliases
from src.io_utils import load_raw_tiff_sample, match_channel_file


def make_xml(channels, px_um=0.5, z_um=2.0):
    chans = "".join(
        f'<Channel Id="Channel:{i}" Name="{n}"><ShortName>{n}</ShortName>'
        f"<EmissionWavelength>{em}</EmissionWavelength></Channel>"
        for i, (n, em) in enumerate(channels)
    )
    return (
        "<ImageDocument><Metadata><Information><Image><Dimensions><Channels>"
        f"{chans}</Channels></Dimensions></Image></Information>"
        "<Scaling><Items>"
        f'<Distance Id="X"><Value>{px_um * 1e-6}</Value></Distance>'
        f'<Distance Id="Y"><Value>{px_um * 1e-6}</Value></Distance>'
        f'<Distance Id="Z"><Value>{z_um * 1e-6}</Value></Distance>'
        "</Items></Scaling></Metadata></ImageDocument>"
    )


@pytest.fixture
def fake_czi(monkeypatch):
    """Register what a path "contains": fake_czi(path, xml, [(dims, array), ...])."""
    store = {}

    @contextmanager
    def fake_open(path):
        xml, scenes = store[str(path)]
        yield xml, [(dims, (lambda a=arr: a)) for dims, arr in scenes]

    monkeypatch.setattr(cc, "_open_czi", fake_open)

    def register(path, xml, scenes):
        path.write_bytes(b"CZI")
        store[str(path)] = (xml, scenes)

    yield register
    set_channel_aliases(None)


THREE = [("DAPI", 460), ("EGFP", 520), ("Alexa 568", 600)]


def three_channel_array(h=8, w=6):
    rng = np.random.default_rng(1)
    return rng.integers(0, 60000, (3, h, w), dtype=np.uint16)


# ── channel identification ────────────────────────────────────────────────────


def infos(*names, em=None):
    return [
        cc.ChannelInfo(i, name=n, emission_nm=(em[i] if em else None)) for i, n in enumerate(names)
    ]


def test_identify_by_name_and_alias():
    assert cc.identify_channels(infos("DAPI", "GFP", "rfp")) == ["DAPI", "FITC", "TRITC"]


def test_identify_long_alias_inside_name_but_short_alias_needs_exact_token():
    assert cc.identify_channels(infos("Calcofluor White"))[0] == "DAPI"
    # "CW" must not match inside an unrelated word
    assert cc.identify_channels(infos("Showcase"))[0] is None


def test_identify_uses_user_aliases(fake_czi):
    set_channel_aliases({"DAPI": "cell_wall"})
    assert cc.identify_channels(infos("Cell_Wall stain"))[0] == "DAPI"


def test_identify_emission_fallback_and_each_channel_used_once():
    got = cc.identify_channels(infos("Ch1", "Ch2", "Ch3", em=[455, 525, 590]))
    assert got == ["DAPI", "FITC", "TRITC"]
    # two blue channels: only the first claims DAPI
    assert cc.identify_channels(infos("a", "b", em=[450, 460])) == ["DAPI", None]


def test_identify_does_not_guess_without_evidence():
    assert cc.identify_channels(infos("Brightfield")) == [None]


# ── metadata ──────────────────────────────────────────────────────────────────


def test_parse_metadata_channels_and_pixel_size():
    m = cc.parse_metadata(make_xml(THREE, px_um=0.325, z_um=1.5))
    assert [c.name for c in m.channels] == ["DAPI", "EGFP", "Alexa 568"]
    assert m.channels[1].emission_nm == 520
    assert m.pixel_size_um["X"] == pytest.approx(0.325)
    assert m.pixel_size_um["Z"] == pytest.approx(1.5)


def test_parse_metadata_survives_garbage():
    m = cc.parse_metadata("not xml")
    assert m.channels == [] and m.pixel_size_um == {} and m.xml == "not xml"


# ── file discovery / layout ───────────────────────────────────────────────────


def test_find_and_plan(tmp_path):
    (tmp_path / "root1.czi").write_bytes(b"")
    (tmp_path / "UPPER.CZI").write_bytes(b"")
    (tmp_path / "single").mkdir()
    (tmp_path / "single" / "a.czi").write_bytes(b"")
    (tmp_path / "multi").mkdir()
    (tmp_path / "multi" / "x.czi").write_bytes(b"")
    (tmp_path / "multi" / "y.czi").write_bytes(b"")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "h.czi").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")

    czis = cc.find_czi_files(tmp_path)
    assert {p.name for p in czis} == {"root1.czi", "UPPER.CZI", "a.czi", "x.czi", "y.czi"}

    plan = {p.name: cc.plan_sample(p, tmp_path, czis) for p in czis}
    assert plan["root1.czi"] == (tmp_path / "root1", "root1")
    assert plan["a.czi"] == (tmp_path / "single", "single")
    assert plan["x.czi"] == (tmp_path / "multi_x", "multi_x")
    assert plan["y.czi"] == (tmp_path / "multi_y", "multi_y")


def test_find_czi_missing_folder(tmp_path):
    assert cc.find_czi_files(tmp_path / "nope") == []


# ── conversion ────────────────────────────────────────────────────────────────


def test_convert_writes_loader_compatible_files(tmp_path, fake_czi):
    arr = three_channel_array()
    fake_czi(tmp_path / "Sorghum_1.czi", make_xml(THREE), [("CYX", arr)])

    (res,) = cc.convert_all(tmp_path)
    assert res.error is None and not res.warnings
    assert res.channel_map == [("DAPI", "DAPI"), ("EGFP", "FITC"), ("Alexa 568", "TRITC")]

    out = tmp_path / "Sorghum_1"
    assert sorted(p.name for p in out.glob("*.ome.tif")) == [
        "Sorghum_1_raw_CH(DAPI)_CH1.ome.tif",
        "Sorghum_1_raw_CH(FITC)_CH2.ome.tif",
        "Sorghum_1_raw_CH(TRITC)_CH3.ome.tif",
    ]
    # the app's own loader finds each channel, in order, with pixel data intact
    tifs = list(out.glob("*.tif*"))
    assert match_channel_file(tifs, "FITC").name.startswith("Sorghum_1_raw_CH(FITC)")
    stacked = load_raw_tiff_sample("Sorghum_1", tmp_path, ["TRITC", "FITC", "DAPI"])
    assert stacked.dtype == np.uint16
    np.testing.assert_array_equal(stacked[..., 2], arr[0])  # DAPI
    np.testing.assert_array_equal(stacked[..., 1], arr[1])  # FITC
    np.testing.assert_array_equal(stacked[..., 0], arr[2])  # TRITC


def test_convert_preserves_metadata(tmp_path, fake_czi):
    xml = make_xml(THREE, px_um=0.325)
    fake_czi(tmp_path / "s.czi", xml, [("CYX", three_channel_array())])
    cc.convert_all(tmp_path)

    with tifffile.TiffFile(tmp_path / "s" / "s_raw_CH(FITC)_CH2.ome.tif") as tf:
        ome = tf.ome_metadata
    assert 'PhysicalSizeX="0.325"' in ome
    assert "EGFP" in ome  # original channel name kept
    assert (tmp_path / "s" / "s_czi_metadata.xml").read_text(encoding="utf-8") == xml


def test_unidentified_channel_is_kept_and_reported(tmp_path, fake_czi):
    chans = [("DAPI", 460), ("Brightfield", 0), ("EGFP", 520)]
    fake_czi(tmp_path / "s.czi", make_xml(chans), [("CYX", three_channel_array())])
    (res,) = cc.convert_all(tmp_path)
    assert "s_raw_CH(Brightfield)_CH2.ome.tif" in [p.name for p in res.outputs]
    assert any("Brightfield" in w for w in res.warnings)
    assert any("TRITC" in w for w in res.warnings)  # nothing identified as TRITC


def test_z_stack_max_projection_and_keep(tmp_path, fake_czi):
    rng = np.random.default_rng(2)
    arr = rng.integers(0, 5000, (3, 4, 8, 6), dtype=np.uint16)  # C Z Y X
    fake_czi(tmp_path / "z.czi", make_xml(THREE), [("CZYX", arr)])
    cc.convert_all(tmp_path)
    f = tmp_path / "z" / "z_raw_CH(DAPI)_CH1.ome.tif"
    np.testing.assert_array_equal(tifffile.imread(f), arr[0].max(axis=0))

    cc.convert_all(tmp_path, z_mode="keep", overwrite=True)
    assert tifffile.imread(f).shape == (4, 8, 6)


def test_single_channel_image_without_c_axis(tmp_path, fake_czi):
    arr = np.ones((8, 6), dtype=np.uint8)
    fake_czi(tmp_path / "one.czi", make_xml([("DAPI", 460)]), [("YX", arr)])
    (res,) = cc.convert_all(tmp_path)
    assert [p.name for p in res.outputs] == ["one_raw_CH(DAPI)_CH1.ome.tif"]
    assert tifffile.imread(res.outputs[0]).dtype == np.uint8


def test_time_series_is_reported_not_converted(tmp_path, fake_czi):
    arr = np.zeros((2, 3, 8, 6), dtype=np.uint16)
    fake_czi(tmp_path / "t.czi", make_xml(THREE), [("TCYX", arr)])
    (res,) = cc.convert_all(tmp_path)
    assert res.error and "'T'" in res.error and not res.outputs


def test_skip_already_converted_unless_overwrite(tmp_path, fake_czi):
    fake_czi(tmp_path / "s.czi", make_xml(THREE), [("CYX", three_channel_array())])
    assert cc.convert_all(tmp_path)[0].outputs
    again = cc.convert_all(tmp_path)[0]
    assert again.skipped == "already converted" and not again.outputs
    assert cc.convert_all(tmp_path, overwrite=True)[0].outputs


def test_multi_scene_gets_one_folder_per_scene(tmp_path, fake_czi):
    a, b = three_channel_array(), three_channel_array()
    fake_czi(tmp_path / "m.czi", make_xml(THREE), [("CYX", a), ("CYX", b)])
    cc.convert_all(tmp_path)
    for i, arr in enumerate((a, b), start=1):
        f = tmp_path / f"m_S{i}" / f"m_S{i}_raw_CH(DAPI)_CH1.ome.tif"
        np.testing.assert_array_equal(tifffile.imread(f), arr[0])


def test_nested_single_czi_converts_into_its_own_folder(tmp_path, fake_czi):
    (tmp_path / "plantA").mkdir()
    fake_czi(tmp_path / "plantA" / "scan.czi", make_xml(THREE), [("CYX", three_channel_array())])
    cc.convert_all(tmp_path)
    assert (tmp_path / "plantA" / "plantA_raw_CH(DAPI)_CH1.ome.tif").is_file()
    assert cc.convert_all(tmp_path)[0].skipped == "already converted"


def test_reader_failure_is_reported_per_file(tmp_path, fake_czi):
    fake_czi(tmp_path / "ok.czi", make_xml(THREE), [("CYX", three_channel_array())])
    (tmp_path / "bad.czi").write_bytes(b"junk")  # not registered -> fake reader raises KeyError
    results = {r.czi.name: r for r in cc.convert_all(tmp_path)}
    assert results["bad.czi"].error
    assert results["ok.czi"].outputs


def test_missing_czifile_gives_install_hint(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_czifile(name, *args, **kwargs):
        if name == "czifile":
            raise ImportError("no czifile")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_czifile)
    (tmp_path / "x.czi").write_bytes(b"")
    (res,) = cc.convert_all(tmp_path)
    assert res.error and "pip install czifile" in res.error
