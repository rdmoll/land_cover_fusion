import numpy as np
import pytest
import yaml

from lcf.crosswalk import apply_bins, check_coverage, load_crosswalk, parse_crosswalk
from lcf.scheme import load_scheme
from lcf.sources import ADAPTERS, io_lulc, nlcd, worldcover

LEGENDS = {
    "esa_worldcover": worldcover.LEGEND,
    "io_lulc_annual": io_lulc.LEGEND,
    "nlcd_annual": nlcd.LEGEND,
}


@pytest.fixture
def scheme(repo):
    return load_scheme(repo / "schemes/v1.yaml")


@pytest.mark.parametrize("name", sorted(ADAPTERS))
def test_every_adapter_has_a_valid_crosswalk(repo, scheme, name):
    cw = load_crosswalk(repo / f"crosswalks/{name}.yaml", scheme)
    assert cw.source == name
    assert len(cw.sha256) == 64
    lut = cw.lookup_table(scheme, cw.target_codes(scheme))
    rows = lut[list(cw.native_codes)]
    np.testing.assert_allclose(rows.sum(axis=1), 1, atol=1e-6)
    assert np.isnan(lut[list(cw.nodata)]).all()


@pytest.mark.parametrize("name", sorted(LEGENDS))
def test_crosswalk_covers_the_published_legend(repo, scheme, name):
    check_coverage(
        load_crosswalk(repo / f"crosswalks/{name}.yaml", scheme), LEGENDS[name]
    )


def test_gsw_bins_cover_every_percentage_once(repo, scheme):
    cw = load_crosswalk(repo / "crosswalks/jrc_gsw.yaml", scheme)
    hits = np.zeros(101, int)
    for lo, hi in cw.bins.values():
        hits[lo : hi + 1] += 1
    assert (hits == 1).all()
    values = np.array([0, 1, 24, 25, 74, 75, 89, 90, 100, 255], np.uint8)
    np.testing.assert_array_equal(
        apply_bins(values, cw), [0, 1, 1, 2, 3, 4, 4, 5, 5, 255]
    )


def test_other_spreads_over_unnamed_level1_classes(scheme):
    raw = {
        "source": "t",
        "scheme": "v1",
        "nodata": [255],
        "native": {0: {"name": "a", "to": {11: 0.1, "other": 0.9}}},
    }
    cw = parse_crosswalk(raw, scheme)
    classes = cw.target_codes(scheme)
    row = dict(zip(classes, cw.lookup_table(scheme, classes)[0], strict=True))
    assert row[11] == pytest.approx(0.1)
    assert row[10] == 0  # parent of a named code gets no share of "other"
    others = [c for c in scheme.level1_codes if c != 10]
    assert all(row[c] == pytest.approx(0.9 / len(others)) for c in others)


@pytest.mark.parametrize(
    "native, match",
    [
        ({1: {"name": "a", "to": {10: 0.5}}}, "sum to"),
        ({1: {"name": "a", "to": {13: 1.0}}}, "not a scheme code"),
        ({255: {"name": "a", "to": {10: 1.0}}}, "also nodata"),
        ({1: {"name": "a", "to": {10: 1.5, 20: -0.5}}}, "outside"),
    ],
)
def test_bad_crosswalks_are_rejected(scheme, native, match):
    raw = {"source": "t", "scheme": "v1", "nodata": [255], "native": native}
    with pytest.raises(ValueError, match=match):
        parse_crosswalk(raw, scheme)


def test_coverage_check_names_missing_codes(repo, scheme):
    cw = load_crosswalk(repo / "crosswalks/io_lulc_annual.yaml", scheme)
    with pytest.raises(ValueError, match=r"\[3\] not mapped"):
        check_coverage(cw, (*io_lulc.LEGEND, 3))


def test_crosswalk_files_name_a_reason_for_every_row(repo):
    for name in ADAPTERS:
        raw = yaml.safe_load((repo / f"crosswalks/{name}.yaml").read_text())
        assert all(row.get("why") for row in raw["native"].values()), name
