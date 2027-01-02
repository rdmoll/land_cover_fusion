import numpy as np
import pytest
from affine import Affine

from lcf.crosswalk import load_crosswalk
from lcf.grid import grid_from_center
from lcf.raster_io import GeoGrid, write_raster
from lcf.sources import SourceUnavailable
from lcf.sources.nlcd import NlcdAnnual, refine_developed, temper
from lcf.sources.osm import (
    BUILDING,
    RESIDENTIAL,
    ROAD_MAJOR,
    WATER,
    Osm,
    burn_features,
    categorize,
)


def test_refine_developed_sets_built_to_impervious():
    classes = [10, 20, 40, 70]
    ev = np.zeros((4, 1, 2), np.float32)
    ev[:, 0, 0] = [0, 0.25, 0.35, 0.4]  # developed low
    ev[:, 0, 1] = [1, 0, 0, 0]  # open water
    codes = np.array([[22, 11]], np.uint8)
    imperv = np.array([[80, 0]], np.uint8)
    out = refine_developed(ev.copy(), codes, imperv, classes)
    np.testing.assert_allclose(
        out[:, 0, 0], [0, 0.25 / 0.6 * 0.2, 0.35 / 0.6 * 0.2, 0.8], rtol=1e-6
    )
    np.testing.assert_allclose(out[:, 0, 1], [1, 0, 0, 0])


def test_temper_blends_toward_uniform():
    ev = np.array([[[1.0, 1.0]], [[0.0, 0.0]]], np.float32)
    u = np.array([0.5, 0.5], np.float32)
    out = temper(ev, np.array([[60, 250]], np.uint8), u)
    np.testing.assert_allclose(out[:, 0, 0], [0.8, 0.2], rtol=1e-6)
    np.testing.assert_allclose(out[:, 0, 1], [1, 0])  # no confidence: unchanged


def test_nlcd_needs_a_configured_path(repo, scheme_v1):
    cw = load_crosswalk(repo / "crosswalks/nlcd_annual.yaml", scheme_v1)
    with pytest.raises(SourceUnavailable, match="land_cover"):
        NlcdAnnual("nlcd_annual", cw, 2024).paths()


def test_nlcd_from_local_files(repo, scheme_v1, tmp_path, grid):
    src = GeoGrid(grid.crs, Affine(30, 0, 499990, 0, -30, 5000070), 4, 3)
    lc = np.array([[41, 41, 24, 24], [41, 41, 24, 24], [11, 11, 11, 11]], np.uint8)
    write_raster(tmp_path / "lc_2024.tif", lc, src, nodata=250)
    write_raster(tmp_path / "imp_2024.tif", np.full((3, 4), 90, np.uint8), src)
    cw = load_crosswalk(repo / "crosswalks/nlcd_annual.yaml", scheme_v1)
    s = NlcdAnnual(
        "nlcd_annual",
        cw,
        2024,
        options={
            "land_cover": str(tmp_path / "lc_{year}.tif"),
            "impervious": str(tmp_path / "imp_{year}.tif"),
            "confidence": str(tmp_path / "missing_{year}.tif"),  # skipped
        },
    )
    ds = s.fetch(grid, tmp_path / "cache")
    assert set(ds.data_vars) == {"code", "impervious", "edge"}
    assert ds.attrs["year"] == 2024
    assert ds["edge"].values[:, 40:].all()  # within 15 m of the 41/24 boundary
    classes = cw.target_codes(scheme_v1)
    ev = s.evidence(ds, scheme_v1, classes)
    np.testing.assert_allclose(ev.sum("class").values, 1, atol=1e-5)
    # Without edge softening, built evidence in the developed block is the
    # pixel's 90 % impervious fraction.
    ev = s.evidence(ds.assign(edge=ds["edge"] & False), scheme_v1, classes)
    assert float(ev.sel({"class": 70}).values[20, 60]) == pytest.approx(0.9)


@pytest.mark.parametrize(
    "tags, cat",
    [
        ({"building": "yes"}, BUILDING),
        ({"highway": "primary"}, ROAD_MAJOR),
        ({"natural": "water"}, WATER),
        ({"highway": "footway"}, 0),
        ({"landuse": "residential"}, RESIDENTIAL),
        ({"name": "x"}, 0),
    ],
)
def test_categorize(tags, cat):
    assert categorize(tags) == cat


def _square(lon0, lat0, d):
    ring = [
        [lon0, lat0],
        [lon0 + d, lat0],
        [lon0 + d, lat0 + d],
        [lon0, lat0 + d],
        [lon0, lat0],
    ]
    return {"type": "Polygon", "coordinates": [ring]}


def test_burn_features_layers_roads_over_land_use():
    grid = grid_from_center(-83.995, 39.785, 100, 1.0)
    road = {"type": "LineString", "coordinates": [[-84.0, 39.785], [-83.99, 39.785]]}
    feats = [
        {
            "properties": {"landuse": "residential"},
            "geometry": _square(-84.0, 39.78, 0.01),
        },
        {"properties": {"highway": "primary"}, "geometry": road},
    ]
    codes = burn_features(feats, grid)
    n_road = int((codes == ROAD_MAJOR).sum())
    assert n_road > 100
    assert (codes == RESIDENTIAL).sum() > n_road


def test_osm_needs_a_file(repo, scheme_v1, tmp_path):
    cw = load_crosswalk(repo / "crosswalks/osm.yaml", scheme_v1)
    with pytest.raises(SourceUnavailable):
        Osm("osm", cw, 2024, options={"path": str(tmp_path / "none.geojson")}).path()
