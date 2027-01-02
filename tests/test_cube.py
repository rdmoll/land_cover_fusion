import json

import numpy as np
import pytest
import rasterio
import yaml
from affine import Affine

from lcf.cli import main
from lcf.config import parse_config
from lcf.cube import build_cube, cube_classes, open_cube
from lcf.diagnostics import agreement, argmax_labels, entropy, level1_evidence
from lcf.raster_io import GeoGrid, write_raster
from lcf.sources import SourceUnavailable, build_sources

CENTER = (-84.11056, 39.78139)


def _nlcd_files(tmp_path, cfg_grid):
    """A 30 m land cover raster in the AOI's CRS: trees west, developed east."""
    left, bottom, right, top = cfg_grid.bounds
    w, h = int((right - left) // 30) + 2, int((top - bottom) // 30) + 2
    src = GeoGrid(cfg_grid.crs, Affine(30, 0, left - 30, 0, -30, top + 30), w, h)
    lc = np.full((h, w), 41, np.uint8)
    lc[:, w // 2 :] = 24
    write_raster(tmp_path / "lc_2024.tif", lc, src, nodata=250)
    write_raster(tmp_path / "cnf_2024.tif", np.full((h, w), 80, np.uint8), src)


@pytest.fixture
def raw(tmp_path):
    return {
        "aoi": {"name": "tiny", "center": list(CENTER), "size_m": 240},
        "grid": {"resolution": 2.0},
        "reference_year": 2024,
        "use": {"commercial": True},
        "sources": {
            "enabled": ["nlcd_annual"],
            "options": {
                "nlcd_annual": {
                    "land_cover": str(tmp_path / "lc_{year}.tif"),
                    "confidence": str(tmp_path / "cnf_{year}.tif"),
                }
            },
        },
        "outputs": {"dir": str(tmp_path / "run"), "cache_dir": str(tmp_path / "cache")},
    }


def _build(raw, repo, scheme, tmp_path, **kw):
    cfg = parse_config(raw, base_dir=repo)
    _nlcd_files(tmp_path, cfg.grid())
    return cfg, build_cube(cfg, scheme, build_sources(cfg, scheme), **kw)


def test_cube_holds_normalized_evidence_and_a_manifest(raw, repo, scheme_v1, tmp_path):
    cfg, res = _build(raw, repo, scheme_v1, tmp_path)
    cube = open_cube(res.path)
    assert cube.evidence.dims == ("source", "class", "y", "x")
    assert list(cube.source.values) == ["nlcd_annual"]
    assert (cube.sizes["y"], cube.sizes["x"]) == (120, 120)
    ev = cube.evidence.values
    assert cube.valid.values.all()
    np.testing.assert_allclose(ev.sum(axis=1), 1, atol=1e-5)
    m = json.loads(res.manifest.read_text())
    assert m["sources"]["nlcd_annual"]["license"] == "public domain"
    assert len(m["sources"]["nlcd_annual"]["crosswalk_sha256"]) == 64
    assert m["grid"]["epsg"] == 32616 and m["skipped"] == {}
    assert m["classes"] == [int(c) for c in cube["class"].values]


def test_cube_is_deterministic(raw, repo, scheme_v1, tmp_path):
    _, a = _build(raw, repo, scheme_v1, tmp_path)
    first = open_cube(a.path).evidence.values.copy()
    _, b = _build(raw, repo, scheme_v1, tmp_path)  # second run reads the cache
    np.testing.assert_array_equal(first, open_cube(b.path).evidence.values)


def test_missing_source_stops_or_is_skipped(raw, repo, scheme_v1, tmp_path):
    raw["sources"]["enabled"] = ["nlcd_annual", "jrc_gsw"]
    raw["sources"]["options"]["nlcd_annual"]["land_cover"] = str(tmp_path / "x.tif")
    cfg = parse_config(raw, base_dir=repo)
    sources = build_sources(cfg, scheme_v1)
    sources[1].fetch = lambda grid, cache: (_ for _ in ()).throw(SourceUnavailable("x"))
    with pytest.raises(SourceUnavailable):
        build_cube(cfg, scheme_v1, sources)
    with pytest.raises(SourceUnavailable, match="no source"):
        build_cube(cfg, scheme_v1, sources, allow_missing=True)


def test_cube_classes_include_level1_and_targeted_level2(raw, repo, scheme_v1):
    raw["sources"]["enabled"] = ["nlcd_annual", "jrc_gsw", "esa_worldcover"]
    cfg = parse_config(raw, base_dir=repo)
    classes = cube_classes(build_sources(cfg, scheme_v1), scheme_v1)
    assert set(scheme_v1.level1_codes) <= set(classes)
    assert {11, 12, 21, 22, 51, 61, 62} <= set(classes)
    assert 71 not in classes  # no source here targets buildings


def test_level1_sum_argmax_agreement_entropy(scheme_v1):
    classes = np.array([10, 11, 20])
    ev = np.zeros((2, 3, 1, 3), np.float32)
    ev[0, :, 0, 0] = [0.2, 0.5, 0.3]  # water (0.7 at level 1)
    ev[1, :, 0, 0] = [0.0, 0.0, 1.0]  # trees
    ev[:, :, 0, 1] = [0.0, 0.0, 1.0]  # both trees
    ev[0, :, 0, 2] = np.nan  # source 0 silent
    ev[1, :, 0, 2] = [0.5, 0.0, 0.5]  # tie
    l1 = level1_evidence(ev, classes, scheme_v1)
    codes = scheme_v1.level1_codes
    assert l1.shape == (2, len(codes), 1, 3)
    labels = argmax_labels(l1, codes)
    np.testing.assert_array_equal(labels[:, 0], [[10, 20, 0], [20, 20, 255]])
    mode, count = agreement(labels, codes)
    np.testing.assert_array_equal(count[0], [1, 2, 0])
    assert mode[0, 1] == 20 and mode[0, 2] == 0
    one_hot = np.zeros((1, 4, 1, 1), np.float32)
    one_hot[0, 0] = 1
    assert entropy(one_hot)[0, 0] == pytest.approx(0)
    assert entropy(np.full((1, 4, 1, 1), 0.25, np.float32))[0, 0] == pytest.approx(1)


def test_lcf_cube_cli_writes_cube_and_diagnostics(
    raw, repo, tmp_path, monkeypatch, scheme_v1
):
    cfg = parse_config(raw, base_dir=repo)
    _nlcd_files(tmp_path, cfg.grid())
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.chdir(repo)
    assert main(["cube", "--config", str(path)]) == 0
    run = tmp_path / "run"
    assert (run / "evidence.zarr").is_dir()
    m = json.loads((run / "manifest.json").read_text())
    shares = m["diagnostics"]["label_shares"]["nlcd_annual"]
    assert set(shares) == {"tree_cover", "built"}
    for name in ("labels_nlcd_annual.tif", "agreement.tif", "entropy.tif"):
        with rasterio.open(run / "diagnostics" / name) as src:
            assert src.crs == cfg.grid().crs
    assert (run / "diagnostics" / "diagnostics.png").stat().st_size > 0
