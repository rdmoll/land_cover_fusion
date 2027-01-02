import copy

import pytest
import yaml

from lcf.config import load_catalog, load_config, parse_config


@pytest.fixture
def catalog(repo):
    return load_catalog(repo / "catalog/sources.yaml")


@pytest.fixture
def dayton_raw(repo):
    return yaml.safe_load((repo / "configs/dayton.yaml").read_text())


@pytest.mark.parametrize(
    "name, epsg, size, res",
    [("dayton", 32616, 3000, 1.0), ("melbourne", 32755, 1500, 2.0)],
)
def test_site_configs(repo, name, epsg, size, res):
    cfg = load_config(repo / f"configs/{name}.yaml", base_dir=repo)
    assert cfg.reference_year == 2024
    assert cfg.use.commercial
    g = cfg.grid()
    assert g.crs.to_epsg() == epsg
    assert (g.width, g.height) == (size, size)
    assert g.resolution == res


def test_catalog_entries_are_consistent(catalog):
    for s in catalog.values():
        if s.share_alike:
            assert s.license.startswith("ODbL")
        if s.terms_checked:
            assert s.terms_url.startswith("https://")
            assert s.terms_checked_on
            assert s.commercial_use in {"yes", "no"}
            if s.attribution_required:
                assert s.attribution
        else:
            assert s.key not in PHASE1_SOURCES


PHASE1_SOURCES = {"esa_worldcover", "io_lulc_annual", "nlcd_annual", "jrc_gsw", "osm"}


def test_phase1_sources_have_checked_terms(catalog):
    for key in PHASE1_SOURCES:
        assert catalog[key].terms_checked, key
    assert catalog["osm"].share_alike  # stays blocked without an explicit opt-in


def test_source_options_are_parsed(dayton_raw, repo, catalog):
    cfg = parse_config(dayton_raw, repo, catalog)
    assert "land_cover" in cfg.source_options["nlcd_annual"]
    assert cfg.crosswalk_dir == repo / "crosswalks"
    raw = copy.deepcopy(dayton_raw)
    raw["sources"]["options"]["nope"] = {}
    with pytest.raises(ValueError, match="unknown sources"):
        parse_config(raw, repo, catalog)


def test_resolution_limit(dayton_raw, repo, catalog):
    raw = copy.deepcopy(dayton_raw)
    raw["grid"]["resolution"] = 10
    with pytest.raises(ValueError, match="pixel size"):
        parse_config(raw, repo, catalog)


def test_commercial_blocks_unchecked_and_share_alike(dayton_raw, repo, catalog):
    raw = copy.deepcopy(dayton_raw)
    raw["sources"]["enabled"] = ["lcfm", "osm", "dynamic_world"]
    with pytest.raises(ValueError) as e:
        parse_config(raw, repo, catalog)
    msg = str(e.value)
    assert "lcfm: commercial use is 'check'" in msg
    assert "osm: ODbL-1.0 is share-alike" in msg
    assert "dynamic_world: needs Earth Engine" in msg


def test_share_alike_opt_in(dayton_raw, repo, catalog):
    raw = copy.deepcopy(dayton_raw)
    raw["sources"]["enabled"] = ["osm"]
    raw["use"]["allow_share_alike"] = True
    cfg = parse_config(raw, repo, catalog)
    assert [s.key for s in cfg.sources] == ["osm"]


def test_non_commercial_allows_check_sources(dayton_raw, repo, catalog):
    raw = copy.deepcopy(dayton_raw)
    raw["sources"]["enabled"] = ["jrc_gsw"]
    raw["use"]["commercial"] = False
    parse_config(raw, repo, catalog)


def test_conus_only_sources_blocked_outside_us(repo, catalog):
    raw = yaml.safe_load((repo / "configs/melbourne.yaml").read_text())
    raw["sources"]["enabled"] = ["nlcd_annual"]
    with pytest.raises(ValueError, match="contiguous US"):
        parse_config(raw, repo, catalog)


def test_unknown_source(dayton_raw, repo, catalog):
    raw = copy.deepcopy(dayton_raw)
    raw["sources"]["enabled"] = ["nope"]
    with pytest.raises(ValueError, match="unknown sources"):
        parse_config(raw, repo, catalog)


def test_aoi_needs_one_of_center_or_bbox(dayton_raw, repo, catalog):
    raw = copy.deepcopy(dayton_raw)
    raw["aoi"]["bbox"] = [-84.12, 39.77, -84.10, 39.79]
    with pytest.raises(ValueError, match="exactly one"):
        parse_config(raw, repo, catalog)
    del raw["aoi"]["center"]
    del raw["aoi"]["size_m"]
    cfg = parse_config(raw, repo, catalog)
    assert cfg.grid().crs.to_epsg() == 32616


def test_relative_paths_resolve_against_base(dayton_raw, repo, catalog):
    cfg = parse_config(dayton_raw, repo, catalog)
    assert cfg.outputs.dir == repo / "runs/dayton_usaf_museum"
    assert cfg.scheme_path == repo / "schemes/v1.yaml"
