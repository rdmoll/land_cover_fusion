import pytest

from lcf.config import load_config
from lcf.sources import io_lulc, jrc_gsw, worldcover


@pytest.mark.parametrize(
    "lat, lon, name",
    [(39.78, -84.11, "N39W087"), (-37.81, 144.96, "S39E144"), (0.5, 0.5, "N00E000")],
)
def test_worldcover_tile_names(lat, lon, name):
    assert worldcover.tile_name(lat, lon) == name


def test_worldcover_tiles_across_a_corner():
    assert worldcover.tiles_for_bounds((-84.1, 38.9, -83.9, 39.1)) == [
        "N36W087",
        "N36W084",
        "N39W087",
        "N39W084",
    ]


def test_worldcover_year_and_url():
    assert worldcover.pick_year(2024) == 2021
    assert worldcover.pick_year(2019) == 2020
    assert worldcover.tile_url("N39W087", 2021).endswith(
        "/v200/2021/map/ESA_WorldCover_10m_2021_v200_N39W087_Map.tif"
    )


@pytest.mark.parametrize(
    "lat, lon, tile", [(39.78, -84.11, "16S"), (-37.81, 144.96, "55H"), (0.1, 3, "31N")]
)
def test_io_zone_band(lat, lon, tile):
    assert io_lulc.zone_band(lat, lon) == tile


def test_io_year_is_clipped():
    assert io_lulc.pick_year(2030) == io_lulc.LAST_YEAR
    assert io_lulc.pick_year(2010) == io_lulc.FIRST_YEAR


@pytest.mark.parametrize(
    "lat, lon, name", [(39.78, -84.11, "90W_40N"), (-37.81, 144.96, "140E_30S")]
)
def test_gsw_tile_names(lat, lon, name):
    assert jrc_gsw.tile_name(lat, lon) == name


@pytest.mark.parametrize(
    "site, wc, io, gsw",
    [
        ("dayton", ["N39W087"], ["16S_2024"], ["90W_40N"]),
        ("melbourne", ["S39E144"], ["55H_2024"], ["140E_30S"]),
    ],
)
def test_test_sites_resolve_to_the_expected_tiles(repo, scheme_v1, site, wc, io, gsw):
    cfg = load_config(repo / f"configs/{site}.yaml", base_dir=repo)
    grid = cfg.grid()
    urls = worldcover.WorldCover("w", None, 2024).urls(grid)
    assert [u.split("_")[-2] for u in urls] == wc
    urls = io_lulc.IoLulcAnnual("i", None, 2024).urls(grid)
    assert [u.rsplit("/", 1)[1][:-4] for u in urls] == io
    urls = jrc_gsw.JrcGsw("j", None, 2024).urls(grid)
    assert [u.split("occurrence_")[1].split("v1")[0] for u in urls] == gsw
