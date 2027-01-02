import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS

from lcf.raster_io import GeoGrid, write_raster
from lcf.sources.base import (
    SourceUnavailable,
    cached_read,
    codes_to_evidence,
    dilate,
    edge_mask,
    edge_radius,
    grid_coords,
    grid_key,
    read_on_grid,
    uniform,
)


def brute_dilate(mask, r):
    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs, strict=True):
        out[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1] = True
    return out


@pytest.mark.parametrize("r", [0, 1, 3])
def test_dilate_matches_brute_force(r):
    rng = np.random.default_rng(0)
    mask = rng.random((23, 31)) > 0.97
    np.testing.assert_array_equal(dilate(mask, r), brute_dilate(mask, r))


def test_edge_mask_and_radius(grid):
    codes = np.zeros((10, 10), np.uint8)
    codes[:, 5:] = 1
    e = edge_mask(codes, 0)
    assert e[:, 4:6].all() and not e[:, :4].any() and not e[:, 6:].any()
    assert edge_mask(codes, 2)[:, 2:8].all()
    assert edge_radius(10.0, grid) == 4  # half of 10 m on a 1 m grid
    assert edge_radius(1.0, grid) == 0


def test_uniform_puts_weight_on_level1_only():
    u = uniform([10, 11, 12, 20, 21])
    np.testing.assert_allclose(u, [0.5, 0, 0, 0.5, 0])


def test_codes_to_evidence_softens_edges():
    lut = np.full((256, 2), np.nan, np.float32)
    lut[1] = [1.0, 0.0]
    codes = np.array([[1, 1], [0, 1]], np.uint8)
    edge = np.array([[True, False], [False, False]])
    ev = codes_to_evidence(codes, lut, edge, np.array([0.5, 0.5], np.float32))
    assert ev.shape == (2, 2, 2)
    np.testing.assert_allclose(ev[:, 0, 0], [0.75, 0.25])
    np.testing.assert_allclose(ev[:, 0, 1], [1, 0])
    assert np.isnan(ev[:, 1, 0]).all()


def test_grid_coords_are_pixel_centers(grid):
    c = grid_coords(grid)
    assert c["x"][0] == 500000.5 and c["y"][0] == 5000047.5
    assert len(c["x"]) == grid.width and len(c["y"]) == grid.height


def test_read_on_grid_warps_and_mosaics(tmp_path, grid):
    # Two 4 m source tiles in the same CRS; the left one has a nodata hole.
    left = np.full((12, 8), 10, np.uint8)
    left[0, 0] = 0
    right = np.full((12, 8), 20, np.uint8)
    t_left = Affine(4, 0, 500000, 0, -4, 5000048)
    t_right = Affine(4, 0, 500032, 0, -4, 5000048)
    crs = CRS.from_epsg(32610)
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    write_raster(a, left, GeoGrid(crs, t_left, 8, 12), nodata=0)
    write_raster(b, right, GeoGrid(crs, t_right, 8, 12), nodata=0)
    out = read_on_grid([str(a), str(b)], grid, nodata=0)
    assert out.shape == (grid.height, grid.width)
    assert (out[:, :32][4:] == 10).all()
    assert (out[:, 32:] == 20).all()
    assert (out[:4, :4] == 0).all()  # the hole stays nodata


def test_read_on_grid_missing_file_is_unavailable(tmp_path, grid):
    with pytest.raises(SourceUnavailable):
        read_on_grid([str(tmp_path / "nope.tif")], grid, nodata=0)


def test_cached_read_reads_back_without_calling_read(tmp_path, grid):
    calls = []

    def read():
        calls.append(1)
        return {"code": np.full((grid.height, grid.width), 7, np.uint8)}

    f = tmp_path / "c" / f"{grid_key(grid)}.tif"
    first = cached_read(f, grid, read, nodata=0, band_names=["code"])
    second = cached_read(f, grid, read, nodata=0, band_names=["code"])
    assert len(calls) == 1
    np.testing.assert_array_equal(first["code"], second["code"])
