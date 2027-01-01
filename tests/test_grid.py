import pytest

from lcf.grid import MAX_PIXEL_SIZE_M, grid_from_center, target_grid, utm_epsg


def test_utm_epsg():
    assert utm_epsg(-84.11, 39.78) == 32616  # Dayton, UTM 16N
    assert utm_epsg(144.96, -37.81) == 32755  # Melbourne, UTM 55S
    assert utm_epsg(-122.41, 47.66) == 32610  # Seattle, UTM 10N


@pytest.mark.parametrize("res", [1.0, 0.5, 2.0])
def test_grid_from_center_is_exact_and_centered(res):
    g = grid_from_center(-84.11056, 39.78139, 3000, res)
    assert g.crs.to_epsg() == 32616
    assert (g.width, g.height) == (round(3000 / res), round(3000 / res))
    left, bottom, right, top = g.bounds
    assert right - left == pytest.approx(3000)
    assert top - bottom == pytest.approx(3000)
    # Edges sit on whole pixels.
    assert left / res == pytest.approx(round(left / res))
    assert top / res == pytest.approx(round(top / res))


def test_grid_from_center_rectangle_and_epsg():
    g = grid_from_center(144.963, -37.814, (4000, 2000), 2.0, epsg=32755)
    assert (g.width, g.height) == (2000, 1000)


def test_pixel_size_limit():
    assert MAX_PIXEL_SIZE_M == 2.0
    with pytest.raises(ValueError, match="2.0"):
        grid_from_center(-84.1, 39.8, 3000, 2.5)
    with pytest.raises(ValueError):
        target_grid((-84.12, 39.77, -84.10, 39.79), 10.0)
    with pytest.raises(ValueError):
        target_grid((-84.12, 39.77, -84.10, 39.79), 0.0)


def test_geographic_epsg_rejected():
    with pytest.raises(ValueError, match="projected"):
        grid_from_center(-84.1, 39.8, 3000, 1.0, epsg=4326)


def test_target_grid_snaps_to_pixels():
    g = target_grid((-122.420, 47.655, -122.405, 47.665), 1.0)
    left, bottom, right, top = g.bounds
    assert left == int(left) and top == int(top)
    assert g.width == round(right - left)
