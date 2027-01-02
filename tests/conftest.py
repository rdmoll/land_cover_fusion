from pathlib import Path

import pytest
from affine import Affine
from rasterio.crs import CRS

from lcf.raster_io import GeoGrid

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo() -> Path:
    """Repository root."""
    return REPO


@pytest.fixture
def grid() -> GeoGrid:
    """A 64 x 48 px, 1 m UTM grid."""
    return GeoGrid(CRS.from_epsg(32610), Affine(1, 0, 500000, 0, -1, 5000048), 64, 48)


@pytest.fixture
def scheme_v1():
    """Scheme v1 as loaded from the repo."""
    from lcf.scheme import load_scheme

    return load_scheme(REPO / "schemes/v1.yaml")
