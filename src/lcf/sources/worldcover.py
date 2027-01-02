"""ESA WorldCover 10 m (2020 v100, 2021 v200) from the ESA bucket on AWS.

Tiles are 3 x 3 degree COGs in EPSG:4326, named by their south-west corner,
e.g. ``ESA_WorldCover_10m_2021_v200_N39W087_Map.tif``. Licence CC BY 4.0
(checked 2027-01-02, registry.opendata.aws/esa-worldcover-vito).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import xarray as xr
from rasterio.warp import transform_bounds

from lcf.crosswalk import Crosswalk
from lcf.raster_io import GeoGrid
from lcf.scheme import Scheme
from lcf.sources.base import (
    cached_read,
    crosswalk_evidence,
    edge_mask,
    edge_radius,
    grid_key,
    make_dataset,
    read_on_grid,
)

BUCKET_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
VERSIONS = {2020: "v100", 2021: "v200"}
NATIVE_RES_M = 10.0
LEGEND = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)


def pick_year(reference_year: int) -> int:
    """The WorldCover year closest to the reference year (ties go later)."""
    return min(VERSIONS, key=lambda y: (abs(y - reference_year), -y))


def tile_name(lat: float, lon: float) -> str:
    """Tile name (``N39W087``) of the 3-degree tile containing a point."""
    la = math.floor(lat / 3) * 3
    lo = math.floor(lon / 3) * 3
    ns = "N" if la >= 0 else "S"
    ew = "E" if lo >= 0 else "W"
    return f"{ns}{abs(la):02d}{ew}{abs(lo):03d}"


def tiles_for_bounds(bounds: tuple[float, float, float, float]) -> list[str]:
    """Names of every tile touching a lon/lat bbox, south-west first."""
    w, s, e, n = bounds
    names = []
    for la in range(math.floor(s / 3) * 3, math.floor(n / 3) * 3 + 1, 3):
        for lo in range(math.floor(w / 3) * 3, math.floor(e / 3) * 3 + 1, 3):
            names.append(tile_name(la, lo))
    return names


def tile_url(name: str, year: int) -> str:
    """HTTPS URL of a WorldCover map tile."""
    v = VERSIONS[year]
    return f"{BUCKET_URL}/{v}/{year}/map/ESA_WorldCover_10m_{year}_{v}_{name}_Map.tif"


class WorldCover:
    """ESA WorldCover adapter."""

    family = "sentinel_ml"

    def __init__(self, name: str, crosswalk: Crosswalk, reference_year: int, **_):
        self.name = name
        self.crosswalk = crosswalk
        self.year = pick_year(reference_year)

    def urls(self, grid: GeoGrid) -> list[str]:
        """Tile URLs covering a grid."""
        bounds = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds, densify_pts=21)
        return [tile_url(t, self.year) for t in tiles_for_bounds(bounds)]

    def fetch(self, grid: GeoGrid, cache: Path) -> xr.Dataset:
        """WorldCover codes on ``grid``, plus an edge mask."""
        urls = self.urls(grid)
        cache_file = Path(cache) / self.name / f"{grid_key(grid)}_{self.year}.tif"

        def read():
            codes = read_on_grid([f"/vsicurl/{u}" for u in urls], grid, nodata=0)
            return {"code": codes}

        bands = cached_read(cache_file, grid, read, nodata=0, band_names=["code"])
        bands["edge"] = edge_mask(bands["code"], edge_radius(NATIVE_RES_M, grid))
        return make_dataset(
            bands,
            grid,
            {
                "source": self.name,
                "year": self.year,
                "version": VERSIONS[self.year],
                "urls": urls,
            },
        )

    def evidence(
        self, ds: xr.Dataset, scheme: Scheme, classes: Sequence[int] | None = None
    ) -> xr.DataArray:
        """Crosswalk evidence, softened at class edges."""
        return crosswalk_evidence(ds, self.crosswalk, scheme, classes, self.name)
