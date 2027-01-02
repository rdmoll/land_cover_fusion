"""JRC Global Surface Water occurrence (v1.4, 1984-2021), 30 m.

10 x 10 degree tiles in EPSG:4326 named by their north-west corner, e.g.
``occurrence_90W_40Nv1_4_2021.tif``, on the JRC/Google download bucket. The
download page says the data is free of charge and without restriction of use
(Copernicus), with attribution "Source: EC JRC/Google" and Pekel et al. 2016
(checked 2027-01-02, global-surface-water.appspot.com/download).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import xarray as xr
from rasterio.warp import transform_bounds

from lcf.crosswalk import Crosswalk, apply_bins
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

BUCKET_URL = "https://storage.googleapis.com/global-surface-water/downloads2021"
VERSION = "1_4_2021"
YEAR = 2021  # last year of the occurrence record
NATIVE_RES_M = 30.0
NODATA = 255


def tile_name(lat: float, lon: float) -> str:
    """Tile name (``90W_40N``) of the 10-degree tile containing a point."""
    west = math.floor(lon / 10) * 10
    north = math.floor(lat / 10) * 10 + 10
    ew = f"{abs(west)}{'E' if west >= 0 else 'W'}"
    ns = f"{abs(north)}{'N' if north > 0 else 'S'}"
    return f"{ew}_{ns}"


def tiles_for_bounds(bounds: tuple[float, float, float, float]) -> list[str]:
    """Tiles touching a lon/lat bbox."""
    w, s, e, n = bounds
    out = []
    for lat in range(math.floor(n / 10) * 10, math.floor(s / 10) * 10 - 1, -10):
        for lon in range(math.floor(w / 10) * 10, math.floor(e / 10) * 10 + 1, 10):
            out.append(tile_name(lat + 0.5, lon + 0.5))
    return out


def tile_url(name: str) -> str:
    """HTTPS URL of an occurrence tile."""
    return f"{BUCKET_URL}/occurrence/occurrence_{name}v{VERSION}.tif"


class JrcGsw:
    """JRC Global Surface Water occurrence adapter."""

    family = "landsat_ml"

    def __init__(self, name: str, crosswalk: Crosswalk, reference_year: int, **_):
        self.name = name
        self.crosswalk = crosswalk
        self.year = YEAR

    def urls(self, grid: GeoGrid) -> list[str]:
        """Tile URLs covering a grid."""
        bounds = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds, densify_pts=21)
        return [tile_url(t) for t in tiles_for_bounds(bounds)]

    def fetch(self, grid: GeoGrid, cache: Path) -> xr.Dataset:
        """Occurrence (%) on ``grid``, its bin codes and an edge mask."""
        urls = self.urls(grid)
        cache_file = Path(cache) / self.name / f"{grid_key(grid)}_{VERSION}.tif"

        def read():
            occ = read_on_grid([f"/vsicurl/{u}" for u in urls], grid, nodata=NODATA)
            return {"occurrence": occ}

        bands = cached_read(
            cache_file, grid, read, nodata=NODATA, band_names=["occurrence"]
        )
        occ = bands["occurrence"]
        code = apply_bins(occ, self.crosswalk)
        bands["code"] = code
        bands["edge"] = edge_mask(code, edge_radius(NATIVE_RES_M, grid))
        return make_dataset(
            bands,
            grid,
            {"source": self.name, "year": self.year, "version": VERSION, "urls": urls},
        )

    def evidence(
        self, ds: xr.Dataset, scheme: Scheme, classes: Sequence[int] | None = None
    ) -> xr.DataArray:
        """Crosswalk evidence from occurrence bins, softened at bin edges."""
        return crosswalk_evidence(ds, self.crosswalk, scheme, classes, self.name)
