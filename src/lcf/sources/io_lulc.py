"""Esri / Impact Observatory 10 m annual land use land cover (9 classes).

One COG per UTM zone and latitude band per year on the AWS open data bucket
``io-10m-annual-lulc``, e.g. ``16S_2024.tif`` (2017 onward). Licence CC BY 4.0
(checked 2027-01-02, registry.opendata.aws/io-lulc).
"""

from __future__ import annotations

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

BUCKET_URL = "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com"
FIRST_YEAR = 2017
LAST_YEAR = 2025
NATIVE_RES_M = 10.0
LEGEND = (0, 1, 2, 4, 5, 7, 8, 9, 10, 11)
BANDS = "CDEFGHJKLMNPQRSTUVWX"  # MGRS latitude bands, 8 degrees each from 80 S


def pick_year(reference_year: int) -> int:
    """The reference year, clipped to the years published."""
    return min(max(reference_year, FIRST_YEAR), LAST_YEAR)


def zone_band(lat: float, lon: float) -> str:
    """UTM zone and MGRS latitude band of a point, e.g. ``16S``.

    Norway and Svalbard zone exceptions are ignored; they do not affect the
    test sites.
    """
    if not -80 <= lat < 84:
        raise ValueError("latitude outside the UTM bands")
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    band = BANDS[min(int((lat + 80) // 8), len(BANDS) - 1)]
    return f"{zone:02d}{band}"


def tiles_for_bounds(bounds: tuple[float, float, float, float]) -> list[str]:
    """Zone-band tiles touching a lon/lat bbox (corners and center)."""
    w, s, e, n = bounds
    pts = [((s + n) / 2, (w + e) / 2), (s, w), (s, e), (n, w), (n, e)]
    out: list[str] = []
    for lat, lon in pts:
        t = zone_band(lat, lon)
        if t not in out:
            out.append(t)
    return out


def tile_url(tile: str, year: int) -> str:
    """HTTPS URL of one zone-band tile."""
    return f"{BUCKET_URL}/{tile}_{year}.tif"


class IoLulcAnnual:
    """Impact Observatory annual LULC adapter."""

    family = "sentinel_ml"

    def __init__(self, name: str, crosswalk: Crosswalk, reference_year: int, **_):
        self.name = name
        self.crosswalk = crosswalk
        self.year = pick_year(reference_year)

    def urls(self, grid: GeoGrid) -> list[str]:
        """Tile URLs covering a grid; the center's tile comes first."""
        bounds = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds, densify_pts=21)
        return [tile_url(t, self.year) for t in tiles_for_bounds(bounds)]

    def fetch(self, grid: GeoGrid, cache: Path) -> xr.Dataset:
        """IO codes on ``grid``, plus an edge mask."""
        urls = self.urls(grid)
        cache_file = Path(cache) / self.name / f"{grid_key(grid)}_{self.year}.tif"

        def read():
            codes = read_on_grid([f"/vsicurl/{u}" for u in urls], grid, nodata=0)
            return {"code": codes}

        bands = cached_read(cache_file, grid, read, nodata=0, band_names=["code"])
        bands["edge"] = edge_mask(bands["code"], edge_radius(NATIVE_RES_M, grid))
        return make_dataset(
            bands, grid, {"source": self.name, "year": self.year, "urls": urls}
        )

    def evidence(
        self, ds: xr.Dataset, scheme: Scheme, classes: Sequence[int] | None = None
    ) -> xr.DataArray:
        """Crosswalk evidence, softened at class edges."""
        return crosswalk_evidence(ds, self.crosswalk, scheme, classes, self.name)
