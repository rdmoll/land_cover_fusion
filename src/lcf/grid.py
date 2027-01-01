"""Build the one output grid that every source is resampled onto.

``utm_epsg`` and ``target_grid`` are copied from ``rdmoll/land_cover_tools``
(``src/imagery.py`` at ``1c899ff``); ``target_grid`` now also enforces the
pixel-size limit. ``grid_from_center`` is new.
"""

from __future__ import annotations

import math

from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import transform, transform_bounds

from lcf.raster_io import GeoGrid

MAX_PIXEL_SIZE_M = 2.0
"""Coarsest output pixel allowed, in meters (a hard project limit)."""


def check_pixel_size(resolution: float) -> None:
    """Raise if ``resolution`` is not a positive size no coarser than the limit."""
    if not 0 < resolution <= MAX_PIXEL_SIZE_M:
        raise ValueError(
            f"pixel size {resolution} m is outside (0, {MAX_PIXEL_SIZE_M}] m; "
            "coarser sources are resampled onto the grid, the grid itself "
            f"is never coarser than {MAX_PIXEL_SIZE_M} m"
        )


def utm_epsg(lon: float, lat: float) -> int:
    """EPSG code of the WGS84 UTM zone containing a point."""
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


def target_grid(
    bbox: tuple[float, float, float, float], resolution: float = 1.0
) -> GeoGrid:
    """Build a north-up UTM grid covering a lon/lat bounding box.

    The grid edges are snapped to whole multiples of ``resolution`` so that
    pixel ``(row, col)`` always covers the same square on the ground.

    Parameters
    ----------
    bbox : tuple of float
        ``(min_lon, min_lat, max_lon, max_lat)`` in WGS84.
    resolution : float
        Pixel size in meters, at most :data:`MAX_PIXEL_SIZE_M`.

    Returns
    -------
    GeoGrid
        Grid in the UTM zone of the bbox center.
    """
    check_pixel_size(resolution)
    lon_c = (bbox[0] + bbox[2]) / 2
    lat_c = (bbox[1] + bbox[3]) / 2
    crs = CRS.from_epsg(utm_epsg(lon_c, lat_c))
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox, densify_pts=21)
    left = math.floor(left / resolution) * resolution
    bottom = math.floor(bottom / resolution) * resolution
    right = math.ceil(right / resolution) * resolution
    top = math.ceil(top / resolution) * resolution
    width = round((right - left) / resolution)
    height = round((top - bottom) / resolution)
    affine = Affine(resolution, 0.0, left, 0.0, -resolution, top)
    return GeoGrid(crs, affine, width, height)


def grid_from_center(
    lon: float,
    lat: float,
    size_m: float | tuple[float, float],
    resolution: float = 1.0,
    epsg: int | None = None,
) -> GeoGrid:
    """Build a north-up square (or rectangular) grid centered on a point.

    The center is projected to UTM (or ``epsg``), the extent is laid out in
    meters around it and the edges are snapped to whole pixels, so a
    3 km x 3 km AOI at 1 m is exactly 3000 x 3000 pixels.

    Parameters
    ----------
    lon, lat : float
        Center in WGS84 degrees.
    size_m : float or (float, float)
        Extent in meters, either one side of a square or ``(width, height)``.
    resolution : float
        Pixel size in meters, at most :data:`MAX_PIXEL_SIZE_M`.
    epsg : int, optional
        Projected CRS in meters. Defaults to the UTM zone of the center.

    Returns
    -------
    GeoGrid
    """
    check_pixel_size(resolution)
    width_m, height_m = (size_m, size_m) if isinstance(size_m, int | float) else size_m
    if width_m <= 0 or height_m <= 0:
        raise ValueError("AOI size must be positive")
    crs = CRS.from_epsg(epsg or utm_epsg(lon, lat))
    if not crs.is_projected:
        raise ValueError(f"EPSG:{crs.to_epsg()} is not a projected CRS in meters")
    xs, ys = transform("EPSG:4326", crs, [lon], [lat])
    cx, cy = xs[0], ys[0]
    width = round(width_m / resolution)
    height = round(height_m / resolution)
    left = round((cx - width * resolution / 2) / resolution) * resolution
    top = round((cy + height * resolution / 2) / resolution) * resolution
    affine = Affine(resolution, 0.0, left, 0.0, -resolution, top)
    return GeoGrid(crs, affine, width, height)
