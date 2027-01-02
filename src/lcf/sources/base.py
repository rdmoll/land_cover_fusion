"""The ``Source`` protocol and the helpers every adapter shares (WP1.1).

An adapter's :meth:`Source.fetch` puts the source's native values on the
AOI's grid and caches them; :meth:`Source.evidence` turns those values into
an evidence array ``(class, y, x)`` in [0, 1], NaN where the source says
nothing.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from lcf.crosswalk import Crosswalk
from lcf.raster_io import GeoGrid, write_raster
from lcf.scheme import Scheme

logger = logging.getLogger(__name__)

EDGE_WEIGHT = 0.5
"""Share of a row's evidence kept within half a source pixel of a boundary."""


class SourceUnavailable(RuntimeError):
    """The source's data could not be reached or is not configured."""


@runtime_checkable
class Source(Protocol):
    """What every source adapter provides (roadmap 3.3)."""

    name: str
    family: str
    year: int | None

    def fetch(self, grid: GeoGrid, cache: Path) -> xr.Dataset:
        """Native values on ``grid``, read from ``cache`` when present."""
        ...

    def evidence(
        self, ds: xr.Dataset, scheme: Scheme, classes: Sequence[int] | None = None
    ) -> xr.DataArray:
        """Evidence ``(class, y, x)`` in [0, 1] or NaN for the pixels in ``ds``."""
        ...


def grid_key(grid: GeoGrid) -> str:
    """Short stable hash of a grid's CRS, transform and size, for cache names."""
    text = f"{grid.crs.to_wkt()}|{tuple(grid.transform)[:6]}|{grid.width}|{grid.height}"
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def grid_coords(grid: GeoGrid) -> dict[str, np.ndarray]:
    """Pixel-center ``x`` and ``y`` coordinates of a north-up grid."""
    t = grid.transform
    x = t.c + t.a * (np.arange(grid.width) + 0.5)
    y = t.f + t.e * (np.arange(grid.height) + 0.5)
    return {"y": y, "x": x}


def read_on_grid(
    paths: Sequence[str],
    grid: GeoGrid,
    nodata: int,
    resampling: Resampling = Resampling.nearest,
    band: int = 1,
) -> np.ndarray:
    """Read one band from one or more rasters, warped onto ``grid``.

    Rasters are read through a warped VRT, so only the blocks that cover the
    grid are fetched, which matters for remote COGs. Where rasters overlap,
    the first one with data wins.

    Parameters
    ----------
    paths : sequence of str
        GDAL paths, e.g. local files or ``/vsicurl/https://...``.
    grid : GeoGrid
        Target grid.
    nodata : int
        Value for pixels no raster covers; also used as the source nodata
        when a file declares none.
    resampling : Resampling
        Nearest for categorical data (the default), bilinear for continuous.
    band : int
        Band to read.

    Returns
    -------
    np.ndarray
        ``(height, width)`` array in the rasters' dtype.
    """
    out: np.ndarray | None = None
    for path in paths:
        try:
            src = rasterio.open(path)
        except rasterio.errors.RasterioIOError as e:
            raise SourceUnavailable(f"cannot open {path}: {e}") from e
        with src:
            src_nodata = src.nodata if src.nodata is not None else nodata
            with WarpedVRT(
                src,
                crs=grid.crs,
                transform=grid.transform,
                width=grid.width,
                height=grid.height,
                resampling=resampling,
                src_nodata=src_nodata,
                nodata=nodata,
            ) as vrt:
                data = vrt.read(band)
        if out is None:
            out = data
        else:
            fill = out == nodata
            out[fill] = data[fill]
        logger.debug("read %s", path)
    if out is None:
        raise ValueError("no paths given")
    return out


def _dilate_1d(mask: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """True where any pixel within ``radius`` along ``axis`` is True."""
    m = np.moveaxis(mask, axis, -1).astype(np.int32)
    pad = np.pad(m, [(0, 0)] * (m.ndim - 1) + [(radius + 1, radius)])
    c = np.cumsum(pad, axis=-1)
    window = c[..., 2 * radius + 1 :] - c[..., : -2 * radius - 1]
    return np.moveaxis(window > 0, -1, axis)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation by a square of half-width ``radius`` pixels.

    Separable and cumulative-sum based, so the cost does not grow with the
    radius.
    """
    mask = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return mask.copy()
    return _dilate_1d(_dilate_1d(mask, radius, 0), radius, 1)


def edge_mask(codes: np.ndarray, radius: int) -> np.ndarray:
    """Pixels within ``radius`` pixels of a change in ``codes``.

    Used to down-weight resampled categorical evidence within half a source
    pixel of a class boundary (roadmap 3.3).
    """
    change = np.zeros(codes.shape, dtype=bool)
    dy = codes[1:, :] != codes[:-1, :]
    dx = codes[:, 1:] != codes[:, :-1]
    change[1:, :] |= dy
    change[:-1, :] |= dy
    change[:, 1:] |= dx
    change[:, :-1] |= dx
    return dilate(change, radius) if radius > 0 else change


def edge_radius(source_res_m: float, grid: GeoGrid) -> int:
    """Half a source pixel, in whole output pixels (0 when not coarser)."""
    if source_res_m <= grid.resolution:
        return 0
    return max(int(np.ceil(0.5 * source_res_m / grid.resolution)) - 1, 0)


def uniform(classes: Sequence[int]) -> np.ndarray:
    """An uninformative distribution on a class axis: equal weight on every
    level-1 code, none on level-2 codes.

    Spreading over level-2 codes too would favor level-1 classes that have
    more children once evidence is summed to level 1.
    """
    l1 = np.array([int(c) % 10 == 0 for c in classes], dtype=np.float32)
    if not l1.any():
        raise ValueError("class axis has no level-1 code")
    return l1 / l1.sum()


def soften(
    ev: np.ndarray, mask: np.ndarray, weight: np.ndarray | float, u: np.ndarray
) -> None:
    """In place: ``E = w * E + (1 - w) * u`` for pixels in ``mask``.

    Parameters
    ----------
    ev : np.ndarray
        ``(K, y, x)`` evidence.
    mask : np.ndarray
        ``(y, x)`` bool.
    weight : float or np.ndarray
        Scalar, or ``(y, x)`` weights (only ``mask`` pixels are used).
    u : np.ndarray
        ``(K,)`` distribution to blend toward, from :func:`uniform`.
    """
    if not mask.any():
        return
    w = weight[mask] if np.ndim(weight) else np.float32(weight)
    ev[:, mask] = w * ev[:, mask] + (1 - w) * u[:, np.newaxis]


def codes_to_evidence(
    codes: np.ndarray,
    lut: np.ndarray,
    edge: np.ndarray | None = None,
    u: np.ndarray | None = None,
    edge_weight: float = EDGE_WEIGHT,
) -> np.ndarray:
    """Look up evidence for native codes; soften it at edges.

    At edge pixels the evidence is ``w * row + (1 - w) * u``, which keeps it
    a distribution but says less. ``u`` is required when ``edge`` is given.

    Returns
    -------
    np.ndarray
        ``(K, height, width)`` float32.
    """
    ev = np.moveaxis(lut[np.asarray(codes, dtype=np.uint8)], -1, 0)
    ev = np.ascontiguousarray(ev)
    if edge is not None:
        if u is None:
            raise ValueError("pass u with edge")
        soften(ev, edge, edge_weight, u)
    return ev


def to_dataarray(
    ev: np.ndarray, ds: xr.Dataset, classes: Sequence[int], name: str
) -> xr.DataArray:
    """Wrap an evidence array with the dataset's coordinates."""
    return xr.DataArray(
        ev,
        dims=("class", "y", "x"),
        coords={"class": np.asarray(classes, dtype=np.uint8), "y": ds.y, "x": ds.x},
        name=name,
    )


def cached_read(
    cache_file: Path,
    grid: GeoGrid,
    read: Callable[[], dict[str, np.ndarray]],
    nodata: int,
    band_names: Sequence[str],
) -> dict[str, np.ndarray]:
    """Read bands from a cache GeoTIFF, or build them with ``read`` and cache.

    ``read()`` returns a mapping of band name to ``(height, width)`` uint8.
    """
    if cache_file.exists():
        with rasterio.open(cache_file) as src:
            if (src.crs, src.transform, src.width, src.height) == (
                grid.crs,
                grid.transform,
                grid.width,
                grid.height,
            ):
                logger.info("cache hit %s", cache_file)
                return {n: src.read(i + 1) for i, n in enumerate(band_names)}
        logger.warning("cache %s is for another grid; rebuilding", cache_file)
    bands = read()
    stack = np.stack([bands[n] for n in band_names]).astype(np.uint8)
    write_raster(cache_file, stack, grid, nodata=nodata, descriptions=tuple(band_names))
    return bands


def make_dataset(
    bands: dict[str, np.ndarray], grid: GeoGrid, attrs: dict
) -> xr.Dataset:
    """Dataset of ``(y, x)`` variables with grid coordinates and attributes."""
    coords = grid_coords(grid)
    return xr.Dataset(
        {k: (("y", "x"), v) for k, v in bands.items()},
        coords=coords,
        attrs={
            "crs": grid.crs.to_wkt(),
            "transform": list(grid.transform)[:6],
            **attrs,
        },
    )


def crosswalk_evidence(
    ds: xr.Dataset,
    crosswalk: Crosswalk,
    scheme: Scheme,
    classes: Sequence[int] | None,
    name: str,
) -> xr.DataArray:
    """Evidence from a ``code`` variable (and ``edge`` if present) via a crosswalk."""
    classes = list(classes) if classes is not None else list(scheme.codes)
    lut = crosswalk.lookup_table(scheme, classes)
    edge = ds["edge"].values.astype(bool) if "edge" in ds else None
    ev = codes_to_evidence(ds["code"].values, lut, edge, uniform(classes))
    return to_dataarray(ev, ds, classes, name)
