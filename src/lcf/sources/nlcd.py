"""USGS Annual NLCD (Collection 1) land cover, confidence and impervious, 30 m.

CONUS only, public domain (US government public domain label, checked
2027-01-02 on data.usgs.gov). USGS serves it from EarthExplorer, the MRLC
site and viewer, ScienceBase, and a requester-pays S3 bucket
(``s3://usgs-landcover/annual-nlcd/``), so there is no fixed open URL to
build. Paths are set per run in the config::

    sources:
      options:
        nlcd_annual:
          land_cover: data/nlcd/Annual_NLCD_LndCov_{year}_CU_C1V1.tif
          confidence: data/nlcd/Annual_NLCD_LndCnf_{year}_CU_C1V1.tif   # optional
          impervious: data/nlcd/Annual_NLCD_FctImp_{year}_CU_C1V1.tif   # optional

Any GDAL path works, e.g. a clip downloaded from the MRLC viewer, or
``/vsis3/usgs-landcover/...`` with AWS credentials and
``AWS_REQUEST_PAYER=requester`` (which bills the caller).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import xarray as xr

from lcf.crosswalk import Crosswalk
from lcf.raster_io import GeoGrid
from lcf.scheme import Scheme
from lcf.sources.base import (
    EDGE_WEIGHT,
    SourceUnavailable,
    cached_read,
    codes_to_evidence,
    edge_mask,
    edge_radius,
    grid_key,
    make_dataset,
    read_on_grid,
    soften,
    to_dataarray,
    uniform,
)

logger = logging.getLogger(__name__)

FIRST_YEAR = 1985
LAST_YEAR = 2025
NATIVE_RES_M = 30.0
NODATA = 250
DEVELOPED = (21, 22, 23, 24)
BUILT = 70
LEGEND = (11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95, NODATA)


def pick_year(reference_year: int) -> int:
    """The reference year, clipped to the years published."""
    return min(max(reference_year, FIRST_YEAR), LAST_YEAR)


def refine_developed(
    ev: np.ndarray, codes: np.ndarray, impervious: np.ndarray, classes: Sequence[int]
) -> np.ndarray:
    """Set built evidence to the impervious fraction in developed pixels.

    In classes 21-24 the built (70) share becomes the pixel's impervious
    fraction; the rest of the row is rescaled to fill ``1 - f``. Other
    pixels, and pixels with no impervious value (> 100), are unchanged.
    """
    classes = list(classes)
    if BUILT not in classes:
        return ev
    b = classes.index(BUILT)
    f = impervious.astype(np.float32) / 100.0
    sel = np.isin(codes, DEVELOPED) & (impervious <= 100)
    if not sel.any():
        return ev
    rows = ev[:, sel]  # (K, n)
    rest = rows.sum(axis=0) - rows[b]
    scale = np.where(rest > 0, (1 - f[sel]) / np.where(rest > 0, rest, 1), 0)
    rows = rows * scale
    rows[b] = f[sel]
    ev[:, sel] = rows
    return ev


def temper(ev: np.ndarray, confidence: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Blend evidence toward ``u`` by the land cover confidence (0-100 %).

    ``E' = c * E + (1 - c) * u``. Pixels with no confidence value (> 100)
    are unchanged.
    """
    ok = confidence <= 100
    soften(ev, ok, confidence.astype(np.float32) / 100.0, u)
    return ev


class NlcdAnnual:
    """Annual NLCD adapter (land cover, optional confidence and impervious)."""

    family = "landsat_ml"

    def __init__(
        self,
        name: str,
        crosswalk: Crosswalk,
        reference_year: int,
        options: dict | None = None,
        base_dir: Path | None = None,
        **_,
    ):
        self.name = name
        self.crosswalk = crosswalk
        self.year = pick_year(reference_year)
        self.options = dict(options or {})
        self.base_dir = base_dir or Path.cwd()

    def paths(self) -> dict[str, str]:
        """Configured GDAL paths for this year, by band name."""
        out = {}
        for band in ("land_cover", "confidence", "impervious"):
            template = self.options.get(band)
            if not template:
                continue
            p = str(template).format(year=self.year)
            local = "://" not in p and not p.startswith("/vsi")
            if local and not Path(p).is_absolute():
                p = str(self.base_dir / p)
            if local and band != "land_cover" and not Path(p).exists():
                logger.warning("nlcd_annual: no %s file at %s; skipping it", band, p)
                continue
            out[band] = p
        if "land_cover" not in out:
            raise SourceUnavailable(
                "nlcd_annual: set sources.options.nlcd_annual.land_cover in the "
                "config (USGS has no open URL; see lcf.sources.nlcd)"
            )
        return out

    def fetch(self, grid: GeoGrid, cache: Path) -> xr.Dataset:
        """NLCD codes, confidence and impervious on ``grid``, plus edges."""
        paths = self.paths()
        names = list(paths)
        bands_id = "-".join(names)
        cache_file = (
            Path(cache) / self.name / f"{grid_key(grid)}_{self.year}_{bands_id}.tif"
        )

        def read():
            out = {}
            for band, p in paths.items():
                if "://" in p:
                    p = f"/vsicurl/{p}"
                out[band] = read_on_grid([p], grid, nodata=NODATA)
            return out

        bands = cached_read(cache_file, grid, read, nodata=NODATA, band_names=names)
        bands["code"] = bands.pop("land_cover")
        bands["edge"] = edge_mask(bands["code"], edge_radius(NATIVE_RES_M, grid))
        return make_dataset(
            bands, grid, {"source": self.name, "year": self.year, "paths": paths}
        )

    def evidence(
        self, ds: xr.Dataset, scheme: Scheme, classes: Sequence[int] | None = None
    ) -> xr.DataArray:
        """Crosswalk evidence, refined by impervious fraction and confidence."""
        classes = list(classes) if classes is not None else list(scheme.codes)
        lut = self.crosswalk.lookup_table(scheme, classes)
        codes = ds["code"].values
        u = uniform(classes)
        ev = codes_to_evidence(codes, lut)
        if "impervious" in ds:
            ev = refine_developed(ev, codes, ds["impervious"].values, classes)
        if "confidence" in ds:
            ev = temper(ev, ds["confidence"].values, u)
        soften(ev, ds["edge"].values.astype(bool), EDGE_WEIGHT, u)
        return to_dataarray(ev, ds, classes, self.name)
