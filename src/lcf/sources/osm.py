"""OpenStreetMap features from a local GeoJSON export (ODbL, share-alike).

OSM is off by default: its ODbL licence would likely make a label raster
built from it a derivative database that must stay ODbL if shared (OSMF
Licence and Legal FAQ, checked 2027-01-02). A config enables it only with
``use.allow_share_alike: true`` and a file path::

    sources:
      options:
        osm:
          path: data/osm/dayton.geojson   # WGS84 FeatureCollection of OSM ways

Features are sorted into the categories of ``crosswalks/osm.yaml`` by their
tags, then burnt onto the grid in a fixed order so that later layers (water,
roads, buildings) override earlier ones (land use). Roads are buffered by a
width per ``highway`` class; polygons are eroded by one pixel first to absorb
small registration errors (roadmap 3.3).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import xarray as xr
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from lcf.crosswalk import Crosswalk
from lcf.raster_io import GeoGrid
from lcf.scheme import Scheme
from lcf.sources.base import (
    SourceUnavailable,
    cached_read,
    crosswalk_evidence,
    dilate,
    grid_key,
    make_dataset,
)

WATER, BUILDING, ROAD_MAJOR, ROAD_MINOR, PARKING = 1, 2, 3, 4, 5
FOREST, SCRUB, GRASS, FARMLAND, WETLAND, BARE = 6, 7, 8, 9, 10, 11
PARK, RESIDENTIAL, INDUSTRIAL = 12, 13, 14

BURN_ORDER = (
    RESIDENTIAL,
    INDUSTRIAL,
    FARMLAND,
    PARK,
    GRASS,
    SCRUB,
    FOREST,
    WETLAND,
    BARE,
    PARKING,
    WATER,
    ROAD_MINOR,
    ROAD_MAJOR,
    BUILDING,
)
"""Later categories overwrite earlier ones."""

ROAD_HALF_WIDTH_M = {
    "motorway": 7.0,
    "trunk": 6.0,
    "primary": 5.0,
    "secondary": 4.0,
    "tertiary": 3.5,
    "unclassified": 3.0,
    "residential": 3.0,
    "service": 2.0,
}
"""Half carriageway width by ``highway`` tag, in meters (rough defaults)."""

MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def categorize(tags: dict) -> int:
    """OSM category code for a feature's tags, 0 if none applies."""
    t = {k: str(v) for k, v in tags.items()}
    if "building" in t and t["building"] != "no":
        return BUILDING
    hw = t.get("highway")
    if hw in ROAD_HALF_WIDTH_M:
        return ROAD_MAJOR if hw in MAJOR_ROADS else ROAD_MINOR
    if t.get("amenity") == "parking":
        return PARKING
    if (
        t.get("natural") == "water"
        or "water" in t
        or t.get("waterway") == "riverbank"
        or t.get("landuse") in {"reservoir", "basin"}
    ):
        return WATER
    nat, lu, lei = t.get("natural"), t.get("landuse"), t.get("leisure")
    if nat == "wetland":
        return WETLAND
    if nat == "wood" or lu == "forest":
        return FOREST
    if nat in {"scrub", "heath"}:
        return SCRUB
    if nat in {"bare_rock", "sand", "beach", "scree"}:
        return BARE
    if lu in {"grass", "meadow"} or nat == "grassland":
        return GRASS
    if lu in {"farmland", "orchard", "vineyard"}:
        return FARMLAND
    if lei in {"park", "pitch", "golf_course"}:
        return PARK
    if lu == "residential":
        return RESIDENTIAL
    if lu in {"industrial", "commercial", "retail"}:
        return INDUSTRIAL
    return 0


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return ~dilate(~mask, radius)


def burn_features(features: Sequence[dict], grid: GeoGrid) -> np.ndarray:
    """Rasterize categorized OSM features onto ``grid`` (uint8 category codes).

    Parameters
    ----------
    features : sequence of dict
        GeoJSON features in WGS84 with OSM tags as ``properties``.
    grid : GeoGrid
    """
    shape = (grid.height, grid.width)
    out = np.zeros(shape, dtype=np.uint8)
    by_cat: dict[int, list[dict]] = {}
    for f in features:
        cat = categorize(f.get("properties") or {})
        if cat and f.get("geometry"):
            by_cat.setdefault(cat, []).append(f)
    for cat in BURN_ORDER:
        feats = by_cat.get(cat, [])
        if not feats:
            continue
        if cat in (ROAD_MAJOR, ROAD_MINOR):
            for hw, half in ROAD_HALF_WIDTH_M.items():
                geoms = [
                    transform_geom("EPSG:4326", grid.crs, f["geometry"])
                    for f in feats
                    if f["properties"].get("highway") == hw
                ]
                if not geoms:
                    continue
                line = rasterize(
                    geoms,
                    out_shape=shape,
                    transform=grid.transform,
                    all_touched=True,
                    dtype=np.uint8,
                ).astype(bool)
                r = max(int(round(half / grid.resolution)) - 1, 0)
                out[dilate(line, r)] = cat
            continue
        geoms = [transform_geom("EPSG:4326", grid.crs, f["geometry"]) for f in feats]
        mask = rasterize(
            geoms,
            out_shape=shape,
            transform=grid.transform,
            all_touched=False,
            dtype=np.uint8,
        ).astype(bool)
        if cat != BUILDING:
            mask = _erode(mask, 1)
        out[mask] = cat
    return out


class Osm:
    """OpenStreetMap adapter reading a local GeoJSON export."""

    family = "osm"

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
        self.year = None  # OSM is a snapshot; its date is recorded from the file
        self.options = dict(options or {})
        self.base_dir = base_dir or Path.cwd()

    def path(self) -> Path:
        """The configured GeoJSON file."""
        p = self.options.get("path")
        if not p:
            raise SourceUnavailable("osm: set sources.options.osm.path in the config")
        p = Path(p)
        p = p if p.is_absolute() else self.base_dir / p
        if not p.exists():
            raise SourceUnavailable(f"osm: {p} does not exist")
        return p

    def fetch(self, grid: GeoGrid, cache: Path) -> xr.Dataset:
        """OSM category codes on ``grid``."""
        path = self.path()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        cache_file = Path(cache) / self.name / f"{grid_key(grid)}_{digest}.tif"

        def read():
            features = json.loads(path.read_text())["features"]
            return {"code": burn_features(features, grid)}

        bands = cached_read(cache_file, grid, read, nodata=0, band_names=["code"])
        return make_dataset(
            bands, grid, {"source": self.name, "path": str(path), "sha256": digest}
        )

    def evidence(
        self, ds: xr.Dataset, scheme: Scheme, classes: Sequence[int] | None = None
    ) -> xr.DataArray:
        """Crosswalk evidence; untagged pixels carry none."""
        return crosswalk_evidence(ds, self.crosswalk, scheme, classes, self.name)
