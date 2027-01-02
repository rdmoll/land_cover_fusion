"""Load and validate a run configuration (roadmap WP0.3).

A config names one AOI, the output grid, the reference year, the scheme, how
the outputs may be used, which sources are enabled, fusion parameters and
where outputs go. Everything that decides a pixel's label is in the config
or in versioned files it points to, so runs are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from lcf.grid import check_pixel_size, grid_from_center, target_grid
from lcf.raster_io import GeoGrid

CONUS_BBOX = (-125.0, 24.0, -66.5, 49.5)
"""Rough lon/lat box of the contiguous US, used to catch CONUS-only sources."""


@dataclass(frozen=True)
class AOIConfig:
    """Area of interest: either a center and size, or a lon/lat bbox."""

    name: str
    center: tuple[float, float] | None = None
    size_m: tuple[float, float] | None = None
    bbox: tuple[float, float, float, float] | None = None
    epsg: int | None = None
    description: str = ""

    @property
    def lonlat_center(self) -> tuple[float, float]:
        """Center of the AOI in WGS84."""
        if self.center is not None:
            return self.center
        assert self.bbox is not None
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)


@dataclass(frozen=True)
class UseConfig:
    """How outputs may be used, which decides which sources are allowed."""

    commercial: bool = True
    allow_share_alike: bool = False
    allow_earth_engine: bool = False


@dataclass(frozen=True)
class SourceEntry:
    """One source from ``catalog/sources.yaml``."""

    key: str
    title: str
    family: str
    access: str
    coverage: str
    license: str
    commercial_use: str
    share_alike: bool
    attribution_required: bool
    terms_checked: bool
    attribution: str = ""
    terms_url: str = ""
    terms_checked_on: str = ""


@dataclass(frozen=True)
class FusionConfig:
    """Fusion parameters (used from Phase 2)."""

    method: str = "rules_pool"
    min_confidence: float = 0.5
    year_decay_per_year: float = 0.1


@dataclass(frozen=True)
class OutputConfig:
    """Where a run writes its files."""

    dir: Path
    cache_dir: Path


@dataclass(frozen=True)
class Config:
    """Full run configuration."""

    aoi: AOIConfig
    resolution: float
    reference_year: int
    scheme_path: Path
    use: UseConfig
    sources: tuple[SourceEntry, ...]
    fusion: FusionConfig
    outputs: OutputConfig
    extra: dict[str, Any] = field(default_factory=dict)
    source_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    base_dir: Path = field(default_factory=Path.cwd)

    @property
    def crosswalk_dir(self) -> Path:
        """Directory holding ``<source>.yaml`` crosswalks."""
        return self.base_dir / "crosswalks"

    def grid(self) -> GeoGrid:
        """The output grid for this AOI and resolution."""
        if self.aoi.center is not None:
            assert self.aoi.size_m is not None
            lon, lat = self.aoi.center
            return grid_from_center(
                lon, lat, self.aoi.size_m, self.resolution, self.aoi.epsg
            )
        assert self.aoi.bbox is not None
        if self.aoi.epsg is not None:
            raise ValueError("aoi.epsg is only supported with aoi.center")
        return target_grid(self.aoi.bbox, self.resolution)


def load_catalog(path: Path) -> dict[str, SourceEntry]:
    """Read ``catalog/sources.yaml``."""
    with Path(path).open() as f:
        raw = yaml.safe_load(f)
    out = {}
    for key, v in raw.items():
        entry = SourceEntry(
            key=key,
            title=str(v["title"]),
            family=str(v["family"]),
            access=str(v["access"]),
            coverage=str(v["coverage"]),
            license=str(v["license"]),
            commercial_use=str(v["commercial_use"]),
            share_alike=bool(v["share_alike"]),
            attribution_required=bool(v["attribution_required"]),
            terms_checked=bool(v["terms_checked"]),
            attribution=str(v.get("attribution", "")),
            terms_url=str(v.get("terms_url", "")),
            terms_checked_on=str(v.get("terms_checked_on", "")),
        )
        if entry.commercial_use not in {"yes", "no", "check"}:
            raise ValueError(f"{key}: commercial_use must be yes, no or check")
        if entry.coverage not in {"conus", "global"}:
            raise ValueError(f"{key}: coverage must be conus or global")
        if entry.terms_checked and not (entry.terms_url and entry.terms_checked_on):
            raise ValueError(
                f"{key}: terms_checked needs terms_url and terms_checked_on"
            )
        if entry.attribution_required and entry.terms_checked and not entry.attribution:
            raise ValueError(f"{key}: attribution is required but not given")
        out[key] = entry
    return out


def _in_conus(lon: float, lat: float) -> bool:
    w, s, e, n = CONUS_BBOX
    return w <= lon <= e and s <= lat <= n


def check_sources(
    sources: tuple[SourceEntry, ...], use: UseConfig, aoi: AOIConfig
) -> None:
    """Raise if an enabled source is not allowed for this use or AOI.

    Rules: a commercial run needs ``commercial_use: yes``; share-alike
    licences need ``allow_share_alike``; Earth Engine sources need
    ``allow_earth_engine``; CONUS-only sources need a CONUS AOI.
    """
    problems = []
    lon, lat = aoi.lonlat_center
    for s in sources:
        if use.commercial and s.commercial_use != "yes":
            problems.append(
                f"{s.key}: commercial use is '{s.commercial_use}' in the catalog "
                "(check its terms, then update catalog/sources.yaml)"
            )
        if s.share_alike and not use.allow_share_alike:
            problems.append(
                f"{s.key}: {s.license} is share-alike; set use.allow_share_alike "
                "to enable it"
            )
        if s.access == "earth_engine" and not use.allow_earth_engine:
            problems.append(f"{s.key}: needs Earth Engine, which this config disallows")
        if s.coverage == "conus" and not _in_conus(lon, lat):
            problems.append(f"{s.key}: covers the contiguous US only")
    if problems:
        raise ValueError("source check failed:\n  " + "\n  ".join(problems))


def parse_config(
    raw: dict[str, Any],
    base_dir: Path | None = None,
    catalog: dict[str, SourceEntry] | None = None,
) -> Config:
    """Build a :class:`Config` from a parsed YAML mapping.

    Parameters
    ----------
    raw : dict
        Mapping as loaded from YAML.
    base_dir : Path, optional
        Directory that relative paths are resolved against (the repo root).
        Defaults to the current working directory.
    catalog : dict, optional
        Source catalog. Defaults to ``<base_dir>/catalog/sources.yaml``.
    """
    base = base_dir or Path.cwd()

    def path(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else base / p

    a = dict(raw["aoi"])
    center = tuple(float(v) for v in a["center"]) if "center" in a else None
    bbox = tuple(float(v) for v in a["bbox"]) if "bbox" in a else None
    if (center is None) == (bbox is None):
        raise ValueError("aoi needs exactly one of 'center' (with size_m) or 'bbox'")
    size_m = None
    if center is not None:
        if len(center) != 2 or not (
            -180 <= center[0] <= 180 and -90 <= center[1] <= 90
        ):
            raise ValueError("aoi.center must be [lon, lat] in degrees")
        if "size_m" not in a:
            raise ValueError("aoi.size_m is required with aoi.center")
        s = a["size_m"]
        size_m = (
            (float(s), float(s))
            if isinstance(s, int | float)
            else tuple(float(v) for v in s)
        )
        if len(size_m) != 2 or min(size_m) <= 0:
            raise ValueError("aoi.size_m must be a positive number or [width, height]")
    if bbox is not None and (
        len(bbox) != 4 or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]
    ):
        raise ValueError("aoi.bbox must be [min_lon, min_lat, max_lon, max_lat]")
    aoi = AOIConfig(
        name=str(a["name"]),
        center=center,
        size_m=size_m,
        bbox=bbox,
        epsg=int(a["epsg"]) if a.get("epsg") is not None else None,
        description=str(a.get("description", "")),
    )

    resolution = float(raw["grid"]["resolution"])
    check_pixel_size(resolution)

    year = int(raw["reference_year"])
    if not 1985 <= year <= 2100:
        raise ValueError("reference_year looks wrong")

    use = UseConfig(**raw.get("use", {}))
    cat = (
        catalog if catalog is not None else load_catalog(base / "catalog/sources.yaml")
    )
    enabled = list(raw.get("sources", {}).get("enabled") or [])
    unknown = [k for k in enabled if k not in cat]
    if unknown:
        raise ValueError(f"unknown sources {unknown}; add them to catalog/sources.yaml")
    if len(set(enabled)) != len(enabled):
        raise ValueError("a source is enabled twice")
    sources = tuple(cat[k] for k in enabled)
    check_sources(sources, use, aoi)
    options = dict(raw.get("sources", {}).get("options") or {})
    unknown_opts = [k for k in options if k not in cat]
    if unknown_opts:
        raise ValueError(f"options for unknown sources {unknown_opts}")

    fusion = FusionConfig(**raw.get("fusion", {}))
    if not 0 <= fusion.min_confidence <= 1:
        raise ValueError("fusion.min_confidence must be in [0, 1]")

    o = raw["outputs"]
    outputs = OutputConfig(
        dir=path(o["dir"]), cache_dir=path(o.get("cache_dir", "cache"))
    )

    known = {
        "aoi",
        "grid",
        "reference_year",
        "scheme",
        "use",
        "sources",
        "fusion",
        "outputs",
    }
    return Config(
        aoi=aoi,
        resolution=resolution,
        reference_year=year,
        scheme_path=path(raw.get("scheme", "schemes/v1.yaml")),
        use=use,
        sources=sources,
        fusion=fusion,
        outputs=outputs,
        extra={k: v for k, v in raw.items() if k not in known},
        source_options={k: dict(v or {}) for k, v in options.items()},
        base_dir=base,
    )


def load_config(path: Path, base_dir: Path | None = None) -> Config:
    """Read a YAML config file.

    Relative paths inside the file are resolved against ``base_dir``, which
    defaults to the current working directory (run from the repo root).
    """
    with Path(path).open() as f:
        raw = yaml.safe_load(f)
    return parse_config(raw, base_dir=base_dir)
