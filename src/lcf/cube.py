"""The evidence cube ``E[source, class, y, x]`` in Zarr (roadmap 3.3, WP1.1).

Each source's evidence is computed in row blocks and written into one Zarr
store, so a 3000 x 3000 grid never needs the whole cube in memory. A
``manifest.json`` next to the store records what went in: source years,
URLs or paths, crosswalk hashes, licences, attributions and the git SHA.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

from lcf.config import Config, SourceEntry
from lcf.raster_io import GeoGrid
from lcf.scheme import Scheme
from lcf.sources.base import Source, SourceUnavailable, grid_coords

logger = logging.getLogger(__name__)

BLOCK_ROWS = 512


@dataclass
class CubeResult:
    """What :func:`build_cube` wrote."""

    path: Path
    manifest: Path
    sources: list[str]
    skipped: dict[str, str] = field(default_factory=dict)


def cube_classes(sources: Sequence[Source], scheme: Scheme) -> list[int]:
    """Class axis of the cube: every level-1 code plus any level-2 code a
    crosswalk targets, ascending."""
    codes = set(scheme.level1_codes)
    for s in sources:
        codes |= set(s.crosswalk.target_codes(scheme))
    return sorted(codes)


def git_sha(repo: Path) -> str:
    """Current commit of ``repo``, with ``-dirty`` if there are local changes."""
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def _empty_cube(
    names: Sequence[str], classes: Sequence[int], grid: GeoGrid
) -> xr.Dataset:
    coords = grid_coords(grid)
    shape = (len(names), len(classes), grid.height, grid.width)
    return xr.Dataset(
        {
            "evidence": (
                ("source", "class", "y", "x"),
                # zero-stride views: the template costs no memory
                np.broadcast_to(np.float32(np.nan), shape),
            ),
            "valid": (
                ("source", "y", "x"),
                np.broadcast_to(np.False_, shape[:1] + shape[2:]),
            ),
        },
        coords={
            "source": list(names),
            "class": np.asarray(classes, dtype=np.uint8),
            **coords,
        },
        attrs={
            "crs": grid.crs.to_wkt(),
            "epsg": grid.crs.to_epsg() or 0,
            "transform": list(grid.transform)[:6],
        },
    )


def _entry_record(entry: SourceEntry, source: Source, ds: xr.Dataset) -> dict:
    rec = {
        "title": entry.title,
        "family": entry.family,
        "year": source.year,
        "license": entry.license,
        "commercial_use": entry.commercial_use,
        "share_alike": entry.share_alike,
        "attribution": entry.attribution,
        "terms_url": entry.terms_url,
        "terms_checked_on": entry.terms_checked_on,
        "crosswalk_sha256": source.crosswalk.sha256,
    }
    for k in ("urls", "paths", "path", "version", "sha256"):
        if k in ds.attrs:
            rec[k] = ds.attrs[k]
    return rec


def build_cube(
    cfg: Config,
    scheme: Scheme,
    sources: Sequence[Source],
    out_dir: Path | None = None,
    allow_missing: bool = False,
) -> CubeResult:
    """Fetch every source, compute its evidence and write the cube.

    Parameters
    ----------
    cfg : Config
    scheme : Scheme
    sources : sequence of Source
        Adapters, in the config's order.
    out_dir : Path, optional
        Defaults to ``cfg.outputs.dir``. The cube is ``evidence.zarr`` there.
    allow_missing : bool
        If true, a source whose data cannot be reached is skipped and listed
        in the manifest instead of stopping the run.
    """
    grid = cfg.grid()
    out_dir = Path(out_dir or cfg.outputs.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched: list[tuple[Source, xr.Dataset]] = []
    skipped: dict[str, str] = {}
    for s in sources:
        try:
            ds = s.fetch(grid, cfg.outputs.cache_dir)
        except SourceUnavailable as e:
            if not allow_missing:
                raise
            logger.warning("skipping %s: %s", s.name, e)
            skipped[s.name] = str(e)
            continue
        fetched.append((s, ds))
    if not fetched:
        raise SourceUnavailable("no source could be fetched")

    classes = cube_classes([s for s, _ in fetched], scheme)
    names = [s.name for s, _ in fetched]
    store = out_dir / "evidence.zarr"
    template = _empty_cube(names, classes, grid)
    chunks = {"source": 1, "class": len(classes), "y": BLOCK_ROWS, "x": BLOCK_ROWS}
    encoding = {
        "evidence": {"chunks": tuple(chunks[d] for d in template.evidence.dims)},
        "valid": {"chunks": (1, BLOCK_ROWS, BLOCK_ROWS)},
    }
    template.to_zarr(store, mode="w", encoding=encoding, consolidated=False)
    for i, (s, ds) in enumerate(fetched):
        for y0 in range(0, grid.height, BLOCK_ROWS):
            ys = slice(y0, min(y0 + BLOCK_ROWS, grid.height))
            ev = s.evidence(ds.isel(y=ys), scheme, classes).values
            block = xr.Dataset(
                {
                    "evidence": (("source", "class", "y", "x"), ev[np.newaxis]),
                    "valid": (
                        ("source", "y", "x"),
                        np.isfinite(ev).all(axis=0)[np.newaxis],
                    ),
                }
            )
            block.to_zarr(
                store,
                region={"source": slice(i, i + 1), "y": ys, "x": slice(None)},
                consolidated=False,
            )
        logger.info("wrote evidence for %s", s.name)

    catalog = {e.key: e for e in cfg.sources}
    manifest = {
        "aoi": cfg.aoi.name,
        "reference_year": cfg.reference_year,
        "grid": {
            "epsg": grid.crs.to_epsg(),
            "transform": list(grid.transform)[:6],
            "width": grid.width,
            "height": grid.height,
        },
        "scheme": scheme.name,
        "classes": classes,
        "git_sha": git_sha(cfg.base_dir),
        "sources": {s.name: _entry_record(catalog[s.name], s, ds) for s, ds in fetched},
        "skipped": skipped,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, default=str))
    return CubeResult(store, mpath, names, skipped)


def open_cube(path: Path) -> xr.Dataset:
    """Open an evidence cube lazily."""
    return xr.open_zarr(path, consolidated=False)
