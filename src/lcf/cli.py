"""Command line entry point: ``lcf <command> --config <file>``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from lcf.config import load_config
from lcf.raster_io import GeoGrid, write_cog
from lcf.scheme import load_scheme

logger = logging.getLogger("lcf")


def write_empty_grid(
    config_path: Path, output: Path | None = None
) -> tuple[Path, GeoGrid]:
    """Write an all-nodata label COG on the config's grid.

    This is the Phase 0 acceptance check: the grid, CRS, scheme color table
    and COG writer all work for an AOI before any source is added.

    Returns
    -------
    path : Path
        The file written (``<outputs.dir>/grid.tif`` unless ``output`` is given).
    grid : GeoGrid
    """
    cfg = load_config(config_path)
    scheme = load_scheme(cfg.scheme_path)
    grid = cfg.grid()
    path = output or cfg.outputs.dir / "grid.tif"
    data = np.full((grid.height, grid.width), scheme.nodata, dtype=np.uint8)
    write_cog(
        path,
        data,
        grid,
        nodata=scheme.nodata,
        colormap=scheme.colormap(),
        descriptions=(f"land_cover_{scheme.name}",),
    )
    return path, grid


def build_evidence_cube(
    config_path: Path, output: Path | None = None, allow_missing: bool = False
) -> tuple[Path, dict]:
    """Fetch the config's sources, write the evidence cube and diagnostics.

    This is the Phase 1 acceptance check (roadmap WP1.1 to WP1.4).

    Returns
    -------
    out_dir : Path
        Directory holding ``evidence.zarr``, ``manifest.json`` and
        ``diagnostics/``.
    summary : dict
        The manifest plus diagnostic statistics.
    """
    import json

    from lcf.cube import build_cube, open_cube
    from lcf.diagnostics import write_diagnostics
    from lcf.sources import build_sources

    cfg = load_config(config_path)
    scheme = load_scheme(cfg.scheme_path)
    sources = build_sources(cfg, scheme)
    result = build_cube(cfg, scheme, sources, output, allow_missing=allow_missing)
    out_dir = result.path.parent
    diag = write_diagnostics(open_cube(result.path), scheme, out_dir / "diagnostics")
    summary = json.loads(result.manifest.read_text())
    summary["diagnostics"] = diag.stats
    result.manifest.write_text(json.dumps(summary, indent=2, default=str))
    return out_dir, summary


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    parser = argparse.ArgumentParser(prog="lcf", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid", help="write an empty label COG on the AOI's grid")
    g.add_argument("--config", type=Path, required=True)
    g.add_argument("--output", type=Path, help="override <outputs.dir>/grid.tif")
    c = sub.add_parser("cube", help="build the evidence cube and diagnostics")
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--output", type=Path, help="override <outputs.dir>")
    c.add_argument(
        "--allow-missing",
        action="store_true",
        help="skip sources whose data can't be reached (listed in manifest.json)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "grid":
        path, grid = write_empty_grid(args.config, args.output)
        left, bottom, right, top = grid.bounds
        logger.info(
            "%s: %s, %d x %d px at %g m, bounds %.1f %.1f %.1f %.1f",
            path,
            grid.crs,
            grid.width,
            grid.height,
            grid.resolution,
            left,
            bottom,
            right,
            top,
        )
    elif args.command == "cube":
        out_dir, summary = build_evidence_cube(
            args.config, args.output, args.allow_missing
        )
        logger.info(
            "%s: cube of %s; skipped %s",
            out_dir,
            ", ".join(summary["sources"]),
            ", ".join(summary["skipped"]) or "none",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
