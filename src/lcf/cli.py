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


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    parser = argparse.ArgumentParser(prog="lcf", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid", help="write an empty label COG on the AOI's grid")
    g.add_argument("--config", type=Path, required=True)
    g.add_argument("--output", type=Path, help="override <outputs.dir>/grid.tif")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
