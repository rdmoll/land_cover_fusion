"""Source adapters (Phase 1): one module per data source, on a shared protocol."""

from __future__ import annotations

from pathlib import Path

from lcf.config import Config
from lcf.crosswalk import load_crosswalk
from lcf.scheme import Scheme
from lcf.sources.base import Source, SourceUnavailable
from lcf.sources.io_lulc import IoLulcAnnual
from lcf.sources.jrc_gsw import JrcGsw
from lcf.sources.nlcd import NlcdAnnual
from lcf.sources.osm import Osm
from lcf.sources.worldcover import WorldCover

ADAPTERS = {
    "esa_worldcover": WorldCover,
    "io_lulc_annual": IoLulcAnnual,
    "nlcd_annual": NlcdAnnual,
    "jrc_gsw": JrcGsw,
    "osm": Osm,
}
"""Catalog key -> adapter class, for the sources that have one."""

__all__ = ["ADAPTERS", "Source", "SourceUnavailable", "build_sources"]


def build_sources(cfg: Config, scheme: Scheme) -> list[Source]:
    """Adapters for every source the config enables, with their crosswalks.

    Raises
    ------
    ValueError
        If an enabled source has no adapter yet.
    """
    out = []
    for entry in cfg.sources:
        cls = ADAPTERS.get(entry.key)
        if cls is None:
            raise ValueError(f"{entry.key} has no adapter yet")
        crosswalk = load_crosswalk(
            Path(cfg.crosswalk_dir) / f"{entry.key}.yaml", scheme
        )
        out.append(
            cls(
                name=entry.key,
                crosswalk=crosswalk,
                reference_year=cfg.reference_year,
                options=cfg.source_options.get(entry.key, {}),
                base_dir=cfg.base_dir,
            )
        )
    return out
