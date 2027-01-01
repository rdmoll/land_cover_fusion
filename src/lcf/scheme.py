"""Load and validate a land cover scheme, and map it to other legends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lcf.raster_io import hex_to_rgba


@dataclass(frozen=True)
class SchemeClass:
    """One class of a scheme.

    Attributes
    ----------
    code : int
        Pixel value, 1 to 254.
    name : str
        Short machine name.
    color : str
        ``#RRGGBB`` color for the GeoTIFF color table.
    definition : str
        What the class covers, in land cover (not land use) terms.
    parent : int or None
        Level-1 code for a level-2 class, ``None`` for a level-1 class.
    """

    code: int
    name: str
    color: str
    definition: str
    parent: int | None


@dataclass(frozen=True)
class Scheme:
    """A two-level land cover scheme stored as uint8 codes."""

    name: str
    nodata: int
    unresolved: int
    classes: tuple[SchemeClass, ...]

    @property
    def codes(self) -> tuple[int, ...]:
        """All class codes in ascending order."""
        return tuple(c.code for c in self.classes)

    @property
    def level1_codes(self) -> tuple[int, ...]:
        """Level-1 codes in ascending order."""
        return tuple(c.code for c in self.classes if c.parent is None)

    def colormap(self) -> dict[int, tuple[int, int, int, int]]:
        """GeoTIFF color table; nodata is transparent, unresolved is black."""
        cmap = {c.code: hex_to_rgba(c.color) for c in self.classes}
        cmap[self.nodata] = (0, 0, 0, 0)
        cmap[self.unresolved] = (0, 0, 0, 255)
        return cmap

    def to_level1(self, labels: np.ndarray) -> np.ndarray:
        """Replace every level-2 code by its level-1 parent.

        ``nodata`` and ``unresolved`` pass through unchanged.
        """
        lut = np.arange(256, dtype=np.uint8)
        for c in self.classes:
            if c.parent is not None:
                lut[c.code] = c.parent
        return lut[np.asarray(labels, dtype=np.uint8)]


def parse_scheme(raw: dict[str, Any]) -> Scheme:
    """Build and validate a :class:`Scheme` from a parsed YAML mapping.

    Rules: codes are unique and in 1..254; a level-1 code is a multiple of
    10; a level-2 code's parent is its tens, and that parent exists; names
    are unique; colors are ``#RRGGBB``.
    """
    nodata = int(raw.get("nodata", 0))
    unresolved = int(raw.get("unresolved", 255))
    if (nodata, unresolved) != (0, 255):
        raise ValueError("scheme must use nodata 0 and unresolved 255")
    classes = []
    for item in raw["classes"]:
        code = int(item["code"])
        if not 1 <= code <= 254:
            raise ValueError(f"class code {code} must be in 1..254")
        parent = None if code % 10 == 0 else (code // 10) * 10
        color = str(item["color"])
        hex_to_rgba(color)
        classes.append(
            SchemeClass(code, str(item["name"]), color, str(item["definition"]), parent)
        )
    codes = [c.code for c in classes]
    if len(set(codes)) != len(codes):
        raise ValueError("duplicate class codes in scheme")
    names = [c.name for c in classes]
    if len(set(names)) != len(names):
        raise ValueError("duplicate class names in scheme")
    for c in classes:
        if c.parent is not None and c.parent not in codes:
            raise ValueError(f"class {c.code} has no level-1 parent {c.parent}")
    return Scheme(
        name=str(raw["name"]),
        nodata=nodata,
        unresolved=unresolved,
        classes=tuple(sorted(classes, key=lambda c: c.code)),
    )


def load_scheme(path: Path) -> Scheme:
    """Read a scheme YAML file."""
    with Path(path).open() as f:
        return parse_scheme(yaml.safe_load(f))


def load_legend_map(path: Path, scheme: Scheme) -> np.ndarray:
    """Read a scheme-to-other-legend map as a 256-entry lookup table.

    Every code of ``scheme``, plus nodata and unresolved, must be mapped.
    Apply with ``lut[labels]``.
    """
    with Path(path).open() as f:
        raw = yaml.safe_load(f)
    if raw.get("source_scheme") != scheme.name:
        raise ValueError(
            f"{path} maps scheme {raw.get('source_scheme')!r}, not {scheme.name!r}"
        )
    mapping = {int(k): int(v) for k, v in raw["map"].items()}
    needed = {*scheme.codes, scheme.nodata, scheme.unresolved}
    missing = sorted(needed - mapping.keys())
    if missing:
        raise ValueError(f"{path} does not map codes {missing}")
    lut = np.zeros(256, dtype=np.uint16)
    for k, v in mapping.items():
        lut[k] = v
    return lut
