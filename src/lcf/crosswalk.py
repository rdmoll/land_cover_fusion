"""Legend crosswalks: a source's native codes -> soft evidence over scheme codes.

A crosswalk is a YAML file in ``crosswalks/`` (roadmap 3.3, WP1.3)::

    source: esa_worldcover
    scheme: v1
    nodata: [0]             # native codes that carry no evidence
    native:
      30: {name: grassland, to: {40: 0.8, 50: 0.2}, why: "..."}

Each row's weights sum to 1. The special target ``other`` spreads its weight
evenly over every level-1 class that the row does not name (a named level-2
code also excludes its parent), so a source can say "not water" without
guessing which land class it is.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lcf.scheme import Scheme

OTHER = "other"
ROW_SUM_TOL = 1e-6


@dataclass(frozen=True)
class CrosswalkRow:
    """One native code and its distribution over scheme codes."""

    code: int
    name: str
    to: dict[int | str, float]
    why: str


@dataclass(frozen=True)
class Crosswalk:
    """A validated crosswalk for one source."""

    source: str
    scheme: str
    nodata: tuple[int, ...]
    rows: tuple[CrosswalkRow, ...]
    bins: dict[int, tuple[int, int]]
    sha256: str

    @property
    def native_codes(self) -> tuple[int, ...]:
        """Native codes that carry evidence, ascending."""
        return tuple(r.code for r in self.rows)

    def target_codes(self, scheme: Scheme) -> tuple[int, ...]:
        """Scheme codes this crosswalk can put evidence on, ascending."""
        named = {int(t) for r in self.rows for t in r.to if t != OTHER}
        if any(OTHER in r.to for r in self.rows):
            named |= set(scheme.level1_codes)
        return tuple(sorted(named))

    def lookup_table(self, scheme: Scheme, classes: Sequence[int]) -> np.ndarray:
        """Build a ``(256, len(classes))`` float32 table of evidence.

        Row ``n`` is the evidence for native code ``n``. Codes that are nodata
        or not in the crosswalk are NaN. Weight on a code that is not in
        ``classes`` is dropped, so pass every code in :meth:`target_codes`.

        Parameters
        ----------
        scheme : Scheme
            Target scheme, used to expand ``other``.
        classes : sequence of int
            Scheme codes for the class axis, in order.
        """
        classes = [int(c) for c in classes]
        index = {c: i for i, c in enumerate(classes)}
        missing = [c for c in self.target_codes(scheme) if c not in index]
        if missing:
            raise ValueError(f"{self.source}: class axis lacks codes {missing}")
        lut = np.full((256, len(classes)), np.nan, dtype=np.float32)
        for row in self.rows:
            vec = np.zeros(len(classes), dtype=np.float64)
            for target, w in row.to.items():
                if target == OTHER:
                    others = _other_codes(row, scheme)
                    for c in others:
                        vec[index[c]] += w / len(others)
                else:
                    vec[index[int(target)]] += w
            lut[row.code] = vec
        return lut


def _other_codes(row: CrosswalkRow, scheme: Scheme) -> list[int]:
    """Level-1 codes that ``other`` spreads over for this row."""
    named = {int(t) for t in row.to if t != OTHER}
    excluded = {c if c % 10 == 0 else (c // 10) * 10 for c in named}
    return [c for c in scheme.level1_codes if c not in excluded]


def parse_crosswalk(raw: dict[str, Any], scheme: Scheme, sha256: str = "") -> Crosswalk:
    """Build and validate a :class:`Crosswalk` from a parsed YAML mapping.

    Rules (R16): native codes are 0..255 and unique; every row sums to 1
    within ``1e-6``; weights are in [0, 1]; targets are scheme codes or
    ``other``; nodata codes have no row; the crosswalk names ``scheme``.
    """
    if raw.get("scheme") != scheme.name:
        raise ValueError(f"crosswalk is for scheme {raw.get('scheme')!r}")
    source = str(raw["source"])
    nodata = tuple(int(c) for c in raw.get("nodata", []))
    codes = set(scheme.codes)
    rows = []
    for code, item in raw["native"].items():
        code = int(code)
        if not 0 <= code <= 255:
            raise ValueError(f"{source}: native code {code} is not a uint8")
        if code in nodata:
            raise ValueError(f"{source}: native code {code} is also nodata")
        to: dict[int | str, float] = {}
        for target, w in item["to"].items():
            w = float(w)
            if not 0 <= w <= 1:
                raise ValueError(f"{source} {code}: weight {w} is outside [0, 1]")
            if target == OTHER:
                to[OTHER] = w
            elif int(target) in codes:
                to[int(target)] = w
            else:
                raise ValueError(f"{source} {code}: {target} is not a scheme code")
        total = sum(to.values())
        if abs(total - 1) > ROW_SUM_TOL:
            raise ValueError(f"{source} {code}: weights sum to {total}, not 1")
        rows.append(CrosswalkRow(code, str(item["name"]), to, str(item.get("why", ""))))
    native = [r.code for r in rows]
    if len(set(native)) != len(native):
        raise ValueError(f"{source}: duplicate native codes")
    bins = {int(k): (int(v[0]), int(v[1])) for k, v in raw.get("bins", {}).items()}
    if bins and set(bins) != set(native):
        raise ValueError(f"{source}: bins and native codes differ")
    return Crosswalk(
        source=source,
        scheme=scheme.name,
        nodata=nodata,
        rows=tuple(sorted(rows, key=lambda r: r.code)),
        bins=bins,
        sha256=sha256,
    )


def load_crosswalk(path: Path, scheme: Scheme) -> Crosswalk:
    """Read and validate a crosswalk YAML file; records its SHA-256."""
    data = Path(path).read_bytes()
    return parse_crosswalk(
        yaml.safe_load(data), scheme, sha256=hashlib.sha256(data).hexdigest()
    )


def check_coverage(crosswalk: Crosswalk, legend: Sequence[int]) -> None:
    """Raise unless every code of a source's published legend is covered.

    Parameters
    ----------
    crosswalk : Crosswalk
    legend : sequence of int
        Every code the source can contain, nodata included.
    """
    covered = set(crosswalk.native_codes) | set(crosswalk.nodata)
    missing = sorted(set(int(c) for c in legend) - covered)
    if missing:
        raise ValueError(f"{crosswalk.source}: native codes {missing} not mapped")
    extra = sorted(covered - set(int(c) for c in legend))
    if extra:
        raise ValueError(f"{crosswalk.source}: codes {extra} are not in the legend")


def apply_bins(values: np.ndarray, crosswalk: Crosswalk) -> np.ndarray:
    """Map a continuous uint8 product to the crosswalk's bin codes.

    Values outside every bin become the first nodata code.
    """
    if not crosswalk.bins:
        raise ValueError(f"{crosswalk.source} has no bins")
    lut = np.full(256, crosswalk.nodata[0] if crosswalk.nodata else 255, np.uint8)
    for code, (lo, hi) in crosswalk.bins.items():
        lut[lo : hi + 1] = code
    return lut[np.asarray(values, dtype=np.uint8)]
