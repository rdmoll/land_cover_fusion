"""Diagnostics on an evidence cube (WP1.4).

- per-source level-1 label maps (argmax of each source's evidence),
- agreement: how many sources pick the most common level-1 class,
- entropy of the mean level-1 evidence across sources (0 = certain).

All maps are computed in row blocks and written as GeoTIFFs and PNGs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from affine import Affine  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from rasterio.crs import CRS  # noqa: E402

from lcf.raster_io import GeoGrid, write_cog  # noqa: E402
from lcf.scheme import Scheme  # noqa: E402

logger = logging.getLogger(__name__)

BLOCK_ROWS = 512


def level1_evidence(ev: np.ndarray, classes: np.ndarray, scheme: Scheme) -> np.ndarray:
    """Sum evidence over each level-1 code and its level-2 children.

    Parameters
    ----------
    ev : np.ndarray
        ``(..., K, y, x)`` evidence on ``classes``.
    classes : np.ndarray
        Scheme codes of the class axis.

    Returns
    -------
    np.ndarray
        ``(..., L, y, x)`` on ``scheme.level1_codes``; NaN where any input is.
    """
    parents = scheme.to_level1(np.asarray(classes, dtype=np.uint8))
    l1 = scheme.level1_codes
    out = np.stack([ev[..., parents == c, :, :].sum(axis=-3) for c in l1], axis=-3)
    return out


def argmax_labels(
    l1: np.ndarray, level1_codes: tuple[int, ...], unresolved: int = 255
) -> np.ndarray:
    """Level-1 code of the strongest evidence.

    0 where the source has no evidence; ``unresolved`` where the top two
    classes tie, which is how a source that only rules a class out (e.g.
    "not water") shows up.
    """
    valid = np.isfinite(l1).all(axis=-3)
    filled = np.nan_to_num(l1, nan=-1.0)
    top2 = -np.partition(-filled, 1, axis=-3)[..., :2, :, :]
    tie = (top2[..., 0, :, :] - top2[..., 1, :, :]) < 1e-6
    idx = np.argmax(filled, axis=-3)
    labels = np.asarray(level1_codes, dtype=np.uint8)[idx]
    labels = np.where(tie, unresolved, labels)
    return np.where(valid, labels, 0).astype(np.uint8)


def agreement(
    labels: np.ndarray, codes: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the modal label among sources and how many sources chose it.

    Parameters
    ----------
    labels : np.ndarray
        ``(S, y, x)`` uint8 labels, 0 = no evidence.
    codes : tuple of int
        Codes that can occur; ties go to the lowest code.

    Returns
    -------
    mode : np.ndarray
        ``(y, x)`` uint8 modal label (0 if no source has evidence).
    count : np.ndarray
        ``(y, x)`` uint8 number of sources that chose it.
    """
    counts = np.stack([(labels == c).sum(axis=0) for c in codes])
    best = np.argmax(counts, axis=0)
    count = np.take_along_axis(counts, best[np.newaxis], axis=0)[0]
    mode = np.asarray(codes, dtype=np.uint8)[best]
    return np.where(count > 0, mode, 0).astype(np.uint8), count.astype(np.uint8)


def entropy(l1: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy (0-1) of the mean level-1 evidence.

    Parameters
    ----------
    l1 : np.ndarray
        ``(S, L, y, x)`` level-1 evidence; NaN sources are ignored per pixel.
    """
    with np.errstate(invalid="ignore"):
        p = np.nanmean(l1, axis=0)  # (L, y, x)
    total = np.nansum(p, axis=0)
    p = p / np.where(total > 0, total, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0), axis=0)
    h = h / np.log(l1.shape[1])
    return np.where(total > 0, h, np.nan).astype(np.float32)


@dataclass
class DiagnosticsResult:
    """Files written by :func:`write_diagnostics`."""

    files: list[Path]
    stats: dict


def _grid_of(cube: xr.Dataset) -> GeoGrid:
    t = Affine(*cube.attrs["transform"])
    crs = CRS.from_wkt(cube.attrs["crs"])
    return GeoGrid(crs, t, cube.sizes["x"], cube.sizes["y"])


def write_diagnostics(
    cube: xr.Dataset, scheme: Scheme, out_dir: Path
) -> DiagnosticsResult:
    """Write label, agreement and entropy maps for a cube.

    Returns
    -------
    DiagnosticsResult
        Files written and summary statistics per source (class shares of
        the argmax labels) and for agreement and entropy.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = _grid_of(cube)
    names = [str(s) for s in cube.source.values]
    classes = cube["class"].values
    l1_codes = scheme.level1_codes
    h, w = grid.height, grid.width
    labels = np.zeros((len(names), h, w), dtype=np.uint8)
    ent = np.full((h, w), np.nan, dtype=np.float32)
    for y0 in range(0, h, BLOCK_ROWS):
        ys = slice(y0, min(y0 + BLOCK_ROWS, h))
        ev = cube["evidence"].isel(y=ys).values  # (S, K, b, x)
        l1 = level1_evidence(ev, classes, scheme)
        labels[:, ys] = argmax_labels(l1, l1_codes)
        ent[ys] = entropy(l1)
    mode, count = agreement(labels, l1_codes)
    called = (labels > 0) & (labels != scheme.unresolved)
    n_valid = called.sum(axis=0).astype(np.uint8)

    files: list[Path] = []
    cmap = scheme.colormap()
    for i, n in enumerate(names):
        p = out_dir / f"labels_{n}.tif"
        write_cog(
            p,
            labels[i],
            grid,
            nodata=0,
            colormap=cmap,
            descriptions=(f"level1_argmax_{n}",),
        )
        files.append(p)
    p = out_dir / "agreement.tif"
    write_cog(
        p,
        np.stack([count, n_valid, mode]),
        grid,
        nodata=None,
        descriptions=("agreeing_sources", "sources_with_evidence", "modal_label"),
    )
    files.append(p)
    p = out_dir / "entropy.tif"
    write_cog(
        p,
        np.nan_to_num(ent, nan=-1).astype(np.float32),
        grid,
        nodata=-1,
        descriptions=("normalized_entropy",),
    )
    files.append(p)
    files.append(_plot(labels, names, count, n_valid, ent, scheme, out_dir))

    def shares(a: np.ndarray) -> dict[str, float]:
        vals, cnt = np.unique(a[a > 0], return_counts=True)
        tot = cnt.sum() or 1
        by = {c.code: c.name for c in scheme.classes}
        by[scheme.unresolved] = "no_call"
        return {
            by[int(v)]: round(float(k) / tot, 4) for v, k in zip(vals, cnt, strict=True)
        }

    full = count == n_valid
    stats = {
        "label_shares": {n: shares(labels[i]) for i, n in enumerate(names)},
        "modal_label_shares": shares(mode),
        "all_sources_agree_share": round(float(full[n_valid > 0].mean()), 4)
        if (n_valid > 0).any()
        else 0.0,
        "mean_entropy": round(float(np.nanmean(ent)), 4)
        if np.isfinite(ent).any()
        else None,
    }
    return DiagnosticsResult(files, stats)


def _plot(labels, names, count, n_valid, ent, scheme, out_dir) -> Path:
    l1 = scheme.level1_codes
    by = {c.code: c for c in scheme.classes}
    colors = ["#ffffff"] + [by[c].color for c in l1] + ["#d9d9d9"]
    lut = np.zeros(256, dtype=np.uint8)
    for i, c in enumerate(l1, start=1):
        lut[c] = i
    lut[scheme.unresolved] = len(l1) + 1
    cm = ListedColormap(colors)
    n = len(names) + 2
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False
    )
    step = max(1, labels.shape[1] // 1000)  # plot at most ~1000 px a side
    for ax, i in zip(axes.flat, range(len(names)), strict=False):
        ax.imshow(
            lut[labels[i, ::step, ::step]],
            cmap=cm,
            vmin=-0.5,
            vmax=len(colors) - 0.5,
            interpolation="nearest",
        )
        ax.set_title(names[i])
    frac = np.where(n_valid > 0, count / np.maximum(n_valid, 1), np.nan)
    ax = axes.flat[len(names)]
    im = ax.imshow(frac[::step, ::step], cmap="viridis", vmin=0, vmax=1)
    ax.set_title("share of sources agreeing")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes.flat[len(names) + 1]
    im = ax.imshow(ent[::step, ::step], cmap="magma", vmin=0, vmax=1)
    ax.set_title("entropy of mean evidence")
    fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=by[c].color) for c in l1]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#d9d9d9"))
    labels_ = [by[c].name for c in l1] + ["no call (tie)"]
    fig.legend(handles, labels_, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = out_dir / "diagnostics.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
