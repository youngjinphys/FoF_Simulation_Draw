#!/usr/bin/env python3
"""
MST filament statistics pipeline.

Input layout is expected to be a FoF catalog folder such as ``data/FoF_R``
containing realization subfolders (for example ``resR0``) with
``0.000_FoF_b0.20_1.bin`` catalogs.
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass, field
import multiprocessing as mp
import os
from pathlib import Path
import re
import tempfile

import numpy as np

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(tempfile.gettempdir(), "matplotlib_cache"),
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

from common_io import CATALOG_NAME, CatalogData, read_catalog_path
from pipeline_config import GlobalConfig, numeric_token


DEFAULT_CONFIG = GlobalConfig()
SHAPE_BINS = np.linspace(0.0, 1.0, 31)
MASS_STAT_KEYS = ("mean_mass", "mode_mass", "max_mass")


def _empty_float_array() -> np.ndarray:
    return np.empty(0, dtype=np.float64)


@dataclass(frozen=True)
class RealizationStats:
    path: Path
    n_halos: int
    threshold: float
    sphericity: np.ndarray
    intermediacy: np.ndarray
    triaxiality: np.ndarray
    node_count: np.ndarray
    mean_mass: np.ndarray
    mode_mass: np.ndarray
    max_mass: np.ndarray
    alignment_node_count: np.ndarray = field(default_factory=_empty_float_array)
    alignment_cos: np.ndarray = field(default_factory=_empty_float_array)


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be a finite positive number")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def _realization_sort_key(path: Path):
    name = path.parent.name
    match = re.search(r"(\d+)$", name)
    if match is None:
        return name, float("inf"), name
    return name[: match.start()], int(match.group(1)), name


def discover_catalog_paths(input_dir: str | Path, nfiles: int | None = 500) -> list[Path]:
    """Return catalog paths under ``input_dir`` in realization-number order."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"input folder does not exist: {root}")
    if nfiles is not None and nfiles <= 0:
        raise ValueError("nfiles must be positive or None")

    paths = []
    direct_catalog = root / CATALOG_NAME
    if direct_catalog.is_file():
        paths.append(direct_catalog)
    paths.extend(path for path in root.glob(f"*/{CATALOG_NAME}") if path.is_file())
    paths = sorted(set(paths), key=_realization_sort_key)
    if nfiles is not None:
        paths = paths[:nfiles]
    return paths


def _component_shape_ratios(points: np.ndarray) -> tuple[float, float, float]:
    """
    Return S=c/a, q=b/a, and T=(a^2-b^2)/(a^2-c^2) from unwrapped positions.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        return np.nan, np.nan, np.nan

    centered = pts - np.mean(pts, axis=0)
    moment = centered.T @ centered / float(len(centered))
    moment = 0.5 * (moment + moment.T)
    if not np.all(np.isfinite(moment)):
        return np.nan, np.nan, np.nan

    try:
        evals = np.linalg.eigvalsh(moment)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan

    if not np.all(np.isfinite(evals)):
        return np.nan, np.nan, np.nan
    scale = max(abs(float(evals[-1])), 1.0)
    tol = 64.0 * np.finfo(np.float64).eps * scale
    if np.any(evals < -tol) or evals[-1] <= tol:
        return np.nan, np.nan, np.nan

    minor2, inter2, major2 = np.maximum(evals, 0.0)
    sphericity = float(np.sqrt(minor2 / major2))
    intermediacy = float(np.sqrt(inter2 / major2))
    triaxiality = np.nan
    denom = major2 - minor2
    if denom > tol:
        triaxiality = float(np.clip((major2 - inter2) / denom, 0.0, 1.0))
    return sphericity, intermediacy, triaxiality


def _smallest_tie_mode(values: np.ndarray) -> float:
    vals, counts = np.unique(values, return_counts=True)
    return float(vals[np.argmax(counts)])


def _component_alignment_cosines(
    unwrapped: dict[int, np.ndarray],
    adjacency: dict[int, list[int]],
    indices: np.ndarray,
) -> list[float]:
    cosines = []
    component_nodes = {int(index) for index in indices}
    for center in indices:
        center = int(center)
        neighbors = [
            int(neighbor)
            for neighbor in adjacency[center]
            if int(neighbor) in component_nodes and int(neighbor) in unwrapped
        ]
        if len(neighbors) < 2:
            continue

        center_pos = unwrapped[center]
        vectors = []
        for neighbor in neighbors:
            vec = unwrapped[neighbor] - center_pos
            norm = float(np.linalg.norm(vec))
            if norm > 0.0 and np.isfinite(norm):
                vectors.append(vec / norm)

        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                # Skeleton segments are undirected; straight continuation should
                # represent perfect alignment regardless of traversal direction.
                cosines.append(float(abs(np.clip(np.dot(vectors[i], vectors[j]), -1.0, 1.0))))
    return cosines


def _empty_stats(path: Path, n_halos: int, threshold: float) -> RealizationStats:
    empty = np.empty(0, dtype=np.float64)
    return RealizationStats(
        path=path,
        n_halos=n_halos,
        threshold=threshold,
        sphericity=empty,
        intermediacy=empty,
        triaxiality=empty,
        node_count=empty,
        mean_mass=empty,
        mode_mass=empty,
        max_mass=empty,
    )


def process_catalog_path(
    catalog_path: str | Path,
    thr: float,
    box_size: float = DEFAULT_CONFIG.box_size,
    grid_size: int = DEFAULT_CONFIG.grid_size,
    particle_mass: float = DEFAULT_CONFIG.particle_mass,
    min_particles: int = 0,
) -> RealizationStats | None:
    """
    Read one realization, find MST filament components, and return raw
    component statistics after the optional particle-count cutoff.
    """
    if thr <= 0.0 or not np.isfinite(thr):
        raise ValueError("thr must be finite and positive")
    if box_size <= 0.0 or grid_size <= 0 or particle_mass <= 0.0:
        raise ValueError("box_size, grid_size, and particle_mass must be positive")
    if min_particles < 0:
        raise ValueError("min_particles must be non-negative")

    path = Path(catalog_path)
    raw = read_catalog_path(str(path))
    if raw is None:
        return None

    catalog = CatalogData(raw)
    particles = catalog.particles.astype(np.float64)
    positions = catalog.positions.astype(np.float64)
    masses_all = particles * particle_mass

    selected = particles >= float(min_particles)

    n_halos = int(np.count_nonzero(selected))
    if n_halos < 3:
        threshold = box_size / np.cbrt(max(n_halos, 1)) * thr
        return _empty_stats(path, n_halos, threshold)

    coord_scale = box_size / grid_size
    pos = (positions[selected] * coord_scale) % box_size
    masses = masses_all[selected]
    threshold = box_size / np.cbrt(float(n_halos)) * thr

    tree = cKDTree(pos, boxsize=box_size)
    dist_mat = tree.sparse_distance_matrix(tree, max_distance=threshold)
    mst = minimum_spanning_tree(dist_mat.tocsr())
    mst_sym = mst + mst.T

    _, labels = connected_components(mst_sym, directed=False)
    unique, counts = np.unique(labels, return_counts=True)
    valid_components = unique[counts >= 3]
    if len(valid_components) == 0:
        return _empty_stats(path, n_halos, threshold)

    coo = mst.tocoo()
    adjacency = collections.defaultdict(list)
    for i, j in zip(coo.row, coo.col):
        adjacency[int(i)].append(int(j))
        adjacency[int(j)].append(int(i))

    sphericity = []
    intermediacy = []
    triaxiality = []
    node_count = []
    mean_mass = []
    mode_mass = []
    max_mass = []
    alignment_node_count = []
    alignment_cos = []

    for label in valid_components:
        indices = np.where(labels == label)[0]
        root = int(indices[0])
        unwrapped = {root: pos[root].astype(np.float64).copy()}
        queue = collections.deque([root])
        while queue:
            u = queue.popleft()
            for v in adjacency[u]:
                if v in unwrapped:
                    continue
                delta = pos[v] - pos[u]
                delta -= np.round(delta / box_size) * box_size
                unwrapped[v] = unwrapped[u] + delta
                queue.append(v)

        points = np.array([unwrapped[int(index)] for index in indices], dtype=np.float64)
        shape_s, shape_q, shape_t = _component_shape_ratios(points)
        component_masses = masses[indices]
        component_node_count = float(len(indices))
        component_cosines = _component_alignment_cosines(unwrapped, adjacency, indices)

        sphericity.append(shape_s)
        intermediacy.append(shape_q)
        triaxiality.append(shape_t)
        node_count.append(component_node_count)
        mean_mass.append(float(np.mean(component_masses)))
        mode_mass.append(_smallest_tie_mode(component_masses))
        max_mass.append(float(np.max(component_masses)))
        alignment_node_count.extend([component_node_count] * len(component_cosines))
        alignment_cos.extend(component_cosines)

    # Fail loudly: node count, the mass statistics and the alignment cosines must
    # always be finite (only S/Q/T may legitimately be NaN for a degenerate
    # shape). A NaN/inf here means a silent numerical fault, not missing data.
    for _name, _vals in (
        ("node_count", node_count),
        ("mean_mass", mean_mass),
        ("mode_mass", mode_mass),
        ("max_mass", max_mass),
        ("alignment_cos", alignment_cos),
    ):
        if _vals and not np.all(np.isfinite(_vals)):
            raise RuntimeError(
                f"{path.name}: non-finite {_name} among MST components — "
                "refusing to emit silent NaN/inf"
            )

    return RealizationStats(
        path=path,
        n_halos=n_halos,
        threshold=threshold,
        sphericity=np.asarray(sphericity, dtype=np.float64),
        intermediacy=np.asarray(intermediacy, dtype=np.float64),
        triaxiality=np.asarray(triaxiality, dtype=np.float64),
        node_count=np.asarray(node_count, dtype=np.float64),
        mean_mass=np.asarray(mean_mass, dtype=np.float64),
        mode_mass=np.asarray(mode_mass, dtype=np.float64),
        max_mass=np.asarray(max_mass, dtype=np.float64),
        alignment_node_count=np.asarray(alignment_node_count, dtype=np.float64),
        alignment_cos=np.asarray(alignment_cos, dtype=np.float64),
    )


def _density_histogram(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(values, bins=bins)
    total = counts.sum()
    if total == 0:
        return np.full(len(bins) - 1, np.nan, dtype=np.float64)
    widths = np.diff(bins)
    return counts.astype(np.float64) / (total * widths)


def _nanmean_rows(rows: list[np.ndarray], width: int) -> np.ndarray:
    if not rows:
        return np.full(width, np.nan, dtype=np.float64)
    arr = np.vstack(rows)
    finite = np.isfinite(arr)
    counts = finite.sum(axis=0)
    sums = np.nansum(arr, axis=0)
    return np.divide(
        sums,
        counts,
        out=np.full(arr.shape[1], np.nan, dtype=np.float64),
        where=counts > 0,
    )


def _nanstd_rows(rows: list[np.ndarray], width: int) -> np.ndarray:
    """Per-column sample std (ddof=1) across realisations, NaN where < 2 contribute."""
    if not rows:
        return np.full(width, np.nan, dtype=np.float64)
    arr = np.vstack(rows)
    counts = np.isfinite(arr).sum(axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    valid = counts > 1
    if np.any(valid):
        out[valid] = np.nanstd(arr[:, valid], axis=0, ddof=1)
    return out


def average_pdfs(results: list[RealizationStats], bins_by_key: dict[str, np.ndarray]):
    averaged = {}
    for key, bins in bins_by_key.items():
        rows = [_density_histogram(getattr(result, key), bins) for result in results]
        averaged[key] = _nanmean_rows(rows, len(bins) - 1)
    return averaged


def _binned_mean(x: np.ndarray, y: np.ndarray, bins: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = np.full(len(bins) - 1, np.nan, dtype=np.float64)
    for index in range(len(out)):
        if index == len(out) - 1:
            mask = (x >= bins[index]) & (x <= bins[index + 1])
        else:
            mask = (x >= bins[index]) & (x < bins[index + 1])
        mask &= np.isfinite(y)
        if np.any(mask):
            out[index] = float(np.mean(y[mask]))
    return out


def _profile_mean_scatter(
    results: list[RealizationStats], key: str, node_bins: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble mean and realisation-to-realisation std of a per-bin profile."""
    rows = [_binned_mean(r.node_count, getattr(r, key), node_bins) for r in results]
    width = len(node_bins) - 1
    return _nanmean_rows(rows, width), _nanstd_rows(rows, width)


def average_mass_profiles_by_node_count(
    results: list[RealizationStats], node_bins: np.ndarray
) -> dict[str, np.ndarray]:
    """Ensemble-mean profile per mass statistic (realisation scatter dropped)."""
    return {
        key: _profile_mean_scatter(results, key, node_bins)[0]
        for key in MASS_STAT_KEYS
    }


def average_alignment_mean_by_node_count(
    results: list[RealizationStats],
    node_bins: np.ndarray,
) -> np.ndarray:
    node_counts = [
        np.asarray(result.alignment_node_count, dtype=np.float64)
        for result in results
        if len(result.alignment_node_count) > 0
    ]
    cosines = [
        np.asarray(result.alignment_cos, dtype=np.float64)
        for result in results
        if len(result.alignment_cos) > 0
    ]
    if not node_counts or not cosines:
        return np.full(len(node_bins) - 1, np.nan, dtype=np.float64)
    return _binned_mean(np.concatenate(node_counts), np.abs(np.concatenate(cosines)), node_bins)


def _node_count_bins(results: list[RealizationStats]) -> np.ndarray:
    """
    Node-count bin edges that never split a discrete integer count.

    Node count is integer-valued, so sub-integer-width bins alias into an
    empty/occupied comb. Unit-width (half-integer) bins are therefore used
    where filaments are common (small N, and entirely when the range is short).
    For a long tail, geometric bins take over above ``LINEAR_TOP`` starting one
    geometric step past the seam, so the first wide bin is several counts wide
    (no lone width-one bin at the join) and every bin still spans >= 1 count.
    """
    # Integer bins only where filaments are abundant per realisation (small N);
    # beyond ~15 single-count bins get too sparse and their realisation scatter
    # turns spiky, so geometric (multi-count) bins take over there.
    LINEAR_TOP = 15
    ALL_INTEGER_MAX = 30

    node_counts = np.concatenate([result.node_count for result in results])
    finite = node_counts[np.isfinite(node_counts)]
    if finite.size == 0:
        return np.array([2.5, 3.5], dtype=np.float64)

    max_count = int(np.max(finite))
    if max_count <= ALL_INTEGER_MAX:
        return np.arange(2.5, max_count + 1.5, 1.0, dtype=np.float64)

    edges = list(np.arange(2.5, LINEAR_TOP + 1.5, 1.0))  # integers 3..LINEAR_TOP
    # Drop the seam point (== edges[-1]); the next geometric edge is already
    # several counts away, so the join bin is wide rather than width-one.
    log_edges = np.logspace(np.log10(LINEAR_TOP + 0.5), np.log10(max_count + 0.5), 22)
    edges.extend(float(value) for value in log_edges[1:])
    return np.asarray(edges, dtype=np.float64)


def _default_output_dir(
    input_dir: Path, thr: float, min_particles: int
) -> Path:
    suffix = f"thr{numeric_token(thr)}_pN{min_particles}"
    return Path("output") / input_dir.name / "MST" / suffix


def _style_axes(ax) -> None:
    """Shared cosmetic defaults: black ticks and a light background grid."""
    ax.tick_params(colors="black")
    ax.grid(True, which="both", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def _bin_centers(bins: np.ndarray, log: bool) -> np.ndarray:
    if log:
        return np.sqrt(bins[:-1] * bins[1:])
    return 0.5 * (bins[:-1] + bins[1:])


def _step_band(ax, bins: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: str) -> None:
    """Shade a ``stairs``-aligned band; NaN columns are skipped automatically."""
    lo_step = np.append(lo, lo[-1])
    hi_step = np.append(hi, hi[-1])
    ax.fill_between(bins, lo_step, hi_step, step="post", color=color, alpha=0.18, linewidth=0)


def _plot_pdf(
    values: np.ndarray,
    bins: np.ndarray,
    xlabel: str,
    title: str,
    out_path: Path,
    plot_dpi: int,
    log_x: bool = False,
    log_y: bool = False,
    xlim: tuple[float, float] | None = None,
) -> None:
    plot_vals = np.array(values, dtype=np.float64)
    plot_vals[~np.isfinite(plot_vals)] = np.nan
    if log_y:
        # zero-density bins cannot sit on a log axis; drop them to gaps.
        plot_vals = np.where(plot_vals > 0.0, plot_vals, np.nan)

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    if not log_y:
        ax.stairs(plot_vals, bins, color="steelblue", fill=True, alpha=0.25, baseline=0.0)
    ax.stairs(plot_vals, bins, color="steelblue", linewidth=2, baseline=None)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, color="black")
    ax.set_ylabel("Realization-averaged PDF", color="black")
    ax.set_title(title, color="black")
    _style_axes(ax)
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_mass_profile(
    values: np.ndarray,
    scatter: np.ndarray | None,
    bins: np.ndarray,
    ylabel: str,
    title: str,
    out_path: Path,
    plot_dpi: int,
) -> None:
    values = np.asarray(values, dtype=np.float64)
    log_x = bins[-1] / bins[0] > 20.0
    log_y = bool(np.any(np.isfinite(values) & (values > 0.0)))

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    if scatter is not None:
        lo = values - scatter
        hi = values + scatter
        if log_y:
            # A symmetric +/-1 sigma band can dip <= 0 where the realisation
            # scatter rivals the mean; drop that lower edge to a gap instead of
            # faking a value that would spike on the log axis.
            lo = np.where(np.isfinite(lo) & (lo > 0.0), lo, np.nan)
        _step_band(ax, bins, lo, hi, "steelblue")
    ax.stairs(values, bins, color="steelblue", linewidth=2, baseline=None)
    ax.plot(_bin_centers(bins, log_x), values, "o", color="navy", markersize=3)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(r"Filament node count $N_{\rm halo}$", color="black")
    ax.set_ylabel(ylabel, color="black")
    ax.set_title(title, color="black")
    _style_axes(ax)
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_alignment_mean_profile(
    values: np.ndarray,
    node_bins: np.ndarray,
    out_path: Path,
    plot_dpi: int,
) -> None:
    values = np.asarray(values, dtype=np.float64)
    log_x = node_bins[-1] / node_bins[0] > 20.0

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    # For random 3D orientations E[|cos theta|] = 1/2, the no-alignment baseline.
    ax.axhline(0.5, color="0.5", linestyle="--", linewidth=1.0,
               label=r"isotropic $\langle|\cos\theta|\rangle=\frac{1}{2}$")
    ax.stairs(values, node_bins, color="steelblue", linewidth=2,
              label=r"MST skeleton", baseline=None)
    ax.plot(_bin_centers(node_bins, log_x), values, "o", color="navy", markersize=3)
    if log_x:
        ax.set_xscale("log")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"Filament node count $N_{\rm halo}$", color="black")
    ax.set_ylabel(r"Pooled mean adjacent skeleton $\langle |\cos\theta| \rangle$", color="black")
    ax.set_title("Mean MST Skeleton Alignment by Filament Node Count", color="black")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


_SHAPE_OVERLAY_SPECS = (
    ("sphericity", r"Sphericity $S=c/a$", "#1f77b4"),
    ("intermediacy", r"Intermediacy $q=b/a$", "#2ca02c"),
    ("triaxiality", r"Triaxiality $T$", "#d62728"),
)
_MASS_OVERLAY_SPECS = (
    ("mean_mass", "Mean", "#1f77b4"),
    ("mode_mass", "Mode", "#2ca02c"),
    ("max_mass", "Maximum", "#d62728"),
)


def _plot_shape_overlay(
    pdfs: dict[str, np.ndarray], out_path: Path, plot_dpi: int
) -> None:
    """All three component-shape PDFs on one axis for direct comparison."""
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    for key, label, color in _SHAPE_OVERLAY_SPECS:
        vals = np.array(pdfs[key], dtype=np.float64)
        vals[~np.isfinite(vals)] = np.nan
        ax.stairs(vals, SHAPE_BINS, color=color, linewidth=2, label=label, baseline=None)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Component shape ratio", color="black")
    ax.set_ylabel("Realization-averaged PDF", color="black")
    ax.set_title("MST Filament Shape-Ratio PDFs", color="black")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_mass_overlay(
    profiles: dict[str, np.ndarray], bins: np.ndarray, out_path: Path, plot_dpi: int
) -> None:
    """Mean / mode / maximum member-halo mass profiles on one log axis."""
    log_x = bins[-1] / bins[0] > 20.0
    centers = _bin_centers(bins, log_x)
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    for key, label, color in _MASS_OVERLAY_SPECS:
        vals = np.asarray(profiles[key], dtype=np.float64)
        ax.stairs(vals, bins, color=color, linewidth=2, label=label, baseline=None)
        ax.plot(centers, vals, "o", color=color, markersize=3)
    if log_x:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Filament node count $N_{\rm halo}$", color="black")
    ax.set_ylabel(r"Member-halo mass [$M_\odot/h$]", color="black")
    ax.set_title("Member-Halo Mass Statistics by Filament Node Count", color="black")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_plots(
    results: list[RealizationStats],
    output_dir: str | Path,
    plot_dpi: int = DEFAULT_CONFIG.plot_dpi,
) -> Path:
    if not results:
        raise ValueError("at least one realization with MST filaments is required")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    node_bins = _node_count_bins(results)
    pdf_bins = {
        "sphericity": SHAPE_BINS,
        "intermediacy": SHAPE_BINS,
        "triaxiality": SHAPE_BINS,
        "node_count": node_bins,
    }
    pdfs = average_pdfs(results, pdf_bins)

    _plot_pdf(
        pdfs["sphericity"],
        SHAPE_BINS,
        r"Sphericity $S=c/a$",
        "MST Filament Sphericity PDF",
        out_dir / "MST_sphericity_pdf.png",
        plot_dpi,
    )
    _plot_pdf(
        pdfs["intermediacy"],
        SHAPE_BINS,
        r"Intermediacy $q=b/a$",
        "MST Filament Intermediacy PDF",
        out_dir / "MST_intermediacy_pdf.png",
        plot_dpi,
    )
    _plot_pdf(
        pdfs["triaxiality"],
        SHAPE_BINS,
        r"Triaxiality $T=(a^2-b^2)/(a^2-c^2)$",
        "MST Filament Triaxiality PDF",
        out_dir / "MST_triaxiality_pdf.png",
        plot_dpi,
    )
    _plot_pdf(
        pdfs["node_count"],
        node_bins,
        r"Filament node count $N_{\rm halo}$",
        "MST Filament Node Count PDF",
        out_dir / "MST_node_count_pdf.png",
        plot_dpi,
        log_x=node_bins[-1] / node_bins[0] > 20.0,
        log_y=True,
    )
    _plot_shape_overlay(pdfs, out_dir / "MST_shape_ratio_pdf_overlay.png", plot_dpi)

    mass_titles = {
        "mean_mass": (r"Mean member-halo mass [$M_\odot/h$]",
                      "Mean Member-Halo Mass by Filament Node Count"),
        "mode_mass": (r"Mode member-halo mass [$M_\odot/h$]",
                      "Mode Member-Halo Mass by Filament Node Count"),
        "max_mass": (r"Maximum member-halo mass [$M_\odot/h$]",
                     "Maximum Member-Halo Mass by Filament Node Count"),
    }
    mass_means: dict[str, np.ndarray] = {}
    for key in MASS_STAT_KEYS:
        mean, scatter = _profile_mean_scatter(results, key, node_bins)
        mass_means[key] = mean
        ylabel, title = mass_titles[key]
        _plot_mass_profile(
            mean,
            scatter,
            node_bins,
            ylabel,
            title,
            out_dir / f"MST_{key}_by_node_count.png",
            plot_dpi,
        )
    _plot_mass_overlay(
        mass_means, node_bins, out_dir / "MST_mass_by_node_count_overlay.png", plot_dpi
    )

    alignment_mean = average_alignment_mean_by_node_count(
        results,
        node_bins,
    )
    _plot_alignment_mean_profile(
        alignment_mean,
        node_bins,
        out_dir / "MST_skeleton_alignment_mean_cos_by_node_count.png",
        plot_dpi,
    )
    return out_dir


def _process_task(args):
    return process_catalog_path(*args)


def run_pipeline(
    input_dir: str | Path,
    thr: float,
    nfiles: int | None = 500,
    output_dir: str | Path | None = None,
    box_size: float = DEFAULT_CONFIG.box_size,
    grid_size: int = DEFAULT_CONFIG.grid_size,
    particle_mass: float = DEFAULT_CONFIG.particle_mass,
    plot_dpi: int = DEFAULT_CONFIG.plot_dpi,
    use_multiprocessing: bool = True,
    min_particles: int = 0,
) -> Path:
    input_path = Path(input_dir)
    catalog_paths = discover_catalog_paths(input_path, nfiles=nfiles)
    if not catalog_paths:
        raise FileNotFoundError(f"no {CATALOG_NAME} catalogs found under {input_path}")

    tasks = [
        (
            path,
            thr,
            box_size,
            grid_size,
            particle_mass,
            min_particles,
        )
        for path in catalog_paths
    ]
    if use_multiprocessing and len(tasks) > 1:
        workers = min(len(tasks), os.cpu_count() or 1)
        with mp.Pool(workers) as pool:
            processed = pool.map(_process_task, tasks)
    else:
        processed = [_process_task(task) for task in tasks]

    all_results = [result for result in processed if result is not None]
    filament_results = [result for result in all_results if len(result.node_count) > 0]
    if not filament_results:
        raise RuntimeError("catalogs were read, but no MST components with >=3 nodes were found")

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else _default_output_dir(input_path, thr, min_particles)
    )
    write_plots(filament_results, out_dir, plot_dpi=plot_dpi)

    mean_threshold = float(np.mean([result.threshold for result in all_results]))
    print(
        f"[MST] input={input_path} files={len(all_results)}/{len(catalog_paths)} "
        f"with_filaments={len(filament_results)} min_particles={min_particles} "
        f"mean_threshold={mean_threshold:.6g} "
        f"output={out_dir}",
        flush=True,
    )
    return out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MST filament PDF pipeline")
    parser.add_argument("--input", required=True, type=Path, help="FoF input folder, e.g. data/FoF_R")
    parser.add_argument(
        "--thr",
        default=0.5,
        type=_positive_float,
        help="MST threshold factor multiplied by the selected-halo mean separation; default 0.5",
    )
    parser.add_argument(
        "--min-particles",
        type=_nonnegative_int,
        default=0,
        help="Lower inclusive cutoff on member particle count Np; default 0",
    )
    parser.add_argument(
        "--nfiles",
        type=_positive_int,
        default=500,
        help="Number of realization folders to process after numeric sorting; default 500",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_pipeline(
        args.input,
        args.thr,
        nfiles=args.nfiles,
        min_particles=args.min_particles,
    )


if __name__ == "__main__":
    main()
