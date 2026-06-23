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


@dataclass(frozen=True)
class WithSpec:
    kind: str
    token: str
    label: str
    mean_sep_factor: float
    min_particles: int = 0
    mass_log_range: tuple[float, float] | None = None
    include_mass_upper: bool = False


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


def _is_integer_value(value: float) -> bool:
    return np.isfinite(value) and float(value).is_integer()


def build_with_specs(
    with_type: str,
    range_start: float,
    range_end: float,
    diff: int,
    base_mean_sep_factor: float,
) -> list[WithSpec]:
    if not np.isfinite(range_start) or not np.isfinite(range_end):
        raise ValueError("range_start and range_end must be finite numbers")
    if diff <= 0:
        raise ValueError("diff must be a positive integer")
    if base_mean_sep_factor <= 0.0 or not np.isfinite(base_mean_sep_factor):
        raise ValueError("base_mean_sep_factor must be finite and positive")

    kind = with_type.strip().lower()
    if kind not in {"thr", "np", "mass"}:
        raise ValueError("with type must be one of: thr, np, mass")

    if kind == "thr":
        if range_start <= 0.0 or range_end <= 0.0:
            raise ValueError("thr range values must be positive")
        if range_end <= range_start:
            raise ValueError("thr range_end must be greater than range_start")
        if diff < 2:
            raise ValueError("thr diff must be at least 2")
        values = np.linspace(range_start, range_end, diff)
        return [
            WithSpec(
                kind=kind,
                token=f"thr{numeric_token(value)}",
                label=rf"$f_{{\rm sep}}={value:.4g}$",
                mean_sep_factor=float(value),
            )
            for value in values
        ]

    if kind == "np":
        if range_start < 0.0 or range_end < 0.0:
            raise ValueError("np range values must be non-negative")
        if not _is_integer_value(range_start) or not _is_integer_value(range_end):
            raise ValueError("np range_start and range_end must be integer-valued")
        start = int(range_start)
        end = int(range_end)
        if end < start:
            raise ValueError("np range_end must be greater than or equal to range_start")
        if (end - start) % diff != 0:
            raise ValueError("np range width must be divisible by diff")
        return [
            WithSpec(
                kind=kind,
                token=f"np{value}",
                label=rf"$N_p \geq {value}$",
                mean_sep_factor=base_mean_sep_factor,
                min_particles=value,
            )
            for value in range(start, end + 1, diff)
        ]

    if range_end <= range_start:
        raise ValueError("mass range_end must be greater than range_start")
    edges = np.linspace(range_start, range_end, diff + 1)
    specs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        specs.append(WithSpec(
            kind=kind,
            token=f"logM{numeric_token(lo)}-{numeric_token(hi)}",
            label=rf"$10^{{{lo:.3g}}}\leq M < 10^{{{hi:.3g}}}$",
            mean_sep_factor=base_mean_sep_factor,
            mass_log_range=(float(lo), float(hi)),
        ))
    return specs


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
    mean_sep_factor: float,
    box_size: float = DEFAULT_CONFIG.box_size,
    grid_size: int = DEFAULT_CONFIG.grid_size,
    particle_mass: float = DEFAULT_CONFIG.particle_mass,
    min_particles: int = 0,
    mass_log_range: tuple[float, float] | None = None,
    include_mass_upper: bool = False,
) -> RealizationStats | None:
    """
    Read one realization, find MST filament components, and return raw component
    statistics. No particle-count cut is applied.
    """
    if mean_sep_factor <= 0.0 or not np.isfinite(mean_sep_factor):
        raise ValueError("mean_sep_factor must be finite and positive")
    if box_size <= 0.0 or grid_size <= 0 or particle_mass <= 0.0:
        raise ValueError("box_size, grid_size, and particle_mass must be positive")
    if min_particles < 0:
        raise ValueError("min_particles must be non-negative")
    if mass_log_range is not None:
        log_min, log_max = mass_log_range
        if not np.isfinite(log_min) or not np.isfinite(log_max) or log_max <= log_min:
            raise ValueError("mass_log_range must be finite and increasing")

    path = Path(catalog_path)
    raw = read_catalog_path(str(path))
    if raw is None:
        return None

    catalog = CatalogData(raw)
    particles = catalog.particles.astype(np.float64)
    positions = catalog.positions.astype(np.float64)
    masses_all = particles * particle_mass

    selected = particles >= float(min_particles)
    if mass_log_range is not None:
        log_min, log_max = mass_log_range
        positive_mass = masses_all > 0.0
        log_mass = np.full(len(masses_all), np.nan, dtype=np.float64)
        log_mass[positive_mass] = np.log10(masses_all[positive_mass])
        selected &= log_mass >= log_min
        if include_mass_upper:
            selected &= log_mass <= log_max
        else:
            selected &= log_mass < log_max

    n_halos = int(np.count_nonzero(selected))
    if n_halos < 3:
        threshold = box_size / np.cbrt(max(n_halos, 1)) * mean_sep_factor
        return _empty_stats(path, n_halos, threshold)

    coord_scale = box_size / grid_size
    pos = (positions[selected] * coord_scale) % box_size
    masses = masses_all[selected]
    threshold = box_size / np.cbrt(float(n_halos)) * mean_sep_factor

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


def average_mass_profiles_by_node_count(
    results: list[RealizationStats], node_bins: np.ndarray
) -> dict[str, np.ndarray]:
    profiles = {}
    for key in MASS_STAT_KEYS:
        rows = [
            _binned_mean(result.node_count, getattr(result, key), node_bins)
            for result in results
        ]
        profiles[key] = _nanmean_rows(rows, len(node_bins) - 1)
    return profiles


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
    node_counts = np.concatenate([result.node_count for result in results])
    finite = node_counts[np.isfinite(node_counts)]
    if finite.size == 0:
        return np.array([2.5, 3.5], dtype=np.float64)

    max_count = int(np.max(finite))
    if max_count <= 80:
        return np.arange(2.5, max_count + 1.5, 1.0, dtype=np.float64)

    edges = np.logspace(np.log10(2.5), np.log10(max_count + 0.5), 41)
    edges = np.unique(edges)
    if len(edges) < 2:
        return np.array([2.5, max_count + 0.5], dtype=np.float64)
    return edges


def _default_output_dir(input_dir: Path, mean_sep_factor: float) -> Path:
    return Path("output") / input_dir.name / "MST" / f"meansep{numeric_token(mean_sep_factor)}"


def _default_overlay_output_dir(input_dir: Path) -> Path:
    return Path("output") / input_dir.name / "MST" / "overlay"


def _overlay_filename(with_type: str, range_start: float, range_end: float, diff: int) -> str:
    if with_type == "np":
        suffix = f"with_np_{int(range_start)}_{int(range_end)}_step{diff}"
    elif with_type == "mass":
        suffix = (
            f"with_mass_log{numeric_token(range_start)}_"
            f"log{numeric_token(range_end)}_bins{diff}"
        )
    else:
        suffix = (
            f"with_thr_{numeric_token(range_start)}_"
            f"{numeric_token(range_end)}_n{diff}"
        )
    return f"MST_skeleton_alignment_mean_cos_by_node_count_{suffix}.png"


def _plot_pdf(
    values: np.ndarray,
    bins: np.ndarray,
    xlabel: str,
    title: str,
    out_path: Path,
    plot_dpi: int,
    log_x: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    ax.stairs(np.nan_to_num(values, nan=0.0), bins, color="steelblue", linewidth=2)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, color="black")
    ax.set_ylabel("Realization-averaged PDF", color="black")
    ax.set_title(title, color="black")
    ax.tick_params(colors="black")
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_mass_profile(
    values: np.ndarray,
    bins: np.ndarray,
    ylabel: str,
    title: str,
    out_path: Path,
    plot_dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    ax.stairs(np.nan_to_num(values, nan=0.0), bins, color="steelblue", linewidth=2)
    if bins[-1] / bins[0] > 20.0:
        ax.set_xscale("log")
    if np.any(np.isfinite(values) & (values > 0.0)):
        ax.set_yscale("log")
    ax.set_xlabel(r"Filament node count $N_{\rm halo}$", color="black")
    ax.set_ylabel(ylabel, color="black")
    ax.set_title(title, color="black")
    ax.tick_params(colors="black")
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_alignment_mean_profile(
    values: np.ndarray,
    node_bins: np.ndarray,
    out_path: Path,
    plot_dpi: int,
    label: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    ax.stairs(
        np.nan_to_num(values, nan=0.0),
        node_bins,
        color="steelblue",
        linewidth=2,
        label=label,
    )
    if node_bins[-1] / node_bins[0] > 20.0:
        ax.set_xscale("log")
    ax.set_ylim(0.0, 1.0)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(r"Filament node count $N_{\rm halo}$", color="black")
    ax.set_ylabel(r"Pooled mean adjacent skeleton $\langle |\cos\theta| \rangle$", color="black")
    ax.set_title("Mean MST Skeleton Alignment by Filament Node Count", color="black")
    ax.tick_params(colors="black")
    if label is not None:
        ax.legend(frameon=False)
    fig.savefig(out_path, dpi=plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_alignment_overlay(
    series: list[tuple[str, np.ndarray]],
    node_bins: np.ndarray,
    out_path: Path,
    plot_dpi: int,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, max(len(series), 1)))
    for color, (label, values) in zip(colors, series):
        ax.stairs(
            np.nan_to_num(values, nan=0.0),
            node_bins,
            linewidth=2,
            color=color,
            label=label,
        )
    if node_bins[-1] / node_bins[0] > 20.0:
        ax.set_xscale("log")
    ax.set_ylim(0.0, 1.0)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(r"Filament node count $N_{\rm halo}$", color="black")
    ax.set_ylabel(r"Pooled mean adjacent skeleton $\langle |\cos\theta| \rangle$", color="black")
    ax.set_title(title, color="black")
    ax.tick_params(colors="black")
    ax.legend(frameon=False, fontsize=8)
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
    )

    mass_profiles = average_mass_profiles_by_node_count(results, node_bins)
    _plot_mass_profile(
        mass_profiles["mean_mass"],
        node_bins,
        r"Mean member-halo mass [$M_\odot/h$]",
        "Mean Member-Halo Mass by Filament Node Count",
        out_dir / "MST_mean_mass_by_node_count.png",
        plot_dpi,
    )
    _plot_mass_profile(
        mass_profiles["mode_mass"],
        node_bins,
        r"Mode member-halo mass [$M_\odot/h$]",
        "Mode Member-Halo Mass by Filament Node Count",
        out_dir / "MST_mode_mass_by_node_count.png",
        plot_dpi,
    )
    _plot_mass_profile(
        mass_profiles["max_mass"],
        node_bins,
        r"Maximum member-halo mass [$M_\odot/h$]",
        "Maximum Member-Halo Mass by Filament Node Count",
        out_dir / "MST_max_mass_by_node_count.png",
        plot_dpi,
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
    mean_sep_factor: float,
    nfiles: int | None = 500,
    output_dir: str | Path | None = None,
    box_size: float = DEFAULT_CONFIG.box_size,
    grid_size: int = DEFAULT_CONFIG.grid_size,
    particle_mass: float = DEFAULT_CONFIG.particle_mass,
    plot_dpi: int = DEFAULT_CONFIG.plot_dpi,
    use_multiprocessing: bool = True,
    min_particles: int = 0,
    mass_log_range: tuple[float, float] | None = None,
    include_mass_upper: bool = False,
) -> Path:
    input_path = Path(input_dir)
    catalog_paths = discover_catalog_paths(input_path, nfiles=nfiles)
    if not catalog_paths:
        raise FileNotFoundError(f"no {CATALOG_NAME} catalogs found under {input_path}")

    tasks = [
        (
            path,
            mean_sep_factor,
            box_size,
            grid_size,
            particle_mass,
            min_particles,
            mass_log_range,
            include_mass_upper,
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

    out_dir = Path(output_dir) if output_dir is not None else _default_output_dir(input_path, mean_sep_factor)
    write_plots(filament_results, out_dir, plot_dpi=plot_dpi)

    mean_threshold = float(np.mean([result.threshold for result in all_results]))
    print(
        f"[MST] input={input_path} files={len(all_results)}/{len(catalog_paths)} "
        f"with_filaments={len(filament_results)} mean_threshold={mean_threshold:.6g} "
        f"output={out_dir}",
        flush=True,
    )
    return out_dir


def _process_catalogs(
    catalog_paths: list[Path],
    spec: WithSpec,
    box_size: float,
    grid_size: int,
    particle_mass: float,
    use_multiprocessing: bool,
) -> list[RealizationStats]:
    tasks = [
        (
            path,
            spec.mean_sep_factor,
            box_size,
            grid_size,
            particle_mass,
            spec.min_particles,
            spec.mass_log_range,
            spec.include_mass_upper,
        )
        for path in catalog_paths
    ]
    if use_multiprocessing and len(tasks) > 1:
        workers = min(len(tasks), os.cpu_count() or 1)
        with mp.Pool(workers) as pool:
            processed = pool.map(_process_task, tasks)
    else:
        processed = [_process_task(task) for task in tasks]
    return [
        result
        for result in processed
        if result is not None and len(result.alignment_node_count) > 0
    ]


def run_overlay_pipeline(
    input_dir: str | Path,
    with_type: str,
    range_start: float,
    range_end: float,
    diff: int,
    nfiles: int | None = 500,
    output_dir: str | Path | None = None,
    box_size: float = DEFAULT_CONFIG.box_size,
    grid_size: int = DEFAULT_CONFIG.grid_size,
    particle_mass: float = DEFAULT_CONFIG.particle_mass,
    plot_dpi: int = DEFAULT_CONFIG.plot_dpi,
    use_multiprocessing: bool = True,
    base_mean_sep_factor: float = 0.5,
) -> Path:
    input_path = Path(input_dir)
    specs = build_with_specs(
        with_type,
        range_start,
        range_end,
        diff,
        base_mean_sep_factor=base_mean_sep_factor,
    )
    catalog_paths = discover_catalog_paths(input_path, nfiles=nfiles)
    if not catalog_paths:
        raise FileNotFoundError(f"no {CATALOG_NAME} catalogs found under {input_path}")

    collected: list[tuple[WithSpec, list[RealizationStats]]] = []
    for spec in specs:
        results = _process_catalogs(
            catalog_paths,
            spec,
            box_size=box_size,
            grid_size=grid_size,
            particle_mass=particle_mass,
            use_multiprocessing=use_multiprocessing,
        )
        if results:
            collected.append((spec, results))
        else:
            print(f"[MST overlay] skipped {spec.label}: no adjacent skeleton angles", flush=True)

    if not collected:
        raise RuntimeError("no overlay variants produced adjacent skeleton angles")

    all_results = [result for _, results in collected for result in results]
    node_bins = _node_count_bins(all_results)
    series = [
        (spec.label, average_alignment_mean_by_node_count(results, node_bins))
        for spec, results in collected
    ]

    out_dir = Path(output_dir) if output_dir is not None else _default_overlay_output_dir(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / _overlay_filename(with_type, range_start, range_end, diff)
    _plot_alignment_overlay(
        series,
        node_bins,
        out_path,
        plot_dpi,
        title=f"MST Skeleton Alignment Overlay ({with_type})",
    )
    print(
        f"[MST overlay] input={input_path} type={with_type} files={len(catalog_paths)} "
        f"variants={len(collected)}/{len(specs)} output={out_path}",
        flush=True,
    )
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MST filament PDF pipeline")
    parser.add_argument("--input", required=True, type=Path, help="FoF input folder, e.g. data/FoF_R")
    parser.add_argument(
        "--mean-sep-factor",
        default=0.5,
        type=_positive_float,
        help=(
            "Base MST threshold factor. Used directly without --with and as the "
            "fixed threshold factor for --with np/mass. Default: 0.5"
        ),
    )
    parser.add_argument(
        "--nfiles",
        type=_positive_int,
        default=500,
        help="Number of realization folders to process after numeric sorting; default 500",
    )
    parser.add_argument(
        "--with",
        dest="with_spec",
        nargs=4,
        metavar=("TYPE", "RANGE_START", "RANGE_END", "DIFF"),
        help=(
            "Overlay one parameter: TYPE=thr uses DIFF linspace samples; "
            "TYPE=np uses DIFF as an integer particle-count step; "
            "TYPE=mass splits log10(M) range into DIFF bins."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.with_spec is None:
        run_pipeline(args.input, args.mean_sep_factor, nfiles=args.nfiles)
        return

    with_type, range_start, range_end, diff = args.with_spec
    try:
        run_overlay_pipeline(
            args.input,
            with_type=with_type,
            range_start=float(range_start),
            range_end=float(range_end),
            diff=int(diff),
            nfiles=args.nfiles,
            base_mean_sep_factor=args.mean_sep_factor,
        )
    except ValueError as exc:
        raise SystemExit(f"invalid --with arguments: {exc}") from exc


if __name__ == "__main__":
    main()
