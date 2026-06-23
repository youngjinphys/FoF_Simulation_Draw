#!/usr/bin/env python3
"""
Spatial Projection of Halos
----------------------------------------------------
This script reads FoF halo catalogs and projects their mass and triaxiality
into 2D slices.

Visual encoding (kept mutually distinguishable on purpose):
  - halo markers (circles)  : colored by triaxiality, RdYlBu_r (blue-yellow-red)
  - major-axis lines        : uniform black (not present in any colorbar)
  - MST skeleton edges      : colored by component size (number of member
                              halos), truncated Greens + log scale — green is
                              absent from RdYlBu_r so the two cannot be
                              confused
  - T-web nodes (x markers) : Eulerian panels only; PuOr_r by lambda_3,
                              diverging about 0
                              (purple = lambda_3 < 0 filament,
                              orange = lambda_3 > 0 knot). Purple-orange shares
                              no hue with the triaxiality (blue-red) or
                              skeleton (green) maps, so all four stay
                              distinguishable. Only with --filament-method
                              T-web/all.
"""

import os
import time
from multiprocessing import Pool

from pipeline_config import (
    setup_common_argparse,
    get_global_config,
    get_configs_from_args,
    GlobalConfig,
    numeric_token,
)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm

# Skeleton colormap: Greens truncated to the saturated range so even the
# smallest components stay visible on white; green does not occur in the
# RdYlBu_r triaxiality map nor in PuOr_r (T-web), avoiding any confusion.
CMAP_SKELETON = LinearSegmentedColormap.from_list(
    "skeleton_greens", plt.cm.Greens(np.linspace(0.35, 0.9, 256)))
MAJOR_AXIS_LINE_COLOR = "black"  # deliberately outside every colorbar

COMP_N_NODES = 1
COMP_MEAN_MASS = 10
COMP_MAX_MASS = 11
COMP_MODE_MASS = 12
COMP_MEMBER_MASSES = 13
COMP_SPHERICITY = 14
COMP_INTERMEDIACY = 15
COMP_TRIAXIALITY = 16


def _numeric_token(value: float) -> str:
    """Stable compact numeric token for paths without two-decimal collisions."""
    return numeric_token(value)


def spatial_catalog_suffix(config: GlobalConfig) -> str:
    """Encode settings that change the MST component catalog values."""
    parts = [
        f"pN{config.slice_min_particles}",
        f"ns{config.num_slices}",
        f"box{_numeric_token(config.box_size)}",
        f"grid{config.grid_size}",
    ]
    return "_" + "_".join(parts)


def spatial_output_suffix(
    config: GlobalConfig, tensor_type: str | None = None
) -> str:
    """Encode settings that change the spatial catalog or rendered geometry."""
    parts = []
    if config.line_length_mode == "fixed":
        parts.append(f"line-fixed{_numeric_token(config.norm_line_length)}")
    else:
        parts.append("line-uniform")
    if (
        config.filament_method in {"T-web", "all"}
        and tensor_type != "qq"
    ):
        parts.append(f"tweb{_numeric_token(config.filament_tweb_th)}")
    return spatial_catalog_suffix(config) + "_" + "_".join(parts)


# -------------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------------
def _slice_physical_bounds(config, col):
    slice_width = config.box_size / config.num_slices
    return col * slice_width, (col + 1) * slice_width


def _tensor_props_batch(flat_tensors):
    """
    Vectorized triaxiality, validity, and symmetrized matrices for (N, 9)
    flat tensors. Triaxiality T = (a^2-b^2)/(a^2-c^2) with a^2 >= b^2 >= c^2
    the eigenvalues of the second-moment tensor (Franx et al. 1991); defaults
    to NaN with valid=False when eigenvalues are non-positive, non-finite, or
    direction-degenerate.
    Eigenvectors are not needed here: the 2D line direction is obtained by
    diagonalizing the projected 2x2 submatrix instead. Undefined triaxiality
    is represented by NaN rather than a valid-looking midpoint color.
    """
    flat = np.asarray(flat_tensors, dtype=np.float64)
    t = flat.reshape(-1, 3, 3)
    t = 0.5 * (t + np.swapaxes(t, 1, 2))

    n = len(t)
    triax = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)

    finite_in = np.all(np.isfinite(flat), axis=1)
    if np.any(finite_in):
        evals = np.linalg.eigvalsh(t[finite_in])  # ascending: c^2, b^2, a^2
        c2, b2, a2 = evals[:, 0], evals[:, 1], evals[:, 2]
        sub_valid = np.all(evals > 0.0, axis=1)
        ok = sub_valid & (a2 > c2)
        sub_triax = np.full(len(evals), np.nan)
        sub_triax[ok] = np.clip((a2[ok] - b2[ok]) / (a2[ok] - c2[ok]), 0.0, 1.0)
        triax[finite_in] = sub_triax
        valid[finite_in] = ok

    return triax, valid, t


def _projected_major_axis(tensor, idx1, idx2):
    """Return a stable 2D major direction and variance, or None if undefined."""
    t2d = np.array(
        [
            [tensor[idx1, idx1], tensor[idx1, idx2]],
            [tensor[idx2, idx1], tensor[idx2, idx2]],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(t2d)):
        return None
    try:
        evals, evecs = np.linalg.eigh(t2d)
    except np.linalg.LinAlgError:
        return None

    major_variance = float(evals[1])
    scale = max(abs(float(evals[0])), abs(major_variance))
    # Catalog tensors are float32. Below this relative eigengap the orientation
    # is not resolved by the stored precision and should not become an arbitrary
    # plotted line.
    min_gap = 8.0 * np.finfo(np.float32).eps * scale
    if major_variance <= 0.0 or float(evals[1] - evals[0]) <= min_gap:
        return None
    return evecs[:, 1], major_variance


def _tweb_selection(tide_evals, threshold):
    """Select finite T-web filament/knot rows and return a safe lambda_3 scale."""
    tide = np.asarray(tide_evals, dtype=np.float64)
    if tide.ndim != 2 or tide.shape[1] != 3:
        raise ValueError(
            f"tide_evals must have shape (N, 3), got {tide.shape}"
        )

    finite = np.all(np.isfinite(tide), axis=1)
    selected = finite & (tide[:, 1] > threshold)
    l3_values = tide[selected, 2]
    if len(l3_values) == 0:
        return selected, 1.0

    l3_max = float(np.percentile(np.abs(l3_values), 95))
    if l3_max <= 0.0:
        l3_max = max(abs(float(threshold)), np.finfo(np.float64).eps)
    return selected, l3_max


def _component_shape_ratios(points):
    """
    Orientation-invariant component shape from unwrapped member positions.

    The ratios follow the halo-shape convention: S=c/a, Q=b/a, and
    T=(a^2-b^2)/(a^2-c^2). Degenerate filament-like components are retained
    when their largest variance is resolved; exactly isotropic T is undefined.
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
    denom = major2 - minor2
    triaxiality = np.nan
    if denom > tol:
        triaxiality = float(np.clip((major2 - inter2) / denom, 0.0, 1.0))
    return sphericity, intermediacy, triaxiality


def _component_catalog(pos, mst, labels, counts_by_label, box_size, num_slices, masses=None):
    """
    Per-component statistics of the MST forest: number of member halos,
    PBC-unwrapped bounding-box extents and diagonal (diameter), how many
    display slabs the component touches along each axis, and the summed edge
    length. Components with < 3 members are skipped (not displayed).
    """
    import collections

    slab_w = box_size / num_slices
    coo = mst.tocoo()
    adj = collections.defaultdict(list)
    edge_len = collections.defaultdict(float)
    for i, j, w in zip(coo.row, coo.col, coo.data):
        adj[i].append(j)
        adj[j].append(i)
        edge_len[labels[i]] += w

    rows = []
    for lab, n_nodes in counts_by_label.items():
        if n_nodes < 3:
            continue
        idx = np.where(labels == lab)[0]
        # BFS unwrap through the tree so PBC wrap cannot inflate extents
        unwrapped = {int(idx[0]): pos[idx[0]].astype(np.float64).copy()}
        queue = collections.deque([int(idx[0])])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in unwrapped:
                    dv = pos[v] - pos[u]
                    dv -= np.round(dv / box_size) * box_size
                    unwrapped[v] = unwrapped[u] + dv
                    queue.append(v)
        pts = np.array(list(unwrapped.values()))
        ext = pts.max(axis=0) - pts.min(axis=0)
        diam = float(np.linalg.norm(ext))
        shape_s, shape_q, shape_t = _component_shape_ratios(pts)
        spans = [len(np.unique((pos[idx][:, k] // slab_w).astype(int))) for k in range(3)]
        
        if masses is not None:
            comp_masses = np.asarray(masses[idx], dtype=np.float32)
            mean_m = float(np.mean(comp_masses))
            max_m = float(np.max(comp_masses))
            vals, c = np.unique(comp_masses, return_counts=True)
            mode_m = float(vals[np.argmax(c)])
        else:
            comp_masses = np.empty(0, dtype=np.float32)
            mean_m = max_m = mode_m = np.nan

        # comp_masses keeps every member-halo mass so downstream statistics can
        # pool individual halos across filaments/realisations, not just
        # per-filament aggregates.
        rows.append((int(lab), int(n_nodes), diam, ext[0], ext[1], ext[2],
                     spans[0], spans[1], spans[2], edge_len[lab],
                     mean_m, max_m, mode_m, comp_masses,
                     shape_s, shape_q, shape_t))
    rows.sort(key=lambda r: -r[1])
    return rows


def _compute_mst_edges(pos, config, nhalo=None, verbose_label="", masses=None):
    """
    Global (full-realization) MST on the periodic box. Returns
    {th: None | dict(edges=(E,6), sizes=(E,), catalog=list)} where `sizes`
    is the member-halo count of each edge's connected component.

    The thresholded-graph MSF has the same components as single-linkage
    (halo-level FoF) clustering at linking length th; the automatic threshold
    is factor x mean separation (L^3/N)^(1/3) = L * N^(-1/3).
    """
    pos = np.asarray(pos, dtype=np.float64) % config.box_size
    n_points = len(pos)

    mst_edges_dict = {}
    if config.filament_method in ["MST", "all"] and n_points > 1:
        from scipy.spatial import cKDTree
        from scipy.sparse.csgraph import minimum_spanning_tree, connected_components

        tree = cKDTree(pos, boxsize=config.box_size)

        if config.filament_mst_dist < 0:
            mean_sep = config.box_size / (n_points ** (1/3))
            th = mean_sep * config.filament_mst_mean_sep_factor
        else:
            th = config.filament_mst_dist

        dist_mat = tree.sparse_distance_matrix(tree, max_distance=th)
        mst = minimum_spanning_tree(dist_mat.tocsr())
        mst_sym = mst + mst.T

        _, labels = connected_components(mst_sym, directed=False)
        unique, counts = np.unique(labels, return_counts=True)
        counts_by_label = dict(zip(unique.tolist(), counts.tolist()))
        valid_comp = unique[counts >= 3]
        valid_mask = np.isin(labels, valid_comp)

        mst_coo = mst.tocoo()
        edge_mask = valid_mask[mst_coo.row] & valid_mask[mst_coo.col]

        row = mst_coo.row[edge_mask]
        col = mst_coo.col[edge_mask]
        raw_edges = np.column_stack((pos[row], pos[col]))
        raw_sizes = counts[np.searchsorted(unique, labels[row])].astype(np.float64)
        raw_comp_ids = labels[row]

        # Filter and splice wrap-around edges (sizes follow the split edges)
        half_box = config.box_size / 2.0
        pos_i = raw_edges[:, :3]
        pos_j = raw_edges[:, 3:]

        diff = pos_j - pos_i
        diff = diff - np.round(diff / config.box_size) * config.box_size

        cross_mask = np.max(np.abs(pos_i - pos_j), axis=1) > half_box

        inside_edges = raw_edges[~cross_mask]
        inside_sizes = raw_sizes[~cross_mask]
        inside_comp_ids = raw_comp_ids[~cross_mask]

        cross_i = pos_i[cross_mask]
        cross_j = pos_j[cross_mask]
        cross_diff = diff[cross_mask]
        cross_sizes = raw_sizes[cross_mask]
        cross_comp_ids = raw_comp_ids[cross_mask]

        cross_edges_1 = np.column_stack((cross_i, cross_i + cross_diff))
        cross_edges_2 = np.column_stack((cross_j - cross_diff, cross_j))

        if len(cross_edges_1) > 0:
            edges = np.vstack((inside_edges, cross_edges_1, cross_edges_2))
            sizes = np.concatenate((inside_sizes, cross_sizes, cross_sizes))
            comp_ids = np.concatenate((inside_comp_ids, cross_comp_ids, cross_comp_ids))
        else:
            edges = inside_edges
            sizes = inside_sizes
            comp_ids = inside_comp_ids

        catalog = _component_catalog(pos, mst, labels, counts_by_label,
                                     config.box_size, config.num_slices, masses=masses)
        if verbose_label:
            n_iso = int((counts < 3).sum())
            largest = catalog[0][1] if catalog else 0
            print(f"[MST {verbose_label}] th={th:.2f} Mpc/h: nodes={n_points}, "
                  f"components(>=3)={len(catalog)}, largest={largest} halos "
                  f"({largest/n_points:.0%} of nodes), isolated(<3)={n_iso}",
                  flush=True)

        mst_edges_dict[th] = {"edges": edges, "sizes": sizes, "comp_ids": comp_ids, "catalog": catalog}
    elif config.filament_method in ["MST", "all"]:
        th = config.filament_mst_dist if config.filament_mst_dist >= 0 else 2.0
        mst_edges_dict[th] = None
    else:
        mst_edges_dict[0.0] = None
    return mst_edges_dict


def _project_edges(edges, sizes, comp_ids, axis, lo=None, hi=None):
    """
    Project 3D MST edges onto the 2D panel perpendicular to `axis`.
    With lo/hi given, edges are Liang-Barsky clipped to the slab first
    (pass-through edges included); per-edge component sizes and ids follow.
    Returns (segments, sizes, comp_ids).
    """
    if edges is None or len(edges) == 0:
        return [], [], []
    i1, i2 = [a for a in (0, 1, 2) if a != axis]
    p1, p2 = edges[:, axis], edges[:, axis + 3]
    a1, a2 = edges[:, i1], edges[:, i1 + 3]
    b1, b2 = edges[:, i2], edges[:, i2 + 3]

    if lo is None:
        segs = [[(a1[k], b1[k]), (a2[k], b2[k])] for k in range(len(edges))]
        return segs, list(sizes), list(comp_ids)

    dp = p2 - p1
    t_enter = np.zeros(len(p1))
    t_exit = np.ones(len(p1))
    valid = np.ones(len(p1), dtype=bool)
    for p, q in [(-dp, p1 - lo), (dp, hi - p1)]:
        mask_zero = (p == 0)
        valid[mask_zero & (q < 0)] = False
        mask_neg = (p < 0)
        if np.any(mask_neg):
            t_enter[mask_neg] = np.maximum(t_enter[mask_neg], q[mask_neg] / p[mask_neg])
        mask_pos = (p > 0)
        if np.any(mask_pos):
            t_exit[mask_pos] = np.minimum(t_exit[mask_pos], q[mask_pos] / p[mask_pos])
    valid &= (t_enter <= t_exit)
    if not np.any(valid):
        return [], [], []

    t_in, t_out = t_enter[valid], t_exit[valid]
    da, db = (a2 - a1)[valid], (b2 - b1)[valid]
    a_in, b_in = a1[valid] + t_in * da, b1[valid] + t_in * db
    a_out, b_out = a1[valid] + t_out * da, b1[valid] + t_out * db
    segs = [[(a_in[k], b_in[k]), (a_out[k], b_out[k])] for k in range(len(a_in))]
    return segs, list(np.asarray(sizes)[valid]), list(np.asarray(comp_ids)[valid])


# -------------------------------------------------------------------------
# Plotting
# -------------------------------------------------------------------------
def plot_filament_node_count_statistics(catalog, out_dir, prefix_name, config):
    """
    MST filament component statistics, pooled over all realisations.

    Outputs:
      - node-count PDF
      - component-shape PDFs with PDF on Y and S/Q/T on X
      - node-count versus member-halo mass statistic scatter plots, colored by
        S/Q/T (3 mass statistics x 3 shape metrics)
    """
    if not catalog:
        return

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    def catalog_values(index):
        vals = []
        for row in catalog:
            if len(row) > index:
                vals.append(row[index])
            else:
                vals.append(np.nan)
        return np.asarray(vals, dtype=np.float64)

    def finite_mask(*arrays):
        mask = np.ones(len(arrays[0]), dtype=bool)
        for arr in arrays:
            mask &= np.isfinite(arr)
        return mask

    n_nodes_all = catalog_values(COMP_N_NODES)
    if n_nodes_all.size == 0:
        return

    os.makedirs(out_dir, exist_ok=True)
    cut = config.slice_min_particles
    sel_label = "all halos" if cut <= 0 else rf"$N_p \geq {cut}$"

    n_min = max(3, int(np.min(n_nodes_all)))
    n_max = int(np.max(n_nodes_all))
    
    if n_max <= n_min:
        bins = np.array([n_min - 0.5, n_min + 0.5])
        log_scale = False
    else:
        nbins = min(40, n_max - n_min + 1)
        bins = np.logspace(np.log10(n_min), np.log10(n_max), nbins)
        log_scale = True

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
    ax.set_facecolor("white")

    ax.hist(n_nodes_all, bins=bins, density=True, histtype="step",
            color="steelblue", linewidth=2)
    
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_xlabel(r"Filament node count $N_{\rm nodes}$", color="black")
    ax.set_ylabel("PDF (density)", color="black")
    ax.set_title("Probability Density of Filament Node Count", color="black")
    ax.tick_params(colors="black")
    
    fig.suptitle(f"Pooled over all realisations ({sel_label})", fontsize=11, color="black")
    
    fig.savefig(os.path.join(out_dir, f"{prefix_name}_pdf_node_count.png"),
                dpi=config.plot_dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    shape_specs = [
        (
            "sphericity",
            COMP_SPHERICITY,
            "Sphericity",
            r"$S = c/a$",
        ),
        (
            "intermediacy",
            COMP_INTERMEDIACY,
            "Intermediacy",
            r"$Q = b/a$",
        ),
        (
            "triaxiality",
            COMP_TRIAXIALITY,
            "Triaxiality",
            r"$T = (a^2-b^2)/(a^2-c^2)$",
        ),
    ]
    mass_specs = [
        ("mean", COMP_MEAN_MASS, "Arithmetic mean"),
        ("mode", COMP_MODE_MASS, "Mode"),
        ("max", COMP_MAX_MASS, "Maximum"),
    ]
    shape_bins = np.linspace(0.0, 1.0, 31)

    for file_token, index, title_name, xlabel in shape_specs:
        vals = catalog_values(index)
        mask = finite_mask(vals) & (vals >= 0.0) & (vals <= 1.0)
        if not np.any(mask):
            continue

        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
        ax.set_facecolor("white")
        ax.hist(vals[mask], bins=shape_bins, density=True, histtype="step",
                color="steelblue", linewidth=2)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(xlabel, color="black")
        ax.set_ylabel("PDF (density)", color="black")
        ax.set_title(f"Probability Density of Filament {title_name}", color="black")
        ax.tick_params(colors="black")
        fig.suptitle(f"Pooled over all realisations ({sel_label})", fontsize=11, color="black")
        fig.savefig(os.path.join(out_dir, f"{prefix_name}_pdf_{file_token}.png"),
                    dpi=config.plot_dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    for shape_token, shape_index, shape_title, shape_label in shape_specs:
        shape_vals = catalog_values(shape_index)
        for mass_token, mass_index, mass_title in mass_specs:
            mass_vals = catalog_values(mass_index)
            mask = finite_mask(n_nodes_all, mass_vals, shape_vals)
            mask &= (n_nodes_all > 0.0) & (mass_vals > 0.0)
            mask &= (shape_vals >= 0.0) & (shape_vals <= 1.0)
            if not np.any(mask):
                continue

            fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True, facecolor="white")
            ax.set_facecolor("white")
            scatter = ax.scatter(
                n_nodes_all[mask],
                mass_vals[mask],
                c=shape_vals[mask],
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                s=12.0,
                alpha=0.75,
                edgecolors="none",
            )
            if np.nanmax(n_nodes_all[mask]) > np.nanmin(n_nodes_all[mask]):
                ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"Filament node count $N_{\rm halo}$", color="black")
            ax.set_ylabel(rf"{mass_title} member-halo mass [$M_\odot/h$]", color="black")
            ax.set_title(
                f"{mass_title} Member-Halo Mass vs Filament Node Count",
                color="black",
            )
            ax.tick_params(colors="black")
            cb = fig.colorbar(scatter, ax=ax, shrink=0.85, label=shape_label)
            cb.ax.yaxis.set_tick_params(color="black")
            cb.ax.yaxis.label.set_color("black")
            fig.suptitle(f"Colored by filament {shape_title} ({sel_label})",
                         fontsize=11, color="black")
            fig.savefig(
                os.path.join(
                    out_dir,
                    f"{prefix_name}_node_count_vs_{mass_token}_mass_by_{shape_token}.png",
                ),
                dpi=config.plot_dpi,
                bbox_inches="tight",
                facecolor="white",
            )
            plt.close(fig)

def make_3panel_plot_scatter(
    scatter_data,
    lines_data,
    config,
    cmap,
    title,
    cbar_label,
    out_path,
    bounds,
    fil_lines_data=None,
    fil_nodes_data=None,
    with_lines=False,
    l3_max=1.0,
    comp_vmax=4.0,
):
    """
    scatter_data[i] : (points list of (c1, c2, triax), axis name, xlabel, ylabel, count)
    lines_data[i]   : list of major-axis segments (drawn in uniform black)
    fil_lines_data[i]: (segments, component sizes) for the MST skeleton
    bounds          : (slab_start, slab_end) in Mpc/h; full box = (0, box_size)
    """
    triax_norm = plt.Normalize(vmin=0.0, vmax=1.0)
    skel_norm = LogNorm(vmin=3.0, vmax=max(4.0, comp_vmax))
    slice_start, slice_end = bounds

    stem, extension = os.path.splitext(out_path)
    for i, (scatter_pts, ax_name, xlabel, ylabel, count) in enumerate(scatter_data):
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True, facecolor='white')
        ax.set_facecolor('white')

        # MST skeleton: colored by component halo count (Greens, log scale)
        has_skeleton = False
        if fil_lines_data is not None:
            segs, vals, comp_ids = fil_lines_data[i]
            if len(segs) > 0:
                lc_fil = LineCollection(segs, cmap=CMAP_SKELETON, norm=skel_norm,
                                        linewidths=0.5, alpha=0.8, zorder=5)
                lc_fil.set_array(np.asarray(vals))
                ax.add_collection(lc_fil)
                has_skeleton = True

        # Major-axis direction lines: uniform black (outside every colorbar)
        if with_lines and len(lines_data[i]) > 0:
            lc = LineCollection(lines_data[i], colors=MAJOR_AXIS_LINE_COLOR,
                                linewidths=0.2, alpha=0.8, zorder=4)
            ax.add_collection(lc)

        # Halo markers: circles colored by triaxiality
        if len(scatter_pts) > 0:
            s_pts = np.array(scatter_pts)
            ax.scatter(s_pts[:, 0], s_pts[:, 1], c=s_pts[:, 2], cmap=cmap,
                       norm=triax_norm, s=1.5, marker='o', edgecolors='0.4', linewidths=0.2,
                       alpha=0.9, zorder=3)

        # T-web nodes
        if fil_nodes_data is not None and len(fil_nodes_data[i]) > 0:
            fnd = np.array(fil_nodes_data[i])
            if fnd.shape[1] >= 3:
                ax.scatter(fnd[:, 0], fnd[:, 1], s=10.0, c=fnd[:, 2], cmap='PuOr_r',
                           vmin=-l3_max, vmax=l3_max, marker='x', alpha=0.8, zorder=6)
            else:
                ax.scatter(fnd[:, 0], fnd[:, 1], s=10.0, color='red', marker='x',
                           alpha=0.8, zorder=6)

        ax.set_xlim(0, config.box_size)
        ax.set_ylim(0, config.box_size)
        ax.set_aspect('equal')
        
        title_str = f"{ax_name}-axis Proj: [{slice_start:g}, {slice_end:g}] Mpc/h (N={count}"
        if has_skeleton:
            n_fil = len(set(comp_ids))
            title_str += f", N_fil={n_fil}"
        title_str += ")"
        
        ax.set_title(title_str, color='black')
        ax.set_xlabel(xlabel, color='black')
        ax.set_ylabel(ylabel, color='black')
        ax.tick_params(colors='black')

        # Colorbar 1: triaxiality (halo markers)
        sm = ScalarMappable(cmap=cmap, norm=triax_norm)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, shrink=0.8, label=cbar_label)
        cb.ax.yaxis.set_tick_params(color='black')
        cb.ax.yaxis.label.set_color('black')
        if len(scatter_pts) > 0:
            slice_vmin = np.min(np.array(scatter_pts)[:, 2])
            slice_vmax = np.max(np.array(scatter_pts)[:, 2])
            cb.ax.axhline(slice_vmin, color='red', linestyle='--', linewidth=1.5)
            cb.ax.axhline(slice_vmax, color='red', linestyle='--', linewidth=1.5)

        # Colorbar 2: skeleton component size (log)
        if has_skeleton:
            sm_skel = ScalarMappable(cmap=CMAP_SKELETON, norm=skel_norm)
            sm_skel.set_array([])
            cb_skel = fig.colorbar(sm_skel, ax=ax, shrink=0.8, pad=0.08,
                                   label='Filament component size [$N_{\\rm halo}$]')
            cb_skel.ax.yaxis.set_tick_params(color='black')
            cb_skel.ax.yaxis.label.set_color('black')
            if len(vals) > 0:
                slice_skel_min = np.min(vals)
                slice_skel_max = np.max(vals)
                cb_skel.ax.axhline(slice_skel_min, color='red', linestyle='--', linewidth=1.5)
                cb_skel.ax.axhline(slice_skel_max, color='red', linestyle='--', linewidth=1.5)

        # Colorbar 3: T-web lambda_3
        if fil_nodes_data is not None and len(fil_nodes_data[i]) > 0 and np.array(fil_nodes_data[i]).shape[1] >= 3:
            sm_tweb = ScalarMappable(cmap='PuOr_r', norm=plt.Normalize(vmin=-l3_max, vmax=l3_max))
            sm_tweb.set_array([])
            cb_tweb = fig.colorbar(sm_tweb, ax=ax, shrink=0.8, pad=0.08,
                                   label='T-web $\\lambda_3$ ($>0$ knot / $<0$ filament)')
            cb_tweb.ax.yaxis.set_tick_params(color='black')
            cb_tweb.ax.yaxis.label.set_color('black')

        cut = config.slice_min_particles
        sel_label = "All halos" if cut <= 0 else rf"$N_p \geq {cut}$"
        fig.suptitle(title + f'\n({sel_label})', fontsize=14, color='black')
        fig.savefig(f"{stem}_proj{ax_name}{extension}", dpi=config.plot_dpi,
                    bbox_inches='tight', facecolor='white')
        plt.close(fig)


def worker_task(data, fn: int, config: GlobalConfig, base_output_dir: str):
    if data is None or len(data) == 0:
        return False, None
    valid_data_all = data
    
    # Organize outputs into folder based on realization name (Disabled per user request)
    # realization_dir = os.path.join(base_output_dir, f"{config.data_prefix}{fn}")
    # os.makedirs(realization_dir, exist_ok=True)

    mask = valid_data_all.particles >= config.slice_min_particles
    valid_data = valid_data_all[mask]
    num_valid = valid_data.shape[0]

    if num_valid == 0:
        return False, None

    NUM_SLICES = config.num_slices
    catalog_suffix = spatial_catalog_suffix(config)

    # ---------------------------------------------------------------------
    # Global MST Computation (full 3D realization; slabs only clip display)
    # ---------------------------------------------------------------------
    tensors_to_plot = ["xx", "qq"] if config.tensor_type == "both" else [config.tensor_type]
    want_xx = "xx" in tensors_to_plot
    want_qq = "qq" in tensors_to_plot

    f_pos_by_tensor = {
        "xx": valid_data.positions * config.coord_scale,
        "qq": valid_data.pos_lagrangian * config.coord_scale,
    }
    halo_masses = valid_data.particles.astype(np.float64) * config.particle_mass
    mst_edges_by_tensor = {
        t_type: _compute_mst_edges(
            f_pos_by_tensor[t_type],
            config,
            verbose_label=f"file {fn} {t_type}",
            masses=halo_masses
        )
        for t_type in tensors_to_plot
    }

    # Component catalogs to CSV + consistent skeleton color scale per file
    comp_vmax = 4.0
    csv_header = (
        "comp_id,n_nodes,diameter_mpc_per_h,extent_x_mpc_per_h,"
        "extent_y_mpc_per_h,extent_z_mpc_per_h,span_slabs_x,span_slabs_y,"
        "span_slabs_z,total_edge_len_mpc_per_h,mean_mass_msun_per_h,"
        "max_mass_msun_per_h,mode_mass_msun_per_h,shape_s,shape_q,shape_t"
    )
    for t_type, mst_dict in mst_edges_by_tensor.items():
        for th, payload in mst_dict.items():
            if payload is None or not payload["catalog"]:
                continue
            comp_vmax = max(comp_vmax, payload["catalog"][0][1])
            
            # (Disabled per user request: 파일이 너무 많이 생성되는 것을 방지하기 위해 개별 파일 CSV 저장을 끕니다)
            # thr_dir = os.path.join(realization_dir, f"thr_{_numeric_token(th)}")
            # os.makedirs(thr_dir, exist_ok=True)
            # 
            # threshold_token = _numeric_token(th)
            # csv_name = (
            #     f"mst_components_{config.data_prefix}{fn}_{t_type}"
            #     f"_th{threshold_token}{catalog_suffix}.csv"
            # )
            # csv_header = "label,n_nodes,vol_vx,span_x,span_y,span_z,len_MST,len_MST_max,len_MST_mode,mean_mass,max_mass,mode_mass"
            # np.savetxt(os.path.join(thr_dir, csv_name),
            #            np.array(payload["catalog"], dtype=np.float64),
            #            delimiter=",", header=csv_header, comments="",
            #            fmt=["%d", "%d", "%.3f", "%.3f", "%.3f", "%.3f", "%d", "%d", "%d", "%.3f", "%.3f", "%.3f", "%.3f"])

    # ---------------------------------------------------------------------
    # Per-halo geometry is slice-independent: compute once, reuse across slices.
    # Only the requested tensor(s) are diagonalized; the unused panel's arrays
    # are never indexed (their loop blocks are gated on want_xx/want_qq).
    coords_E = (valid_data.positions * config.coord_scale) % config.box_size
    coords_L = (valid_data.pos_lagrangian * config.coord_scale) % config.box_size
    if want_xx:
        triax_xx_all, valid_xx_all, xx_mats = _tensor_props_batch(valid_data.xx_flat)
    else:
        triax_xx_all = valid_xx_all = xx_mats = None
    if want_qq:
        triax_qq_all, valid_qq_all, qq_mats = _tensor_props_batch(valid_data.qq_flat)
    else:
        triax_qq_all = valid_qq_all = qq_mats = None
    particles_all = valid_data.particles.astype(np.float64)

    if want_xx and config.filament_method in ["T-web", "all"]:
        tide_evals = valid_data.lambda_tide_catalog
        th_tweb = config.filament_tweb_th
        is_tweb_node, l3_max = _tweb_selection(tide_evals, th_tweb)
    else:
        tide_evals = np.zeros((num_valid, 3))
        is_tweb_node = np.zeros(num_valid, dtype=bool)
        l3_max = 1.0

    def add_line(l_list, c1, c2, t_mat, idx1, idx2, n_particles, tensor_type):
        # The major axis of the 2D projected ellipse is NOT the 2D projection
        # of the 3D major axis. We must diagonalize the 2x2 projected shape
        # tensor (= marginal covariance of the projected mass distribution).
        projected = _projected_major_axis(t_mat, idx1, idx2)
        if projected is None:
            return
        major_2d, lam2d_max = projected

        if config.line_length_mode == "fixed":
            # Equal-length orientation field: variable lengths would visually
            # overweight massive halos when only alignments are of interest.
            L_major = config.norm_line_length
        else:
            # "uniform": physical projected major axis in Mpc/h. Stored
            # tensors are box-normalized; xx is particle-summed (extra 1/Np),
            # qq is particle-averaged. sigma = projected RMS half-length
            # along the major direction; for a uniform ellipsoid the
            # silhouette semi-axis equals sqrt(5)*sigma exactly
            # (projection-invariant, by the affine-map argument), so this
            # draws the full visible major axis. qq lines are
            # Lagrangian-patch sizes, meaningful only on the q-space panels
            # where they are drawn.
            denom = float(n_particles) if tensor_type == "xx" else 1.0
            sigma = config.box_size * np.sqrt(lam2d_max / denom)
            L_major = 2.0 * np.sqrt(5.0) * sigma

        L2 = L_major / 2.0
        p1_base = (c1 - major_2d[0] * L2, c2 - major_2d[1] * L2)
        p2_base = (c1 + major_2d[0] * L2, c2 + major_2d[1] * L2)

        for dy in [-config.box_size, 0.0, config.box_size]:
            for dz in [-config.box_size, 0.0, config.box_size]:
                p1 = (p1_base[0] + dy, p1_base[1] + dz)
                p2 = (p2_base[0] + dy, p2_base[1] + dz)

                if max(p1[0], p2[0]) >= 0 and min(p1[0], p2[0]) <= config.box_size and \
                   max(p1[1], p2[1]) >= 0 and min(p1[1], p2[1]) <= config.box_size:
                    l_list.append([p1, p2])

    cmap_triax = plt.cm.RdYlBu_r
    def render_views(bounds, view_tag, slice_label):
        """Build scatter/line/skeleton data for one slab (or the full box)
        and save the three projection panels per requested tensor."""
        lo, hi = bounds
        full_box = (lo <= 0.0) and (hi >= config.box_size)

        counts = {"xx": [0, 0, 0], "qq": [0, 0, 0]}
        scatters = {"xx": [[], [], []], "qq": [[], [], []]}
        axlines = {"xx": [[], [], []], "qq": [[], [], []]}
        fil_nodes = [[], [], []]

        panels = [(1, 2), (0, 2), (0, 1)]  # drawn coords per slab axis X,Y,Z

        for i in range(num_valid):
            cE = coords_E[i]
            cL = coords_L[i]
            for ax_i in range(3):
                d1, d2 = panels[ax_i]
                if want_qq and lo <= cL[ax_i] < hi:
                    if valid_qq_all[i]:
                        counts["qq"][ax_i] += 1
                        scatters["qq"][ax_i].append((cL[d1], cL[d2], triax_qq_all[i]))
                        add_line(axlines["qq"][ax_i], cL[d1], cL[d2], qq_mats[i],
                                 d1, d2, particles_all[i], "qq")
                if want_xx and lo <= cE[ax_i] < hi:
                    if valid_xx_all[i]:
                        counts["xx"][ax_i] += 1
                        scatters["xx"][ax_i].append((cE[d1], cE[d2], triax_xx_all[i]))
                        add_line(axlines["xx"][ax_i], cE[d1], cE[d2], xx_mats[i],
                                 d1, d2, particles_all[i], "xx")
                    if is_tweb_node[i]:
                        fil_nodes[ax_i].append((cE[d1], cE[d2], tide_evals[i, 2]))

        panel_meta = [("X", "Y (Mpc/h)", "Z (Mpc/h)"),
                      ("Y", "X (Mpc/h)", "Z (Mpc/h)"),
                      ("Z", "X (Mpc/h)", "Y (Mpc/h)")]

        for t_type in tensors_to_plot:
            mst_dict = mst_edges_by_tensor[t_type]
            has_tweb = (
                t_type == "xx"
                and config.filament_method in ["T-web", "all"]
            )
            output_suffix = spatial_output_suffix(config, t_type)
            for mst_th, payload in mst_dict.items():
                fil_suffix = ""
                fil_title_parts = []
                if payload is not None:
                    fil_title_parts.append(f"MST thr={mst_th:.2f}")
                    fil_suffix += f"_Filament_MST_thr{_numeric_token(mst_th)}"
                if has_tweb:
                    fil_title_parts.append("T-web")
                    fil_suffix += "_Tweb"
                current_fil_title = f" ({', '.join(fil_title_parts)})" if fil_title_parts else ""
                file_label = f"{config.data_prefix}{fn} {slice_label}{current_fil_title}"

                fil_lines_data = []
                for ax_i in range(3):
                    if payload is None:
                        fil_lines_data.append(([], [], []))
                    elif full_box:
                        fil_lines_data.append(_project_edges(payload["edges"], payload["sizes"], payload.get("comp_ids", []), ax_i))
                    else:
                        fil_lines_data.append(_project_edges(payload["edges"], payload["sizes"], payload.get("comp_ids", []), ax_i, lo, hi))

                scatter_data = [
                    (scatters[t_type][ax_i], panel_meta[ax_i][0], panel_meta[ax_i][1],
                     panel_meta[ax_i][2], counts[t_type][ax_i])
                    for ax_i in range(3)
                ]
                nodes = fil_nodes if has_tweb else [[], [], []]
                thr_dir = os.path.join(
                    realization_dir, f"thr_{_numeric_token(mst_th)}"
                )
                os.makedirs(thr_dir, exist_ok=True)
                out_name = (f"halo_{view_tag}_{config.data_prefix}{fn}"
                            f"{fil_suffix}_{t_type}{output_suffix}.png")
                shape_name = "Eulerian Shape" if t_type == "xx" else "Lagrangian Shape"
                make_3panel_plot_scatter(
                    scatter_data,
                    axlines[t_type],
                    config,
                    cmap_triax,
                    f"{file_label} ({shape_name}, {t_type.upper()})",
                    "Triaxiality (valid-tensor halo markers)",
                    os.path.join(thr_dir, out_name),
                    bounds,
                    fil_lines_data,
                    nodes,
                    with_lines=True,
                    l3_max=l3_max,
                    comp_vmax=comp_vmax,
                )

    # Per-slab views (global MST clipped to each slab)
    # Disabled per user request (슬라이스 그래프 그리지 않음)
    # if config.num_slices > 0:
    #     for col in range(config.num_slices):
    #         t0 = time.time()
    #         bounds = _slice_physical_bounds(config, col)
    #         render_views(bounds, f"slices_slice{col+1}of{config.num_slices}", f"Slice {col+1}/{config.num_slices}")
    #         print(f"File {fn} Slice {col+1}: done in {time.time() - t0:.1f}s.", flush=True)
    #
    #     if config.num_slices != 1:
    #         t0 = time.time()
    #         render_views((0.0, config.box_size), "fullbox", "Full box")
    #         print(f"File {fn} Full box: done in {time.time() - t0:.1f}s.", flush=True)
            
    # Return the extracted catalogs for global accumulation
    return True, mst_edges_by_tensor

# -------------------------------------------------------------------------
# Main Execution
# -------------------------------------------------------------------------
def process_single_file_helper(args_tuple):
    fi, config, output_dir = args_tuple
    from common_io import read_catalog_data
    data = read_catalog_data(fi, config)
    return worker_task(data, fi, config, output_dir)


def estimated_pngs_per_file(config: GlobalConfig) -> int:
    """Estimate outputs for the common one-threshold rendering path."""
    n_tensors = 2 if config.tensor_type == "both" else 1
    view_count = config.num_slices + (0 if config.num_slices == 1 else 1)
    return view_count * 3 * n_tensors


def run_spatial_for_config(config: GlobalConfig):
    output_dir = config.output_dir("HaloShape_Slices")
    os.makedirs(output_dir, exist_ok=True)

    t0 = time.time()
    figs_per_file = estimated_pngs_per_file(config)
    dataset_label = os.path.basename(config.data_dir.rstrip("/"))
    print("\n==================================================")
    print(f"Running Spatial Slices Projection standalone for {config.data_dir}")
    print(f"Processing {config.num_files} files with {config.num_workers} workers.")
    print(f"[주의] 예상 출력 규모: 파일당 ~{figs_per_file}개, 총 ~{config.num_files * figs_per_file:,}개 PNG "
          f"(dpi={config.plot_dpi}). --nfiles/--num-slices/--plot-dpi로 조절하세요.")
    print("==================================================")

    tasks = [(fi, config, output_dir) for fi in range(config.num_files)]
    with Pool(config.num_workers) as pool:
        results = pool.map(process_single_file_helper, tasks)

    n_done = 0
    global_catalog = {}
    
    for res in results:
        if isinstance(res, tuple) and res[0]:
            n_done += 1
            mst_edges_by_tensor = res[1]
            for t_type, mst_dict in mst_edges_by_tensor.items():
                if t_type not in global_catalog:
                    global_catalog[t_type] = []
                for th, payload in mst_dict.items():
                    if payload is None or not payload["catalog"]:
                        continue
                    global_catalog[t_type].extend(payload["catalog"])
                    
    # Generate accumulated statistics plots
    catalog_suffix = spatial_catalog_suffix(config)
    print("Generating accumulated MST mass statistics plots (All realizations combined)...")
    for t_type, catalog in global_catalog.items():
        if not catalog: continue
        prefix_name = f"mst_stats_accumulated_{t_type}{catalog_suffix}"
        # save the accumulated plots at the root of output_dir
        plot_filament_node_count_statistics(catalog, output_dir, prefix_name, config)

    print(f"All files processed ({n_done}/{len(results)} files produced output).")
    print(f"{dataset_label} standalone execution completed in {time.time() - t0:.1f}s.")


def main():
    parser = setup_common_argparse("Spatial Slices Projection Pipeline")
    args = parser.parse_args()
    configs = get_configs_from_args(args)

    if args.dry_run:
        from integrity_validation import run_integrity_validation
        raise SystemExit(0 if run_integrity_validation(configs) else 1)

    if not configs:
        print("[오류] 설정된 config가 없습니다.")
        return

    t_total = time.time()
    for config in configs:
        run_spatial_for_config(config)
    if len(configs) > 1:
        print(f"\nAll Spatial Slices datasets completed in {time.time() - t_total:.1f}s.")


if __name__ == "__main__":
    main()
