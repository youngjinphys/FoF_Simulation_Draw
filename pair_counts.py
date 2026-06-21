"""
Pair-counting helpers for 2-point correlation histograms.

These functions avoid materializing the O(N^2) distance array.  SciPy's
cKDTree.count_neighbors performs binned pair counting directly, which is the
operation needed for DD, DR, and RR.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial import cKDTree


def _as_tree(points: np.ndarray, boxsize: Optional[float] = None) -> cKDTree:
    data = np.ascontiguousarray(points, dtype=np.float64)
    return cKDTree(data, boxsize=boxsize)


def _binned_counts(tree_a: cKDTree, tree_b: cKDTree, bin_edges: np.ndarray) -> np.ndarray:
    """
    Return counts for bins (edge[i], edge[i+1]].

    count_neighbors(..., cumulative=False) returns one extra leading bin for
    (-inf, edge[0]], so we drop it.  With the current log-spaced floating-point
    bins this matches np.histogram on the project data and avoids the distance
    array allocation.
    """
    raw = tree_a.count_neighbors(tree_b, bin_edges, cumulative=False)
    return np.asarray(raw[1:], dtype=np.int64)


def auto_pair_counts(
    points: np.ndarray,
    bin_edges: np.ndarray,
    *,
    boxsize: Optional[float] = None,
) -> np.ndarray:
    """Count unique pairs within one catalog for each distance bin."""
    if len(points) < 2:
        return np.zeros(len(bin_edges) - 1, dtype=np.int64)

    tree = _as_tree(points, boxsize=boxsize)
    # self-vs-self counts ordered pairs; divide by 2 to get i < j pairs.
    return _binned_counts(tree, tree, bin_edges) // 2


def cross_pair_counts(
    points_a: np.ndarray,
    points_b: np.ndarray,
    bin_edges: np.ndarray,
    *,
    boxsize: Optional[float] = None,
) -> np.ndarray:
    """Count cross-catalog pairs for each distance bin."""
    if len(points_a) == 0 or len(points_b) == 0:
        return np.zeros(len(bin_edges) - 1, dtype=np.int64)

    tree_a = _as_tree(points_a, boxsize=boxsize)
    tree_b = _as_tree(points_b, boxsize=boxsize)
    return _binned_counts(tree_a, tree_b, bin_edges)
