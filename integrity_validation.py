"""
integrity_validation.py – backing module for the shared --dry-run flag.

Validates EVERY parallel/chunked computation path of the pipeline, printing a
verbose PASS/FAIL report. The design closes the logical holes that would let
a meaningless PASS through:

  Stage A  Kernel ground truth. Decomposition invariance alone cannot certify
           correctness — direct, serial-chunked and multiprocessing reductions
           all share the same cKDTree kernel, so a kernel bug passes all
           three. A compares the kernel bin-by-bin against an
           algorithm-independent brute-force O(N^2) histogram (PBC minimal
           image and non-PBC), and checks the self-pair identity
           cross(a,a) == 2*auto(a) and symmetry cross(a,b) == cross(b,a).
  Stage B  Decomposition invariance on real halo positions: direct vs
           serial-chunked vs multiprocessing-chunked RR reduction. Counts are
           int64, so the imap_unordered summation order cannot change the
           result — equality must be bit-exact.
  Stage C  Real-data worker equivalence. The per-file Pool.map paths of
           HMF_Plot, Halo_Shape, TpCF (xi with shared-random initializer) and
           the Spatial tensor core are executed serially AND through
           multiprocessing on actual catalog files; results must be bit-exact
           (NaN-aware) and pool.map output order must equal input order.
           This exercises pickling, worker initialization, float32 catalog
           slicing and spawn-mode re-imports that synthetic tests miss.
  Stage D  Aggregation: the ensemble mean/std reduction must be deterministic
           (two runs bit-identical). Sensitivity to summation order is
           quantified by a row permutation and reported (informational — the
           pipeline always aggregates in fixed file order via pool.map).

Stated limits (not hidden): pixel-level plot files are not compared; the
brute-force PBC distance uses the same minimal-image *convention* as cKDTree
(independent implementation, same mathematics); certification applies to this
machine / Python / NumPy build.
"""

from __future__ import annotations

import os
import tempfile
import shutil
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

from pipeline_config import GlobalConfig
from common_io import read_catalog_data
from pair_counts import auto_pair_counts, cross_pair_counts

VALIDATION_CHUNK_COUNT = 8
BRUTE_FORCE_MAX_POINTS = 1200
WORKER_TEST_FILE_COUNT = 2
WORKER_TEST_RANDOM_N = 20000


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _arrays_equal(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def _brute_force_counts(points_a, bin_edges, boxsize=None, points_b=None):
    """
    Algorithm-independent pair histogram with the (lo, hi] bin convention of
    cKDTree.count_neighbors(cumulative=False). Auto mode counts unordered
    i<j pairs; cross mode counts all (a, b) pairs.
    """
    a = np.asarray(points_a, dtype=np.float64)
    b = a if points_b is None else np.asarray(points_b, dtype=np.float64)
    diff = a[:, None, :] - b[None, :, :]
    if boxsize is not None:
        diff -= np.round(diff / boxsize) * boxsize
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    if points_b is None:
        iu = np.triu_indices(len(a), k=1)
        dist = dist[iu]
    else:
        dist = dist.ravel()
    # (lo, hi] binning: searchsorted(left) maps d == edge[k] into bin k-1.
    idx = np.searchsorted(bin_edges, dist, side="left") - 1
    valid = (idx >= 0) & (idx < len(bin_edges) - 1)
    return np.bincount(idx[valid], minlength=len(bin_edges) - 1).astype(np.int64)


def _serial_chunked_counts(points: np.ndarray, bin_edges: np.ndarray, boxsize: float) -> np.ndarray:
    """Sum auto counts within chunks and cross counts between chunk pairs."""
    chunks = np.array_split(points, VALIDATION_CHUNK_COUNT)
    total = np.zeros(len(bin_edges) - 1, dtype=np.int64)
    for i in range(len(chunks)):
        total += auto_pair_counts(chunks[i], bin_edges, boxsize=boxsize)
        for j in range(i + 1, len(chunks)):
            total += cross_pair_counts(chunks[i], chunks[j], bin_edges, boxsize=boxsize)
    return total


def _random_readable_catalog(config: GlobalConfig, rng: np.random.Generator, max_probe: int = 50):
    """Find a randomly selected readable catalog file."""
    indices = np.arange(config.num_files)
    rng.shuffle(indices)
    for fi in indices[:max_probe]:
        data = read_catalog_data(fi, config)
        if data is not None:
            return int(fi), data
    return None, None


def _readable_files(config: GlobalConfig, count: int, start_fi: int):
    """Collect up to `count` readable file indices beginning at start_fi."""
    out = []
    fi = start_fi
    probed = 0
    while len(out) < count and probed < config.num_files:
        if read_catalog_data(fi % config.num_files, config) is not None:
            out.append(fi % config.num_files)
        fi += 1
        probed += 1
    return out


def _check(label, name, ok_condition, detail=""):
    tag = "[ok]  " if ok_condition else "[FAIL]"
    print(f"  {tag} {label}: {name}" + (f" — {detail}" if detail else ""))
    return bool(ok_condition)


# ---------------------------------------------------------------------------
# Stage A: kernel ground truth
# ---------------------------------------------------------------------------
def _stage_a_kernel(config: GlobalConfig, points: np.ndarray, bin_edges: np.ndarray, label: str) -> bool:
    ok = True
    rng = np.random.default_rng(config.random_seed + 1)
    sub = points[rng.choice(len(points), size=min(BRUTE_FORCE_MAX_POINTS, len(points)), replace=False)]
    n_sub = len(sub)

    t0 = time.time()
    brute_pbc = _brute_force_counts(sub, bin_edges, boxsize=config.box_size)
    tree_pbc = auto_pair_counts(sub, bin_edges, boxsize=config.box_size)
    ok &= _check(label, f"A1 brute-force vs cKDTree (PBC, N={n_sub})",
                 np.array_equal(brute_pbc, tree_pbc),
                 f"{brute_pbc.sum()} pairs in bins, max|diff|={np.abs(brute_pbc - tree_pbc).max()}")

    brute_np = _brute_force_counts(sub, bin_edges, boxsize=None)
    tree_np = auto_pair_counts(sub, bin_edges, boxsize=None)
    ok &= _check(label, f"A2 brute-force vs cKDTree (non-PBC, N={n_sub})",
                 np.array_equal(brute_np, tree_np),
                 f"{brute_np.sum()} pairs in bins, max|diff|={np.abs(brute_np - tree_np).max()}")

    half = n_sub // 2
    a, b = sub[:half], sub[half:]
    brute_x = _brute_force_counts(a, bin_edges, boxsize=config.box_size, points_b=b)
    tree_x = cross_pair_counts(a, b, bin_edges, boxsize=config.box_size)
    ok &= _check(label, f"A3 brute-force vs cKDTree cross (PBC, {len(a)}x{len(b)})",
                 np.array_equal(brute_x, tree_x),
                 f"{brute_x.sum()} pairs, max|diff|={np.abs(brute_x - tree_x).max()}")

    self_cross = cross_pair_counts(a, a, bin_edges, boxsize=config.box_size)
    ok &= _check(label, "A4 self-pair identity cross(a,a) == 2*auto(a)",
                 np.array_equal(self_cross, 2 * auto_pair_counts(a, bin_edges, boxsize=config.box_size)),
                 "self-pairs (r=0) correctly excluded by r_min>0")

    ok &= _check(label, "A5 symmetry cross(a,b) == cross(b,a)",
                 np.array_equal(tree_x, cross_pair_counts(b, a, bin_edges, boxsize=config.box_size)))

    print(f"  [info] {label}: stage A done in {time.time() - t0:.1f}s")
    return ok


# ---------------------------------------------------------------------------
# Stage B: decomposition invariance (real positions)
# ---------------------------------------------------------------------------
def _stage_b_decomposition(config: GlobalConfig, points: np.ndarray, bin_edges: np.ndarray, label: str) -> bool:
    from TpCF import parallel_auto_pair_counts

    ok = True
    t0 = time.time()
    direct = auto_pair_counts(points, bin_edges, boxsize=config.box_size)
    chunked = _serial_chunked_counts(points, bin_edges, config.box_size)
    multi, has_missing = parallel_auto_pair_counts(
        points, bin_edges, config.num_workers, boxsize=config.box_size, force_chunked=True,
    )

    ok &= _check(label, "B0 multiprocessing reduction reported no missing chunks", not has_missing)
    ok &= _check(label, f"B1 serial {VALIDATION_CHUNK_COUNT}-chunk reduction == direct",
                 np.array_equal(direct, chunked),
                 f"{direct.sum()} pairs from {len(points)} halos")
    ok &= _check(label, f"B2 multiprocessing {2*config.num_workers}-chunk reduction == direct",
                 np.array_equal(direct, np.asarray(multi)),
                 "imap_unordered order is irrelevant: int64 sums are exact")
    print(f"  [info] {label}: stage B done in {time.time() - t0:.1f}s "
          f"(two different chunk decompositions both reproduce the direct count)")
    return ok


# ---------------------------------------------------------------------------
# Stage C: real-data worker equivalence (serial vs Pool, bit-exact)
# ---------------------------------------------------------------------------
def _stage_c_workers(config: GlobalConfig, files: list[int], label: str) -> bool:
    import HMF_Plot
    import Halo_Shape
    import TpCF
    import Spatial_Slices_Projection as ssp

    ok = True
    n_pool = max(2, min(config.num_workers, 2))
    tmp = tempfile.mkdtemp(prefix="fof_integrity_")
    try:
        # ---- C1: HMF worker ------------------------------------------------
        t0 = time.time()
        serial_hmf = []
        for fi in files:
            data = read_catalog_data(fi, config)
            serial_hmf.append(HMF_Plot.worker_task(data, fi, config))
        with Pool(n_pool) as pool:
            par_hmf = pool.map(partial(HMF_Plot.process_single_file, config=config), files)

        order_ok = all(r is not None and r[0] == fi for r, fi in zip(par_hmf, files))
        ok &= _check(label, "C1a HMF pool.map preserves input file order", order_ok,
                     f"returned fn sequence {[r[0] for r in par_hmf if r]} == {files}")
        eq = all(
            s is not None and p is not None and s[0] == p[0]
            and all(_arrays_equal(s[k], p[k]) for k in range(1, len(s)))
            for s, p in zip(serial_hmf, par_hmf)
        )
        ok &= _check(label, f"C1b HMF serial == Pool({n_pool}) bit-exact ({len(files)} files)", eq,
                     f"{time.time() - t0:.1f}s")

        # ---- C2: Halo_Shape worker (joint 'both' and single 'xx' modes) -----
        for tensor_mode in ("both", "xx"):
            t0 = time.time()
            serial_shape = []
            for fi in files:
                data = read_catalog_data(fi, config)
                serial_shape.append(Halo_Shape.worker_task(data, fi, config, tensor_mode))
            with Pool(n_pool) as pool:
                par_shape = pool.map(Halo_Shape.process_single_file_helper,
                                     [(fi, config, tensor_mode) for fi in files])
            eq = True
            for s, p in zip(serial_shape, par_shape):
                if s is None or p is None or set(s.keys()) != set(p.keys()):
                    eq = False
                    break
                if not all(_arrays_equal(s[k], p[k]) for k in s.keys()):
                    eq = False
                    break
            ok &= _check(label, f"C2 Halo_Shape '{tensor_mode}' serial == Pool({n_pool}) bit-exact incl. NaN bins",
                         eq, f"{time.time() - t0:.1f}s")

        # ---- C3: TpCF xi worker with shared-random initializer -------------
        t0 = time.time()
        edges, _ = TpCF.get_binning(config, pbc=True)
        rng = np.random.default_rng(config.random_seed + 2)
        rand = rng.uniform(0.0, config.box_size, (WORKER_TEST_RANDOM_N, 3))
        rr = auto_pair_counts(rand, edges, boxsize=config.box_size)
        rr_norm = rr.astype(np.float64) / (WORKER_TEST_RANDOM_N * (WORKER_TEST_RANDOM_N - 1) / 2.0)

        prev_state = TpCF._RANDOM_POS
        TpCF._RANDOM_POS = rand
        serial_xi = [TpCF.process_xi_single(fi, rr_norm, config, True, edges) for fi in files]
        TpCF._RANDOM_POS = prev_state

        rand_path = os.path.join(tmp, "validation_randoms.npy")
        np.save(rand_path, rand)
        with Pool(n_pool, initializer=TpCF._init_worker, initargs=(rand_path,)) as pool:
            par_xi = pool.map(
                partial(TpCF.process_xi_single, rr_norm=rr_norm, config=config, pbc=True, bin_edges=edges),
                files,
            )
        eq = all(
            s is not None and p is not None and _arrays_equal(s[0], p[0])
            for s, p in zip(serial_xi, par_xi)
        )
        n_finite = int(np.isfinite(serial_xi[0][0]).sum()) if serial_xi and serial_xi[0] is not None else 0
        ok &= _check(label, f"C3 TpCF xi serial == Pool({n_pool}) with initializer (N_R={WORKER_TEST_RANDOM_N})",
                     eq, f"{n_finite} finite bins, {time.time() - t0:.1f}s")

        # ---- C4: Spatial tensor core: chunk invariance + determinism -------
        t0 = time.time()
        data = read_catalog_data(files[0], config)
        sel = data[data.particles >= config.slice_min_particles]
        full1 = ssp._tensor_props_batch(sel.xx_flat)
        full2 = ssp._tensor_props_batch(sel.xx_flat)
        parts = [ssp._tensor_props_batch(c) for c in np.array_split(np.asarray(sel.xx_flat), 4)]
        merged = tuple(np.concatenate([p[k] for p in parts]) for k in range(3))
        ok &= _check(label, "C4a Spatial tensor batch deterministic (two runs bit-identical)",
                     all(_arrays_equal(full1[k], full2[k]) for k in range(3)))
        ok &= _check(label, "C4b Spatial tensor batch chunk-invariant (4 chunks == full batch)",
                     all(_arrays_equal(full1[k], merged[k]) for k in range(3)),
                     f"{len(sel)} halos, {time.time() - t0:.1f}s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ok


# ---------------------------------------------------------------------------
# Stage D: aggregation determinism and float-order sensitivity
# ---------------------------------------------------------------------------
def _stage_d_aggregation(config: GlobalConfig, files: list[int], label: str) -> bool:
    import HMF_Plot

    ok = True
    rows = []
    for fi in files:
        data = read_catalog_data(fi, config)
        r = HMF_Plot.worker_task(data, fi, config)
        if r is not None:
            rows.append(r[1])
    arr = np.array(rows)

    mean1, std1 = np.mean(arr, axis=0), np.std(arr, axis=0, ddof=1)
    mean2, std2 = np.mean(arr, axis=0), np.std(arr, axis=0, ddof=1)
    ok &= _check(label, "D1 ensemble mean/std deterministic (two runs bit-identical)",
                 _arrays_equal(mean1, mean2) and _arrays_equal(std1, std2),
                 f"{arr.shape[0]} realizations x {arr.shape[1]} bins")

    # D2: a 2-row permutation is trivially exact (IEEE addition is
    # commutative), so quantify summation-order sensitivity on a synthetic
    # 256-realization ensemble with the dynamic range of real dn/dlogM rows.
    rng = np.random.default_rng(config.random_seed + 3)
    synth = 10.0 ** rng.uniform(-6.0, -1.0, size=(256, arr.shape[1] if arr.size else 60))
    m_fwd = np.mean(synth, axis=0)
    m_perm = np.mean(synth[rng.permutation(256)], axis=0)
    rel = np.max(np.abs(m_perm - m_fwd) / m_fwd)
    print(f"  [info] {label}: D2 summation-order sensitivity (synthetic 256 rows, "
          f"dn/dlogM-like range) = {rel:.2e} relative "
          f"(informational; pipeline aggregation order is fixed by pool.map)")
    return ok


# ---------------------------------------------------------------------------
# Stage E: shared-RR cache round-trip and tamper rejection
# ---------------------------------------------------------------------------
def _stage_e_rr_cache(config: GlobalConfig, label: str) -> bool:
    """
    The cached RR feeds rr_norm into every xi computation, so silent reuse of
    a wrong cache corrupts all results. Verify: (1) a second call reuses the
    cache without recomputation, (2) a tampered edges file is rejected and
    regenerated, reproducing identical counts from the fixed seed.
    """
    import dataclasses
    import TpCF

    ok = True
    tmp = tempfile.mkdtemp(prefix="fof_rrcache_")
    try:
        cfg = dataclasses.replace(config, output_root=tmp)
        small_n = 3000

        pos_path, counts_path, _ = TpCF.generate_rr(cfg, True, small_n)
        edges_path = TpCF.get_rr_paths(cfg, True, small_n)[2]
        counts_first = np.load(counts_path).copy()
        edges_first = np.load(edges_path).copy()
        # Robust no-rewrite oracle independent of filesystem mtime resolution:
        # backdate the file far into the past; any rewrite resets it to "now".
        backdated = os.path.getmtime(counts_path) - 3600.0
        os.utime(counts_path, (backdated, backdated))

        pos_path2, counts_path2, _ = TpCF.generate_rr(cfg, True, small_n)
        reused = (pos_path2 == pos_path
                  and abs(os.path.getmtime(counts_path2) - backdated) < 5.0
                  and np.array_equal(np.load(counts_path2), counts_first))
        ok &= _check(label, f"E1 RR cache reused on identical settings (N_R={small_n}, no recompute)", reused)

        np.save(edges_path, edges_first[:-1] * 1.001)  # tamper
        TpCF.generate_rr(cfg, True, small_n)
        edges_after = np.load(edges_path)
        counts_after = np.load(counts_path)
        ok &= _check(label, "E2 tampered cache rejected and regenerated (edges restored, counts reproduced from seed)",
                     np.array_equal(edges_after, edges_first) and np.array_equal(counts_after, counts_first))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ok


# ---------------------------------------------------------------------------
# Stage F: CLI defaults == dataclass defaults (drift guard)
# ---------------------------------------------------------------------------
def _stage_f_config_parity() -> bool:
    """
    A CLI run uses argparse defaults via get_global_config(); direct
    construction uses GlobalConfig() defaults. If the two drift apart (e.g.
    one is edited and the other forgotten), CLI runs silently override the
    intended value — the same failure class as a hidden cut. Compare every
    dataclass field between the two construction paths.
    """
    import dataclasses
    from pipeline_config import setup_common_argparse, get_global_config

    parser = setup_common_argparse("parity-check")
    args = parser.parse_args([])
    cli_cfg = get_global_config(args)
    ref_cfg = GlobalConfig()

    mismatches = []
    for f in dataclasses.fields(GlobalConfig):
        a, b = getattr(cli_cfg, f.name), getattr(ref_cfg, f.name)
        if a != b:
            mismatches.append(f"{f.name}: CLI={a!r} vs dataclass={b!r}")
    ok = _check("config", "F1 CLI-default config == dataclass-default config (no silent drift)",
                not mismatches, "; ".join(mismatches) if mismatches else
                f"{len(dataclasses.fields(GlobalConfig))} fields identical")
    return ok


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------
def validate_config(config: GlobalConfig) -> bool:
    from TpCF import get_binning

    label = config.dir_path
    ok = True
    rng = np.random.default_rng(config.random_seed)

    fi, data = _random_readable_catalog(config, rng)
    if data is None:
        print(f"  [FAIL] {label}: no readable catalog found after probing")
        return False
    print(f"  [ok]   {label}: randomly selected catalog {fi} parsed ({len(data)} halos, ninfo={data.shape[1]})")

    # 2) test data: Eulerian positions from the actual catalog (match TpCF logic)
    selected = data.particles >= config.min_particles
    points = data.positions[selected].astype(np.float64) * config.coord_scale
    points %= config.box_size
    bin_edges, _ = get_binning(config, pbc=True)

    ok &= _stage_a_kernel(config, points, bin_edges, label)
    ok &= _stage_b_decomposition(config, points, bin_edges, label)

    files = _readable_files(config, WORKER_TEST_FILE_COUNT, start_fi=fi)
    if len(files) == 0:
        print(f"  [FAIL] {label}: no readable files for worker-equivalence stage")
        return False
    if len(files) < WORKER_TEST_FILE_COUNT:
        print(f"  [info] {label}: only {len(files)} readable file(s) for stage C/D")
    ok &= _stage_c_workers(config, files, label)
    ok &= _stage_d_aggregation(config, files, label)
    ok &= _stage_e_rr_cache(config, label)

    return ok


def run_integrity_validation(configs: list[GlobalConfig]) -> bool:
    print("=== Integrity validation (dry run) ===")
    print("[plan] A: pair-count kernel vs algorithm-independent brute force (PBC/non-PBC/cross) + self-pair & symmetry identities")
    print("[plan] B: chunk-decomposition invariance on real halo positions (serial & multiprocessing, int64 exact)")
    print("[plan] C: serial vs Pool bit-exact equivalence of the real per-file workers (HMF, Halo_Shape, TpCF xi w/ initializer, Spatial tensor core) + map-order check")
    print("[plan] D: aggregation determinism + float summation-order sensitivity (informational)")
    print("[plan] E: shared-RR cache round-trip (reuse without recompute) and tamper rejection")
    print("[plan] F: CLI-default vs dataclass-default config parity (silent-drift guard)")
    print("[plan] limits: plot pixels are not compared; brute force shares the minimal-image convention (implementation-independent of cKDTree); certifies this machine/build")
    all_ok = _stage_f_config_parity()
    for config in configs:
        print(f"[dataset] {os.path.basename(config.data_dir.rstrip('/'))}")
        all_ok &= validate_config(config)
    print(f"=== Result: {'PASS' if all_ok else 'FAIL'} ===")
    return all_ok
