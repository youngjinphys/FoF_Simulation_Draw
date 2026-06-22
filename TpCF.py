"""
two_point_cf.py – Unified 2-Point Correlation Function Pipeline

This script consolidates previous standalone scripts for Data-Data (DD), 
Random-Random (RR), and Landy-Szalay estimator calculations. 
It supports both Periodic Boundary Conditions (PBC) and non-PBC, 
selectable via argparse, and uses the central `pipeline_config.py`.
"""

import argparse
import hashlib
import json
import os
import tempfile
import time

# This import must precede NumPy/Matplotlib: it establishes thread limits and
# a writable MPLCONFIGDIR for standalone imports and multiprocessing workers.
from pipeline_config import (
    setup_common_argparse,
    get_configs_from_args,
    GlobalConfig,
    numeric_token,
)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from multiprocessing import Pool
from functools import partial
from typing import Optional, Tuple

from pair_counts import auto_pair_counts, cross_pair_counts

# ==========================================
# 헬퍼 함수
# ==========================================

def read_halo_positions(fn: int, config: GlobalConfig, pbc: bool) -> np.ndarray:
    """헤일로 위치 읽기 (단위: Mpc/h). PBC 활성화 시 [0, BOX_SIZE) 안으로 래핑."""
    from common_io import read_catalog_data

    data = read_catalog_data(fn, config)
    if data is None:
        return np.empty((0, 3), dtype=np.float64)
    selected = data.particles >= config.min_particles
    if not np.any(selected):
        return np.empty((0, 3), dtype=np.float64)

    positions = data.positions[selected].astype(np.float64) * config.coord_scale
    if pbc:
        positions %= config.box_size
    return positions


def _catalog_path(config: GlobalConfig, fn: int) -> str:
    from common_io import CATALOG_NAME

    return os.path.join(f"{config.dir_path}{fn}", CATALOG_NAME)


def _array_digest(values: np.ndarray) -> str:
    """Digest array values together with dtype and shape."""
    array = np.ascontiguousarray(values)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _file_digest(path: str, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _atomic_save_npy(path: str, values: np.ndarray) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".npy",
            prefix=".array_tmp_",
            dir=os.path.dirname(path),
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            np.save(temporary, values, allow_pickle=False)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _atomic_write_json(path: str, payload: dict) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            prefix=".metadata_tmp_",
            dir=os.path.dirname(path),
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            json.dump(payload, temporary, sort_keys=True, separators=(",", ":"))
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


DD_CACHE_VERSION = 2


def _dd_settings(config: GlobalConfig, pbc: bool, bin_edges: np.ndarray) -> dict:
    return {
        "version": DD_CACHE_VERSION,
        "data_dir": os.path.realpath(config.data_dir),
        "data_prefix": config.data_prefix,
        "box_size": float(config.box_size),
        "grid_size": int(config.grid_size),
        "coord_scale": float(config.coord_scale),
        "min_particles": int(config.min_particles),
        "pbc": bool(pbc),
        "bin_edges_digest": _array_digest(np.asarray(bin_edges, dtype="<f8")),
    }


def _catalog_fingerprint(config: GlobalConfig, fn: int) -> dict:
    path = _catalog_path(config, fn)
    stat = os.stat(path)
    return {
        "path": os.path.realpath(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "blake2b": _file_digest(path),
    }


def get_dd_cache_dir(
    config: GlobalConfig,
    pbc: bool,
    bin_edges: np.ndarray | None = None,
) -> str:
    """Return the output cache directory keyed by every DD-defining setting."""
    if bin_edges is None:
        bin_edges, _ = get_binning(config, pbc)
    settings = _dd_settings(config, pbc, bin_edges)
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    key = hashlib.blake2b(payload, digest_size=12).hexdigest()
    mode = "PBC" if pbc else "noPBC"
    cache_dir = os.path.join(config.output_dir("2pCF"), "DD_cache", f"{mode}_{key}")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _dd_cache_path(
    fn: int,
    config: GlobalConfig,
    pbc: bool,
    bin_edges: np.ndarray,
    cache_dir: str | None = None,
) -> str:
    directory = cache_dir or get_dd_cache_dir(config, pbc, bin_edges)
    return os.path.join(directory, f"DD_{config.data_prefix}{fn:04d}.npz")


def load_valid_dd_counts(
    fn: int,
    config: GlobalConfig,
    pbc: bool,
    bin_edges: np.ndarray,
    *,
    expected_n_data: int | None = None,
    cache_dir: str | None = None,
) -> np.ndarray | None:
    """Load DD only if source bytes, settings, metadata, and counts agree."""
    path = _dd_cache_path(fn, config, pbc, bin_edges, cache_dir)
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as cached:
            counts = np.asarray(cached["counts"])
            metadata = json.loads(str(cached["metadata"].item()))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None

    if metadata.get("settings") != _dd_settings(config, pbc, bin_edges):
        return None
    try:
        current_source = _catalog_fingerprint(config, fn)
    except OSError:
        return None
    if metadata.get("source") != current_source:
        return None

    n_data = metadata.get("n_data")
    if not isinstance(n_data, int) or n_data < 0:
        return None
    if expected_n_data is not None and n_data != int(expected_n_data):
        return None
    if (
        counts.shape != (len(bin_edges) - 1,)
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
        or sum(int(value) for value in counts) > n_data * (n_data - 1) // 2
        or metadata.get("counts_digest") != _array_digest(counts)
    ):
        return None
    return counts.astype(np.int64, copy=False)


def compute_dd_cache_entry(
    fn: int,
    config: GlobalConfig,
    pbc: bool,
    bin_edges: np.ndarray,
) -> str:
    """Compute and atomically store one source-validated DD histogram."""
    cache_dir = get_dd_cache_dir(config, pbc, bin_edges)
    path = _dd_cache_path(fn, config, pbc, bin_edges, cache_dir)
    if load_valid_dd_counts(
        fn, config, pbc, bin_edges, cache_dir=cache_dir
    ) is not None:
        return path

    source_before = _catalog_fingerprint(config, fn)
    positions = read_halo_positions(fn, config, pbc)
    boxsize = config.box_size if pbc else None
    counts = np.asarray(
        auto_pair_counts(positions, bin_edges, boxsize=boxsize), dtype=np.int64
    )
    source_after = _catalog_fingerprint(config, fn)
    if source_before != source_after:
        raise RuntimeError(
            f"catalog changed while DD was being computed: {_catalog_path(config, fn)}"
        )
    metadata = {
        "settings": _dd_settings(config, pbc, bin_edges),
        "source": source_after,
        "n_data": int(len(positions)),
        "counts_digest": _array_digest(counts),
    }

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".npz",
            prefix=".dd_tmp_",
            dir=cache_dir,
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            np.savez_compressed(
                temporary,
                counts=counts,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return path


def get_binning(config: GlobalConfig, pbc: bool):
    """
    Build logarithmic bins without exceeding the requested radial range.

    Under PBC, use at most L/2 so every radial shell is fully represented in
    the minimal-image cube.  Regular log-width bins are followed by one
    shorter terminal bin when the effective maximum is not step-aligned.
    """
    if not np.isfinite(config.tpcf_r_min) or config.tpcf_r_min <= 0:
        raise ValueError("tpcf_r_min must be finite and > 0")
    if not np.isfinite(config.tpcf_r_max) or config.tpcf_r_max <= config.tpcf_r_min:
        raise ValueError("tpcf_r_max must be finite and greater than tpcf_r_min")
    if not np.isfinite(config.tpcf_log_bin_step) or config.tpcf_log_bin_step <= 0:
        raise ValueError("tpcf_log_bin_step must be finite and > 0")
    if not np.isfinite(config.box_size) or config.box_size <= 0:
        raise ValueError("box_size must be finite and > 0")
    if pbc and config.tpcf_r_min >= config.box_size / 2.0:
        raise ValueError("under PBC, tpcf_r_min must be smaller than box_size / 2")

    effective_max = min(
        config.tpcf_r_max,
        config.box_size / 2.0 if pbc else config.tpcf_r_max,
    )
    log_min = np.log10(config.tpcf_r_min)
    span_in_bins = (
        np.log10(effective_max) - log_min
    ) / config.tpcf_log_bin_step
    full_bins = int(np.floor(span_in_bins + 1.0e-12))
    edges = np.logspace(
        log_min,
        log_min + full_bins * config.tpcf_log_bin_step,
        full_bins + 1,
    )
    if np.isclose(edges[-1], effective_max, rtol=1e-12, atol=1e-12):
        edges[-1] = effective_max
    else:
        edges = np.append(edges, effective_max)
        
    centers = 10 ** (0.5 * (np.log10(edges[:-1]) + np.log10(edges[1:])))
    return edges, centers

# ==========================================
# 워커 함수들
# ==========================================
_RANDOM_POS = None


def _nan_mean_scatter(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite-only column means and sample scatter, including empty bins."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    count = np.sum(finite, axis=0)
    total = np.sum(np.where(finite, values, 0.0), axis=0)
    mean = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=mean, where=count > 0)

    centered = np.where(finite, values - mean, 0.0)
    sum_sq = np.sum(centered * centered, axis=0)
    scatter = np.full(count.shape, np.nan, dtype=np.float64)
    multi = count > 1
    scatter[multi] = np.sqrt(sum_sq[multi] / (count[multi] - 1))
    return mean, scatter, count


def tpcf_output_suffix(
    config: GlobalConfig,
    pbc: bool,
    random_n: int,
    approx_dr: bool = False,
) -> str:
    """Encode every selection/binning choice that changes a 2pCF product."""
    mode = "PBC" if pbc else "noPBC"
    estimator_mode = "approxDR" if approx_dr else "exactDR"
    bin_edges, _ = get_binning(config, pbc)
    effective_r_min = float(bin_edges[0])
    effective_r_max = float(bin_edges[-1])
    return (
        f"{mode}_pN{config.min_particles}"
        f"_L{numeric_token(config.box_size)}_g{config.grid_size}"
        f"_rN{random_n}_seed{config.random_seed}_{estimator_mode}"
        f"_rmin{numeric_token(effective_r_min)}"
        f"_rmax{numeric_token(effective_r_max)}"
        f"_bin{numeric_token(config.tpcf_log_bin_step)}"
    )


def tpcf_selection_label(config: GlobalConfig) -> str:
    if config.min_particles <= 0:
        return "All catalog halos"
    return rf"$N_p \geq {config.min_particles}$"


def validate_tpcf_overlay_configs(
    configs: list[GlobalConfig], pbc: bool
) -> None:
    """Reject mixed configurations that one RR grid/output name cannot represent."""
    if not configs:
        return
    fields = (
        "box_size",
        "grid_size",
        "min_particles",
        "tpcf_r_min",
        "tpcf_r_max",
        "tpcf_log_bin_step",
        "random_seed",
    )
    base = configs[0]
    for index, config in enumerate(configs[1:], start=1):
        for field in fields:
            if getattr(config, field) != getattr(base, field):
                raise ValueError(
                    "2pCF overlay configs must share "
                    f"{field}; configs[0]={getattr(base, field)!r}, "
                    f"configs[{index}]={getattr(config, field)!r}, pbc={pbc}"
                )


def _init_worker(random_pos_path: str):
    global _RANDOM_POS
    _RANDOM_POS = np.load(random_pos_path)

def process_xi_single(fn: int, rr_norm: np.ndarray, config: GlobalConfig, pbc: bool, bin_edges: np.ndarray, approx_dr: bool = False, dd_cache_dir: Optional[str] = None):
    halo_pos = read_halo_positions(fn, config, pbc)
    N_D = len(halo_pos)
    if N_D < 2:
        return None

    boxsize = config.box_size if pbc else None

    dd_raw = None
    if dd_cache_dir is not None:
        dd_raw = load_valid_dd_counts(
            fn,
            config,
            pbc,
            bin_edges,
            expected_n_data=N_D,
            cache_dir=dd_cache_dir,
        )
    if dd_raw is None:
        dd_raw = auto_pair_counts(halo_pos, bin_edges, boxsize=boxsize)

    random_pos = _RANDOM_POS

    N_R = len(random_pos)

    n_dd = N_D * (N_D - 1) / 2.0
    dd_norm = dd_raw.astype(np.float64) / n_dd
    
    mask = rr_norm > 0
    xi_exact = np.full(len(bin_edges)-1, np.nan)
    xi_approx = np.full(len(bin_edges)-1, np.nan)
    
    if approx_dr:
        # User wants to see the overlay, so we compute both
        # WARNING: Using DR=RR makes this equivalent to the Peebles-Hauser estimator ((DD-RR)/RR),
        # which lacks the first-order variance cancellation of the Landy-Szalay estimator.
        # This will significantly amplify the error bars, especially on large scales.
        if fn == 0:
            print("\n[User Warning] 'approx-dr' mode activated (DR=RR).")
            print("This degenerates the Landy-Szalay estimator to a Peebles-Hauser type estimator.")
            print("Theoretical limit: Variance will NOT be suppressed, leading to artificially amplified SEM.\n")
            
        dr_raw = cross_pair_counts(halo_pos, random_pos, bin_edges, boxsize=boxsize)
        n_dr = N_D * N_R * 1.0
        dr_norm = dr_raw.astype(np.float64) / n_dr
        xi_exact[mask] = (dd_norm[mask] - 2 * dr_norm[mask] + rr_norm[mask]) / rr_norm[mask]
        xi_approx[mask] = (dd_norm[mask] - rr_norm[mask]) / rr_norm[mask]
        return xi_exact, xi_approx
    else:
        # Exact only
        dr_raw = cross_pair_counts(halo_pos, random_pos, bin_edges, boxsize=boxsize)
        n_dr = N_D * N_R * 1.0
        dr_norm = dr_raw.astype(np.float64) / n_dr
        xi_exact[mask] = (dd_norm[mask] - 2 * dr_norm[mask] + rr_norm[mask]) / rr_norm[mask]
        return xi_exact, None

def _chunked_rr_worker(task):
    i, j, points_i, points_j, bin_edges, boxsize = task
    if i == j:
        return auto_pair_counts(points_i, bin_edges, boxsize=boxsize)
    else:
        return cross_pair_counts(points_i, points_j, bin_edges, boxsize=boxsize)

def parallel_auto_pair_counts(
    points: np.ndarray,
    bin_edges: np.ndarray,
    num_workers: int,
    boxsize: Optional[float] = None,
    *,
    force_chunked: bool = False,
) -> Tuple[np.ndarray, bool]:
    if not force_chunked and (num_workers <= 1 or len(points) < 10000):
        return auto_pair_counts(points, bin_edges, boxsize=boxsize), False
        
    n_chunks = num_workers * 2  # To allow better load balancing
    chunks = np.array_split(points, n_chunks)
    
    tasks = []
    for i in range(n_chunks):
        for j in range(i, n_chunks):
            tasks.append((i, j, chunks[i], chunks[j], bin_edges, boxsize))
            
    with Pool(num_workers) as pool:
        results = list(pool.imap_unordered(_chunked_rr_worker, tasks, chunksize=1))
        
    missing_chunks = len(tasks) - len(results)
    has_missing = missing_chunks > 0
    if has_missing:
        print(f"[경고] RR 병렬 처리 중 {missing_chunks}개의 청크가 누락되었습니다!")
        
    return np.sum(results, axis=0), has_missing

# ==========================================
# 모드별 실행 로직
# ==========================================

def _compute_dd_cache_worker(task: tuple) -> str:
    fn, config, pbc, bin_edges = task
    return compute_dd_cache_entry(fn, config, pbc, bin_edges)


def generate_dd(config: GlobalConfig, pbc: bool) -> str:
    """Generate or validate per-realization DD entries for existing catalogs."""
    bin_edges, _ = get_binning(config, pbc)
    cache_dir = get_dd_cache_dir(config, pbc, bin_edges)
    tasks = [
        (fn, config, pbc, bin_edges)
        for fn in range(config.num_files)
        if os.path.isfile(_catalog_path(config, fn))
    ]
    print(
        f"\n--- Generating validated DD cache: {config.data_prefix} "
        f"({'PBC' if pbc else 'noPBC'}, files={len(tasks)}) ---"
    )
    if not tasks:
        print("[경고] DD 캐시를 생성할 수 있는 카탈로그가 없습니다.")
        return cache_dir
    worker_count = max(1, min(config.num_workers, len(tasks)))
    with Pool(worker_count) as pool:
        list(pool.imap_unordered(_compute_dd_cache_worker, tasks, chunksize=1))
    print(f"[완료] 설정 및 입력 파일 서명이 검증되는 DD 캐시: {cache_dir}")
    return cache_dir

def get_rr_paths(config: GlobalConfig, pbc: bool, random_n: int) -> Tuple[str, str, str]:
    """공용 랜덤 데이터 경로 반환"""
    # 공통으로 사용할 수 있도록 첫 번째 output_root에 저장
    base_dir = os.path.join(config.output_root, "shared_random")
    os.makedirs(base_dir, exist_ok=True)
    mode = "PBC" if pbc else "noPBC"
    bin_edges, _ = get_binning(config, pbc)
    effective_r_min = float(bin_edges[0])
    effective_r_max = float(bin_edges[-1])
    key = (
        f"{mode}_N{random_n}_L{numeric_token(config.box_size)}"
        f"_seed{config.random_seed}"
        f"_r{numeric_token(effective_r_min)}-{numeric_token(effective_r_max)}"
        f"_dlog{numeric_token(config.tpcf_log_bin_step)}"
    )
    pos_path = os.path.join(base_dir, f"random_points_{key}.npy")
    counts_path = os.path.join(base_dir, f"RR_counts_{key}.npy")
    edges_path = os.path.join(base_dir, f"bin_edges_{key}.npy")
    return pos_path, counts_path, edges_path


RR_CACHE_VERSION = 2


def get_rr_metadata_path(config: GlobalConfig, pbc: bool, random_n: int) -> str:
    _, _, edges_path = get_rr_paths(config, pbc, random_n)
    return f"{edges_path}.metadata.json"


def _rr_settings(
    config: GlobalConfig,
    pbc: bool,
    random_n: int,
    edges: np.ndarray,
) -> dict:
    return {
        "version": RR_CACHE_VERSION,
        "pbc": bool(pbc),
        "random_n": int(random_n),
        "box_size": float(config.box_size),
        "random_seed": int(config.random_seed),
        "bin_edges_digest": _array_digest(np.asarray(edges, dtype="<f8")),
    }


def _rr_cache_is_valid(
    config: GlobalConfig,
    pbc: bool,
    random_n: int,
    expected_edges: np.ndarray,
) -> bool:
    pos_path, counts_path, edges_path = get_rr_paths(config, pbc, random_n)
    metadata_path = get_rr_metadata_path(config, pbc, random_n)
    if not all(
        os.path.isfile(path)
        for path in (pos_path, counts_path, edges_path, metadata_path)
    ):
        return False
    try:
        with open(metadata_path, encoding="utf-8") as stream:
            metadata = json.load(stream)
        cached_edges = np.load(edges_path, allow_pickle=False)
        positions = np.load(pos_path, mmap_mode="r", allow_pickle=False)
        counts = np.load(counts_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False

    max_pairs = random_n * (random_n - 1) // 2
    arrays_valid = (
        positions.shape == (random_n, 3)
        and positions.dtype.kind == "f"
        and np.all(np.isfinite(positions))
        and np.all(positions >= 0.0)
        and np.all(positions < config.box_size)
        and counts.shape == (len(expected_edges) - 1,)
        and counts.dtype.kind in "iu"
        and np.all(counts >= 0)
        and sum(int(value) for value in counts) <= max_pairs
        and np.array_equal(cached_edges, expected_edges)
    )
    if not arrays_valid:
        return False
    return (
        metadata.get("settings")
        == _rr_settings(config, pbc, random_n, expected_edges)
        and metadata.get("positions_digest") == _array_digest(positions)
        and metadata.get("counts_digest") == _array_digest(counts)
        and metadata.get("edges_digest") == _array_digest(cached_edges)
    )


def generate_rr(config: GlobalConfig, pbc: bool, random_n: int) -> Tuple[str, str, bool]:
    if isinstance(random_n, bool) or not isinstance(random_n, (int, np.integer)) or random_n < 2:
        raise ValueError("random_n must be an integer >= 2")
    pos_path, counts_path, edges_path = get_rr_paths(config, pbc, random_n)
    metadata_path = get_rr_metadata_path(config, pbc, random_n)

    expected_edges, _ = get_binning(config, pbc)
    if _rr_cache_is_valid(config, pbc, random_n, expected_edges):
        print(f"[정보] 내용 서명까지 검증된 Random 카탈로그 재사용: {pos_path}")
        return pos_path, counts_path, False
    if any(os.path.exists(path) for path in (pos_path, counts_path, edges_path)):
        print("[경고] RR 캐시 메타데이터가 현재 설정과 달라 재계산합니다.")
        
    print("\n--- Generating Shared RR (Random-Random) ---")
    edges = expected_edges
    boxsize = config.box_size if pbc else None
    
    # A local generator preserves reproducibility without altering caller RNG state.
    rng = np.random.default_rng(config.random_seed)
    print(f"[정보] 랜덤 좌표 생성 (N={random_n:,}, Seed={config.random_seed})")
    random_pos = rng.uniform(0, config.box_size, (random_n, 3)).astype(np.float64)
    
    t0 = time.time()
    print(f"[정보] cKDTree RR 쌍 계산 중... (병렬 처리: {config.num_workers} 코어)")
    counts, has_missing = parallel_auto_pair_counts(random_pos, edges, config.num_workers, boxsize=boxsize)
    t_calc = time.time() - t0
    print(f"[완료] 쌍 계산 시간: {t_calc:.1f}s")
    
    counts = np.asarray(counts, dtype=np.int64)
    edges = np.asarray(edges, dtype=np.float64)
    _atomic_save_npy(pos_path, random_pos)
    _atomic_save_npy(counts_path, counts)
    _atomic_save_npy(edges_path, edges)
    metadata = {
        "settings": _rr_settings(config, pbc, random_n, edges),
        "positions_digest": _array_digest(random_pos),
        "counts_digest": _array_digest(counts),
        "edges_digest": _array_digest(edges),
    }
    # Metadata is the commit marker and is deliberately written last.
    _atomic_write_json(metadata_path, metadata)
    print("[완료] Random 데이터 저장 완료\n")
    return pos_path, counts_path, has_missing


def run_xi_mode(configs: list[GlobalConfig], pbc: bool, random_n: int, approx_dr: bool = False):
    """Landy-Szalay 2pCF 계산 - 다중 폴더 지원 및 오버레이 플롯"""
    print("\n--- Running XI (Landy-Szalay) Mode ---")
    
    if not configs:
        print("[오류] 설정된 config가 없습니다.")
        return

    validate_tpcf_overlay_configs(configs, pbc)
    base_config = configs[0]
    edges, centers = get_binning(base_config, pbc)
    
    # 공용 RR/DR 계산용 카탈로그 생성 혹은 로드
    pos_path, counts_path, has_missing = generate_rr(base_config, pbc, random_n)
    N_R = len(np.load(pos_path, mmap_mode='r'))
    rr_raw = np.load(counts_path)
    n_rr = N_R * (N_R - 1) / 2.0
    rr_norm = rr_raw.astype(np.float64) / n_rr
    
    xi_label = 'xi_landy_szalay'

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
    
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(configs)))
    
    for idx, config in enumerate(configs):
        dataset_label = os.path.basename(config.data_dir.rstrip('/'))
        out_dir = config.output_dir("2pCF")
        
        dd_cache_dir = get_dd_cache_dir(config, pbc, edges)
        cache_candidates = sum(
            os.path.isfile(
                _dd_cache_path(fn, config, pbc, edges, cache_dir=dd_cache_dir)
            )
            for fn in range(config.num_files)
        )
        print(
            f"\n[처리 중] 데이터셋: {dataset_label} "
            f"(DD cache candidates {cache_candidates}/{config.num_files}; "
            "각 항목은 워커에서 입력 서명까지 재검증)"
        )
            
        worker_func = partial(process_xi_single, rr_norm=rr_norm, config=config, pbc=pbc, bin_edges=edges, approx_dr=approx_dr, dd_cache_dir=dd_cache_dir)
        
        t0 = time.time()
        with Pool(config.num_workers, initializer=_init_worker, initargs=(pos_path,)) as pool:
            results = pool.map(worker_func, range(config.num_files))
            
        valid = [r for r in results if r is not None]
        n_files = len(valid)
        if n_files == 0:
            print(f"[경고] {dataset_label}: xi 계산에 사용할 유효 halo catalog가 없습니다. 건너뜁니다.")
            continue
        
        all_xi_exact = np.array([r[0] for r in valid])
        mean_xi_exact, std_xi_exact, n_xi_exact = _nan_mean_scatter(all_xi_exact)

        if approx_dr:
            all_xi_approx = np.array([r[1] for r in valid])
            mean_xi_approx, _, _ = _nan_mean_scatter(all_xi_approx)

        # CSV 저장
        xi_label_param = (
            f"{xi_label}_{tpcf_output_suffix(config, pbc, random_n)}"
        )
        csv_rows = np.column_stack([
            edges[:-1], edges[1:], centers, mean_xi_exact, std_xi_exact, rr_norm, n_xi_exact.astype(float),
        ])
        np.savetxt(
            os.path.join(out_dir, config.output_filename(xi_label_param, ext='csv')),
            csv_rows, delimiter=',', header='r_min_mpc_h,r_max_mpc_h,r_center_mpc_h,mean_xi_exact,realization_scatter,RR_normalized,n_realizations_bin', comments='',
        )
        
        finite_exact = np.isfinite(mean_xi_exact)
        positive_exact = finite_exact & (mean_xi_exact > 0)
        color = colors[idx]

        # Top Panel
        if np.any(finite_exact):
            if approx_dr:
                ax1.plot(centers[finite_exact], mean_xi_exact[finite_exact], 'o-', markersize=4, linewidth=1.8, color=color, label=f'{dataset_label} (Exact DR, N={n_files})')
                ax1.fill_between(centers[finite_exact], mean_xi_exact[finite_exact] - std_xi_exact[finite_exact], mean_xi_exact[finite_exact] + std_xi_exact[finite_exact], color=color, alpha=0.15)
                finite_approx = np.isfinite(mean_xi_approx)
                ax1.plot(centers[finite_approx], mean_xi_approx[finite_approx], 's--', markersize=4, linewidth=1.8, color=color, alpha=0.7, label=f'{dataset_label} (Approx DR=RR, N={n_files})')
            else:
                ax1.plot(centers[finite_exact], mean_xi_exact[finite_exact], 'o-', markersize=4, linewidth=1.8, color=color, label=f'{dataset_label} (N={n_files})')
                ax1.fill_between(centers[finite_exact], mean_xi_exact[finite_exact] - std_xi_exact[finite_exact], mean_xi_exact[finite_exact] + std_xi_exact[finite_exact], facecolor=color, edgecolor=color, alpha=0.15, linewidth=1.0)

        # Bottom Panel
        if np.any(positive_exact):
            if approx_dr:
                ax2.plot(centers[positive_exact], mean_xi_exact[positive_exact], 'o-', markersize=4, linewidth=1.8, color=color, label=f'{dataset_label} > 0 (Exact, N={n_files})')
                positive_approx = np.isfinite(mean_xi_approx) & (mean_xi_approx > 0)
                ax2.plot(centers[positive_approx], mean_xi_approx[positive_approx], 's--', markersize=4, linewidth=1.8, color=color, alpha=0.7, label=f'{dataset_label} > 0 (Approx, N={n_files})')
            else:
                ax2.plot(centers[positive_exact], mean_xi_exact[positive_exact], 'o-', markersize=4, linewidth=1.8, color=color, label=f'{dataset_label} > 0 (N={n_files})')
                
            ax2.fill_between(centers[positive_exact], mean_xi_exact[positive_exact] - std_xi_exact[positive_exact], mean_xi_exact[positive_exact] + std_xi_exact[positive_exact],
                             facecolor=color, edgecolor=color, alpha=0.15, linewidth=1.0)

        print(f"[{dataset_label} 완료] 소요 시간: {time.time()-t0:.1f}s")

    ax1.axhline(0.0, color='black', alpha=0.5)
    ax1.set_yscale('symlog', linthresh=1e-2)
    ax1.set_ylabel(r'$\xi(r)$', fontsize=13)
    ax1.grid(True, alpha=0.3, linestyle='--')
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc='upper right')
    
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Distance $r$ [Mpc/$h$]', fontsize=14)
    ax2.set_ylabel(r'$\xi(r) > 0$', fontsize=13)
    ax2.grid(True, alpha=0.3, linestyle='--')
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(loc='upper right')
    
    info_text_lines = [
        "Estimator: Landy-Szalay",
        f"Box Size: {base_config.box_size:.1f} Mpc/h",
        f"Selection: {tpcf_selection_label(base_config)}",
    ]
    if approx_dr:
        info_text_lines.append("Mode: DR \u2248 RR Overlay")
    else:
        info_text_lines.append(f"N_random: {random_n:,}")
    
    if has_missing:
        info_text_lines.append("[WARNING] Missing RR Chunks Detected!")
        
    info_text = '\n'.join(info_text_lines)
    
    ax1.text(0.05, 0.05, info_text, transform=ax1.transAxes, fontsize=11,
                   verticalalignment='bottom',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.9))
             
    fig.subplots_adjust(hspace=0.05)
    fig.suptitle('Ensemble 2-Point Correlation Function', fontsize=16)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # 통합 플롯 저장 경로 설정
    out_dir_all = os.path.join(base_config.output_root, "All_Datasets", "2pCF")
    os.makedirs(out_dir_all, exist_ok=True)
    out_name = (
        f"overlay_{xi_label}_"
        f"{tpcf_output_suffix(base_config, pbc, random_n, approx_dr)}.png"
    )
    plt.savefig(os.path.join(out_dir_all, out_name), dpi=base_config.plot_dpi)
    plt.close()
    
    print(f"\n[완료] 오버레이 플롯 저장: {out_dir_all}/{out_name}")


def main():
    parser = setup_common_argparse("Unified 2-Point Correlation Function Pipeline")
    parser.add_argument("--mode", type=str, choices=['rr', 'xi', 'dd'], default='xi',
                        help="Calculation mode (rr: creates shared random, dd: pre-compute data-data pairs, xi: cross pairs and plots).")
    parser.add_argument("--pbc", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable/Disable Periodic Boundary Conditions.")
    parser.add_argument("--random-n", type=int, default=500000,
                        help="Number of random points for RR mode.")
    parser.add_argument("--approx-dr", action=argparse.BooleanOptionalAction, default=False,
                        help="Approximate DR as RR under PBC to visualize overlay.")
    args = parser.parse_args()
    
    configs = get_configs_from_args(args)

    if args.dry_run:
        from integrity_validation import run_integrity_validation
        raise SystemExit(0 if run_integrity_validation(configs) else 1)
    
    if args.mode == 'rr':
        if configs:
            generate_rr(configs[0], args.pbc, args.random_n)
    elif args.mode == 'dd':
        for config in configs:
            generate_dd(config, args.pbc)
    elif args.mode == 'xi':
        run_xi_mode(configs, args.pbc, args.random_n, approx_dr=args.approx_dr)
    else:
        print(f"Mode {args.mode} is implemented as part of 'xi'. Please use 'xi', 'dd', or 'rr'.")

if __name__ == "__main__":
    main()
