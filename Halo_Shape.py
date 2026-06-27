from __future__ import annotations
import os
import time
import argparse
from multiprocessing import Pool

from pipeline_config import (
    setup_common_argparse,
    get_configs_from_args,
    GlobalConfig,
    numeric_token,
)

import numpy as np
from scipy.stats import binned_statistic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Direct binary diagnostics show xx is the particle-SUMMED Eulerian second
# moment while qq is the particle-AVERAGED Lagrangian second moment (both in
# box-normalized coordinates), i.e. they differ by a per-halo factor of Np.
# The axis ratios and triaxiality used here are invariant under any positive
# per-halo scalar, so xx and qq shapes are directly comparable. No absolute
# size is inferred in this module.
def _symmetrise(flat):
    t = flat.astype(np.float64, copy=False).reshape((-1, 3, 3))
    return 0.5 * (t + np.swapaxes(t, 1, 2))

def _axis_ratios(tensor):
    # eigvalsh: eigenvectors are never used downstream, so skip computing them.
    w = np.linalg.eigvalsh(tensor)
    finite = np.all(np.isfinite(w), axis=1)
    pos    = finite & np.all(w > 0.0, axis=1)
    minor2, inter2, major2 = w[:, 0], w[:, 1], w[:, 2]

    s = np.full(w.shape[0], np.nan)
    q = np.full(w.shape[0], np.nan)
    T = np.full(w.shape[0], np.nan)

    denom = major2 - minor2
    ok = pos & (major2 > 0) & (denom > 0)
    s[ok] = np.sqrt(minor2[ok] / major2[ok])
    q[ok] = np.sqrt(inter2[ok] / major2[ok])
    T[ok] = (major2[ok] - inter2[ok]) / denom[ok]

    valid = (ok & np.isfinite(s) & np.isfinite(q) & np.isfinite(T)
             & (s > 0) & (s <= q + 1e-6) & (q <= 1 + 1e-6)
             & (T >= -1e-6) & (T <= 1 + 1e-6))
    s[valid] = np.clip(s[valid], 0.0, 1.0)
    q[valid] = np.clip(q[valid], 0.0, 1.0)
    T[valid] = np.clip(T[valid], 0.0, 1.0)
    return s, q, T, valid


def get_mass_bins(config):
    num_bins = round(
        (config.shape_logm_max - config.shape_logm_min)
        / config.shape_logm_bin_step
    )
    return np.linspace(config.shape_logm_min, config.shape_logm_max, num_bins + 1)


def shape_selection_label(config: GlobalConfig) -> str:
    if config.shape_min_particles <= 0:
        return "All catalog halos"
    return rf"$N_p \geq {config.shape_min_particles}$"


def shape_output_suffix(config: GlobalConfig) -> str:
    return (
        f"_pN{config.shape_min_particles}"
        f"_pm{numeric_token(config.particle_mass)}"
        f"_step{numeric_token(config.shape_logm_bin_step, min_decimals=2)}"
        f"_min{numeric_token(config.shape_logm_min, min_decimals=1)}"
        f"_max{numeric_token(config.shape_logm_max, min_decimals=1)}"
    )


def tensor_display_label(tensor_type: str) -> str:
    labels = {
        "xx": "Eulerian (xx)",
        "qq": "Lagrangian (qq)",
    }
    return labels[tensor_type]


def shape_support_label(valid_count: int, total_count: int) -> str | None:
    if valid_count >= total_count:
        return None
    return f"n={valid_count}/{total_count}"


def validate_shape_overlay_configs(configs: list[GlobalConfig]) -> None:
    if not configs:
        return
    fields = (
        "shape_min_particles",
        "shape_logm_min",
        "shape_logm_max",
        "shape_logm_bin_step",
    )
    base = configs[0]
    for index, config in enumerate(configs[1:], start=1):
        for field in fields:
            if getattr(config, field) != getattr(base, field):
                raise ValueError(
                    "Halo-shape overlay configs must share "
                    f"{field}; configs[0]={getattr(base, field)!r}, "
                    f"configs[{index}]={getattr(config, field)!r}"
                )


def extract_percentiles(hist2d, y_edges, percentiles=[16, 50, 84]):
    n_xbins = hist2d.shape[0]
    out = np.full((len(percentiles), n_xbins), np.nan)
    mean_val = np.full(n_xbins, np.nan)
    
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    for i in range(n_xbins):
        counts = hist2d[i]
        tot = counts.sum()
        if tot == 0:
            continue
        mean_val[i] = np.sum(counts * y_centers) / tot
        
        cum = np.cumsum(counts)
        for j, p in enumerate(percentiles):
            target = p / 100.0 * tot
            idx = np.searchsorted(cum, target)
            if idx == 0:
                val = y_edges[0] + (target / counts[0]) * (y_edges[1] - y_edges[0])
            elif idx < len(counts):
                prev = cum[idx-1]
                val = y_edges[idx] + ((target - prev) / counts[idx]) * (y_edges[idx+1] - y_edges[idx])
            else:
                val = y_edges[-1]
            out[j, i] = val
    return out, mean_val


def worker_task(data: np.ndarray, fn: int, config: GlobalConfig, tensor_type: str):
    if data is None or len(data) == 0:
        return None

    particles = data.particles.astype(np.float64)
    mask = particles >= config.shape_min_particles
    if mask.sum() == 0:
        return None

    sel = data[mask]
    mass = sel.particles.astype(np.float64) * config.particle_mass
    log_mass = np.log10(mass)
    
    mass_edges = get_mass_bins(config)
    shape_edges = np.linspace(0, 1, 101)

    if tensor_type in ['xx', 'qq']:
        if tensor_type == 'xx':
            flat = sel.xx_flat.astype(np.float64)
        else:
            flat = sel.qq_flat.astype(np.float64)
        tensor = _symmetrise(flat)
        s, q, T, valid = _axis_ratios(tensor)
        if valid.sum() == 0:
            return None
            
        lm = log_mass[valid]
        sv, qv, Tv = s[valid], q[valid], T[valid]
        
        counts, _ = np.histogram(lm, bins=mass_edges)
        hist_s, _, _ = np.histogram2d(lm, sv, bins=[mass_edges, shape_edges])
        hist_q, _, _ = np.histogram2d(lm, qv, bins=[mass_edges, shape_edges])
        hist_T, _, _ = np.histogram2d(lm, Tv, bins=[mass_edges, shape_edges])
        
        mean_s, _, _ = binned_statistic(lm, sv, statistic='mean', bins=mass_edges)
        mean_q, _, _ = binned_statistic(lm, qv, statistic='mean', bins=mass_edges)
        mean_T, _, _ = binned_statistic(lm, Tv, statistic='mean', bins=mass_edges)
        mean_lm, _, _ = binned_statistic(lm, lm, statistic='mean', bins=mass_edges)
        
        return {
            'fn': fn, 'counts': counts,
            'hist_s': hist_s, 'hist_q': hist_q, 'hist_T': hist_T,
            'mean_s': mean_s, 'mean_q': mean_q, 'mean_T': mean_T,
            'mean_lm': mean_lm
        }
    
    elif tensor_type == 'both':
        xx = _symmetrise(sel.xx_flat)
        qq = _symmetrise(sel.qq_flat)
        sx, qx, Tx, vx = _axis_ratios(xx)
        sq, qq_, Tq, vq = _axis_ratios(qq)

        # This plot compares marginal shape distributions, not per-halo
        # xx-minus-qq differences. Each tensor therefore uses its own valid
        # sample instead of being filtered by the other tensor's validity.
        if vx.sum() == 0 and vq.sum() == 0:
            return None

        def tensor_summary(valid, s_vals, q_vals, t_vals):
            if valid.sum() == 0:
                n_mass = len(mass_edges) - 1
                n_shape = len(shape_edges) - 1
                return (
                    np.zeros(n_mass, dtype=int),
                    np.zeros((n_mass, n_shape), dtype=np.float64),
                    np.zeros((n_mass, n_shape), dtype=np.float64),
                    np.zeros((n_mass, n_shape), dtype=np.float64),
                    np.full(n_mass, np.nan, dtype=np.float64),
                    np.full(n_mass, np.nan, dtype=np.float64),
                    np.full(n_mass, np.nan, dtype=np.float64),
                    np.full(n_mass, np.nan, dtype=np.float64),
                )
            lm = log_mass[valid]
            s_vals = s_vals[valid]
            q_vals = q_vals[valid]
            t_vals = t_vals[valid]
            counts, _ = np.histogram(lm, bins=mass_edges)
            hist_s, _, _ = np.histogram2d(lm, s_vals, bins=[mass_edges, shape_edges])
            hist_q, _, _ = np.histogram2d(lm, q_vals, bins=[mass_edges, shape_edges])
            hist_T, _, _ = np.histogram2d(lm, t_vals, bins=[mass_edges, shape_edges])
            mean_s, _, _ = binned_statistic(lm, s_vals, statistic='mean', bins=mass_edges)
            mean_q, _, _ = binned_statistic(lm, q_vals, statistic='mean', bins=mass_edges)
            mean_T, _, _ = binned_statistic(lm, t_vals, statistic='mean', bins=mass_edges)
            mean_lm, _, _ = binned_statistic(lm, lm, statistic='mean', bins=mass_edges)
            return counts, hist_s, hist_q, hist_T, mean_s, mean_q, mean_T, mean_lm

        (
            counts_xx,
            hist_xx_s,
            hist_xx_q,
            hist_xx_T,
            mean_xx_s,
            mean_xx_q,
            mean_xx_T,
            mean_xx_lm,
        ) = tensor_summary(vx, sx, qx, Tx)
        (
            counts_qq,
            hist_qq_s,
            hist_qq_q,
            hist_qq_T,
            mean_qq_s,
            mean_qq_q,
            mean_qq_T,
            mean_qq_lm,
        ) = tensor_summary(vq, sq, qq_, Tq)
        
        return {
            'counts': np.maximum(counts_xx, counts_qq),
            'counts_xx': counts_xx,
            'counts_qq': counts_qq,
            'hist_xx_s': hist_xx_s, 'hist_xx_q': hist_xx_q, 'hist_xx_T': hist_xx_T,
            'hist_qq_s': hist_qq_s, 'hist_qq_q': hist_qq_q, 'hist_qq_T': hist_qq_T,
            'mean_xx_s': mean_xx_s, 'mean_xx_q': mean_xx_q, 'mean_xx_T': mean_xx_T,
            'mean_qq_s': mean_qq_s, 'mean_qq_q': mean_qq_q, 'mean_qq_T': mean_qq_T,
            'mean_xx_lm': mean_xx_lm, 'mean_qq_lm': mean_qq_lm,
        }


def process_single_file_helper(args_tuple):
    fi, config, tensor_type = args_tuple
    from common_io import read_catalog_data
    data = read_catalog_data(fi, config)
    return worker_task(data, fi, config, tensor_type)

def plot_shape_ensemble_overlay(datasets: list, base_config: GlobalConfig, tensor_type: str, draw_median: bool):
    validate_shape_overlay_configs([item[2] for item in datasets])
    out_dir_all = os.path.join(base_config.output_root, "All_Datasets", f"HaloShape_{tensor_type}")
    os.makedirs(out_dir_all, exist_ok=True)
    
    mass_edges = get_mass_bins(base_config)
    cx = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    shape_edges = np.linspace(0, 1, 101)
    
    metric_specs = [
        ("s", "Sphericity", r"$s = c/a$"),
        ("q", "Intermediacy", r"$q = b/a$"),
        ("T", "Triaxiality", r"$T$"),
    ]
    figures_axes = [plt.subplots(figsize=(8, 6)) for _ in metric_specs]
    figures = [item[0] for item in figures_axes]
    axes = [item[1] for item in figures_axes]
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(datasets))))
    
    param_suffix = shape_output_suffix(base_config)

    def _plot_with_ignored_labels(
        ax, x, mean_vals, all_means, color, label, marker, ls,
        annotate_support=False,
    ):
        ax.plot(x, mean_vals, marker+ls, color=color, lw=1.5, ms=5, label=label)
        
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            std_vals = np.nanstd(all_means, axis=0, ddof=1)
            
        if ls == "-":
            ax.fill_between(x, mean_vals - std_vals, mean_vals + std_vals, color=color, alpha=0.15, edgecolor='none', zorder=1)
        else:
            ax.fill_between(x, mean_vals - std_vals, mean_vals + std_vals, facecolor='none', edgecolor=color, hatch='////', alpha=0.3, zorder=2)
        
        n_files = all_means.shape[0]
        valid_counts = np.sum(~np.isnan(all_means), axis=0)

        if annotate_support:
            for i in range(len(x)):
                support_label = shape_support_label(valid_counts[i], n_files)
                if np.isfinite(mean_vals[i]) and support_label is not None:
                    ax.text(
                        x[i], mean_vals[i], support_label,
                        fontsize=6, color=color, alpha=0.8,
                        ha='left', va='bottom',
                    )

    for idx, (dataset_label, results, config) in enumerate(datasets):
        dataset_label = f"{dataset_label} (N={len(results)})"
        color = colors[idx % 10]
        
        if tensor_type == 'both':
            all_xx_s = np.array([r['mean_xx_s'] for r in results])
            all_xx_q = np.array([r['mean_xx_q'] for r in results])
            all_xx_T = np.array([r['mean_xx_T'] for r in results])
            all_qq_s = np.array([r['mean_qq_s'] for r in results])
            all_qq_q = np.array([r['mean_qq_q'] for r in results])
            all_qq_T = np.array([r['mean_qq_T'] for r in results])

            all_xx_lm = np.array([r['mean_xx_lm'] for r in results])
            all_qq_lm = np.array([r['mean_qq_lm'] for r in results])

            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                xx_s_mean = np.nanmean(all_xx_s, axis=0)
                xx_q_mean = np.nanmean(all_xx_q, axis=0)
                xx_T_mean = np.nanmean(all_xx_T, axis=0)
                qq_s_mean = np.nanmean(all_qq_s, axis=0)
                qq_q_mean = np.nanmean(all_qq_q, axis=0)
                qq_T_mean = np.nanmean(all_qq_T, axis=0)
                
                xx_lm_mean = np.nanmean(all_xx_lm, axis=0)
                qq_lm_mean = np.nanmean(all_qq_lm, axis=0)
                xx_lm_mean = np.where(np.isnan(xx_lm_mean), cx, xx_lm_mean)
                qq_lm_mean = np.where(np.isnan(qq_lm_mean), cx, qq_lm_mean)

            # Sphericity
            _plot_with_ignored_labels(axes[0], xx_lm_mean, xx_s_mean, all_xx_s, color, f"{dataset_label} {tensor_display_label('xx')} Mean", "x", "-", annotate_support=True)
            _plot_with_ignored_labels(axes[0], qq_lm_mean, qq_s_mean, all_qq_s, color, f"{dataset_label} {tensor_display_label('qq')} Mean", "+", "--")

            # Intermediacy
            _plot_with_ignored_labels(axes[1], xx_lm_mean, xx_q_mean, all_xx_q, color, f"{dataset_label} {tensor_display_label('xx')} Mean", "x", "-", annotate_support=True)
            _plot_with_ignored_labels(axes[1], qq_lm_mean, qq_q_mean, all_qq_q, color, f"{dataset_label} {tensor_display_label('qq')} Mean", "+", "--")

            # Triaxiality
            _plot_with_ignored_labels(axes[2], xx_lm_mean, xx_T_mean, all_xx_T, color, f"{dataset_label} {tensor_display_label('xx')} Mean", "x", "-", annotate_support=True)
            _plot_with_ignored_labels(axes[2], qq_lm_mean, qq_T_mean, all_qq_T, color, f"{dataset_label} {tensor_display_label('qq')} Mean", "+", "--")

            if draw_median:
                hist_xx_s = sum(r['hist_xx_s'] for r in results)
                hist_qq_s = sum(r['hist_qq_s'] for r in results)
                hist_xx_q = sum(r['hist_xx_q'] for r in results)
                hist_qq_q = sum(r['hist_qq_q'] for r in results)
                hist_xx_T = sum(r['hist_xx_T'] for r in results)
                hist_qq_T = sum(r['hist_qq_T'] for r in results)
                
                xx_s_p, _ = extract_percentiles(hist_xx_s, shape_edges)
                qq_s_p, _ = extract_percentiles(hist_qq_s, shape_edges)
                xx_q_p, _ = extract_percentiles(hist_xx_q, shape_edges)
                qq_q_p, _ = extract_percentiles(hist_qq_q, shape_edges)
                xx_T_p, _ = extract_percentiles(hist_xx_T, shape_edges)
                qq_T_p, _ = extract_percentiles(hist_qq_T, shape_edges)
                
                axes[0].plot(xx_lm_mean, xx_s_p[1], "o-", color=color, alpha=0.5, lw=1.8, ms=4, label=f"{dataset_label} {tensor_display_label('xx')} Median")
                axes[0].plot(qq_lm_mean, qq_s_p[1], "s--", color=color, alpha=0.5, lw=1.8, ms=4, label=f"{dataset_label} {tensor_display_label('qq')} Median")
                axes[1].plot(xx_lm_mean, xx_q_p[1], "o-", color=color, alpha=0.5, lw=1.8, ms=4)
                axes[1].plot(qq_lm_mean, qq_q_p[1], "s--", color=color, alpha=0.5, lw=1.8, ms=4)
                axes[2].plot(xx_lm_mean, xx_T_p[1], "o-", color=color, alpha=0.5, lw=1.8, ms=4)
                axes[2].plot(qq_lm_mean, qq_T_p[1], "s--", color=color, alpha=0.5, lw=1.8, ms=4)

        else:
            all_s = np.array([r['mean_s'] for r in results])
            all_q = np.array([r['mean_q'] for r in results])
            all_T = np.array([r['mean_T'] for r in results])
            all_lm = np.array([r['mean_lm'] for r in results])
            
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                s_mean = np.nanmean(all_s, axis=0)
                q_mean = np.nanmean(all_q, axis=0)
                T_mean = np.nanmean(all_T, axis=0)
                lm_mean = np.nanmean(all_lm, axis=0)
                lm_mean = np.where(np.isnan(lm_mean), cx, lm_mean)

            tensor_label = tensor_display_label(tensor_type)
            _plot_with_ignored_labels(axes[0], lm_mean, s_mean, all_s, color, f"{dataset_label} {tensor_label} Mean", "x", "-", annotate_support=True)
            _plot_with_ignored_labels(axes[1], lm_mean, q_mean, all_q, color, f"{dataset_label} {tensor_label} Mean", "x", "-", annotate_support=True)
            _plot_with_ignored_labels(axes[2], lm_mean, T_mean, all_T, color, f"{dataset_label} {tensor_label} Mean", "x", "-", annotate_support=True)

            if draw_median:
                hist_s = sum(r['hist_s'] for r in results)
                hist_q = sum(r['hist_q'] for r in results)
                hist_T = sum(r['hist_T'] for r in results)
                
                s_p, _ = extract_percentiles(hist_s, shape_edges)
                q_p, _ = extract_percentiles(hist_q, shape_edges)
                T_p, _ = extract_percentiles(hist_T, shape_edges)
                
                axes[0].plot(lm_mean, s_p[1], "o-", color=color, alpha=0.5, lw=1.8, ms=4, label=f"{dataset_label} {tensor_label} Median")
                axes[1].plot(lm_mean, q_p[1], "o-", color=color, alpha=0.5, lw=1.8, ms=4)
                axes[2].plot(lm_mean, T_p[1], "o-", color=color, alpha=0.5, lw=1.8, ms=4)

    MASS_AXIS_LABEL = r"$\log_{10}\left(M_{\rm FoF}/h^{-1}M_\odot\right)$"
    for i, ax in enumerate(axes):
        ax.set_xlabel(MASS_AXIS_LABEL)
        ax.set_ylabel(metric_specs[i][2])
        ax.set_title(
            f"{metric_specs[i][1]} Overlay\n"
            f"({shape_selection_label(base_config)})"
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc='best')
        ax.set_xlim(base_config.shape_logm_min, base_config.shape_logm_max)

    output_names = []
    for fig, (suffix, _, _) in zip(figures, metric_specs):
        fig.tight_layout()
        out_name = f"overlay_shape_{tensor_type}{param_suffix}_{suffix}.png"
        fig.savefig(os.path.join(out_dir_all, out_name), dpi=base_config.plot_dpi, transparent=True)
        plt.close(fig)
        output_names.append(out_name)
    print(f"\n[완료] Shape 오버레이 플롯 저장: {', '.join(output_names)}")


def main():
    parser = setup_common_argparse("Halo Shape Analysis Overlay")
    parser.add_argument("--tensor", type=str, choices=['xx', 'qq', 'both'], default='both', help="Tensor to analyze (xx, qq, or both)")
    parser.add_argument("--draw-median", action=argparse.BooleanOptionalAction, default=False, help="Draw median lines in addition to mean lines.")
    args = parser.parse_args()
    configs = get_configs_from_args(args)

    if args.dry_run:
        from integrity_validation import run_integrity_validation
        raise SystemExit(0 if run_integrity_validation(configs) else 1)
    
    if not configs:
        print("[오류] 설정된 config가 없습니다.")
        return

    print(f"[정보] Halo Shape Analysis 시작 (모드: {args.tensor}, Median 표시: {args.draw_median})")
    t0 = time.time()
    
    datasets = []
    
    for config in configs:
        dataset_label = os.path.basename(config.data_dir.rstrip('/'))
        print(f"\n[처리 중] 데이터셋: {dataset_label}")
        
        tasks = [(fi, config, args.tensor) for fi in range(config.num_files)]
        with Pool(config.num_workers) as pool:
            results = pool.map(process_single_file_helper, tasks)
            
        valid_results = [r for r in results if r is not None]
        if not valid_results:
            print(f"[경고] {dataset_label}: 처리 가능한 입력 파일이 없어 건너뜁니다.")
            continue
            
        datasets.append((dataset_label, valid_results, config))
        print(f"  [{dataset_label} 완료] {len(valid_results)}개 파일 처리됨")

    if not datasets:
        print("[오류] 오버레이할 유효한 데이터셋이 없습니다.")
        return

    plot_shape_ensemble_overlay(datasets, configs[0], args.tensor, args.draw_median)
    
    total_seconds = time.time() - t0
    print(f"\n[완료] Halo Shape Analysis 종료 (총 소요 시간: {total_seconds:.1f}s)")

if __name__ == "__main__":
    main()
