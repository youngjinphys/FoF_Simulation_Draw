"""
HMF_Plot.py  –  Halo Mass Function (Individual + Ensemble)

500개 독립 시뮬레이션 파일 각각에 대해:
  1) dn/dlog10M 히스토그램 계산
  2) 복수 폴더 입력(--data-dir)에 대해 각각 계산 후 오버레이 플롯 생성
  3) --draw-reference 옵션으로 이론 곡선(Tinker/Watson) 및 잔차 플롯 토글
"""

import os
import time
import argparse
from multiprocessing import Pool
from typing import Optional, Tuple
from functools import partial

# Import the central config before NumPy/Matplotlib so it can establish thread
# limits and a writable Matplotlib cache for standalone and worker processes.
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

def hmf_particle_guide(
    config: GlobalConfig, particle_count: int = 100,
) -> tuple[float, str]:
    mass = particle_count * config.particle_mass
    label = rf"$N_p={particle_count}$ guide" + "\n(not convergence)"
    return mass, label


def get_mass_bin_edges(config: GlobalConfig) -> np.ndarray:
    """Return fixed-width log-mass bins including both configured bounds."""
    num_bins = round(
        (config.hmf_logm_max - config.hmf_logm_min) / config.hmf_log_bin_step
    )
    log_edges = np.linspace(config.hmf_logm_min, config.hmf_logm_max, num_bins + 1)
    return 10.0 ** log_edges


def hmf_output_suffix(config: GlobalConfig) -> str:
    return (
        f"_L{numeric_token(config.box_size)}"
        f"_pm{numeric_token(config.particle_mass)}"
        f"_step{numeric_token(config.hmf_log_bin_step, min_decimals=2)}"
        f"_min{numeric_token(config.hmf_logm_min, min_decimals=1)}"
        f"_max{numeric_token(config.hmf_logm_max, min_decimals=1)}"
    )


def ensemble_mean_scatter(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the ensemble mean and sample scatter (undefined for one row)."""
    values = np.asarray(values, dtype=np.float64)
    mean = np.mean(values, axis=0)
    scatter = np.full(mean.shape, np.nan, dtype=np.float64)
    if len(values) > 1:
        scatter = np.std(values, axis=0, ddof=1)
    return mean, scatter


def populated_mass_limits(
    ensemble_means: list[np.ndarray],
    bin_centers: np.ndarray,
    default_limits: tuple[float, float],
) -> tuple[float, float]:
    """Find plot limits from populated bins across every overlaid dataset."""
    populated = np.zeros(len(bin_centers), dtype=bool)
    for mean in ensemble_means:
        mean = np.asarray(mean)
        if mean.shape != bin_centers.shape:
            raise ValueError("HMF ensemble rows do not share the configured bins")
        populated |= np.isfinite(mean) & (mean > 0)
    if not np.any(populated):
        return default_limits
    masses = bin_centers[populated]
    return masses[0] / 1.5, masses[-1] * 1.5


def validate_hmf_overlay_configs(configs: list[GlobalConfig]) -> None:
    if not configs:
        return
    fields = ("hmf_log_bin_step", "hmf_logm_min", "hmf_logm_max")
    base = configs[0]
    for index, config in enumerate(configs[1:], start=1):
        for field in fields:
            if getattr(config, field) != getattr(base, field):
                raise ValueError(
                    "HMF overlay configs must share "
                    f"{field}; configs[0]={getattr(base, field)!r}, "
                    f"configs[{index}]={getattr(config, field)!r}"
                )


def worker_task(data: np.ndarray, fn: int, config: GlobalConfig) -> Optional[Tuple[int, np.ndarray, int]]:
    if data is None or len(data) == 0:
        return None

    log_bin_step = config.hmf_log_bin_step
    bin_edges = get_mass_bin_edges(config)

    mass = data.particles.astype(np.float64) * config.particle_mass
    counts, _ = np.histogram(mass, bins=bin_edges)
    dndlogM = counts / (config.box_size**3 * log_bin_step)

    return (fn, dndlogM, len(mass))


def process_single_file(fi: int, config: GlobalConfig):
    from common_io import read_catalog_data
    data = read_catalog_data(fi, config)
    return worker_task(data, fi, config)


def plot_ensemble_multi(datasets: list, base_config: GlobalConfig, draw_reference: bool):
    """
    여러 데이터셋의 HMF 앙상블 평균 + 1σ 오버레이 플롯 생성
    datasets: [(dataset_label, all_dndlogM, n_files, total_halos, config), ...]
    """
    validate_hmf_overlay_configs([item[4] for item in datasets])
    log_bin_step = base_config.hmf_log_bin_step
    bin_edges = get_mass_bin_edges(base_config)
    bin_centers = 10 ** (0.5 * (np.log10(bin_edges[:-1]) + np.log10(bin_edges[1:])))
    
    out_dir_all = os.path.join(base_config.output_root, "All_Datasets", "HMF")
    os.makedirs(out_dir_all, exist_ok=True)
    
    if draw_reference:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
        fig.subplots_adjust(hspace=0.05)
    else:
        fig, ax1 = plt.subplots(figsize=(10, 7))
        ax2 = None

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(datasets)))
    
    dndlog10M_watson = None
    reference_consistency_note = None
    if draw_reference:
        try:
            from colossus.cosmology import cosmology
            from colossus.lss import mass_function
            cosmo_name = base_config.cosmology_name.lower()
            if cosmo_name == "planck":
                cosmo_name = "planck15"
            selected_cosmology = cosmology.setCosmology(cosmo_name)
            implied_omega_m = base_config.particle_implied_omega_m
            omega_m_mismatch = (
                selected_cosmology.Om0 / implied_omega_m - 1.0
            )
            if abs(omega_m_mismatch) > 0.05:
                reference_consistency_note = (
                    f'Reference warning: particle mass implies '
                    f'$\\Omega_m={implied_omega_m:.3f}$; '
                    f'{cosmo_name} has $\\Omega_m={selected_cosmology.Om0:.3f}$'
                )
                print(
                    "[경고] HMF reference cosmology mismatch: "
                    f"particle mass and {base_config.grid_size}^3 particles in "
                    f"{base_config.box_size:g} Mpc/h imply "
                    f"Omega_m={implied_omega_m:.6f}, while {cosmo_name} uses "
                    f"Omega_m={selected_cosmology.Om0:.6f} "
                    f"({omega_m_mismatch:+.1%}). The reference is diagnostic only."
                )
            
            # Tinker 2008
            mfunc_tinker = mass_function.massFunction(bin_centers, z=base_config.redshift, mdef='200m', model='tinker08', q_out='dndlnM')
            dndlog10M_tinker = mfunc_tinker * np.log(10.0)
            ax1.plot(bin_centers, dndlog10M_tinker, '--', color='darkred', linewidth=2, label=f'Tinker 2008 SO 200m ({cosmo_name}) — ref only (FoF mass unconverted)')
            
            # Watson 2013
            mfunc_watson = mass_function.massFunction(bin_centers, z=base_config.redshift, mdef='fof', model='watson13', q_out='dndlnM')
            dndlog10M_watson = mfunc_watson * np.log(10.0)
            ax1.plot(bin_centers, dndlog10M_watson, ':', color='darkorange', linewidth=2, label=f'Watson 2013 FoF ({cosmo_name})')
        except ImportError:
            print("[경고] colossus 패키지가 없어서 이론 곡선을 그리지 못했습니다.")
            draw_reference = False
            plt.close(fig)
            fig, ax1 = plt.subplots(figsize=(10, 7))
            ax2 = None

    default_limits = (
        10**base_config.hmf_logm_min,
        10**base_config.hmf_logm_max,
    )
    ensemble_stats = [ensemble_mean_scatter(item[1]) for item in datasets]
    xlim_min, xlim_max = populated_mass_limits(
        [stats[0] for stats in ensemble_stats], bin_centers, default_limits
    )

    for idx, (dataset_label, all_dndlogM, n_files, total_halos, config) in enumerate(datasets):
        mean_dndlogM, std_dndlogM = ensemble_stats[idx]
        
        # Save CSV per dataset
        out_dir = config.output_dir("HMF")
        param_suffix = hmf_output_suffix(config)
        rows = np.column_stack([bin_edges[:-1], bin_edges[1:], bin_centers, mean_dndlogM, std_dndlogM, np.full(len(bin_centers), n_files, dtype=float)])
        np.savetxt(
            os.path.join(out_dir, config.output_filename(f'mass_function_ensemble{param_suffix}', ext='csv')),
            rows, delimiter=',', header='mass_min,mass_max,mass_center,mean_dndlog10M,realization_scatter,n_realizations', comments=''
        )
        
        mask = mean_dndlogM > 0
        color = colors[idx]
        ax1.plot(bin_centers[mask], mean_dndlogM[mask], 'o-', markersize=4, color=color, linewidth=1.5, label=f'{dataset_label} (N={n_files})', zorder=3)
        ax1.fill_between(bin_centers[mask], (mean_dndlogM[mask] - std_dndlogM[mask]).clip(min=1e-10), mean_dndlogM[mask] + std_dndlogM[mask], alpha=0.15, color=color, edgecolor=color, linewidth=1.0, zorder=1)

        if draw_reference and dndlog10M_watson is not None and ax2 is not None:
            valid = (mean_dndlogM > 0) & (dndlog10M_watson > 0)
            residual_watson = (mean_dndlogM[valid] / dndlog10M_watson[valid]) - 1.0
            ax2.plot(bin_centers[valid], residual_watson, 'o-', color=color, markersize=3, zorder=3)
            rel_std = std_dndlogM[valid] / dndlog10M_watson[valid]
            ax2.fill_between(bin_centers[valid], residual_watson - rel_std, residual_watson + rel_std, alpha=0.15, color=color, edgecolor=color, linewidth=1.0, zorder=1)

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlim(xlim_min, xlim_max)
    ax1.set_ylim(bottom=1e-6)
    if ax2 is None:
        ax1.set_xlabel(r'Halo Mass [$M_\odot/h$]', fontsize=15)
    ax1.set_ylabel(r'$dn/d\log_{10}M$ [$h^3 \, \mathrm{Mpc}^{-3} \, \mathrm{dex}^{-1}$]', fontsize=15)
    ax1.set_title('Ensemble Halo Mass Function (Overlay)', fontsize=18)
    ax1.grid(True, which='both', ls='--', alpha=0.4)
    ax1.legend(loc='upper right', fontsize=12)

    # Low-particle-number interpretation guide. This is not a convergence
    # boundary: FoF mass assignment and shape statistics remain method- and
    # resolution-sensitive above 100 particles in published convergence tests.
    guide_mass, guide_label = hmf_particle_guide(base_config)
    ax1.axvline(guide_mass, color='gray', ls=':', alpha=0.6, zorder=0)
    ax1.text(
        guide_mass * 1.1,
        ax1.get_ylim()[1] * 0.5,
        guide_label,
        fontsize=8,
        color='gray',
        va='top',
    )

    info_text_lines = [
        f'Box Volume: $({base_config.box_size:.1f}\\,h^{{-1}}\\,{{\\rm Mpc}})^3$',
        f'Bin Step: {log_bin_step:.2f} dex'
    ]
    if reference_consistency_note:
        info_text_lines.append(reference_consistency_note)
    info_text = '\n'.join(info_text_lines)
    ax1.text(0.05, 0.05, info_text, transform=ax1.transAxes, fontsize=11, verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.9))

    if ax2 is not None:
        ax2.axhline(0, color='black', linestyle='-', linewidth=1)
        ax2.set_xscale('log')
        ax2.set_xlim(xlim_min, xlim_max)
        ax2.set_ylim(-0.5, 0.5)
        ax2.set_xlabel(r'Halo Mass [$M_\odot/h$]', fontsize=14)
        ax2.set_ylabel(r'$\Delta n / n_{\mathrm{th}}$', fontsize=14)
        ax2.grid(True, which='both', ls='--', alpha=0.4)

    plt.tight_layout()
    overlay_suffix = hmf_output_suffix(base_config)
    out_name = f"overlay_mass_function{overlay_suffix}.png"
    plt.savefig(os.path.join(out_dir_all, out_name), dpi=base_config.plot_dpi, bbox_inches='tight', transparent=True)
    plt.close(fig)
    print(f"\n[완료] 앙상블 HMF 오버레이 플롯 저장됨: {out_dir_all}/{out_name}")


def main():
    parser = setup_common_argparse("Halo Mass Function (HMF) Pipeline")
    parser.set_defaults(data_dir=None)
    parser.add_argument("--draw-reference", action=argparse.BooleanOptionalAction, default=False,
                        help="Draw theoretical reference curves (Tinker/Watson) and residual panel.")
    args = parser.parse_args()
    if not args.data_dir:
        args.data_dir = ["./data/FoF_E", "./data/FoF_R"]
    configs = get_configs_from_args(args)

    if args.dry_run:
        from integrity_validation import run_integrity_validation
        raise SystemExit(0 if run_integrity_validation(configs) else 1)
    
    if not configs:
        print("[오류] 설정된 config가 없습니다.")
        return

    datasets = []
    t_total_start = time.time()

    for config in configs:
        dataset_label = os.path.basename(config.data_dir.rstrip('/'))
        print(f"\n[처리 중] 데이터셋: {dataset_label} ({config.num_files}개 파일, {config.num_workers}개 프로세스)")

        worker = partial(process_single_file, config=config)
        with Pool(config.num_workers) as pool:
            results = pool.map(worker, range(config.num_files))

        valid = [r for r in results if r is not None]
        n_files = len(valid)
        if n_files == 0:
            print(f"[경고] {dataset_label}: 처리 가능한 HMF 입력 파일이 없습니다. 건너뜁니다.")
            continue

        all_dndlogM = np.array([r[1] for r in valid])
        total_halos = sum(r[2] for r in valid)
        datasets.append((dataset_label, all_dndlogM, n_files, total_halos, config))
        print(f"  [{dataset_label} 완료] {n_files}개 파일, 총 헤일로: {total_halos:,}")

    if not datasets:
        print("[오류] 오버레이할 유효한 데이터셋이 없습니다.")
        return

    plot_ensemble_multi(datasets, configs[0], args.draw_reference)
    print(f"  전체 Wall-clock: {time.time() - t_total_start:.1f}s")


if __name__ == "__main__":
    main()
