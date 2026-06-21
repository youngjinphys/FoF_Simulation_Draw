import os
import time
import argparse

# Importing the central config first establishes thread and Matplotlib cache
# environment variables before NumPy/Matplotlib or analysis modules load.
from pipeline_config import setup_common_argparse, get_configs_from_args

import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool
from functools import partial

# Import Common IO & Config
from common_io import read_catalog_data

# Import Analysis Workers
import HMF_Plot
import Spatial_Slices_Projection as spatial_slices_projection
import Halo_Shape as halo_shape
import TpCF as two_point_cf

# 통합 실행에서 Spatial 슬라이스 플롯을 생성할 파일 수 (출력량 제한; 전 파일 플롯은 standalone 사용)
SPATIAL_PREVIEW_FILES = 3

def process_single_file(fi, config):
    """
    워커 함수: 단 1번 파일을 메모리에 로드하고 파싱한 뒤, 모든 분석 모듈에 전달.
    """
    data = read_catalog_data(fi, config)
    if data is None:
        return fi, None

    results = {}

    # HMF
    results['HMF'] = HMF_Plot.worker_task(data, fi, config)

    # Spatial Slices (only run for the first few files to save massive plotting overhead)
    if fi < SPATIAL_PREVIEW_FILES:
        results['SpatialSlices'] = spatial_slices_projection.worker_task(data, fi, config, config.output_dir("HaloShape_Slices"))
    else:
        results['SpatialSlices'] = None

    # Halo Shape
    # we run 'both' tensor mode as default for the unified pipeline
    results['HaloShape'] = halo_shape.worker_task(data, fi, config, 'both')

    # 강제 가비지 컬렉션 대신 maxtasksperchild 옵션으로 메모리 관리
    plt.close('all')

    return fi, results

def main():
    parser = setup_common_argparse("Unified Cosmology Pipeline")
    parser.set_defaults(data_dir=None)
    parser.add_argument("--approx-dr", action="store_true", 
                        help="Approximate DR as RR under PBC to visualize overlay in two_point_cf")
    parser.add_argument("--pbc", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable periodic boundaries for the 2pCF stage.")
    parser.add_argument("--random-n", type=int, default=500000,
                        help="Shared random-catalog size for the 2pCF stage.")
    args = parser.parse_args()
    
    # 통합 실행은 옵션이 없을 때 두 좌표계 카탈로그를 모두 비교한다.
    if not args.data_dir:
        args.data_dir = ["./data/FoF_E", "./data/FoF_R"]
        
    configs = get_configs_from_args(args)
    if args.dry_run:
        from integrity_validation import run_integrity_validation
        raise SystemExit(0 if run_integrity_validation(configs) else 1)

    # 결과 수집용 딕셔너리
    aggregated_results = {
        'HMF': [],
        'HaloShape': []
    }
    
    t_total_start = time.time()
    
    for config in configs:
        t0 = time.time()
        dataset_label = os.path.basename(config.data_dir.rstrip('/'))
        print("\n==================================================")
        print(f"Starting Unified Pipeline for {config.data_dir}")
        print(f"Processing {config.num_files} files with {config.num_workers} workers.")
        print(f"Spatial slice plots: first {SPATIAL_PREVIEW_FILES} files only (use Spatial_Slices_Projection.py standalone for all files).")
        if config.filament_method:
            print(f"Filament Method: {config.filament_method} (MST Dist: {config.filament_mst_dist}, T-web Th: {config.filament_tweb_th:.1e})")
        print("==================================================")

        worker = partial(process_single_file, config=config)
        # 메모리 반환은 참조 해제로 해결하고 워커 재생성 I/O 오버헤드를 방지합니다.
        with Pool(config.num_workers) as pool:
            all_results = pool.map(worker, range(config.num_files))
            
        print(f"All files processed in {time.time() - t0:.1f}s. Aggregating results...")
        
        # ---------------------------------------------------------
        # 데이터 수집
        # ---------------------------------------------------------
        # 1. HMF
        valid_hmf = [r['HMF'] for fi, r in all_results if r is not None and r.get('HMF') is not None]
        if valid_hmf:
            all_dndlogM = np.array([r[1] for r in valid_hmf])
            total_halos = sum(r[2] for r in valid_hmf)
            aggregated_results['HMF'].append((dataset_label, all_dndlogM, len(valid_hmf), total_halos, config))

        # 2. HaloShape
        valid_shape = [r['HaloShape'] for fi, r in all_results if r is not None and r.get('HaloShape') is not None]
        if valid_shape:
            aggregated_results['HaloShape'].append((dataset_label, valid_shape, config))

    # ---------------------------------------------------------
    # 오버레이 플롯팅 (한 번에 다중 데이터셋 전달)
    # ---------------------------------------------------------
    print("\n==================================================")
    print("Generating Ensemble Overlay Plots...")
    print("==================================================")
    
    if aggregated_results['HMF']:
        HMF_Plot.plot_ensemble_multi(aggregated_results['HMF'], configs[0], False)
        
    if aggregated_results['HaloShape']:
        halo_shape.plot_shape_ensemble_overlay(aggregated_results['HaloShape'], configs[0], 'both', False)

    # 10. Two-Point Correlation (2pCF)
    print("\nRunning two_point_cf.py for all directories...")
    t_cf = time.time()
    # run_xi_mode generates (or reuses) the shared RR itself and returns the
    # real has_missing flag; a separate pre-call here would only regenerate it
    # and hide a genuine missing-chunk warning behind the reused cache.
    two_point_cf.run_xi_mode(
        configs,
        args.pbc,
        args.random_n,
        approx_dr=args.approx_dr,
    )
    print(f"two_point_cf.py completed in {time.time() - t_cf:.1f}s.")

    print(f"\nAll Unified Pipeline Tasks Completed in {time.time() - t_total_start:.1f}s.")

if __name__ == "__main__":
    main()
