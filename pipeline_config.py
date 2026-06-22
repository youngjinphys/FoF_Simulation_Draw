import os
import tempfile
import argparse
import math
from dataclasses import dataclass
from numbers import Integral, Real

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(tempfile.gettempdir(), "matplotlib_cache"),
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)


def numeric_token(value: float, min_decimals: int = 0) -> str:
    """
    Stable compact numeric token for output paths without rounding collisions.

    ``min_decimals`` preserves legacy/readable tokens such as ``0.10`` while
    still retaining additional significant digits when the input needs them.
    """
    numeric_value = float(value)
    token = format(numeric_value, ".10g")
    if math.isfinite(numeric_value):
        mantissa, exponent = format(numeric_value, ".9e").split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        scientific = f"{mantissa}e{int(exponent)}"
        if len(scientific) < len(token):
            token = scientific
    if min_decimals > 0 and "e" not in token.lower():
        if "." not in token:
            token += "."
        decimals = len(token.partition(".")[2])
        if decimals < min_decimals:
            token += "0" * (min_decimals - decimals)
    return token


@dataclass
class GlobalConfig:
    """
    전체 파이프라인 중앙 설정 클래스.
    모든 스크립트에서 공통으로 사용되는 경로 및 물리 상수 관리.
    """
    data_dir: str = "./data/FoF_R"          # ./data/FoF_E 또는 ./data/FoF_R
    data_prefix: str = "resR"          # resE 또는 resR
    output_root: str = "./output"      # 결과 출력 루트
    
    num_files: int = 500
    num_workers: int = 5
    
    box_size: float = 100.0
    grid_size: int = 256
    particle_mass: float = 4.27e9
    min_particles: int = 0
    # Shape measurements below roughly 100 particles are strongly resolution
    # sensitive; keep the programmatic default aligned with the CLI default.
    shape_min_particles: int = 100

    # spatial_slices_projection.py
    # 시각화는 카탈로그 전체를 보여주는 것이 기본
    slice_min_particles: int = 0
    num_slices: int = 10

    # two_point_cf.py
    tpcf_r_min: float = 0.5
    tpcf_r_max: float = 173.3
    tpcf_log_bin_step: float = 0.05

    # halo_shape.py
    shape_logm_min: float = 11.5
    shape_logm_max: float = 15.5
    shape_logm_bin_step: float = 0.25

    # HMF_Plot.py
    hmf_log_bin_step: float = 0.1
    hmf_logm_min: float = 10.0
    hmf_logm_max: float = 16.0

    # Cosmology / Random
    random_seed: int = 42
    cosmology_name: str = "Planck"
    redshift: float = 0.0
    
    # Spatial Slices / Tensor Options
    tensor_type: str = "xx"
    # 장축 선 길이 모드: "uniform"=물리 크기(균일 타원체 실루엣 장축 = 2*sqrt(5)*sigma_proj, Mpc/h),
    # "fixed"=norm_line_length 고정 길이(등길이 방향장 — 정렬 관찰용)
    # ("rms" 모드는 uniform의 전역 상수배(÷√5)라 정보 가치가 없어 제거됨)
    line_length_mode: str = "uniform"
    norm_line_length: float = 3.0
    filament_method: str = "MST"  # "MST", "T-web", "all", or "none"
    filament_mst_dist: float = -1.0
    filament_mst_mean_sep_factor: float = 1.0  # th = mean separation (L^3/N)^(1/3)
    filament_tweb_th: float = 5e-12

    # Plotting
    plot_dpi: int = 600  # DPI for all plots (both spatial slices and ensemble overlays)

    def __post_init__(self):
        """Normalize paths and reject settings that cannot produce valid results."""
        if isinstance(self.data_dir, list):
            if not self.data_dir:
                raise ValueError("data_dir list cannot be empty")
            self.data_dir = self.data_dir[0]

        def require_positive_real(name: str) -> None:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive number, got {value!r}")

        def require_positive_int(name: str) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        def require_nonnegative_int(name: str) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")

        def require_finite_real(name: str) -> None:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number, got {value!r}")

        for name in ("data_dir", "data_prefix", "output_root", "cosmology_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")

        for name in ("box_size", "particle_mass"):
            require_positive_real(name)
        for name in ("grid_size", "num_files", "num_workers", "num_slices", "plot_dpi"):
            require_positive_int(name)
        for name in ("min_particles", "shape_min_particles", "slice_min_particles"):
            require_nonnegative_int(name)
        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, Integral)
        ):
            raise ValueError(
                f"random_seed must be an integer, got {self.random_seed!r}"
            )

        require_positive_real("tpcf_r_min")
        require_positive_real("tpcf_log_bin_step")
        require_finite_real("tpcf_r_max")
        if self.tpcf_r_max <= self.tpcf_r_min:
            raise ValueError(
                "tpcf_r_max must be greater than tpcf_r_min "
                f"({self.tpcf_r_max!r} <= {self.tpcf_r_min!r})"
            )
        require_finite_real("redshift")

        for prefix, step_name in (
            ("hmf", "hmf_log_bin_step"),
            ("shape", "shape_logm_bin_step"),
        ):
            for name in (f"{prefix}_logm_min", f"{prefix}_logm_max"):
                require_finite_real(name)
            lower = getattr(self, f"{prefix}_logm_min")
            upper = getattr(self, f"{prefix}_logm_max")
            require_positive_real(step_name)
            if upper <= lower:
                raise ValueError(
                    f"{prefix}_logm_max must be greater than {prefix}_logm_min "
                    f"({upper!r} <= {lower!r})"
                )
            span_in_bins = (upper - lower) / getattr(self, step_name)
            if not math.isclose(
                span_in_bins,
                round(span_in_bins),
                rel_tol=1e-10,
                abs_tol=1e-10,
            ):
                raise ValueError(
                    f"{prefix}_logm_max - {prefix}_logm_min must be an integer "
                    f"multiple of {step_name}; got {span_in_bins!r} bins"
                )

        if self.tensor_type not in {"xx", "qq", "both"}:
            raise ValueError(
                f"tensor_type must be one of 'xx', 'qq', or 'both', got {self.tensor_type!r}"
            )
        if self.line_length_mode not in {"uniform", "fixed"}:
            raise ValueError(
                "line_length_mode must be 'uniform' or 'fixed', "
                f"got {self.line_length_mode!r}"
            )
        require_positive_real("norm_line_length")
        if self.filament_method == "none":
            self.filament_method = None
        if self.filament_method not in {"MST", "T-web", "all", None}:
            raise ValueError(
                "filament_method must be 'MST', 'T-web', 'all', 'none', or None, "
                f"got {self.filament_method!r}"
            )
        require_positive_real("filament_mst_mean_sep_factor")
        require_finite_real("filament_mst_dist")
        if self.filament_mst_dist == 0:
            raise ValueError(
                "filament_mst_dist must be negative for auto mode or positive "
                "for a fixed linking distance"
            )
        require_finite_real("filament_tweb_th")

        if "FoF_E" in self.data_dir and self.data_prefix == "resR":
            self.data_prefix = "resE"
        elif "FoF_R" in self.data_dir and self.data_prefix == "resE":
            self.data_prefix = "resR"
        
        # Ensure data_dir doesn't end with slash
        self.data_dir = self.data_dir.rstrip('/')

    @property
    def coord_scale(self) -> float:
        """격자 단위를 물리 단위(Mpc/h)로 변환하는 스케일 팩터"""
        return self.box_size / self.grid_size

    @property
    def particle_implied_omega_m(self) -> float:
        """
        Matter density implied if the box contains grid_size**3 equal particles.

        This constrains Omega_m but not H0, sigma8, ns, or the full simulation
        cosmology, so it is a consistency diagnostic rather than a replacement
        for simulation metadata.
        """
        rho_crit_h2 = 2.775e11
        rho_m = self.particle_mass * self.grid_size**3 / self.box_size**3
        return rho_m / rho_crit_h2
    
    @property
    def dir_path(self) -> str:
        """데이터 파일이 있는 디렉토리 경로"""
        return f"{self.data_dir}/{self.data_prefix}"
    
    def output_dir(self, task_name: str) -> str:
        """작업(task)별 출력 디렉토리 반환 (데이터셋 이름별로 폴더 분리하여 덮어쓰기 방지, 필요시 생성)"""
        dataset_label = os.path.basename(self.data_dir.rstrip('/'))
        d = os.path.join(self.output_root, dataset_label, task_name)
        os.makedirs(d, exist_ok=True)
        return d
    
    def output_filename(self, plot_name: str, ext: str = "png") -> str:
        """데이터셋 이름이 포함된 표준화된 출력 파일명 반환"""
        dataset_label = os.path.basename(self.data_dir.rstrip('/'))
        return f"{plot_name}_{dataset_label}.{ext}"


def setup_common_argparse(description: str) -> argparse.ArgumentParser:
    """공통 argparse 설정 반환"""
    parser = argparse.ArgumentParser(description=description, conflict_handler='resolve')
    # 주의: nargs='+'로 인해 args.data_dir은 항상 리스트를 반환합니다.
    # 기존 단일 디렉토리를 처리하던 12개 이상의 스크립트들은 모두 get_global_config()를 사용하며,
    # 해당 함수 내부에서 args.data_dir[0] if isinstance(list) else args.data_dir로 처리하므로 
    # 하위 호환성이 안전하게 유지됩니다.
    parser.add_argument("--data-dir", type=str, nargs='+', default=["./data/FoF_R"], 
                        help="Data directories (e.g., ./data/FoF_R ./data/FoF_E)")
    parser.add_argument("--data-prefix", type=str, default="resR", 
                        help="Data prefix (e.g., resR or resE)")
    parser.add_argument("--output-root", type=str, default="./output", 
                        help="Root output directory")
    parser.add_argument("--nfiles", type=int, default=500, 
                        help="Number of files to process")
    parser.add_argument("--workers", type=int, default=5, 
                        help="Number of multiprocessing workers")
    parser.add_argument("--seed", type=int, default=42, 
                        help="Global random seed for reproducible sampling")
    parser.add_argument(
        "--dry-run", "--dryrun",
        dest="dry_run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Validate a seeded random realization per input directory by comparing "
            "direct, chunked, and multiprocessing reductions; print a PASS/FAIL report and exit"
        ),
    )

    # 추가 파라미터들
    parser.add_argument("--box-size", type=float, default=100.0, help="Simulation box size in Mpc/h")
    parser.add_argument("--grid-size", type=int, default=256, help="Simulation grid size")
    parser.add_argument("--particle-mass", type=float, default=4.27e9, help="Simulation particle mass")
    parser.add_argument("--min-particles", type=int, default=0,
                        help="Minimum particles for general catalog. Set to 0 by default to include all halos.")
    parser.add_argument("--shape-min-particles", type=int, default=100, help="Minimum particles for shape catalog")
    parser.add_argument("--cosmology-name", type=str, default="Planck", help="Cosmology name for colossus (e.g., Planck, WMAP9)")
    parser.add_argument("--redshift", type=float, default=0.0, help="Redshift of the simulation snapshot")

    # spatial_slices_projection.py
    parser.add_argument("--slice-min-particles", type=int, default=0,
                        help="Min particles for spatial slice plots. Default 0 = draw ALL halos.")
    parser.add_argument("--num-slices", type=int, default=10, help="Number of projection slices")
    parser.add_argument("--plot-dpi", type=int, default=600,
                        help="DPI for all plots (both spatial slices and ensemble overlays)")
    
    # Spatial Slices / Filament options
    parser.add_argument("--tensor", type=str, choices=["xx", "qq", "both"], default="xx", help="Tensor to visualize size for in Spatial_Slices_Projection (xx=Eulerian, qq=Lagrangian, both=Run both)")
    parser.add_argument("--line-length-mode", type=str, choices=["uniform", "fixed"], default="uniform",
                        help="Major-axis line length: uniform=physical silhouette axis 2*sqrt(5)*sigma_proj [Mpc/h] "
                             "(xx uses lambda/Np, qq uses lambda — box-normalized eigenvalues are dimensionless), "
                             "fixed=constant norm-line-length (equal-length orientation field)")
    parser.add_argument("--norm-line-length", type=float, default=3.0, help="Fixed length in Mpc/h to draw major axis line (used when --line-length-mode fixed).")
    parser.add_argument(
        "--filament-method",
        type=str,
        choices=["MST", "T-web", "all", "none"],
        default="MST",
        help=(
            "Structure overlay: MST uses each requested tensor's coordinate "
            "space; T-web applies only to Eulerian (xx) panels"
        ),
    )
    parser.add_argument("--filament-mst-dist", type=float, default=-1.0, help="MST max linking distance in Mpc/h; negative = auto (filament-mst-mean-sep-factor x mean halo separation)")
    parser.add_argument("--filament-mst-mean-sep-factor", type=float, default=1.0,
                        help="Mean-separation multiplier for the automatic MST linking distance. "
                             "NOTE: 1.0 x mean separation (~6.9 Mpc/h at Np>=100) is above the "
                             "percolation threshold (~4-5), so the largest component spans the box.")
    parser.add_argument("--filament-tweb-th", type=float, default=5e-12, help="ABSOLUTE T-web eigenvalue threshold in raw catalog tide units")

    # two_point_cf.py
    parser.add_argument("--tpcf-r-min", type=float, default=0.5, help="Min separation for 2pCF in Mpc/h")
    parser.add_argument(
        "--tpcf-r-max",
        type=float,
        default=173.3,
        help=(
            "Requested maximum 2pCF separation in Mpc/h. PBC uses the smaller "
            "of this value and L/2 so spherical shells are complete; the final "
            "bin may be shorter than tpcf-log-bin-step."
        ),
    )
    parser.add_argument("--tpcf-log-bin-step", type=float, default=0.05, help="Log step for 2pCF binning")

    # halo_shape.py
    parser.add_argument("--shape-logm-min", type=float, default=11.5, help="Min logM for shape plot bounds")
    parser.add_argument("--shape-logm-max", type=float, default=15.5, help="Max logM for shape plot bounds")
    parser.add_argument("--shape-logm-bin-step", type=float, default=0.25, help="Bin step for shape logM bins")

    # HMF_Plot.py
    parser.add_argument("--hmf-log-bin-step", type=float, default=0.1, help="Log step for HMF bins")
    parser.add_argument("--hmf-logm-min", type=float, default=10.0, help="Min logM for HMF bins")
    parser.add_argument("--hmf-logm-max", type=float, default=16.0, help="Max logM for HMF bins")

    return parser


def get_global_config(args: argparse.Namespace, data_dir: str = None) -> GlobalConfig:
    """argparse 결과로부터 GlobalConfig 생성"""
    if data_dir is None:
        data_dir = args.data_dir[0] if isinstance(args.data_dir, list) else args.data_dir

    prefix = args.data_prefix
    if data_dir:
        dir_basename = os.path.basename(data_dir.rstrip('/'))
        if dir_basename == "FoF_E":
            prefix = "resE"
        elif dir_basename == "FoF_R":
            prefix = "resR"

    return GlobalConfig(
        data_dir=data_dir,
        data_prefix=prefix,
        output_root=args.output_root,
        num_files=args.nfiles,
        num_workers=args.workers,
        random_seed=args.seed,
        box_size=args.box_size,
        grid_size=args.grid_size,
        particle_mass=args.particle_mass,
        min_particles=args.min_particles,
        shape_min_particles=args.shape_min_particles,
        cosmology_name=args.cosmology_name,
        redshift=args.redshift,
        slice_min_particles=args.slice_min_particles,
        num_slices=args.num_slices,
        tpcf_r_min=args.tpcf_r_min,
        tpcf_r_max=args.tpcf_r_max,
        tpcf_log_bin_step=args.tpcf_log_bin_step,
        shape_logm_min=args.shape_logm_min,
        shape_logm_max=args.shape_logm_max,
        shape_logm_bin_step=args.shape_logm_bin_step,
        hmf_log_bin_step=args.hmf_log_bin_step,
        hmf_logm_min=args.hmf_logm_min,
        hmf_logm_max=args.hmf_logm_max,
        plot_dpi=args.plot_dpi,
        tensor_type=getattr(args, 'tensor', 'xx'),
        line_length_mode=getattr(args, 'line_length_mode', 'uniform'),
        norm_line_length=getattr(args, 'norm_line_length', 3.0),
        filament_method=None if getattr(args, 'filament_method', 'MST') == "none" else getattr(args, 'filament_method', 'MST'),
        filament_mst_dist=getattr(args, 'filament_mst_dist', -1.0),
        filament_mst_mean_sep_factor=getattr(args, 'filament_mst_mean_sep_factor', 1.0),
        filament_tweb_th=getattr(args, 'filament_tweb_th', 5e-12)
    )


def get_configs_from_args(args: argparse.Namespace) -> list[GlobalConfig]:
    """다중 입력 폴더에 대한 config 리스트 반환"""
    data_dirs = args.data_dir if isinstance(args.data_dir, list) else [args.data_dir]
    return [get_global_config(args, ddir) for ddir in data_dirs]
