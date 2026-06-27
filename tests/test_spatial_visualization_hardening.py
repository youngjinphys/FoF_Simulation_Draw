import os
import subprocess
import sys
import dataclasses
import builtins
from pathlib import Path

import numpy as np
import pytest

from common_io import CATALOG_HEADER_DTYPE, CATALOG_NAME
from pair_counts import auto_pair_counts
from pipeline_config import GlobalConfig, setup_common_argparse
import HMF_Plot as hmf
import Halo_Shape as shape
import Spatial_Slices_Projection as spatial
import TpCF as tpcf
from Spatial_Slices_Projection import _compute_mst_edges


ROOT = Path(__file__).resolve().parents[1]


def _write_catalog(path: Path, rows: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.array(
        [(len(rows), len(rows), rows.shape[1], 0.2)],
        dtype=CATALOG_HEADER_DTYPE,
    )
    with path.open("wb") as stream:
        header.tofile(stream)
        np.asarray(rows, dtype="<f4").tofile(stream)


def test_shape_particle_cut_matches_cli_and_dataclass_defaults():
    parser = setup_common_argparse("test")
    args = parser.parse_args([])

    assert GlobalConfig().shape_min_particles == args.shape_min_particles == 100


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"box_size": 0.0}, "box_size"),
        ({"box_size": np.inf}, "box_size"),
        ({"grid_size": 0}, "grid_size"),
        ({"particle_mass": -1.0}, "particle_mass"),
    ],
)
def test_global_config_rejects_nonphysical_box_and_particle_scales(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GlobalConfig(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hmf_log_bin_step": 0.0}, "hmf_log_bin_step"),
        ({"hmf_logm_min": 16.0, "hmf_logm_max": 16.0}, "hmf_logm_max"),
        ({"hmf_logm_min": 10.0, "hmf_logm_max": 16.0, "hmf_log_bin_step": 0.13}, "integer multiple"),
        ({"shape_logm_bin_step": -0.25}, "shape_logm_bin_step"),
        ({"shape_logm_min": 15.5, "shape_logm_max": 11.5}, "shape_logm_max"),
        ({"shape_logm_min": 11.5, "shape_logm_max": 15.5, "shape_logm_bin_step": 0.3}, "integer multiple"),
    ],
)
def test_global_config_rejects_invalid_hmf_and_shape_bins(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GlobalConfig(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_files": 0}, "num_files"),
        ({"num_workers": 0}, "num_workers"),
        ({"num_slices": 0}, "num_slices"),
        ({"plot_dpi": 0}, "plot_dpi"),
        ({"min_particles": -1}, "min_particles"),
        ({"shape_min_particles": -1}, "shape_min_particles"),
        ({"slice_min_particles": -1}, "slice_min_particles"),
    ],
)
def test_global_config_rejects_invalid_execution_and_selection_counts(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GlobalConfig(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tensor_type": "xy"}, "tensor_type"),
        ({"line_length_mode": "rms"}, "line_length_mode"),
        ({"line_length_mode": "fixed", "norm_line_length": 0.0}, "norm_line_length"),
        ({"filament_method": "friends-of-friends"}, "filament_method"),
        ({"filament_mst_thr": 0.0}, "filament_mst_thr"),
    ],
)
def test_global_config_rejects_invalid_spatial_modes(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GlobalConfig(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tpcf_r_min": 0.0}, "tpcf_r_min"),
        ({"tpcf_r_min": 5.0, "tpcf_r_max": 5.0}, "tpcf_r_max"),
        ({"tpcf_log_bin_step": np.nan}, "tpcf_log_bin_step"),
        ({"random_seed": 1.5}, "random_seed"),
        ({"redshift": np.inf}, "redshift"),
        ({"filament_mst_dist": 0.0}, "filament_mst_dist"),
        ({"filament_tweb_th": np.nan}, "filament_tweb_th"),
        ({"data_dir": ""}, "data_dir"),
        ({"output_root": ""}, "output_root"),
    ],
)
def test_global_config_rejects_invalid_remaining_numeric_and_path_settings(
    kwargs, message
):
    with pytest.raises(ValueError, match=message):
        GlobalConfig(**kwargs)


def test_global_config_accepts_intentional_zero_cuts_and_auto_mst_sentinel():
    config = GlobalConfig(
        min_particles=0,
        shape_min_particles=0,
        slice_min_particles=0,
        filament_mst_dist=-1.0,
    )

    assert config.filament_mst_dist == -1.0


def test_global_config_normalizes_direct_none_filament_method():
    config = GlobalConfig(filament_method="none")

    assert config.filament_method is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hmf_logm_min": True},
        {"hmf_logm_max": False},
        {"shape_logm_min": True},
        {"shape_logm_max": False},
    ],
)
def test_global_config_rejects_bool_log_mass_bounds(kwargs):
    with pytest.raises(ValueError, match="logm"):
        GlobalConfig(**kwargs)


def test_shape_output_metadata_tracks_effective_selection():
    config = GlobalConfig(shape_min_particles=100, shape_logm_min=11.5)

    assert shape.shape_selection_label(config) == r"$N_p \geq 100$"
    suffix = shape.shape_output_suffix(config)
    assert "pN100" in suffix
    assert "min11.5" in suffix


def test_shape_tensor_labels_preserve_physical_space():
    assert shape.tensor_display_label("xx") == "Eulerian (xx)"
    assert shape.tensor_display_label("qq") == "Lagrangian (qq)"


def test_shape_support_label_reports_valid_realizations_directly():
    assert shape.shape_support_label(23, 500) == "n=23/500"
    assert shape.shape_support_label(500, 500) is None


def test_hmf_particle_guide_does_not_claim_convergence():
    mass, label = hmf.hmf_particle_guide(GlobalConfig(), particle_count=100)

    assert mass == pytest.approx(4.27e11)
    assert "not convergence" in label


def test_hmf_and_shape_bins_include_exact_configured_bounds_at_constant_width():
    config = GlobalConfig()

    hmf_log_edges = np.log10(hmf.get_mass_bin_edges(config))
    shape_edges = shape.get_mass_bins(config)

    assert hmf_log_edges[0] == pytest.approx(config.hmf_logm_min)
    assert hmf_log_edges[-1] == pytest.approx(config.hmf_logm_max)
    np.testing.assert_allclose(np.diff(hmf_log_edges), config.hmf_log_bin_step)
    assert shape_edges[0] == pytest.approx(config.shape_logm_min)
    assert shape_edges[-1] == pytest.approx(config.shape_logm_max)
    np.testing.assert_allclose(np.diff(shape_edges), config.shape_logm_bin_step)


def test_hmf_output_suffix_preserves_default_readable_precision():
    assert hmf.hmf_output_suffix(GlobalConfig()) == (
        "_L100_pm4.27e9_step0.10_min10.0_max16.0"
    )


def test_hmf_and_shape_suffixes_track_physical_mass_and_volume_scales():
    base = GlobalConfig()

    assert hmf.hmf_output_suffix(base) != hmf.hmf_output_suffix(
        dataclasses.replace(base, box_size=120.0)
    )
    assert hmf.hmf_output_suffix(base) != hmf.hmf_output_suffix(
        dataclasses.replace(base, particle_mass=5.0e9)
    )
    assert shape.shape_output_suffix(base) != shape.shape_output_suffix(
        dataclasses.replace(base, particle_mass=5.0e9)
    )


def test_hmf_and_shape_output_suffixes_preserve_distinct_fractional_bin_configs():
    hmf_a = GlobalConfig(hmf_logm_min=10.04, hmf_logm_max=16.04)
    hmf_b = GlobalConfig(hmf_logm_min=10.05, hmf_logm_max=16.05)
    shape_a = GlobalConfig(shape_logm_min=11.24, shape_logm_max=15.24)
    shape_b = GlobalConfig(shape_logm_min=11.25, shape_logm_max=15.25)

    assert hmf.hmf_output_suffix(hmf_a) != hmf.hmf_output_suffix(hmf_b)
    assert shape.shape_output_suffix(shape_a) != shape.shape_output_suffix(shape_b)


def test_hmf_is_independent_of_2pcf_min_particles_knob():
    # The HMF completeness floor is the catalog particle floor, not the 2pCF
    # sampling cut. Raising min_particles must not silently zero straddling
    # bins whose counts are still in the histogram.
    rng = np.random.default_rng(0)
    n = 5000

    class FakeCatalog:
        def __init__(self, particles):
            self._p = particles

        @property
        def particles(self):
            return self._p

        def __len__(self):
            return len(self._p)

    # Particle counts spanning the catalog floor (20) up to well-resolved halos.
    particles = np.concatenate([
        rng.integers(20, 60, size=n // 2),
        rng.integers(60, 2000, size=n - n // 2),
    ]).astype(float)
    data = FakeCatalog(particles)

    base = hmf.worker_task(data, 0, GlobalConfig(min_particles=0))[1]
    raised = hmf.worker_task(data, 0, GlobalConfig(min_particles=50))[1]

    np.testing.assert_array_equal(base, raised)


def test_auto_mst_threshold_defaults_to_half_mean_separation_and_uses_actual_point_count():
    config = GlobalConfig(
        box_size=100.0,
        filament_method="MST",
        filament_mst_dist=-1.0,
    )
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=float,
    )

    # Deliberately pass a stale pre-filter count.  The threshold must be tied
    # to the point cloud actually sent to the MST, not to halos filtered out
    # before visualization.
    result = _compute_mst_edges(pos, config, nhalo=64)

    threshold = next(iter(result.keys()))
    assert threshold == pytest.approx(25.0)


def test_common_cli_uses_thr_for_spatial_auto_mst_and_rejects_removed_mean_sep_name():
    parser = setup_common_argparse("test")

    args = parser.parse_args(["--thr", "0.3"])
    config = GlobalConfig(
        filament_mst_thr=args.filament_mst_thr,
        filament_mst_dist=-1.0,
    )

    assert config.filament_mst_thr == pytest.approx(0.3)
    assert not hasattr(args, "filament_mst_mean_sep_factor")
    with pytest.raises(SystemExit):
        parser.parse_args(["--filament-mst-mean-sep-factor", "0.3"])


def test_mst_positions_are_wrapped_into_periodic_box_before_kdtree():
    config = GlobalConfig(
        box_size=100.0,
        filament_method="MST",
        filament_mst_dist=10.0,
    )
    pos = np.array(
        [
            [100.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    result = _compute_mst_edges(pos, config, nhalo=3)

    assert 10.0 in result


def test_mst_pipeline_discovers_catalogs_in_numeric_realization_order(tmp_path):
    import MST

    for idx in (10, 2, 1):
        rows = np.zeros((3, 98), dtype="<f4")
        _write_catalog(tmp_path / "FoF_R" / f"resR{idx}" / CATALOG_NAME, rows)

    paths = MST.discover_catalog_paths(tmp_path / "FoF_R", nfiles=None)
    limited = MST.discover_catalog_paths(tmp_path / "FoF_R", nfiles=2)

    assert [path.parent.name for path in paths] == ["resR1", "resR2", "resR10"]
    assert [path.parent.name for path in limited] == ["resR1", "resR2"]


def test_mst_realization_uses_all_halos_and_mean_separation_threshold(tmp_path):
    import MST

    catalog_path = tmp_path / "FoF_R" / "resR0" / CATALOG_NAME
    rows = np.zeros((3, 98), dtype="<f4")
    rows[:, 0] = [1, 2, 4]
    rows[:, 1:4] = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    _write_catalog(catalog_path, rows)

    stats = MST.process_catalog_path(
        catalog_path,
        thr=0.1,
        box_size=100.0,
        grid_size=100,
        particle_mass=10.0,
    )

    assert stats is not None
    assert stats.n_halos == 3
    assert stats.threshold == pytest.approx(100.0 / np.cbrt(3.0) * 0.1)
    np.testing.assert_array_equal(stats.node_count, [3.0])
    np.testing.assert_allclose(stats.mean_mass, [70.0 / 3.0])
    np.testing.assert_allclose(stats.mode_mass, [10.0])
    np.testing.assert_allclose(stats.max_mass, [40.0])
    np.testing.assert_allclose(stats.sphericity, [0.0])
    np.testing.assert_allclose(stats.intermediacy, [0.0])
    np.testing.assert_allclose(stats.triaxiality, [1.0])
    np.testing.assert_allclose(stats.alignment_cos, [1.0])


def test_mst_skeleton_alignment_uses_adjacent_edges_at_shared_nodes(tmp_path):
    import MST

    catalog_path = tmp_path / "FoF_R" / "resR0" / CATALOG_NAME
    rows = np.zeros((3, 98), dtype="<f4")
    rows[:, 0] = [1, 1, 1]
    rows[:, 1:4] = [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    _write_catalog(catalog_path, rows)

    stats = MST.process_catalog_path(
        catalog_path,
        thr=0.2,
        box_size=10.0,
        grid_size=10,
        particle_mass=1.0,
    )

    assert stats is not None
    np.testing.assert_array_equal(stats.alignment_node_count, [3.0])
    np.testing.assert_allclose(stats.alignment_cos, [0.0], atol=1.0e-12)


def test_mst_ensemble_averages_mass_statistics_within_node_count_bins():
    import MST

    results = [
        MST.RealizationStats(
            path=Path("resR0"),
            n_halos=5,
            threshold=1.0,
            sphericity=np.array([0.2, 0.4]),
            intermediacy=np.array([0.3, 0.5]),
            triaxiality=np.array([0.6, 0.8]),
            node_count=np.array([3.0, 4.0]),
            mean_mass=np.array([10.0, 20.0]),
            mode_mass=np.array([8.0, 16.0]),
            max_mass=np.array([12.0, 24.0]),
        ),
        MST.RealizationStats(
            path=Path("resR1"),
            n_halos=5,
            threshold=1.0,
            sphericity=np.array([0.6]),
            intermediacy=np.array([0.7]),
            triaxiality=np.array([0.9]),
            node_count=np.array([3.0]),
            mean_mass=np.array([30.0]),
            mode_mass=np.array([18.0]),
            max_mass=np.array([42.0]),
        ),
    ]
    bins = np.array([2.5, 3.5, 4.5])

    profiles = MST.average_mass_profiles_by_node_count(results, bins)

    np.testing.assert_allclose(profiles["mean_mass"], [20.0, 20.0])
    np.testing.assert_allclose(profiles["mode_mass"], [13.0, 16.0])
    np.testing.assert_allclose(profiles["max_mass"], [27.0, 24.0])


def test_mst_ensemble_averages_alignment_mean_by_node_count():
    import MST

    results = [
        MST.RealizationStats(
            path=Path("resR0"),
            n_halos=5,
            threshold=1.0,
            sphericity=np.array([]),
            intermediacy=np.array([]),
            triaxiality=np.array([]),
            node_count=np.array([]),
            mean_mass=np.array([]),
            mode_mass=np.array([]),
            max_mass=np.array([]),
            alignment_node_count=np.array([3.0, 3.0, 4.0]),
            alignment_cos=np.array([-0.9, 0.1, 0.8]),
        ),
        MST.RealizationStats(
            path=Path("resR1"),
            n_halos=5,
            threshold=1.0,
            sphericity=np.array([]),
            intermediacy=np.array([]),
            triaxiality=np.array([]),
            node_count=np.array([]),
            mean_mass=np.array([]),
            mode_mass=np.array([]),
            max_mass=np.array([]),
            alignment_node_count=np.array([3.0]),
            alignment_cos=np.array([0.2]),
        ),
    ]
    node_bins = np.array([2.5, 3.5, 4.5])
    averaged = MST.average_alignment_mean_by_node_count(results, node_bins)

    np.testing.assert_allclose(averaged, [0.4, 0.8])


def test_mst_cli_accepts_threshold_and_particle_cutoff_independently():
    import MST

    args = MST.parse_args(
        [
            "--input",
            "data/FoF_R",
            "--thr",
            "0.3",
            "--min-particles",
            "100",
            "--nfiles",
            "2",
        ]
    )

    assert args.thr == pytest.approx(0.3)
    assert not hasattr(args, "mean_sep_factor")
    assert args.min_particles == 100
    assert args.nfiles == 2
    assert MST._default_output_dir(Path("FoF_R"), 0.3, 100) == Path(
        "output/FoF_R/MST/thr0.3_pN100"
    )


def test_mst_cli_rejects_removed_with_option():
    import MST

    with pytest.raises(SystemExit):
        MST.parse_args(
            ["--input", "data/FoF_R", "--with", "thr", "0.3", "1", "8"]
        )
    with pytest.raises(SystemExit):
        MST.parse_args(
            ["--input", "data/FoF_R", "--mean-sep-factor", "0.3"]
        )


def test_mst_particle_count_cutoff_is_lower_inclusive(tmp_path):
    import MST

    catalog_path = tmp_path / "FoF_R" / "resR0" / CATALOG_NAME
    rows = np.zeros((5, 98), dtype="<f4")
    rows[:, 0] = [20, 99, 100, 101, 102]
    rows[:, 1:4] = [[50, 0, 0], [60, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]]
    _write_catalog(catalog_path, rows)

    stats = MST.process_catalog_path(
        catalog_path,
        thr=0.1,
        box_size=100.0,
        grid_size=100,
        particle_mass=1.0,
        min_particles=100,
    )

    assert stats is not None
    assert stats.n_halos == 3
    np.testing.assert_array_equal(stats.node_count, [3.0])


def test_mst_pipeline_writes_ensemble_pdf_and_node_mass_plots(tmp_path):
    import MST

    input_dir = tmp_path / "FoF_R"
    for idx in range(2):
        rows = np.zeros((3, 98), dtype="<f4")
        rows[:, 0] = [1 + idx, 2 + idx, 4 + idx]
        rows[:, 1:4] = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
        _write_catalog(input_dir / f"resR{idx}" / CATALOG_NAME, rows)

    out_dir = MST.run_pipeline(
        input_dir,
        thr=0.1,
        nfiles=None,
        output_dir=tmp_path / "out",
        box_size=100.0,
        grid_size=100,
        particle_mass=10.0,
        plot_dpi=50,
        use_multiprocessing=False,
    )

    assert (out_dir / "MST_sphericity_pdf.png").is_file()
    assert (out_dir / "MST_triaxiality_pdf.png").is_file()
    assert (out_dir / "MST_mean_mass_by_node_count.png").is_file()
    assert (out_dir / "MST_mode_mass_by_node_count.png").is_file()
    assert (out_dir / "MST_max_mass_by_node_count.png").is_file()
    assert (out_dir / "MST_skeleton_alignment_mean_cos_by_node_count.png").is_file()


def test_spatial_tensor_props_do_not_encode_undefined_shapes_as_triaxiality_half():
    tensors = np.stack(
        [
            np.eye(3),
            np.diag([3.0, 2.0, 1.0]),
            np.diag([1.0, 1.0, 0.0]),
        ]
    ).reshape(-1, 9)

    triax, valid, _ = spatial._tensor_props_batch(tensors)

    np.testing.assert_array_equal(valid, [False, True, False])
    assert np.isnan(triax[0])
    assert triax[1] == pytest.approx(0.5)
    assert np.isnan(triax[2])


def test_projected_major_axis_rejects_direction_degenerate_projection():
    assert spatial._projected_major_axis(np.diag([2.0, 2.0, 1.0]), 0, 1) is None

    direction, variance = spatial._projected_major_axis(
        np.diag([3.0, 2.0, 1.0]), 0, 1
    )
    np.testing.assert_allclose(np.abs(direction), [1.0, 0.0])
    assert variance == pytest.approx(3.0)


def test_tweb_selection_excludes_nonfinite_rows():
    tide_evals = np.array(
        [
            [2.0e-11, 1.0e-11, np.nan],
            [2.0e-11, 1.0e-11, -2.0e-11],
            [2.0e-11, np.inf, 1.0e-11],
        ]
    )

    selected, l3_max = spatial._tweb_selection(tide_evals, 5.0e-12)

    np.testing.assert_array_equal(selected, [False, True, False])
    assert np.isfinite(l3_max) and l3_max > 0.0


def test_tweb_selection_keeps_positive_scale_for_zero_lambda3():
    selected, l3_max = spatial._tweb_selection(
        np.zeros((2, 3), dtype=float), -1.0e-12
    )

    np.testing.assert_array_equal(selected, [True, True])
    assert np.isfinite(l3_max) and l3_max > 0.0


def test_worker_task_computes_mst_only_for_requested_tensor(monkeypatch, tmp_path):
    class FakeCatalog:
        def __init__(self, mask=None):
            idx = np.array([0]) if mask is None else np.where(mask)[0]
            self.particles = np.array([100.0])[idx]
            self.positions = np.array([[0.0, 0.0, 0.0]], dtype=float)[idx]
            self.pos_lagrangian = np.array([[0.0, 0.0, 0.0]], dtype=float)[idx]
            eye = np.eye(3, dtype=float).reshape(1, 9)
            self.xx_flat = eye[idx]
            self.qq_flat = eye[idx]
            self.lambda_tide_catalog = np.zeros((len(idx), 3), dtype=float)

        def __len__(self):
            return len(self.particles)

        @property
        def shape(self):
            return (len(self), 98)

        def __getitem__(self, key):
            if isinstance(key, np.ndarray) and key.dtype == bool:
                return FakeCatalog(key)
            raise TypeError(key)

    calls = []

    captured_masses = []

    def fake_compute_mst_edges(pos, config, nhalo=None, verbose_label="", masses=None):
        calls.append(verbose_label.split()[-1])
        captured_masses.append(np.asarray(masses, dtype=float))
        return {1.0: None}

    monkeypatch.setattr(spatial, "_compute_mst_edges", fake_compute_mst_edges)
    monkeypatch.setattr(spatial, "make_3panel_plot_scatter", lambda *args, **kwargs: None)

    config = GlobalConfig(
        output_root=str(tmp_path),
        tensor_type="xx",
        num_slices=1,
        filament_method="MST",
    )

    assert spatial.worker_task(FakeCatalog(), 0, config, str(tmp_path))
    assert calls == ["xx"]
    np.testing.assert_allclose(captured_masses[0], [100.0 * config.particle_mass])


def test_component_catalog_records_orientation_invariant_component_shape_and_masses():
    config = GlobalConfig(box_size=100.0, num_slices=1)
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=float,
    )

    from scipy.sparse import csr_matrix

    mst = csr_matrix(
        (
            np.array([1.0, 1.0]),
            (np.array([0, 1]), np.array([1, 2])),
        ),
        shape=(3, 3),
    )
    catalog = spatial._component_catalog(
        pos,
        mst,
        np.zeros(3, dtype=int),
        {0: 3},
        config.box_size,
        config.num_slices,
        masses=np.array([1.0e12, 2.0e12, 2.0e12]),
    )

    row = catalog[0]
    assert row[1] == 3
    assert row[10] == pytest.approx(5.0e12 / 3.0)
    assert row[11] == pytest.approx(2.0e12)
    assert row[12] == pytest.approx(2.0e12)
    assert row[14] == pytest.approx(0.0)
    assert row[15] == pytest.approx(0.0)
    assert row[16] == pytest.approx(1.0)


def test_filament_statistics_plot_writes_shape_pdfs_and_nine_mass_plots(tmp_path):
    config = GlobalConfig(output_root=str(tmp_path), plot_dpi=50)
    catalog = [
        (
            0, 3, 2.0, 2.0, 0.0, 0.0, 1, 1, 1, 2.0,
            1.5e12, 2.0e12, 1.0e12, np.array([1.0e12, 1.5e12, 2.0e12]),
            0.0, 0.0, 1.0,
        ),
        (
            1, 5, 4.0, 4.0, 2.0, 1.0, 1, 1, 1, 4.0,
            2.5e12, 4.0e12, 2.0e12, np.array([2.0e12, 2.5e12, 4.0e12]),
            0.25, 0.5, 0.8,
        ),
    ]

    spatial.plot_filament_node_count_statistics(
        catalog,
        str(tmp_path),
        "synthetic",
        config,
    )

    names = {path.name for path in tmp_path.glob("synthetic_*.png")}
    assert "synthetic_pdf_node_count.png" in names
    assert {
        "synthetic_pdf_sphericity.png",
        "synthetic_pdf_intermediacy.png",
        "synthetic_pdf_triaxiality.png",
    }.issubset(names)
    expected_mass_plots = {
        f"synthetic_node_count_vs_{mass_stat}_mass_by_{shape_metric}.png"
        for mass_stat in ("mean", "mode", "max")
        for shape_metric in ("sphericity", "intermediacy", "triaxiality")
    }
    assert expected_mass_plots.issubset(names)


@pytest.mark.skip(reason="Per-file spatial projection rendering is disabled per user request")
def test_qq_only_render_does_not_claim_eulerian_tweb_overlay(monkeypatch, tmp_path):
    class FakeCatalog:
        particles = np.array([100.0])
        positions = np.array([[1.0, 1.0, 1.0]], dtype=float)
        pos_lagrangian = np.array([[2.0, 2.0, 2.0]], dtype=float)
        xx_flat = np.diag([3.0, 2.0, 1.0]).reshape(1, 9)
        qq_flat = xx_flat
        lambda_tide_catalog = np.array([[2.0e-11, 1.0e-11, -1.0e-11]])

        def __len__(self):
            return 1

        @property
        def shape(self):
            return (1, 98)

        def __getitem__(self, key):
            if isinstance(key, np.ndarray) and key.dtype == bool:
                return self
            raise TypeError(key)

    rendered = []
    monkeypatch.setattr(
        spatial,
        "make_3panel_plot_scatter",
        lambda *args, **kwargs: rendered.append(
            (args[4], Path(args[6]).name, args[9])
        ),
    )
    config = GlobalConfig(
        tensor_type="qq",
        num_slices=1,
        filament_method="T-web",
    )

    assert spatial.worker_task(FakeCatalog(), 0, config, str(tmp_path))

    assert len(rendered) == 1
    title, filename, nodes = rendered[0]
    assert "T-web" not in title
    assert "Tweb" not in filename
    assert "tweb" not in filename
    assert all(not panel_nodes for panel_nodes in nodes)


def test_spatial_output_estimate_skips_duplicate_single_slice_fullbox():
    assert spatial.estimated_pngs_per_file(
        GlobalConfig(num_slices=1, tensor_type="xx")
    ) == 0
    assert spatial.estimated_pngs_per_file(
        GlobalConfig(num_slices=2, tensor_type="xx")
    ) == 0
    assert spatial.estimated_pngs_per_file(
        GlobalConfig(num_slices=1, tensor_type="both")
    ) == 0


def test_spatial_output_suffix_records_render_defining_settings():
    config = GlobalConfig(
        slice_min_particles=40,
        num_slices=4,
        box_size=120.0,
        grid_size=512,
        line_length_mode="fixed",
        norm_line_length=2.5,
        filament_method="all",
        filament_tweb_th=7.5e-12,
    )

    suffix = spatial.spatial_output_suffix(config)

    assert "pN40" in suffix
    assert "ns4" in suffix
    assert "box120" in suffix
    assert "grid512" in suffix
    assert "thr0.5" in suffix
    assert "line-fixed2.5" in suffix
    assert "tweb7.5e-12" in suffix


def test_spatial_catalog_suffix_excludes_render_only_settings():
    base = GlobalConfig(
        slice_min_particles=40,
        num_slices=4,
        box_size=120.0,
        grid_size=512,
        line_length_mode="uniform",
        filament_method="MST",
    )
    render_variant = GlobalConfig(
        slice_min_particles=40,
        num_slices=4,
        box_size=120.0,
        grid_size=512,
        line_length_mode="fixed",
        norm_line_length=2.5,
        filament_method="all",
        filament_tweb_th=7.5e-12,
    )

    assert spatial.spatial_catalog_suffix(base) == spatial.spatial_catalog_suffix(
        render_variant
    )
    assert spatial.spatial_output_suffix(base) != spatial.spatial_output_suffix(
        render_variant
    )


def test_spatial_catalog_suffix_tracks_mst_threshold_but_not_render_only_settings():
    base = GlobalConfig(
        slice_min_particles=40,
        filament_mst_dist=-1.0,
        filament_mst_thr=0.5,
        line_length_mode="uniform",
    )
    threshold_variant = dataclasses.replace(base, filament_mst_thr=0.3)
    render_variant = dataclasses.replace(
        base,
        line_length_mode="fixed",
        norm_line_length=2.5,
        filament_tweb_th=7.5e-12,
    )

    assert spatial.spatial_catalog_suffix(base) != spatial.spatial_catalog_suffix(
        threshold_variant
    )
    assert spatial.spatial_catalog_suffix(base) == spatial.spatial_catalog_suffix(
        render_variant
    )


def test_spatial_standalone_dry_run_validates_every_data_dir(monkeypatch, tmp_path):
    class FakeParser:
        def parse_args(self):
            return type("Args", (), {"dry_run": True})()

    config_e = GlobalConfig(
        data_dir=str(tmp_path / "FoF_E"),
        data_prefix="resE",
        output_root=str(tmp_path / "output"),
        num_files=1,
        num_workers=1,
    )
    config_r = GlobalConfig(
        data_dir=str(tmp_path / "FoF_R"),
        data_prefix="resR",
        output_root=str(tmp_path / "output"),
        num_files=1,
        num_workers=1,
    )
    calls = []

    monkeypatch.setattr(spatial, "setup_common_argparse", lambda description: FakeParser())
    monkeypatch.setattr(spatial, "get_global_config", lambda args: config_e)
    monkeypatch.setattr(
        spatial,
        "get_configs_from_args",
        lambda args: [config_e, config_r],
        raising=False,
    )

    import integrity_validation

    monkeypatch.setattr(
        integrity_validation,
        "run_integrity_validation",
        lambda configs: calls.append(configs) or True,
    )
    monkeypatch.setattr(
        spatial,
        "Pool",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dry-run must exit before creating a worker pool")
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        spatial.main()

    assert exc_info.value.code == 0
    assert calls == [[config_e, config_r]]


def test_unified_pipeline_skips_disabled_spatial_projection_worker(monkeypatch):
    import run_pipeline

    class FakeCatalog:
        particles = np.array([100.0])

    monkeypatch.setattr(run_pipeline, "read_catalog_data", lambda fi, config: FakeCatalog())
    monkeypatch.setattr(run_pipeline.HMF_Plot, "worker_task", lambda *args: "hmf")
    monkeypatch.setattr(run_pipeline.halo_shape, "worker_task", lambda *args: "shape")

    _, results = run_pipeline.process_single_file(0, GlobalConfig())

    assert not hasattr(run_pipeline, "spatial_slices_projection")
    assert results["SpatialSlices"] is None
    assert results["HMF"] == "hmf"
    assert results["HaloShape"] == "shape"


@pytest.mark.skip(reason="Per-file MST CSV export is disabled per user request")
def test_mst_component_csv_uses_catalog_suffix_and_mpc_per_h_units(
    monkeypatch, tmp_path
):
    class FakeCatalog:
        particles = np.array([100.0])
        positions = np.array([[0.0, 0.0, 0.0]], dtype=float)
        pos_lagrangian = np.array([[0.0, 0.0, 0.0]], dtype=float)
        xx_flat = np.eye(3, dtype=float).reshape(1, 9)
        qq_flat = xx_flat
        lambda_tide_catalog = np.zeros((1, 3), dtype=float)

        def __len__(self):
            return 1

        @property
        def shape(self):
            return (1, 98)

        def __getitem__(self, key):
            if isinstance(key, np.ndarray) and key.dtype == bool:
                return self
            raise TypeError(key)

    catalog = [(0, 3, 1.0, 0.5, 0.5, 0.5, 1, 1, 1, 2.0)]
    payload = {
        "edges": np.empty((0, 6)),
        "sizes": np.empty(0),
        "comp_ids": np.empty(0, dtype=int),
        "catalog": catalog,
    }
    monkeypatch.setattr(
        spatial,
        "_compute_mst_edges",
        lambda *args, **kwargs: {1.0: payload},
    )
    monkeypatch.setattr(
        spatial, "make_3panel_plot_scatter", lambda *args, **kwargs: None
    )
    config = GlobalConfig(
        tensor_type="xx",
        num_slices=1,
        line_length_mode="fixed",
        norm_line_length=2.5,
        filament_method="all",
        filament_tweb_th=7.5e-12,
    )

    assert spatial.worker_task(FakeCatalog(), 0, config, str(tmp_path))

    csv_path = next(tmp_path.rglob("mst_components_*.csv"))
    assert "line-" not in csv_path.name
    assert "tweb" not in csv_path.name
    header = csv_path.read_text().splitlines()[0]
    assert "diameter_mpc_per_h" in header
    assert "extent_x_mpc_per_h" in header
    assert "total_edge_len_mpc_per_h" in header


def test_spatial_numeric_token_does_not_collapse_distinct_mst_thresholds():
    assert spatial._numeric_token(2.004) != spatial._numeric_token(2.005)


@pytest.mark.parametrize(
    "module_name",
    ["HMF_Plot", "Halo_Shape", "Spatial_Slices_Projection", "TpCF", "MST"],
)
def test_visualization_modules_configure_matplotlib_cache_before_import(module_name):
    env = os.environ.copy()
    env.pop("MPLCONFIGDIR", None)
    env["PYTHONPATH"] = str(ROOT)

    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "Matplotlib created a temporary cache directory" not in proc.stderr
    assert "not a writable directory" not in proc.stderr


def test_tpcf_single_realization_scatter_is_undefined():
    mean, scatter, support = tpcf._nan_mean_scatter(
        np.array([[1.5, np.nan]], dtype=float)
    )

    np.testing.assert_allclose(mean[0], 1.5)
    assert np.isnan(scatter[0])
    assert np.isnan(mean[1]) and np.isnan(scatter[1])
    np.testing.assert_array_equal(support, [1, 0])


def test_tpcf_output_suffix_records_particle_selection():
    suffix = tpcf.tpcf_output_suffix(
        GlobalConfig(min_particles=40, random_seed=17),
        pbc=True,
        random_n=3000,
        approx_dr=True,
    )

    assert "pN40" in suffix
    assert "L100" in suffix
    assert "g256" in suffix
    assert "PBC" in suffix
    assert "rN3000" in suffix
    assert "seed17" in suffix
    assert "approxDR" in suffix
    assert tpcf.tpcf_selection_label(GlobalConfig(min_particles=40)) == r"$N_p \geq 40$"
    assert tpcf.tpcf_selection_label(GlobalConfig(min_particles=0)) == "All catalog halos"


def test_tpcf_output_suffix_tracks_coordinate_scaling():
    base = GlobalConfig(tpcf_r_max=20.0)

    assert tpcf.tpcf_output_suffix(base, True, 100) != tpcf.tpcf_output_suffix(
        dataclasses.replace(base, box_size=120.0), True, 100
    )
    assert tpcf.tpcf_output_suffix(base, True, 100) != tpcf.tpcf_output_suffix(
        dataclasses.replace(base, grid_size=512), True, 100
    )


def test_tpcf_pbc_names_and_rr_cache_use_effective_radial_range(tmp_path):
    base = GlobalConfig(
        output_root=str(tmp_path),
        box_size=100.0,
        tpcf_r_max=100.0,
    )
    wider_request = dataclasses.replace(base, tpcf_r_max=173.3)

    base_edges, _ = tpcf.get_binning(base, pbc=True)
    wider_edges, _ = tpcf.get_binning(wider_request, pbc=True)
    np.testing.assert_array_equal(base_edges, wider_edges)
    assert base_edges[-1] == pytest.approx(50.0)

    base_suffix = tpcf.tpcf_output_suffix(base, True, 500_000)
    wider_suffix = tpcf.tpcf_output_suffix(wider_request, True, 500_000)
    assert base_suffix == wider_suffix
    assert "rmax50" in base_suffix

    assert tpcf.get_rr_paths(base, True, 500_000) == tpcf.get_rr_paths(
        wider_request, True, 500_000
    )


def test_tpcf_names_do_not_collapse_distinct_effective_bin_edges(tmp_path):
    base = GlobalConfig(output_root=str(tmp_path), tpcf_r_max=20.0)
    shifted = dataclasses.replace(base, tpcf_r_max=20.000001)
    base_edges, _ = tpcf.get_binning(base, pbc=True)
    shifted_edges, _ = tpcf.get_binning(shifted, pbc=True)
    assert not np.array_equal(base_edges, shifted_edges)

    assert tpcf.tpcf_output_suffix(
        base, True, 100
    ) != tpcf.tpcf_output_suffix(shifted, True, 100)
    assert tpcf.get_rr_paths(base, True, 100) != tpcf.get_rr_paths(
        shifted, True, 100
    )


def test_tpcf_overlay_rejects_mixed_geometry_or_selection():
    base = GlobalConfig(min_particles=20)

    with pytest.raises(ValueError, match="min_particles"):
        tpcf.validate_tpcf_overlay_configs(
            [base, dataclasses.replace(base, min_particles=40)], pbc=True
        )
    with pytest.raises(ValueError, match="box_size"):
        tpcf.validate_tpcf_overlay_configs(
            [base, dataclasses.replace(base, box_size=200.0)], pbc=True
        )


@pytest.mark.parametrize(
    ("updates", "pbc", "message"),
    [
        ({"tpcf_r_min": 0.0}, False, "tpcf_r_min"),
        ({"tpcf_r_min": 5.0, "tpcf_r_max": 5.0}, False, "tpcf_r_max"),
        ({"tpcf_log_bin_step": 0.0}, False, "tpcf_log_bin_step"),
        ({"box_size": 100.0, "tpcf_r_min": 50.0}, True, "box_size / 2"),
    ],
)
def test_tpcf_binning_defensively_rejects_mutated_nonphysical_ranges(
    updates, pbc, message
):
    config = GlobalConfig()
    for name, value in updates.items():
        setattr(config, name, value)

    with pytest.raises(ValueError, match=message):
        tpcf.get_binning(config, pbc=pbc)


@pytest.mark.parametrize("pbc", [True, False])
def test_tpcf_binning_respects_requested_upper_bound(pbc):
    config = GlobalConfig(
        box_size=100.0,
        tpcf_r_min=0.5,
        tpcf_r_max=20.0,
        tpcf_log_bin_step=0.05,
    )

    edges, centers = tpcf.get_binning(config, pbc=pbc)

    assert edges[0] == pytest.approx(0.5)
    assert edges[-1] == pytest.approx(20.0)
    assert np.all(np.diff(edges) > 0.0)
    assert len(centers) == len(edges) - 1


def test_rr_requires_at_least_two_random_points(tmp_path):
    config = GlobalConfig(output_root=str(tmp_path), num_workers=1)

    with pytest.raises(ValueError, match="random_n"):
        tpcf.generate_rr(config, pbc=True, random_n=1)


def test_dd_cache_round_trip_and_same_size_source_mutation_rejection(tmp_path):
    catalog_path = tmp_path / "FoF_R" / "resR0" / CATALOG_NAME
    rows = np.zeros((5, 98), dtype="<f4")
    rows[:, 0] = [20, 25, 40, 60, 100]
    rows[:, 1:4] = [
        [1, 1, 1],
        [4, 1, 1],
        [10, 1, 1],
        [250, 1, 1],
        [128, 128, 128],
    ]
    _write_catalog(catalog_path, rows)
    config = GlobalConfig(
        data_dir=str(tmp_path / "FoF_R"),
        data_prefix="resR",
        output_root=str(tmp_path / "output"),
        num_files=1,
        min_particles=20,
    )
    edges, _ = tpcf.get_binning(config, pbc=True)

    cache_path = tpcf.compute_dd_cache_entry(0, config, True, edges)
    loaded = tpcf.load_valid_dd_counts(0, config, True, edges)
    positions = rows[:, 1:4].astype(np.float64) * config.coord_scale
    positions %= config.box_size
    expected = auto_pair_counts(positions, edges, boxsize=config.box_size)

    assert cache_path.startswith(tpcf.get_dd_cache_dir(config, True, edges))
    np.testing.assert_array_equal(loaded, expected)

    original_mtime_ns = catalog_path.stat().st_mtime_ns
    rows[1, 1] += 0.25
    _write_catalog(catalog_path, rows)
    os.utime(catalog_path, ns=(original_mtime_ns, original_mtime_ns))

    assert tpcf.load_valid_dd_counts(0, config, True, edges) is None


def test_dd_cache_rejects_selection_change_and_count_corruption(tmp_path):
    catalog_path = tmp_path / "FoF_R" / "resR0" / CATALOG_NAME
    rows = np.zeros((4, 98), dtype="<f4")
    rows[:, 0] = [20, 30, 40, 50]
    rows[:, 1:4] = [[1, 1, 1], [3, 1, 1], [8, 1, 1], [20, 1, 1]]
    _write_catalog(catalog_path, rows)
    config = GlobalConfig(
        data_dir=str(tmp_path / "FoF_R"),
        data_prefix="resR",
        output_root=str(tmp_path / "output"),
        num_files=1,
        min_particles=20,
    )
    edges, _ = tpcf.get_binning(config, pbc=False)
    cache_path = Path(tpcf.compute_dd_cache_entry(0, config, False, edges))

    changed_cut = dataclasses.replace(config, min_particles=40)
    assert tpcf.load_valid_dd_counts(0, changed_cut, False, edges) is None

    with np.load(cache_path, allow_pickle=False) as cached:
        counts = np.asarray(cached["counts"]).copy()
        metadata = np.asarray(cached["metadata"]).copy()
    counts[0] += 1
    np.savez_compressed(cache_path, counts=counts, metadata=metadata)

    assert tpcf.load_valid_dd_counts(0, config, False, edges) is None


def test_rr_cache_rejects_same_shape_count_corruption(tmp_path):
    config = GlobalConfig(
        output_root=str(tmp_path / "output"),
        num_workers=1,
        random_seed=7,
        tpcf_r_min=0.5,
        tpcf_r_max=20.0,
    )
    random_n = 32
    _, counts_path, _ = tpcf.generate_rr(config, pbc=True, random_n=random_n)
    expected_counts = np.load(counts_path).copy()
    corrupted = expected_counts.copy()
    corrupted[0] += 1
    np.save(counts_path, corrupted)

    tpcf.generate_rr(config, pbc=True, random_n=random_n)

    np.testing.assert_array_equal(np.load(counts_path), expected_counts)


def test_rr_generation_does_not_mutate_global_numpy_rng(tmp_path):
    config = GlobalConfig(
        output_root=str(tmp_path / "output"),
        num_workers=1,
        random_seed=11,
        tpcf_r_min=0.5,
        tpcf_r_max=10.0,
    )
    np.random.seed(1234)
    expected = np.random.random(4)
    np.random.seed(1234)

    tpcf.generate_rr(config, pbc=True, random_n=16)
    actual = np.random.random(4)

    np.testing.assert_array_equal(actual, expected)


def test_hmf_populated_xlim_uses_all_datasets():
    centers = np.array([10.0, 100.0, 1000.0])
    means = [
        np.array([0.0, 2.0, 0.0]),
        np.array([1.0, 0.0, 3.0]),
    ]

    assert hmf.populated_mass_limits(means, centers, (1.0, 1.0e4)) == pytest.approx(
        (10.0 / 1.5, 1000.0 * 1.5)
    )


def test_hmf_single_realization_scatter_is_undefined():
    mean, scatter = hmf.ensemble_mean_scatter(
        np.array([[1.0, 0.0]], dtype=float)
    )

    np.testing.assert_array_equal(mean, [1.0, 0.0])
    assert np.isnan(scatter).all()


def test_hmf_overlay_rejects_mixed_mass_bins():
    base = GlobalConfig(hmf_logm_min=10.0, hmf_logm_max=16.0)
    shifted = dataclasses.replace(base, hmf_logm_min=10.5, hmf_logm_max=16.5)

    with pytest.raises(ValueError, match="hmf_logm_min"):
        hmf.validate_hmf_overlay_configs([base, shifted])


def test_hmf_reference_import_failure_falls_back_to_single_panel(
    monkeypatch, tmp_path
):
    config = GlobalConfig(output_root=str(tmp_path), plot_dpi=60)
    n_bins = len(hmf.get_mass_bin_edges(config)) - 1
    datasets = [
        ("synthetic", np.ones((2, n_bins)), 2, 2 * n_bins, config),
    ]
    real_import = builtins.__import__

    def import_without_colossus(name, *args, **kwargs):
        if name.startswith("colossus"):
            raise ImportError("simulated missing optional dependency")
        return real_import(name, *args, **kwargs)

    saved_axis_counts = []
    monkeypatch.setattr(builtins, "__import__", import_without_colossus)
    monkeypatch.setattr(
        hmf.plt,
        "savefig",
        lambda *args, **kwargs: saved_axis_counts.append(len(hmf.plt.gcf().axes)),
    )

    hmf.plot_ensemble_multi(datasets, config, draw_reference=True)

    assert saved_axis_counts == [1]


def test_shape_overlay_rejects_mixed_bins_or_selection():
    base = GlobalConfig(shape_min_particles=100)

    with pytest.raises(ValueError, match="shape_logm_min"):
        shape.validate_shape_overlay_configs(
            [base, dataclasses.replace(base, shape_logm_min=12.0)]
        )
    with pytest.raises(ValueError, match="shape_min_particles"):
        shape.validate_shape_overlay_configs(
            [base, dataclasses.replace(base, shape_min_particles=200)]
        )


def test_halo_shape_both_mode_uses_each_tensor_valid_sample_not_intersection():
    valid = np.diag([1.0, 2.0, 3.0]).reshape(1, 9)
    invalid = np.diag([1.0, 1.0, 0.0]).reshape(1, 9)

    class FakeCatalog:
        def __init__(self, mask=None):
            idx = np.arange(2) if mask is None else np.where(mask)[0]
            self.particles = np.array([100.0, 100.0])[idx]
            self.xx_flat = np.concatenate([valid, invalid], axis=0)[idx]
            self.qq_flat = np.concatenate([invalid, valid], axis=0)[idx]

        def __len__(self):
            return len(self.particles)

        def __getitem__(self, key):
            if isinstance(key, np.ndarray) and key.dtype == bool:
                return FakeCatalog(key)
            raise TypeError(key)

    result = shape.worker_task(
        FakeCatalog(),
        0,
        GlobalConfig(particle_mass=1.0e10, shape_min_particles=100),
        "both",
    )

    assert result is not None
    assert result["hist_xx_s"].sum() == pytest.approx(1.0)
    assert result["hist_qq_s"].sum() == pytest.approx(1.0)


def test_halo_shape_both_mode_handles_one_sided_valid_tensor_sample():
    valid = np.diag([1.0, 2.0, 3.0]).reshape(1, 9)
    invalid = np.diag([1.0, 1.0, 0.0]).reshape(1, 9)

    class FakeCatalog:
        particles = np.array([100.0])
        xx_flat = invalid
        qq_flat = valid

        def __len__(self):
            return len(self.particles)

        def __getitem__(self, key):
            if isinstance(key, np.ndarray) and key.dtype == bool:
                return self
            raise TypeError(key)

    result = shape.worker_task(
        FakeCatalog(),
        0,
        GlobalConfig(particle_mass=1.0e10, shape_min_particles=100),
        "both",
    )

    assert result is not None
    assert result["hist_xx_s"].sum() == pytest.approx(0.0)
    assert result["hist_qq_s"].sum() == pytest.approx(1.0)
    assert np.isnan(result["mean_xx_s"]).all()


def test_halo_shape_standalone_dry_run_validates_and_exits(monkeypatch, tmp_path):
    class FakeParser:
        def add_argument(self, *args, **kwargs):
            return None

        def parse_args(self):
            return type(
                "Args",
                (),
                {"dry_run": True, "tensor": "both", "draw_median": False},
            )()

    config = GlobalConfig(output_root=str(tmp_path), num_files=1, num_workers=1)
    calls = []
    monkeypatch.setattr(shape, "setup_common_argparse", lambda description: FakeParser())
    monkeypatch.setattr(shape, "get_configs_from_args", lambda args: [config])

    import integrity_validation

    monkeypatch.setattr(
        integrity_validation,
        "run_integrity_validation",
        lambda configs: calls.append(configs) or True,
    )
    monkeypatch.setattr(
        shape,
        "Pool",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dry-run must exit before creating a worker pool")
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        shape.main()

    assert exc_info.value.code == 0
    assert calls == [[config]]
