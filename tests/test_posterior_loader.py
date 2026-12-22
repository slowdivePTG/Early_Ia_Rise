from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr

from snia_rise.model.lightcurve import SNLightCurveLib
from snia_rise.posterior import (
    SUMMARY_VARIABLES,
    load_posterior,
    object_ids_sidecar_path,
)
from snia_rise.ztf_lc import SampleConfig, posterior_file_path


def _toy_dataset(with_obj_id: bool = True) -> xr.Dataset:
    rng = np.random.default_rng(0)
    shape = (2, 3, 4, 2)
    t_rise = rng.normal(18.0, 1.0, (2, 3, 4)).astype("float32")
    alpha_0 = rng.uniform(1.3, 3.0, shape).astype("float32")
    Aprime = rng.uniform(20.0, 60.0, shape).astype("float32")
    log_Aprime = np.log(Aprime).astype("float32")

    ds = xr.Dataset(
        {
            "t_rise": (("chain", "draw", "obj"), t_rise),
            "alpha_0": (("chain", "draw", "obj", "filt"), alpha_0),
            "Aprime": (("chain", "draw", "obj", "filt"), Aprime),
            "log_Aprime": (("chain", "draw", "obj", "filt"), log_Aprime),
            "mean_t_rise": (("chain", "draw"), t_rise.mean(axis=-1)),
            "sigma_t_rise": (("chain", "draw"), t_rise.std(axis=-1, ddof=1)),
            "mean_alpha_0": (("chain", "draw", "filt"), alpha_0.mean(axis=-2)),
            "sigma_alpha_0": (("chain", "draw", "filt"), alpha_0.std(axis=-2, ddof=1)),
            "Corr": (
                ("chain", "draw", "mvn_dim_0", "mvn_dim_1"),
                np.broadcast_to(np.eye(3, dtype="float32"), (2, 3, 3, 3)).copy(),
            ),
        },
        coords={
            "chain": np.arange(2),
            "draw": np.arange(3),
            "obj": np.arange(4),
            "filt": np.arange(2),
        },
    )
    if with_obj_id:
        ds = ds.assign_coords(obj_id=("obj", np.array(["SN_A", "SN_B", "SN_C", "SN_D"])))
    return ds


def test_posterior_file_path_matches_existing_filename_notation() -> None:
    cfg = SampleConfig(source="DR2", volume_complete=True)
    assert posterior_file_path(cfg, 0.30) == Path(
        "data/ztf_snia_dr2/results/frac30_power_law/"
        "post_sample_hierarchical_mvn_volume_complete.nc"
    )

    cfg = SampleConfig(
        source="DR2",
        volume_complete=True,
        early_coverage=True,
        baseline_coverage=True,
        sn_type="03fg",
    )
    assert posterior_file_path(
        cfg, 0.4, sampling_model="unpooled", pop_prior_config="mvn_prior"
    ).name == (
        "post_sample_unpooled_pop_prior_mvn_prior_volume_complete_early_baseline_03fg.nc"
    )

    cfg = SampleConfig(
        source="DR2", volume_complete=True, x1_subsample="x1lo_cut0p2"
    )
    assert posterior_file_path(cfg, 0.30).name == (
        "post_sample_hierarchical_mvn_volume_complete_x1lo_cut0p2.nc"
    )


def test_loader_reads_only_core_ids_and_does_not_build_lightcurves(tmp_path) -> None:
    ds = _toy_dataset()
    path = tmp_path / "toy_posterior.nc"
    ds.to_netcdf(path)

    with patch("snia_rise.ztf_lc.ZTFIaDR2", side_effect=AssertionError("must not load LCs")):
        lib = load_posterior(
            path=path,
            ztfid_lib=["SN_C", "SN_A"],
            variables=("t_rise", "alpha_0", "Aprime"),
        )

    assert lib.post_sample.sizes["obj"] == 2
    assert lib.ztfid_lib == ["SN_A", "SN_C"]  # file order, not request order
    np.testing.assert_array_equal(lib.post_sample["obj_id"].values, ["SN_A", "SN_C"])
    assert "log_Aprime" not in lib.post_sample
    assert "t_thresh" in lib.post_sample and "t_from_thresh" in lib.post_sample

    expected = (
        ds["t_rise"].isel(obj=[0, 2])
        - 10 ** (
            (np.log10(2.5) - np.log10(ds["Aprime"].isel(obj=[0, 2])))
            / ds["alpha_0"].isel(obj=[0, 2])
        )
        * 8.0
    )
    np.testing.assert_allclose(lib.post_sample["t_from_thresh"].values, expected.values)
    np.testing.assert_allclose(
        lib.post_sample["mean_t_rise"].values,
        ds["t_rise"].isel(obj=[0, 2]).mean("obj").values,
    )


def test_subset_rebuilds_aggregates_and_matches_direct_loader(tmp_path) -> None:
    path = tmp_path / "toy_posterior.nc"
    _toy_dataset().to_netcdf(path)

    full = load_posterior(path=path, variables=("t_rise", "alpha_0", "Aprime"))
    sub = full.subset(mask=np.array([True, False, True, False]))
    direct = load_posterior(path=path, ztfid_lib=sub.ztfid_lib)

    assert sub.post_sample.sizes["obj"] == 2
    assert sub.ztfid_lib == ["SN_A", "SN_C"]
    np.testing.assert_array_equal(sub.post_sample["obj_id"].values, sub.ztfid_lib)
    for name in sub.post_sample.data_vars:
        np.testing.assert_allclose(sub.post_sample[name].values, direct.post_sample[name].values)


def test_id_subset_requires_obj_id_or_sidecar(tmp_path) -> None:
    path = tmp_path / "toy_no_ids.nc"
    _toy_dataset(with_obj_id=False).to_netcdf(path)
    try:
        load_posterior(path=path, ztfid_lib=["SN_A", "SN_B"])
    except ValueError as exc:
        assert "obj_id" in str(exc)
    else:
        raise AssertionError("missing obj_id should fail for an ID subset")

    object_ids_sidecar_path(path).write_text('["SN_A", "SN_B", "SN_C", "SN_D"]')
    lib = load_posterior(path=path, ztfid_lib=["SN_B", "SN_C"])
    assert lib.ztfid_lib == ["SN_B", "SN_C"]
    assert lib.post_sample.sizes["obj"] == 2


def test_summary_only_loader_supports_posterior_predictive(tmp_path) -> None:
    path = tmp_path / "toy_summary.nc"
    _toy_dataset().to_netcdf(path)
    lib = load_posterior(path=path, variables=SUMMARY_VARIABLES, decode=False)
    pp = lib.generate_posterior_predictive(n_total=10, rng_seed=42)
    assert pp.sizes == {"sample": 10, "filt": 2}
    assert "t_rise" in pp and "alpha_0" in pp


def test_save_post_sample_adds_object_ids(tmp_path) -> None:
    ds = _toy_dataset(with_obj_id=False).drop_vars("Corr")
    lib = SNLightCurveLib()
    lib.post_sample = ds
    lib.ztfid_lib = ["SN_A", "SN_B", "SN_C", "SN_D"]
    lib.pop_prior = ""
    path = tmp_path / "saved.nc"
    lib.save_post_sample(str(path))
    with xr.open_dataset(path) as saved:
        np.testing.assert_array_equal(
            saved["obj_id"].values, ["SN_A", "SN_B", "SN_C", "SN_D"]
        )


def test_snlightcurve_has_drop_nuisances_helper() -> None:
    from snia_rise.model.lightcurve import SNLightCurve

    ds = xr.Dataset(
        {
            "t_rise": ("obj", np.array([15.0, 18.0])),
            "nuisance_raw": ("obj", np.array([1.0, 2.0])),
        }
    )
    out = SNLightCurve.drop_nuisances(ds)
    assert "t_rise" in out
    assert "nuisance_raw" not in out
