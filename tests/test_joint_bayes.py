import types

import numpy as np
import xarray as xr
import numpyro
import pytest
from numpyro.handlers import seed, trace

from snia_rise.analysis.x1_joint import (
    OUTCOME_NAMES as PLOT_OUTCOME_NAMES,
    broken_linear_table,
    joint_information_criteria,
    outcome_view,
    slope_change_samples,
    xbrk_normal_prior,
    xbrk_summary,
)
from ztf_dr2_broken_bayes import (
    OUTCOME_NAMES as MODEL_OUTCOME_NAMES,
    hierarchical_joint_broken_linear_model,
    hierarchical_joint_linear_model,
)


def _dummy_data():
    rng = np.random.default_rng(1)
    x = np.linspace(-2.0, 2.0, 12)
    x_err = np.full(12, 0.05)
    y_mean = np.stack(
        [1.0 + 0.2 * x + 0.5 * np.maximum(x - 0.2, 0) + rng.normal(0, 0.2, 12)]
        * 3
    )
    y_err = np.full((3, 12), 0.2)
    return x, x_err, y_mean, y_err


def test_joint_models_use_one_scalar_xb_and_three_outcomes():
    x, x_err, y_mean, y_err = _dummy_data()
    with seed(rng_seed=0):
        tr = trace(hierarchical_joint_broken_linear_model).get_trace(
            x_mean=x, x_err=x_err, y_mean=y_mean, y_err=y_err
        )
    assert tr["xb"]["value"].shape == ()
    assert tr["beta0"]["value"].shape == (3,)
    assert tr["beta1"]["value"].shape == (3,)
    assert tr["beta2"]["value"].shape == (3,)
    assert tr["y_true"]["value"].shape == (3, 12)

    with seed(rng_seed=0):
        tr_lin = trace(hierarchical_joint_linear_model).get_trace(
            x_mean=x, x_err=x_err, y_mean=y_mean, y_err=y_err
        )
    assert "xb" not in tr_lin
    assert tr_lin["beta1"]["value"].shape == (3,)


def test_joint_information_criteria_counts_and_signs():
    data = np.ones((2, 3, 3, 4)) * 0.5
    ll = xr.DataArray(data, dims=("chain", "draw", "obs_y_dim_0", "obs_y_dim_1"))
    idata = types.SimpleNamespace(log_likelihood={"obs_y": ll})
    ic = joint_information_criteria(idata, idata)
    assert ic.n_obs == 12
    assert ic.loglik_linear == 6.0
    assert ic.delta_bic == pytest.approx((14 - 18) * np.log(12))
    assert ic.delta_aic == pytest.approx(2 * (14 - 18))


def test_joint_interval_helpers():
    n = 100
    xb = np.linspace(0.1, 0.9, n).reshape(2, 50)
    beta1 = np.linspace(1.0, 2.0, n).reshape(2, 50, 1).repeat(3, axis=2)
    beta2 = np.linspace(0.0, 0.5, n).reshape(2, 50, 1).repeat(3, axis=2)
    posterior = xr.Dataset(
        {
            "xb": (("chain", "draw"), xb),
            "beta1": (("chain", "draw", "outcome"), beta1),
            "beta2": (("chain", "draw", "outcome"), beta2),
        },
        coords={"outcome": ["alpha_r", "alpha_g_r", "t_rise"]},
    )
    idata = types.SimpleNamespace(posterior=posterior)

    med, lo, hi = xbrk_summary(idata)
    assert 0.1 < lo < med < hi < 0.9
    med2, sd = xbrk_normal_prior(idata)
    assert med2 == med
    assert sd > 0
    change = slope_change_samples(idata, "alpha_r")
    assert change.shape == (100,)
    assert np.allclose(change, beta1[:, :, 1].ravel() - beta2[:, :, 1].ravel())


def test_joint_broken_model_supports_any_outcome_count():
    x, x_err, y_mean, y_err = _dummy_data()
    for n_outcome in (2, 4):
        y = np.resize(y_mean, (n_outcome, y_mean.shape[1]))
        yerr = np.resize(y_err, (n_outcome, y_err.shape[1]))
        with seed(rng_seed=0):
            tr = trace(hierarchical_joint_broken_linear_model).get_trace(
                x_mean=x, x_err=x_err, y_mean=y, y_err=yerr
            )
        assert tr["xb"]["value"].shape == ()
        assert tr["beta0"]["value"].shape == (n_outcome,)
        assert tr["beta1"]["value"].shape == (n_outcome,)
        assert tr["beta2"]["value"].shape == (n_outcome,)
        assert tr["y_true"]["value"].shape == (n_outcome, x.size)


def test_outcome_view_keeps_one_outcome_of_joint_posterior():
    posterior = xr.Dataset(
        {
            "beta0": (("chain", "draw", "outcome"), np.ones((2, 3, 2))),
            "xb": (("chain", "draw"), np.zeros((2, 3))),
        },
        coords={"outcome": ["first", "second"]},
    )
    idata = types.SimpleNamespace(posterior=posterior)
    view = outcome_view(idata, "second")
    assert view.posterior["beta0"].dims == ("chain", "draw")
    assert view.posterior["xb"].dims == ("chain", "draw")


def test_three_outcome_display_order():
    expected = ("alpha_r", "alpha_g_r", "t_rise")
    assert PLOT_OUTCOME_NAMES == expected
    assert MODEL_OUTCOME_NAMES == expected


def test_broken_linear_table_has_shared_xbrk_and_sigma_int():
    shape = (2, 3, 3)
    posterior = xr.Dataset(
        {
            "beta0": (("chain", "draw", "outcome"), np.zeros(shape)),
            "beta1": (("chain", "draw", "outcome"), np.ones(shape)),
            "beta2": (("chain", "draw", "outcome"), np.zeros(shape)),
            "sigma": (("chain", "draw", "outcome"), np.ones(shape)),
            "nu": (("chain", "draw", "outcome"), np.ones(shape)),
            "xb": (("chain", "draw"), np.full((2, 3), 0.25)),
        },
        coords={"outcome": ["alpha_r", "alpha_g_r", "t_rise"]},
    )
    text = broken_linear_table(
        types.SimpleNamespace(posterior=posterior),
        caption="caption",
        label="tab:test",
    )
    assert r"\sigma_\mathrm{int}" in text
    assert r"\epsilon" not in text
    assert text.count(r"\multicolumn{3}{c}") == 1
    assert r"$x_\mathrm{brk}$" in text
    assert (
        text.index(r"\colhead{$\alpha_r$}")
        < text.index(r"\colhead{$\alpha_g - \alpha_r$}")
        < text.index(r"\colhead{$t_\mathrm{rise}\,[\mathrm{day}]$}")
    )
