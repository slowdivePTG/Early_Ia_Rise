import json

import numpy as np
import pytest

from snia_rise import segmented as segmented_module
from snia_rise.segmented import (
    BreakComparison,
    DaviesTest,
    Estimate,
    LinearFit,
    SegmentedFit,
    check_backend,
    fit_segmented,
    load_comparison,
)


BACKEND = check_backend()
requires_backend = pytest.mark.skipif(
    not BACKEND.available, reason="R segmented backend is unavailable"
)


def _break_data():
    rng = np.random.default_rng(2)
    x = np.linspace(-3.0, 3.0, 100)
    y = 2.0 + 0.2 * x + 0.8 * np.maximum(x - 0.4, 0.0)
    y = y + rng.normal(0.0, 0.25, x.size)
    return x, y


def _comparison_without_r():
    linear = LinearFit(
        intercept=Estimate(2.0, 0.1, 1.8, 2.2),
        slope=Estimate(0.2, 0.05, 0.1, 0.3),
        sigma=0.25,
        n=100,
        df_residual=98,
        loglik=-10.0,
        bic=25.0,
        aic=20.0,
        covariance=np.diag([0.01, 0.0025]),
        ci_level=0.95,
        intrinsic_scatter=0.3,
    )
    broken = SegmentedFit(
        intercept=Estimate(2.0, 0.1, 1.8, 2.2),
        slope_left=Estimate(0.2, 0.05, 0.1, 0.3),
        slope_right=Estimate(1.0, 0.05, 0.9, 1.1),
        slope_change=Estimate(0.8, 0.04, 0.72, 0.88),
        breakpoint=Estimate(0.4, 0.1, 0.2, 0.6),
        sigma=0.25,
        n=100,
        df_residual=96,
        loglik=-8.0,
        bic=20.0,
        aic=15.0,
        covariance=np.diag([0.01, 0.0025, 0.0016, 0.01]),
        ci_level=0.95,
        ci_method="delta",
        intrinsic_scatter=0.3,
    )
    return BreakComparison(
        linear=linear,
        broken=broken,
        davies=DaviesTest(statistic=0.4, parameter=10, p_value=1e-4),
        selected_model="one_break",
        ci_level=0.95,
        ci_method="delta",
        warnings=(),
        backend={"r": "test", "segmented": "test", "rpy2": "test"},
    )


def test_parameter_conventions_and_continuity():
    comparison = _comparison_without_r()
    broken = comparison.broken
    assert broken.slope_right.value == pytest.approx(
        broken.slope_left.value + broken.slope_change.value
    )
    assert broken.beta1_minus_beta2.value == pytest.approx(
        broken.slope_left.value - broken.slope_right.value
    )
    assert broken.beta1_minus_beta2.ci_low == pytest.approx(
        -broken.slope_change.ci_high
    )
    assert broken.beta1_minus_beta2.ci_high == pytest.approx(
        -broken.slope_change.ci_low
    )
    mean, low, high = broken.predict(np.array([0.4 - 1e-9, 0.4, 0.4 + 1e-9]))
    assert mean[0] == pytest.approx(mean[2], abs=1e-6)
    assert np.all(high >= mean)
    assert np.all(low <= mean)
    assert comparison.delta_bic == pytest.approx(5.0)
    assert comparison.selected_model == "one_break"


def test_json_roundtrip_without_r(tmp_path):
    comparison = _comparison_without_r()
    path = comparison.to_json(tmp_path / "fit.json")
    loaded = load_comparison(path)
    assert loaded.to_dict() == comparison.to_dict()
    mean, low, high = loaded.broken.predict(np.array([-1.0, 0.5]))
    assert mean.shape == low.shape == high.shape == (2,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0]},
        {"x": [1.0, 2.0, 2.0, 5.0], "y": [1.0, 5.0, 4.0, 8.0]},
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y_err": [1.0, 1.0, 0.0, 1.0, 1.0],
        },
    ],
)
def test_invalid_inputs_fail_before_r(kwargs):
    with pytest.raises(ValueError):
        fit_segmented(**kwargs)


def test_invalid_options_fail_before_r():
    x = np.arange(10.0)
    y = x.copy()
    with pytest.raises(ValueError):
        fit_segmented(x, y, psi=20.0)
    with pytest.raises(ValueError):
        fit_segmented(x, y, ci_method="bootstrap")
    with pytest.raises(ValueError):
        fit_segmented(x, y, ci_level=1.0)


@requires_backend
def test_break_recovery_tests_and_bic():
    x, y = _break_data()
    result = fit_segmented(x, y)

    assert result.broken.breakpoint.value == pytest.approx(0.4, abs=0.3)
    assert result.broken.slope_left.value == pytest.approx(0.2, abs=0.2)
    assert result.broken.slope_right.value == pytest.approx(1.0, abs=0.2)
    assert result.davies.p_value < 1e-5
    assert result.delta_bic > 10
    assert result.selected_model == "one_break"
    assert result.broken.ci_method == "score"
    assert result.broken.breakpoint.ci_low < 0.4 < result.broken.breakpoint.ci_high


@requires_backend
def test_linear_data_davies_does_not_find_break():
    rng = np.random.default_rng(5)
    x = np.linspace(-3.0, 3.0, 120)
    y = 1.5 + 0.4 * x + rng.normal(0.0, 0.25, x.size)
    result = fit_segmented(x, y, ci_method="delta")

    assert result.davies.p_value > 0.1
    assert result.delta_bic < 0
    assert result.selected_model == "linear"


@requires_backend
def test_constant_weights_equal_unweighted_and_weights_change_fit():
    x, y = _break_data()
    unweighted = fit_segmented(x, y)
    constant = fit_segmented(x, y, y_err=np.full(x.size, 0.3))
    assert constant.broken.breakpoint.value == pytest.approx(
        unweighted.broken.breakpoint.value, abs=1e-8
    )
    assert constant.broken.slope_left.value == pytest.approx(
        unweighted.broken.slope_left.value, abs=1e-8
    )

    yerr = np.full(x.size, 0.2)
    yerr[np.argmax(np.abs(y - np.median(y)))] = 2.0
    weighted = fit_segmented(x, y, y_err=yerr)
    assert weighted.broken.slope_left.std_err != pytest.approx(
        unweighted.broken.slope_left.std_err
    )


@requires_backend
def test_intrinsic_scatter_weighting_recovers_known_relation():
    rng = np.random.default_rng(8)
    x = np.linspace(-3.0, 3.0, 100)
    y = (
        2.0
        + 0.2 * x
        + 0.8 * np.maximum(x - 0.3, 0.0)
        + rng.normal(0.0, 0.3, x.size)
    )
    y_err = 0.08 + 0.12 * (x + 3.0) / 6.0
    result = fit_segmented(
        x, y, y_err=y_err, estimate_intrinsic_scatter=True
    )

    assert result.linear.intrinsic_scatter > 0.0
    assert result.broken.intrinsic_scatter > 0.0
    assert result.broken.slope_left.value == pytest.approx(0.2, abs=0.2)
    assert result.broken.slope_right.value == pytest.approx(1.0, abs=0.2)
    assert result.selected_model == "one_break"
    assert np.isfinite(result.bic_linear)
    assert np.isfinite(result.bic_broken)


def test_intrinsic_scatter_requires_y_err():
    x = np.arange(10.0)
    with pytest.raises(ValueError, match="y_err is required"):
        fit_segmented(x, x, estimate_intrinsic_scatter=True)


@requires_backend
def test_predictions_match_r_predict_and_interval_shapes():
    from rpy2.robjects import FloatVector
    from rpy2.robjects import r

    x, y = _break_data()
    result = fit_segmented(x, y, seed=0)

    r.assign("snia_x_test", FloatVector(x.tolist()))
    r.assign("snia_y_test", FloatVector(y.tolist()))
    r("set.seed(0L)")
    r(
        "snia_s_test <- segmented::segmented("
        "stats::lm(snia_y_test ~ snia_x_test), "
        "seg.Z = ~snia_x_test, "
        "control = segmented::seg.control(n.boot=10L, display=FALSE, seed=0L))"
    )
    grid = np.array([-2.0, -0.5, 0.4, 0.8, 2.0])
    r.assign("snia_grid", FloatVector(grid.tolist()))
    r(
        "snia_pred_test <- predict(snia_s_test, "
        "newdata=data.frame(snia_x_test=snia_grid), interval='confidence')"
    )
    expected = np.asarray(r["snia_pred_test"], dtype=float)
    mean, low, high = result.broken.predict(grid)

    assert np.allclose(mean, expected[:, 0], atol=1e-8)
    assert np.allclose(low, expected[:, 1], atol=1e-8)
    assert np.allclose(high, expected[:, 2], atol=1e-8)


@requires_backend
def test_save_and_load_preserves_predictions(tmp_path):
    x, y = _break_data()
    result = fit_segmented(x, y, rds_path=tmp_path / "fit.rds")
    json_path = result.to_json(tmp_path / "fit.json")
    loaded = load_comparison(json_path)

    assert (tmp_path / "fit.rds").stat().st_size > 0
    grid = np.linspace(-2.5, 2.5, 25)
    for a, b in zip(result.broken.predict(grid), loaded.broken.predict(grid)):
        assert np.allclose(a, b)
    assert loaded.backend["segmented"] == result.backend["segmented"]


def test_backend_check_has_actionable_failure(monkeypatch):
    def unavailable():
        raise segmented_module.SegmentedBackendUnavailable("missing backend")

    monkeypatch.setattr(segmented_module, "_backend", unavailable)
    status = segmented_module.check_backend()
    assert not status.available
    assert "missing backend" in status.message


def test_latex_table_includes_bic_and_davies_test(tmp_path):
    from snia_rise.analysis import x1

    comparison = _comparison_without_r()
    path = tmp_path / "table.tex"
    x1.save_to_latex_table(comparison, comparison, comparison, filename=path)
    text = path.read_text()

    assert "BIC" in text
    assert "Delta\\mathrm{BIC}" in text
    assert "p_{\\mathrm{Davies}}" in text
    assert text.count("$\\mathrm{BIC}") >= 2
