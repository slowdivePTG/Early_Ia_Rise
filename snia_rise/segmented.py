"""Python interface to the original R ``segmented`` package.

This module is a thin, deliberately small bridge to CRAN's ``segmented``
package (Muggeo 2003, 2008, 2017).  It fits weighted linear least-squares
models with one estimated breakpoint, the corresponding straight-line null,
the Davies test for a breakpoint, and BIC for model comparison.

These fits treat ``x`` as measured without error.  ``y_err`` supplies
inverse-variance weights for ``y`` and does not represent covariate uncertainty.
An optional common intrinsic scatter is estimated and added to the response
variance for each candidate model.

The optional R backend is loaded only when this module is used.  Install it
and run ``python -m snia_rise.segmented doctor`` to verify the setup.

Usage
-----
``fit_segmented(x, y, y_err, estimate_intrinsic_scatter=True)`` returns a
``BreakComparison`` with the weighted linear null, the one-break fit, the
Davies test, and BIC.  Use ``result.to_json(path)`` to save it and
``load_comparison(path)`` to reload it.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar


SCHEMA_VERSION = 2
_R_HELPER = Path(__file__).resolve().parent / "resources" / "r" / "segmented.R"


class SegmentedError(RuntimeError):
    """Base exception for the segmented-regression interface."""


class SegmentedBackendUnavailable(SegmentedError):
    """Raised when R, rpy2, or the R ``segmented`` package is unavailable."""


class SegmentedFitError(SegmentedError):
    """Raised when the R segmented fit fails."""


@dataclass(frozen=True)
class Estimate:
    """A point estimate and interval on the fitted-model scale."""

    value: float
    std_err: float | None
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class DaviesTest:
    """Result of R ``segmented::davies.test``."""

    statistic: float
    parameter: int
    p_value: float
    alternative: str = "two.sided"


@dataclass(frozen=True)
class LinearFit:
    """Weighted least-squares straight-line null model."""

    intercept: Estimate
    slope: Estimate
    sigma: float
    n: int
    df_residual: int
    loglik: float
    bic: float
    aic: float
    covariance: np.ndarray
    ci_level: float
    intrinsic_scatter: float | None = None

    def predict(self, x_grid, ci_level: float | None = None):
        """Return the fitted mean and pointwise confidence limits.

        The calculation uses the same covariance matrix and residual degrees
        of freedom that R's ``predict.lm(..., interval="confidence")`` uses.
        """

        xg = _validated_grid(x_grid)
        level = self.ci_level if ci_level is None else _validated_level(ci_level)
        design = np.column_stack((np.ones_like(xg), xg))
        mean = design @ np.array([self.intercept.value, self.slope.value])
        se = _standard_error(design, self.covariance)
        tcrit = stats.t.ppf(0.5 + 0.5 * level, self.df_residual)
        return mean, mean - tcrit * se, mean + tcrit * se


@dataclass(frozen=True)
class SegmentedFit:
    """One-break piecewise-linear weighted least-squares fit.

    ``slope_left`` and ``slope_right`` are the aliases beta1 and beta2 used in
    the paper.  ``slope_change`` is the right-minus-left slope increment and
    is therefore the negative of the paper's ``beta1 - beta2``.
    """

    intercept: Estimate
    slope_left: Estimate
    slope_right: Estimate
    slope_change: Estimate
    breakpoint: Estimate
    sigma: float
    n: int
    df_residual: int
    loglik: float
    bic: float
    aic: float
    covariance: np.ndarray
    ci_level: float
    ci_method: str
    intrinsic_scatter: float | None = None

    @property
    def beta1_minus_beta2(self) -> Estimate:
        """The paper's beta1 - beta2, i.e. left slope minus right slope."""

        d = self.slope_change
        return Estimate(
            value=-d.value,
            std_err=d.std_err,
            ci_low=-d.ci_high,
            ci_high=-d.ci_low,
        )

    def predict(self, x_grid, ci_level: float | None = None):
        """Return the fitted mean and pointwise confidence limits.

        The mean is continuous at the breakpoint.  The confidence limits use
        the delta-method covariance over the intercept, both slope
        parameters, and the breakpoint, which reproduces R's
        ``predict.segmented(..., interval="confidence")``.
        """

        xg = _validated_grid(x_grid)
        level = self.ci_level if ci_level is None else _validated_level(ci_level)
        x0 = self.breakpoint.value
        delta = self.slope_change.value
        hinge = np.maximum(xg - x0, 0.0)
        mean = (
            self.intercept.value
            + self.slope_left.value * xg
            + delta * hinge
        )

        design = np.column_stack(
            (np.ones_like(xg), xg, hinge, -delta * (xg > x0).astype(float))
        )
        se = _standard_error(design, self.covariance)
        tcrit = stats.t.ppf(0.5 + 0.5 * level, self.df_residual)
        return mean, mean - tcrit * se, mean + tcrit * se


@dataclass(frozen=True)
class BreakComparison:
    """Null linear fit, one-break fit, and the evidence comparing them."""

    linear: LinearFit
    broken: SegmentedFit
    davies: DaviesTest
    selected_model: str
    ci_level: float
    ci_method: str
    warnings: tuple[str, ...]
    backend: dict[str, str]

    @property
    def bic_linear(self) -> float:
        return self.linear.bic

    @property
    def bic_broken(self) -> float:
        return self.broken.bic

    @property
    def delta_bic(self) -> float:
        """BIC(linear) - BIC(one break); positive values favour a break."""

        return self.bic_linear - self.bic_broken

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "linear": _linear_to_dict(self.linear),
            "broken": _segmented_to_dict(self.broken),
            "davies": {
                "statistic": self.davies.statistic,
                "parameter": self.davies.parameter,
                "p_value": self.davies.p_value,
                "alternative": self.davies.alternative,
            },
            "selected_model": self.selected_model,
            "ci_level": self.ci_level,
            "ci_method": self.ci_method,
            "warnings": list(self.warnings),
            "backend": dict(self.backend),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BreakComparison":
        if int(data.get("schema_version", -1)) != SCHEMA_VERSION:
            raise SegmentedError(
                f"Unsupported segmented result schema version "
                f"{data.get('schema_version')!r}; expected {SCHEMA_VERSION}."
            )
        linear = _linear_from_dict(data["linear"])
        broken = _segmented_from_dict(data["broken"])
        d = data["davies"]
        return cls(
            linear=linear,
            broken=broken,
            davies=DaviesTest(
                statistic=float(d["statistic"]),
                parameter=int(d["parameter"]),
                p_value=float(d["p_value"]),
                alternative=str(d["alternative"]),
            ),
            selected_model=str(data["selected_model"]),
            ci_level=float(data["ci_level"]),
            ci_method=str(data["ci_method"]),
            warnings=tuple(str(x) for x in data.get("warnings", [])),
            backend={str(k): str(v) for k, v in data["backend"].items()},
        )

    def to_json(self, path, *, indent: int = 2) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=indent, allow_nan=False) + "\n"
        )
        return path


def load_comparison(path) -> BreakComparison:
    """Load a comparison written by :meth:`BreakComparison.to_json`."""

    return BreakComparison.from_dict(json.loads(Path(path).read_text()))


def fit_segmented(
    x,
    y,
    y_err=None,
    *,
    psi: float | None = None,
    ci_level: float = 0.95,
    ci_method: str = "score",
    seed: int = 0,
    davies_k: int = 10,
    davies_alternative: str = "two.sided",
    rds_path=None,
    estimate_intrinsic_scatter: bool = False,
) -> BreakComparison:
    """Fit the WLS straight-line null and one-break-``segmented`` model.

    Parameters
    ----------
    x, y
        One-dimensional object-level values.  ``x`` is treated as measured
        exactly.
    y_err
        Optional one-sigma uncertainties on ``y``.  They enter the fit through
        prior weights ``1 / y_err**2`` and do not represent uncertainty in
        ``x``.
    psi
        Optional initial breakpoint for the iterative R optimiser.  It is not
        a prior or a fixed breakpoint.
    ci_level, ci_method
        Confidence level and interval method for the breakpoint.  ``"score"``
        is the Muggeo (2017) recommendation; ``"delta"`` is faster.
    seed
        Seed used for R's bootstrap restarting and the global R RNG.
    davies_k, davies_alternative
        Options passed to ``segmented::davies.test``.
    rds_path
        If supplied, save the fitted R objects (linear, broken, Davies test)
        at this path.  The JSON result is sufficient for predictions; the RDS
        is an archive for further analysis in R.
    estimate_intrinsic_scatter
        If ``True``, estimate a common extra variance for each model by
        Gaussian maximum likelihood and use weights
        ``1 / (y_err**2 + scatter**2)``.  The scatter is fitted separately for
        the linear and one-break models.  BIC then uses the full profile
        likelihood and counts this additional parameter.  Requires ``y_err``.
    """

    if estimate_intrinsic_scatter:
        if y_err is None:
            raise ValueError(
                "y_err is required when estimating intrinsic scatter"
            )
        return _fit_with_estimated_scatter(
            x,
            y,
            y_err,
            psi=psi,
            ci_level=ci_level,
            ci_method=ci_method,
            seed=seed,
            davies_k=davies_k,
            davies_alternative=davies_alternative,
            rds_path=rds_path,
        )

    x_arr, y_arr, yerr_arr = _validated_inputs(x, y, y_err)
    level = _validated_level(ci_level)
    method = _validated_method(ci_method)
    if davies_alternative not in ("two.sided", "less", "greater"):
        raise ValueError(
            "davies_alternative must be 'two.sided', 'less', or 'greater'"
        )
    if int(davies_k) != davies_k or davies_k < 2:
        raise ValueError("davies_k must be an integer >= 2")
    if psi is not None:
        if not np.isfinite(psi) or not x_arr.min() < psi < x_arr.max():
            raise ValueError("psi must lie strictly inside the range of x")

    r = _backend()
    weights = None if yerr_arr is None else 1.0 / yerr_arr**2

    raw = r.fit(
        r.FloatVector(x_arr.tolist()),
        r.FloatVector(y_arr.tolist()),
        weights=(
            r.NULL
            if weights is None
            else r.FloatVector(weights.tolist())
        ),
        psi=r.NULL if psi is None else r.FloatVector([float(psi)])[0],
        ci_level=float(level),
        ci_method=method,
        seed=int(seed),
        davies_k=int(davies_k),
        davies_alternative=davies_alternative,
        rds_path=r.NULL if rds_path is None else str(Path(rds_path)),
    )
    if not bool(np.asarray(raw.rx2("ok"))[0]):
        message = str(np.asarray(raw.rx2("error"))[0])
        warnings = tuple(str(v) for v in np.asarray(raw.rx2("warnings")).tolist())
        detail = f" Warnings: {'; '.join(warnings)}" if warnings else ""
        raise SegmentedFitError(f"R segmented fit failed: {message}.{detail}")

    warnings = tuple(str(v) for v in np.asarray(raw.rx2("warnings")).tolist())
    linear_raw = raw.rx2("linear")
    broken_raw = raw.rx2("broken")
    davies_raw = raw.rx2("davies")

    linear_coef = _float_array(linear_raw.rx2("coef"))
    linear_cov = _float_array(linear_raw.rx2("vcov"))
    linear_df = int(np.asarray(linear_raw.rx2("df_residual"))[0])
    linear_t = stats.t.ppf(0.5 + 0.5 * level, linear_df)
    linear_intercept = _estimate(
        linear_coef[0], linear_cov[0, 0], linear_t, ci_level=level
    )
    linear_slope = _estimate(
        linear_coef[1], linear_cov[1, 1], linear_t, ci_level=level
    )
    linear = LinearFit(
        intercept=linear_intercept,
        slope=linear_slope,
        sigma=float(np.asarray(linear_raw.rx2("sigma"))[0]),
        n=int(np.asarray(linear_raw.rx2("n"))[0]),
        df_residual=linear_df,
        loglik=float(np.asarray(linear_raw.rx2("loglik"))[0]),
        bic=float(np.asarray(linear_raw.rx2("bic"))[0]),
        aic=float(np.asarray(linear_raw.rx2("aic"))[0]),
        covariance=linear_cov,
        ci_level=level,
    )

    broken_coef = _float_array(broken_raw.rx2("coef"))
    broken_cov = _float_array(broken_raw.rx2("vcov"))
    broken_df = int(np.asarray(broken_raw.rx2("df_residual"))[0])
    broken_t = stats.t.ppf(0.5 + 0.5 * level, broken_df)
    beta0 = _estimate(broken_coef[0], broken_cov[0, 0], broken_t, ci_level=level)
    slope_left = _estimate(
        broken_coef[1], broken_cov[1, 1], broken_t, ci_level=level
    )
    slope_change = _estimate(
        broken_coef[2], broken_cov[2, 2], broken_t, ci_level=level
    )
    slope_right = _sum_estimate(
        slope_left,
        slope_change,
        covariance=broken_cov[1:3, 1:3],
        tcrit=broken_t,
    )
    breakpoint = Estimate(
        value=float(np.asarray(broken_raw.rx2("psi"))[0]),
        std_err=float(np.asarray(broken_raw.rx2("psi_se"))[0]),
        ci_low=float(np.asarray(broken_raw.rx2("psi_ci_low"))[0]),
        ci_high=float(np.asarray(broken_raw.rx2("psi_ci_high"))[0]),
    )
    used_method = str(np.asarray(broken_raw.rx2("used_ci_method"))[0])
    broken = SegmentedFit(
        intercept=beta0,
        slope_left=slope_left,
        slope_right=slope_right,
        slope_change=slope_change,
        breakpoint=breakpoint,
        sigma=float(np.asarray(broken_raw.rx2("sigma"))[0]),
        n=int(np.asarray(broken_raw.rx2("n"))[0]),
        df_residual=broken_df,
        loglik=float(np.asarray(broken_raw.rx2("loglik"))[0]),
        bic=float(np.asarray(broken_raw.rx2("bic"))[0]),
        aic=float(np.asarray(broken_raw.rx2("aic"))[0]),
        covariance=broken_cov,
        ci_level=level,
        ci_method=used_method,
    )

    davies = DaviesTest(
        statistic=float(np.asarray(davies_raw.rx2("statistic"))[0]),
        parameter=int(np.asarray(davies_raw.rx2("parameter"))[0]),
        p_value=float(np.asarray(davies_raw.rx2("p_value"))[0]),
        alternative=str(np.asarray(davies_raw.rx2("alternative"))[0]),
    )

    selected = "one_break" if broken.bic < linear.bic else "linear"
    backend = dict(r.backend_versions)
    return BreakComparison(
        linear=linear,
        broken=broken,
        davies=davies,
        selected_model=selected,
        ci_level=level,
        ci_method=used_method,
        warnings=warnings,
        backend=backend,
    )


def _fit_with_estimated_scatter(
    x,
    y,
    y_err,
    *,
    psi,
    ci_level,
    ci_method,
    seed,
    davies_k,
    davies_alternative,
    rds_path,
):
    """Profile a common intrinsic variance for each candidate mean model."""

    x_arr, y_arr, yerr_arr = _validated_inputs(x, y, y_err)
    level = _validated_level(ci_level)
    method = _validated_method(ci_method)
    if davies_alternative not in ("two.sided", "less", "greater"):
        raise ValueError(
            "davies_alternative must be 'two.sided', 'less', or 'greater'"
        )
    if int(davies_k) != davies_k or davies_k < 2:
        raise ValueError("davies_k must be an integer >= 2")
    if psi is not None:
        if not np.isfinite(psi) or not x_arr.min() < psi < x_arr.max():
            raise ValueError("psi must lie strictly inside the range of x")

    high = max(
        3.0 * float(np.std(y_arr, ddof=1)),
        3.0 * float(np.median(yerr_arr)),
        1e-3,
    )
    cache: dict[float, tuple[BreakComparison, float, float]] = {}

    def at_scatter(tau: float):
        tau = max(float(tau), 0.0)
        key = round(tau, 10)
        if key not in cache:
            variance = yerr_arr**2 + tau**2
            comparison = fit_segmented(
                x_arr,
                y_arr,
                np.sqrt(variance),
                psi=psi,
                ci_level=level,
                ci_method="delta",
                seed=seed,
                davies_k=davies_k,
                davies_alternative=davies_alternative,
                estimate_intrinsic_scatter=False,
            )
            null_mean = comparison.linear.predict(x_arr)[0]
            broken_mean = comparison.broken.predict(x_arr)[0]
            null_ll = _gaussian_loglik(y_arr, null_mean, variance)
            broken_ll = _gaussian_loglik(y_arr, broken_mean, variance)
            cache[key] = (comparison, null_ll, broken_ll)
        return cache[key]

    grid = np.linspace(0.0, high, 25)
    grid_values = np.array([at_scatter(t)[1:] for t in grid])

    optima = {}
    for model_index, model_name in enumerate(("linear", "one_break")):
        values = grid_values[:, model_index]
        best = int(np.argmax(values))
        lo = grid[max(best - 1, 0)]
        hi = grid[min(best + 1, grid.size - 1)]
        if best == 0:
            lo = 0.0
        opt = minimize_scalar(
            lambda tau: -at_scatter(tau)[1 + model_index],
            bounds=(float(lo), float(hi)),
            method="bounded",
            options={"xatol": 1e-4},
        )
        optima[model_name] = max(float(opt.x), 0.0)

    tau_linear = optima["linear"]
    tau_broken = optima["one_break"]
    linear_source = fit_segmented(
        x_arr,
        y_arr,
        np.sqrt(yerr_arr**2 + tau_linear**2),
        psi=psi,
        ci_level=level,
        ci_method=method,
        seed=seed,
        davies_k=davies_k,
        davies_alternative=davies_alternative,
        estimate_intrinsic_scatter=False,
    )
    broken_source = fit_segmented(
        x_arr,
        y_arr,
        np.sqrt(yerr_arr**2 + tau_broken**2),
        psi=psi,
        ci_level=level,
        ci_method=method,
        seed=seed,
        davies_k=davies_k,
        davies_alternative=davies_alternative,
        rds_path=rds_path,
        estimate_intrinsic_scatter=False,
    )

    n = x_arr.size
    ll_linear = _gaussian_loglik(
        y_arr,
        linear_source.linear.predict(x_arr)[0],
        yerr_arr**2 + tau_linear**2,
    )
    ll_broken = _gaussian_loglik(
        y_arr,
        broken_source.broken.predict(x_arr)[0],
        yerr_arr**2 + tau_broken**2,
    )
    bic_linear = 3.0 * np.log(n) - 2.0 * ll_linear
    bic_broken = 5.0 * np.log(n) - 2.0 * ll_broken
    linear_fit = replace(
        linear_source.linear,
        intrinsic_scatter=tau_linear,
        loglik=float(ll_linear),
        bic=float(bic_linear),
        aic=float(6.0 - 2.0 * ll_linear),
    )
    broken_fit = replace(
        broken_source.broken,
        intrinsic_scatter=tau_broken,
        loglik=float(ll_broken),
        bic=float(bic_broken),
        aic=float(10.0 - 2.0 * ll_broken),
    )
    warnings = tuple(
        dict.fromkeys(linear_source.warnings + broken_source.warnings)
    )
    return BreakComparison(
        linear=linear_fit,
        broken=broken_fit,
        davies=broken_source.davies,
        selected_model=(
            "one_break" if broken_fit.bic < linear_fit.bic else "linear"
        ),
        ci_level=level,
        ci_method=broken_source.ci_method,
        warnings=warnings,
        backend=broken_source.backend,
    )


def _gaussian_loglik(y: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> float:
    residual = y - np.asarray(mean, dtype=float)
    variance = np.asarray(variance, dtype=float)
    return float(
        -0.5
        * np.sum(np.log(2.0 * np.pi * variance) + residual**2 / variance)
    )


@dataclass(frozen=True)
class BackendStatus:
    """Availability and versions of the optional R backend."""

    available: bool
    r_version: str | None
    segmented_version: str | None
    rpy2_version: str | None
    message: str


def check_backend() -> BackendStatus:
    """Check that R, rpy2, and CRAN ``segmented`` can be used."""

    try:
        rpy2_version = metadata.version("rpy2")
    except metadata.PackageNotFoundError:
        rpy2_version = None
    try:
        r = _backend()
    except SegmentedBackendUnavailable as exc:
        return BackendStatus(
            available=False,
            r_version=None,
            segmented_version=None,
            rpy2_version=rpy2_version,
            message=str(exc),
        )
    return BackendStatus(
        available=True,
        r_version=r.backend_versions["r"],
        segmented_version=r.backend_versions["segmented"],
        rpy2_version=rpy2_version,
        message="R segmented backend is available.",
    )


class _RBackend:
    FloatVector = None
    NULL = None
    fit = None
    backend_versions: dict[str, str] = {}


@lru_cache(maxsize=1)
def _backend() -> Any:
    """Import rpy2 lazily and source the small R bridge."""

    os.environ.setdefault("RPY2_CFFI_MODE", "ABI")
    try:
        from rpy2 import robjects
        from rpy2.robjects import r
    except Exception as exc:  # rpy2 raises several exception types
        raise _backend_help(exc) from exc

    try:
        if not _R_HELPER.is_file():
            raise FileNotFoundError(f"R helper not found: {_R_HELPER}")
        r["source"](str(_R_HELPER))
        versions = r["snia_segmented_versions"]()
        backend = _RBackend()
        backend.FloatVector = robjects.FloatVector
        backend.NULL = robjects.NULL
        backend.fit = r["snia_fit_segmented_models"]
        backend.backend_versions = {
            "r": str(np.asarray(versions.rx2("r"))[0]),
            "segmented": str(np.asarray(versions.rx2("segmented"))[0]),
            "rpy2": metadata.version("rpy2"),
        }
        return backend
    except Exception as exc:
        raise _backend_help(exc) from exc


def _backend_help(exc: BaseException) -> SegmentedBackendUnavailable:
    return SegmentedBackendUnavailable(
        "The R segmented backend is unavailable. Install rpy2 with "
        "`uv sync --extra segmented`, install R, and install the CRAN package "
        "with `Rscript -e 'install.packages(\"segmented\")'`. "
        "Then run `python -m snia_rise.segmented doctor`. "
        f"Original error: {type(exc).__name__}: {exc}"
    )


def _validated_inputs(x, y, y_err):
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same length")
    if x_arr.size < 5:
        raise ValueError("at least five observations are required")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("x and y must contain only finite values")
    if np.unique(x_arr).size < 3:
        raise ValueError("x must contain at least three distinct values")
    if y_err is None:
        return x_arr, y_arr, None
    yerr_arr = np.asarray(y_err, dtype=float)
    if yerr_arr.shape != x_arr.shape:
        raise ValueError("y_err must have the same shape as x and y")
    if not (np.all(np.isfinite(yerr_arr)) and np.all(yerr_arr > 0)):
        raise ValueError("y_err must be finite and strictly positive")
    return x_arr, y_arr, yerr_arr


def _validated_level(ci_level: float) -> float:
    if not np.isfinite(ci_level) or not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must lie strictly between 0 and 1")
    return float(ci_level)


def _validated_method(ci_method: str) -> str:
    if ci_method not in ("score", "delta"):
        raise ValueError("ci_method must be 'score' or 'delta'")
    return ci_method


def _validated_grid(x_grid) -> np.ndarray:
    grid = np.asarray(x_grid, dtype=float)
    if grid.ndim != 1:
        raise ValueError("x_grid must be one-dimensional")
    if not np.all(np.isfinite(grid)):
        raise ValueError("x_grid must be finite")
    return grid


def _float_array(value) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    return arr.copy()


def _estimate(value, variance, tcrit, *, ci_level):
    se = float(np.sqrt(max(variance, 0.0)))
    return Estimate(
        value=float(value),
        std_err=se,
        ci_low=float(value - tcrit * se),
        ci_high=float(value + tcrit * se),
    )


def _sum_estimate(a: Estimate, b: Estimate, *, covariance, tcrit: float) -> Estimate:
    se = float(np.sqrt(max(covariance[0, 0] + covariance[1, 1] + 2 * covariance[0, 1], 0.0)))
    value = a.value + b.value
    return Estimate(
        value=value,
        std_err=se,
        ci_low=float(value - tcrit * se),
        ci_high=float(value + tcrit * se),
    )


def _standard_error(design: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    variance = np.einsum("ij,jk,ik->i", design, covariance, design)
    return np.sqrt(np.maximum(variance, 0.0))


def _estimate_to_dict(est: Estimate) -> dict[str, float | None]:
    return {
        "value": est.value,
        "std_err": est.std_err,
        "ci_low": est.ci_low,
        "ci_high": est.ci_high,
    }


def _estimate_from_dict(data) -> Estimate:
    return Estimate(
        value=float(data["value"]),
        std_err=None if data.get("std_err") is None else float(data["std_err"]),
        ci_low=float(data["ci_low"]),
        ci_high=float(data["ci_high"]),
    )


def _linear_to_dict(fit: LinearFit) -> dict[str, Any]:
    return {
        "intercept": _estimate_to_dict(fit.intercept),
        "slope": _estimate_to_dict(fit.slope),
        "sigma": fit.sigma,
        "n": fit.n,
        "df_residual": fit.df_residual,
        "loglik": fit.loglik,
        "bic": fit.bic,
        "aic": fit.aic,
        "covariance": fit.covariance.tolist(),
        "ci_level": fit.ci_level,
        "intrinsic_scatter": fit.intrinsic_scatter,
    }


def _linear_from_dict(data) -> LinearFit:
    return LinearFit(
        intercept=_estimate_from_dict(data["intercept"]),
        slope=_estimate_from_dict(data["slope"]),
        sigma=float(data["sigma"]),
        n=int(data["n"]),
        df_residual=int(data["df_residual"]),
        loglik=float(data["loglik"]),
        bic=float(data["bic"]),
        aic=float(data["aic"]),
        covariance=np.asarray(data["covariance"], dtype=float),
        ci_level=float(data["ci_level"]),
        intrinsic_scatter=(
            None
            if data.get("intrinsic_scatter") is None
            else float(data["intrinsic_scatter"])
        ),
    )


def _segmented_to_dict(fit: SegmentedFit) -> dict[str, Any]:
    return {
        "intercept": _estimate_to_dict(fit.intercept),
        "slope_left": _estimate_to_dict(fit.slope_left),
        "slope_right": _estimate_to_dict(fit.slope_right),
        "slope_change": _estimate_to_dict(fit.slope_change),
        "breakpoint": _estimate_to_dict(fit.breakpoint),
        "sigma": fit.sigma,
        "n": fit.n,
        "df_residual": fit.df_residual,
        "loglik": fit.loglik,
        "bic": fit.bic,
        "aic": fit.aic,
        "covariance": fit.covariance.tolist(),
        "ci_level": fit.ci_level,
        "ci_method": fit.ci_method,
        "intrinsic_scatter": fit.intrinsic_scatter,
    }


def _segmented_from_dict(data) -> SegmentedFit:
    return SegmentedFit(
        intercept=_estimate_from_dict(data["intercept"]),
        slope_left=_estimate_from_dict(data["slope_left"]),
        slope_right=_estimate_from_dict(data["slope_right"]),
        slope_change=_estimate_from_dict(data["slope_change"]),
        breakpoint=_estimate_from_dict(data["breakpoint"]),
        sigma=float(data["sigma"]),
        n=int(data["n"]),
        df_residual=int(data["df_residual"]),
        loglik=float(data["loglik"]),
        bic=float(data["bic"]),
        aic=float(data["aic"]),
        covariance=np.asarray(data["covariance"], dtype=float),
        ci_level=float(data["ci_level"]),
        ci_method=str(data["ci_method"]),
        intrinsic_scatter=(
            None
            if data.get("intrinsic_scatter") is None
            else float(data["intrinsic_scatter"])
        ),
    )


def _doctor() -> int:
    status = check_backend()
    print(status.message)
    if status.available:
        print(f"R: {status.r_version}")
        print(f"segmented: {status.segmented_version}")
        print(f"rpy2: {status.rpy2_version}")
        return 0
    print(
        "\nSetup: install R (for example `brew install r` on macOS), install "
        "the R package, and install rpy2 in this project."
    )
    print("  Rscript -e 'install.packages(\"segmented\")'")
    print("  uv sync --extra segmented")
    return 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        raise SystemExit(_doctor())
    print("Usage: python -m snia_rise.segmented doctor")
    raise SystemExit(2)
