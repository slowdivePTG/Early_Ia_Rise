"""Plots and summaries for the shared-breakpoint joint x1 model."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import to_rgb


OUTCOME_NAMES = ("alpha_r", "alpha_g_r", "t_rise")
OUTCOME_LABELS = {
    "alpha_r": r"$\alpha_r$",
    "alpha_g_r": r"$\alpha_g - \alpha_r$",
    "t_rise": r"$t_\mathrm{rise}\,[\mathrm{day}]$",
}


@dataclass(frozen=True)
class JointInformationCriteria:
    """BIC and AIC using the joint response log-likelihood."""

    n_obs: int
    loglik_linear: float
    loglik_break: float
    k_linear: int = 14
    k_break: int = 18

    @property
    def bic_linear(self) -> float:
        return self.k_linear * np.log(self.n_obs) - 2.0 * self.loglik_linear

    @property
    def bic_break(self) -> float:
        return self.k_break * np.log(self.n_obs) - 2.0 * self.loglik_break

    @property
    def aic_linear(self) -> float:
        return 2.0 * self.k_linear - 2.0 * self.loglik_linear

    @property
    def aic_break(self) -> float:
        return 2.0 * self.k_break - 2.0 * self.loglik_break

    @property
    def delta_bic(self) -> float:
        return self.bic_linear - self.bic_break

    @property
    def delta_aic(self) -> float:
        return self.aic_linear - self.aic_break


def _response_loglik_by_draw(idata):
    response = idata.log_likelihood["obs_y"]
    obs_dims = [dim for dim in response.dims if dim not in ("chain", "draw")]
    n_obs = int(np.prod([response.sizes[dim] for dim in obs_dims]))
    return response.sum(dim=obs_dims), n_obs


def joint_information_criteria(
    idata_linear, idata_break
) -> JointInformationCriteria:
    """Return BIC/AIC from the maximum sampled joint response log-likelihood."""

    ll_linear, n_linear = _response_loglik_by_draw(idata_linear)
    ll_break, n_break = _response_loglik_by_draw(idata_break)
    if n_linear != n_break:
        raise ValueError("Linear and broken fits have different response sizes")
    return JointInformationCriteria(
        n_obs=n_linear,
        loglik_linear=float(ll_linear.max()),
        loglik_break=float(ll_break.max()),
    )


def slope_change_samples(idata, outcome):
    """Return (beta1 - beta2) posterior samples for one outcome."""

    posterior = idata.posterior
    change = posterior["beta1"].sel(outcome=outcome) - posterior["beta2"].sel(
        outcome=outcome
    )
    return np.asarray(change.values, dtype=float).reshape(-1)


def xbrk_summary(idata, level: float = 0.68):
    """Return median, lower, and upper quantiles of the shared x_brk."""

    xb = np.asarray(idata.posterior["xb"].values, dtype=float).reshape(-1)
    tail = 0.5 * (1.0 - level)
    low, med, high = np.quantile(xb, [tail, 0.5, 1.0 - tail])
    return float(med), float(low), float(high)


def xbrk_normal_prior(idata):
    """Return the median and standard deviation of the shared x_brk."""

    xb = np.asarray(idata.posterior["xb"].values, dtype=float).ravel()
    return float(np.median(xb)), float(np.std(xb))


def outcome_view(idata, outcome):
    """Return an outcome-sliced posterior view for the relation plotters."""

    if "outcome" not in idata.posterior.dims:
        raise ValueError("idata has no outcome dimension")
    return SimpleNamespace(posterior=idata.posterior.sel(outcome=outcome))


def _outcome_samples(lib, outcome):
    post = lib.post_sample
    if outcome == "t_rise":
        return post["t_rise"]
    if outcome == "alpha_r":
        return post["alpha_0"][..., 1]
    if outcome == "alpha_g_r":
        return post["alpha_0"][..., 0] - post["alpha_0"][..., 1]
    raise KeyError(outcome)


def _draw_joint_panel(
    ax,
    idata,
    lib,
    outcome,
    *,
    x_grid,
    draw_indices,
    color,
    xb_interval,
    show_band=True,
):
    from .x1 import x1_for_ztfids

    x_values, x_errors = x1_for_ztfids(lib.ztfid_lib)
    y_samples = _outcome_samples(lib, outcome)
    y_med = np.asarray(
        y_samples.median(dim=("draw", "chain")).values, dtype=float
    )
    y16 = np.percentile(y_samples.values, 16, axis=(0, 1))
    y84 = np.percentile(y_samples.values, 84, axis=(0, 1))
    line_rgb = np.asarray(to_rgb(color))
    point_color = 0.25 * line_rgb + 0.75 * np.array([0.94, 0.94, 0.94])

    ax.errorbar(
        x_values,
        y_med,
        xerr=x_errors,
        yerr=[y_med - y16, y84 - y_med],
        fmt="none",
        ecolor=point_color,
        elinewidth=0.5,
        alpha=0.12,
        zorder=1,
    )
    ax.scatter(
        x_values,
        y_med,
        color=point_color,
        edgecolor="none",
        s=50,
        alpha=0.4,
        zorder=2,
    )

    if show_band:
        low, high = xb_interval
        ax.fill_between(
            [low, high],
            0.0,
            1.0,
            transform=ax.get_xaxis_transform(),
            color=color,
            alpha=0.14,
            linewidth=0,
            zorder=0,
        )

    posterior = idata.posterior
    beta0 = np.asarray(
        posterior["beta0"].sel(outcome=outcome).values, dtype=float
    ).reshape(-1)
    beta1 = np.asarray(
        posterior["beta1"].sel(outcome=outcome).values, dtype=float
    ).reshape(-1)
    beta2 = np.asarray(
        posterior["beta2"].sel(outcome=outcome).values, dtype=float
    ).reshape(-1)
    xb = np.asarray(posterior["xb"].values, dtype=float).reshape(-1)

    chosen = np.asarray(draw_indices)
    x_col = x_grid[None, :]
    xb_col = xb[chosen, None]
    left = beta0[chosen, None] + beta1[chosen, None] * x_col
    right = (
        beta0[chosen, None]
        + beta1[chosen, None] * xb_col
        + beta2[chosen, None] * (x_col - xb_col)
    )
    for curve in np.where(x_col < xb_col, left, right):
        ax.plot(x_grid, curve, color=color, lw=0.7, alpha=0.2, zorder=9)

    mean_params = {
        name: float(np.median(np.asarray(posterior[name].sel(outcome=outcome).values)))
        for name in ("beta0", "beta1", "beta2")
    }
    xb_med = float(np.median(xb))
    middle = np.where(
        x_grid < xb_med,
        mean_params["beta0"] + mean_params["beta1"] * x_grid,
        mean_params["beta0"]
        + mean_params["beta1"] * xb_med
        + mean_params["beta2"] * (x_grid - xb_med),
    )
    ax.plot(x_grid, middle, "--", color=color, lw=3.0, zorder=11)

    change = slope_change_samples(idata, outcome)
    lo, med, hi = np.quantile(change, [0.16, 0.5, 0.84])
    text = (
        rf"$\Delta\beta={med:.2f}^{{+{hi - med:.2f}}}_{{-{med - lo:.2f}}}$"
    )
    ax.text(
        0.04,
        0.95,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=plt.rcParams["axes.labelsize"],
    )
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(0.2))
    ax.set_box_aspect(1)


def plot_joint_three_by_three(
    results,
    libs,
    *,
    thresholds=("50", "40", "30"),
    outcomes=OUTCOME_NAMES,
    x_grid=None,
    n_draws=50,
):
    """Plot the three outcomes for three thresholds with one shared xb band."""

    if x_grid is None:
        x_grid = np.linspace(-3.3, 2.3, 100)
    colors = sns.color_palette(
        "blend:#4F8699,#CC6A56", n_colors=len(thresholds)
    )
    fig, axes = plt.subplots(
        len(outcomes),
        len(thresholds),
        figsize=(12, 12),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    for j, (threshold, color) in enumerate(zip(thresholds, colors)):
        idata = results[threshold]
        lib = libs[threshold]
        _, low, high = xbrk_summary(idata)
        n_sample = int(np.asarray(idata.posterior["xb"]).size)
        rng = np.random.default_rng(42)
        draw_indices = rng.choice(
            n_sample, size=min(n_draws, n_sample), replace=False
        )
        axes[0, j].set_title(rf"${threshold}\%$")
        for i, outcome in enumerate(outcomes):
            _draw_joint_panel(
                axes[i, j],
                idata,
                lib,
                outcome,
                x_grid=x_grid,
                draw_indices=draw_indices,
                color=color,
                xb_interval=(low, high),
            )
            axes[i, j].set_xlim(-3.25, 2.25)
            axes[i, 0].set_ylabel(OUTCOME_LABELS[outcome])
            axes[i, j].grid(True, linestyle=":", alpha=0.4, zorder=-2)
            if i == len(outcomes) - 1:
                axes[i, j].set_xlabel(r"$x_1$")
    return fig, axes


def plot_joint_pop_prior(
    idata,
    lib,
    *,
    outcomes=OUTCOME_NAMES,
    x_grid=None,
    n_draws=50,
    color="#CC6A56",
):
    """One-row joint fit plot, retaining the population-prior layout."""

    if x_grid is None:
        x_grid = np.linspace(-3.3, 2.3, 100)
    _, low, high = xbrk_summary(idata)
    n_sample = int(np.asarray(idata.posterior["xb"]).size)
    rng = np.random.default_rng(42)
    draw_indices = rng.choice(
        n_sample, size=min(n_draws, n_sample), replace=False
    )
    fig, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(13, 4.5),
        sharex=True,
        constrained_layout=True,
    )
    for ax, outcome in zip(np.atleast_1d(axes), outcomes):
        _draw_joint_panel(
            ax,
            idata,
            lib,
            outcome,
            x_grid=x_grid,
            draw_indices=draw_indices,
            color=color,
            xb_interval=(low, high),
        )
        ax.set_xlim(-3.25, 2.25)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(OUTCOME_LABELS[outcome])
        ax.grid(True, linestyle=":", alpha=0.4, zorder=-2)
    return fig, np.atleast_1d(axes)


def _format_quantile(samples, decimals=2):
    low, median, high = np.percentile(
        np.asarray(samples, dtype=float).reshape(-1), [16, 50, 84]
    )
    median_text = f"{median:.{decimals}f}"
    if float(median_text) == 0.0:
        median_text = f"{0:.{decimals}f}"
    return (
        rf"${median_text}^{{+{high - median:.{decimals}f}}}"
        rf"_{{-{median - low:.{decimals}f}}}$"
    )


def broken_linear_table(idata, *, caption, label):
    """Return the broken-linear posterior table for the three x1 relations."""

    posterior = idata.posterior
    present = {str(value) for value in posterior["outcome"].values}
    outcomes = tuple(OUTCOME_NAMES)
    missing = set(outcomes) - present
    if missing:
        raise ValueError(f"Missing outcomes in posterior: {sorted(missing)}")

    header = " & ".join(
        rf"\colhead{{{OUTCOME_LABELS[outcome]}}}" for outcome in outcomes
    )
    rows = []
    for symbol, variable in (
        (r"\beta_0", "beta0"),
        (r"\beta_1", "beta1"),
        (r"\beta_2", "beta2"),
    ):
        cells = [
            _format_quantile(
                posterior[variable].sel(outcome=outcome).values, decimals=2
            )
            for outcome in outcomes
        ]
        rows.append(f"    ${symbol}$ & " + " & ".join(cells) + r" \\")

    change_cells = [
        _format_quantile(
            slope_change_samples(idata, outcome), decimals=2
        )
        for outcome in outcomes
    ]
    rows.append(
        r"    $\Delta\beta$ & "
        + " & ".join(change_cells)
        + r" \\"
    )
    rows.append(
        r"    $x_\mathrm{brk}$ & \multicolumn{3}{c}{"
        + _format_quantile(posterior["xb"].values, decimals=2)
        + r"} \\"
    )
    rows.append(
        r"    $\sigma_\mathrm{int}$ & "
        + " & ".join(
            _format_quantile(
                posterior["sigma"].sel(outcome=outcome).values, decimals=2
            )
            for outcome in outcomes
        )
        + r" \\"
    )
    rows.append(
        r"    $\nu$ & "
        + " & ".join(
            _format_quantile(
                posterior["nu"].sel(outcome=outcome).values, decimals=1
            )
            for outcome in outcomes
        )
        + r" \\"
    )

    body = "\n".join(rows)
    return rf"""\begin{{deluxetable}}{{cccc}}
    \tablecaption{{{caption}
    \label{{{label}}}
    }}
    \tablehead{{
    \colhead{{Parameter}} & {header}
    }}
    \startdata
{body}
    \enddata
    \end{{deluxetable}}
"""
