"""Shared plotting and summary helpers for the ZTF DR2 x1 notebooks.

The functions here were lifted out of the original ``ztf_dr2_x1.ipynb`` so
that the three focused notebooks can share them without relying on state
from an earlier notebook.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import xarray as xr
from astropy.table import Table
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit
from scipy.stats import norm, pearsonr

from snia_rise.segmented import Estimate

from .dr2 import (
    DR2_DIR,
    DR2_TABLE,
    PROJECT_ROOT,
    idx_baseline,
    idx_complete,
    idx_early,
    load_normal_table,
    tab_info,
)

HEADERS = {"Authorization": f"token {os.environ.get('FRITZ_API_TOKEN')}"}
x1_arr = np.asarray(tab_info["x1"], dtype=float)


def get_param_bins(t_vals, param_vals, param_bins, err_type="median"):

    n_param_bins = len(param_bins) - 1
    m_bin_centers = 0.5 * (param_bins[1:] + param_bins[:-1])

    c_bin_med, c_bin_err_low, c_bin_err_high = [], [], []

    # Calculate sample MEDIAN and its 1-sigma scatter (16th and 84th percentiles) in each x1 bin
    for i in range(n_param_bins):
        mask = (param_vals >= param_bins[i]) & (param_vals < param_bins[i + 1])
        if np.sum(mask) > 10:
            bin_vals = t_vals[..., mask].median(dim=("obj")).values.flatten()

            med = np.median(bin_vals)
            c_bin_med.append(med)

            if err_type == "median":
                # Calculate 1-sigma scatter (16th and 84th percentiles)
                c_bin_err_low.append(med - np.percentile(bin_vals, 16))
                c_bin_err_high.append(np.percentile(bin_vals, 84) - med)
            elif err_type == "scatter":
                # Calculate standard deviation as scatter
                c_bin_err_low.append(
                    med - np.percentile(t_vals[..., mask].values.flatten(), 16)
                )
                c_bin_err_high.append(
                    np.percentile(t_vals[..., mask].values.flatten(), 84) - med
                )
        else:
            c_bin_med.append(np.nan)
            c_bin_err_low.append(0)
            c_bin_err_high.append(0)

    return (
        m_bin_centers,
        np.array(c_bin_med),
        np.array(c_bin_err_low),
        np.array(c_bin_err_high),
    )


def get_x1_bins(t_vals, x_vals, x_bins=np.linspace(-2.8, 1.8, 10), err_type="median"):

    return get_param_bins(
        t_vals, param_vals=x_vals, param_bins=x_bins, err_type=err_type
    )


def plot_relation(result, ax, *, x_grid=None, color="C0"):
    """Overplot a relation: R fit line or real Bayesian posterior draws."""

    if x_grid is None:
        x_grid = np.linspace(-3.3, 2.3, 100)
    if hasattr(result, "posterior"):
        from ztf_dr2_broken_bayes import plot_posterior_predictive

        plot_posterior_predictive(
            result,
            ax=ax,
            model="brok",
            x_grid=x_grid,
            include_intrinsic_scatter=False,
            color=color,
        )
        return ax
    mean = result.broken.predict(x_grid)[0]
    ax.plot(x_grid, mean, "--", color=color, lw=3.0, zorder=11)
    return ax


def plot_corr_x1_at_three_thresh(
    ztflibs, label, idx_value: int = None, fits=None
):
    """Plot all three thresholds; overlay fitted relations where supplied."""

    fits = {} if fits is None else fits

    dr_dir = "ztf_snia_dr2"
    tab_info = Table.read(
        "./data/ztf_snia_dr2/tables/snia_data_basic_normal.csv", format="ascii.csv"
    )

    # Selection mask safely intact
    idx = (
        (tab_info["volume_limited"] == 1)
        & (tab_info["early_coverage"] == 1)
        & (tab_info["baseline_coverage"] == 1)
    )

    fig, ax = plt.subplots(
        1, 3, figsize=(12, 4), sharex=True, sharey=True, constrained_layout=True
    )

    # Colours for the three segmented fits
    thresholds = ["50", "40", "30"]
    color_1 = "#4F8699"  # Teal
    color_2 = "#CC6A56"  # Burnt Orange
    colors = sns.color_palette(f"blend:{color_1},{color_2}", n_colors=len(thresholds))

    for k, ztf_lib in enumerate(ztflibs):
        if idx_value is None:
            t_vals = ztf_lib.post_sample[label]
        else:
            t_vals = ztf_lib.post_sample[label][..., idx_value]

        idx_ztf = idx & np.isin(tab_info["ztfname"], ztf_lib.ztfid_lib)

        # Base color for this panel's model fit
        line_color = colors[k]

        # Explicitly blend the RGB channels to create a desaturated, neutral point color
        rgb_line = np.array(mcolors.to_rgb(line_color))
        rgb_neutral = np.array(mcolors.to_rgb("#F0F0F0"))  # Light neutral gray base
        pt_color = 0.25 * rgb_line + 0.75 * rgb_neutral  # 75% gray tint, 25% panel hue

        # 1. Background: Vertical errors only, subtle panel color tint
        ax[k].errorbar(
            tab_info[idx_ztf]["x1"],
            t_vals.median(dim=("draw", "chain")).values,
            yerr=[
                t_vals.median(dim=("draw", "chain")).values
                - np.percentile(t_vals.values, 16, axis=(0, 1)),
                np.percentile(t_vals.values, 84, axis=(0, 1))
                - t_vals.median(dim=("draw", "chain")).values,
            ],
            fmt="none",
            ecolor=pt_color,
            elinewidth=0.5,
            alpha=0.1,
            zorder=1,
        )

        # 2. Scatter Points: No dark borders, soft color-blending density cloud
        ax[k].scatter(
            tab_info[idx_ztf]["x1"],
            t_vals.median(dim=("draw", "chain")).values,
            color=pt_color,
            edgecolor="none",
            s=50,
            alpha=0.4,
            zorder=2,
        )

        ax[k].text(
            0.06,
            0.94,
            rf"${thresholds[k]}\%$",
            transform=ax[k].transAxes,
            verticalalignment="top",
            horizontalalignment="left",
        )

        ax[k].grid(True, linestyle=":", alpha=0.4, zorder=0)
        ax[k].set_xlabel(r"$x_1$")

        # Overlay the fitted relation where one is supplied (only the 30% sample).
        result = fits.get(thresholds[k])
        if result is not None:
            plot_relation(
                result,
                ax=ax[k],
                x_grid=np.linspace(-3.3, 2.3, 100),
                color=line_color,
            )

    # Paper consistency: Full four-sided layout remains intact
    ax[0].set_xlim(-3.25, 2.25)
    ax[0].xaxis.set_major_locator(plt.MultipleLocator(1))
    ax[0].xaxis.set_minor_locator(plt.MultipleLocator(0.2))
    ax[0].yaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax[0].yaxis.set_minor_locator(plt.MultipleLocator(0.1))

    final_label = r"$\alpha_r$" if label == "alpha_0" else rf"${label}$"
    ax[0].set_ylabel(final_label)

    return ax


def get_t_rise_from_thresh(sample, f_thresh=0.025):
    T_PIVOT = 8.0
    exponent = sample["alpha_0"]  # only for power-law model right now
    log_t_thresh = (np.log10(f_thresh * 100) - np.log10(sample["Aprime"])) / exponent
    t_thresh = 10**log_t_thresh * T_PIVOT
    return sample["t_rise"] - t_thresh


def plot_corr_x1_t_rise(ztf_lib=None, fits=None):
    if ztf_lib is None:
        raise ValueError("Pass ztf_lib to plot_corr_x1_t_rise")
    if fits is None:
        raise ValueError("Pass fits mapping label -> BreakComparison")

    import seaborn as sns
    from scipy.stats import pearsonr
    import numpy as np
    import matplotlib.pyplot as plt

    # --- NEW COLOR MAP ---
    colors = sns.color_palette("flare", n_colors=2)

    # --- 1. Data Preparation ---
    # Separate the baseline t_rise for overplotting
    t_rise_base = ztf_lib.post_sample["t_rise"]

    # Keep only the r band corrected t_rise samples for different thresholds
    f_thresh_list = [0.025, 0.1]
    f_thresh_pcts = ["2_5", "10"]

    # Left Panel Data: The adjusted rise time (from threshold to peak)
    t_rise_samples = [
        get_t_rise_from_thresh(ztf_lib.post_sample, f_thresh=f_thresh)[
            ..., 1
        ]  # Only r-band
        for f_thresh in f_thresh_list
    ]

    # Right Panel Data: The threshold duration itself (from first light to threshold)
    t_thresh_samples = [t_rise_base - t_sample for t_sample in t_rise_samples]

    # Cast to numpy arrays for safe masking later
    x1_means = np.array(tab_info[idx_early]["x1"])
    x1_errs = np.array(tab_info[idx_early]["x1_err"])

    # Flatten the baseline chain/draw for correlation calculations later
    t_base_vals = t_rise_base.stack(sample=("chain", "draw")).values.T

    # --- 2. Plotting ---
    # Height ratios 1:0.618 for vertical orientation
    fig, ax = plt.subplots(
        2,
        1,
        figsize=(6, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 0.618]},
        constrained_layout=True,
    )

    # Pair the axes with their respective datasets
    datasets = [t_rise_samples, t_thresh_samples]

    for i, (ax_i, dataset) in enumerate(zip(ax, datasets)):
        # --- i) Baseline Correlation (Top Panel Only) ---
        if i == 0:
            n_samples_base, n_objects_base = t_base_vals.shape
            x1_samples_base = np.random.normal(
                loc=x1_means, scale=x1_errs, size=(n_samples_base, n_objects_base)
            )
            rho_posterior_base = np.array(
                [
                    pearsonr(t_base_vals[j], x1_samples_base[j])[0]
                    for j in range(n_samples_base)
                ]
            )

            rho_m_base = np.median(rho_posterior_base)
            rho_up_base = np.percentile(rho_posterior_base, 84) - rho_m_base
            rho_dn_base = rho_m_base - np.percentile(rho_posterior_base, 16)

            ax_i.text(
                0.95,
                0.05,
                rf"$t_\mathrm{{fl}}$$:$ $\rho = {rho_m_base:.2f}_{{-{rho_dn_base:.2f}}}^{{+{rho_up_base:.2f}}}$",
                transform=ax_i.transAxes,
                ha="right",
                va="bottom",
                fontweight="bold",
                color="0.6",
            )

        # --- ii) Loop Through Thresholds ---
        for k, t_sample in enumerate(dataset):
            current_color = colors[k]

            # Flatten chain/draw: (n_samples, n_objects)
            t_vals = t_sample.stack(sample=("chain", "draw")).values.T
            n_samples, n_objects = t_vals.shape

            # Calculate point estimates for scatter
            t_mean = np.median(t_vals, axis=0)
            t_err_low = t_mean - np.percentile(t_vals, 16, axis=0)
            t_err_high = np.percentile(t_vals, 84, axis=0) - t_mean

            # 1. Plot error bars (Faded style matching reference)
            ax_i.errorbar(
                x1_means,
                t_mean,
                xerr=x1_errs,
                yerr=[t_err_low, t_err_high],
                fmt="none",
                ecolor=current_color,
                elinewidth=0.5,
                alpha=0.1,
                zorder=1,
            )

            # 2. Plot scatter points (Simplified Hollow Style)
            ax_i.scatter(
                x1_means,
                t_mean,
                facecolor=current_color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
                s=60,
                alpha=0.15,
            )

            # 3. Plot the R segmented relation and its confidence band
            thresh_pct = f_thresh_pcts[k]
            label_predictive = "t_rise_from" if i == 0 else "t_thresh"
            fit_key = f"{label_predictive}_{thresh_pct}"
            plot_relation(
                fits[fit_key],
                ax=ax_i,
                x_grid=np.linspace(-3.3, 2.3, 100),
                color=current_color,
            )

            # Active Data Correlation (Top Panel Only)
            if i == 0:
                # Posterior correlation sampling
                x1_samples = np.random.normal(
                    loc=x1_means, scale=x1_errs, size=(n_samples, n_objects)
                )

                # Calculate active correlation for each draw
                rho_posterior = np.array(
                    [pearsonr(t_vals[j], x1_samples[j])[0] for j in range(n_samples)]
                )

                rho_m = np.median(rho_posterior)
                rho_up = np.percentile(rho_posterior, 84) - rho_m
                rho_dn = rho_m - np.percentile(rho_posterior, 16)

                y_pos = 0.96 - (k * 0.08)

                ax_i.text(
                    0.05,
                    y_pos,
                    rf"$t_{{{f_thresh_list[k] * 100:g}\%}}$$:$ $\rho = {rho_m:.2f}_{{-{rho_dn:.2f}}}^{{+{rho_up:.2f}}}$",
                    transform=ax_i.transAxes,
                    ha="left",
                    va="top",
                    fontweight="bold",
                    color=current_color,
                )

        # Apply grid to both panels
        ax_i.grid(True, linestyle=":", alpha=0.4)

    # --- 3. Final Formatting ---
    ax[1].set_xlabel(r"$x_1$")
    ax[0].set_ylabel(r"$t_\mathrm{rise} - t_{\mathrm{X}\%, r}\,\mathrm{[day]}$")
    ax[1].set_ylabel(r"$t_{\mathrm{X}\%, r}\,\mathrm{[day]}$")

    # Y-axis ticks for the top panel (large day values)
    ax[0].yaxis.set_major_locator(plt.MultipleLocator(2))
    ax[0].yaxis.set_minor_locator(plt.MultipleLocator(0.4))

    # Y-axis ticks for the bottom panel (small day values)
    ax[1].yaxis.set_major_locator(plt.MultipleLocator(2))
    ax[1].yaxis.set_minor_locator(plt.MultipleLocator(0.5))

    # X-axis limits and tick management
    ax[1].xaxis.set_major_locator(plt.MultipleLocator(1))
    ax[1].xaxis.set_minor_locator(plt.MultipleLocator(0.2))

    return ax


def plot_corr_x1_for_three_params(
    ztf_lib,
    idx_values: list[int] = None,
    fits=None,
    threshold_text: str | None = r"$30\%$",
):
    if fits is None:
        raise ValueError("Pass fits mapping label -> BreakComparison")

    dr_dir = "ztf_snia_dr2"
    tab_info = Table.read(
        "./data/ztf_snia_dr2/tables/snia_data_basic_normal.csv", format="ascii.csv"
    )
    idx = (
        (tab_info["volume_limited"] == 1)
        & (tab_info["early_coverage"] == 1)
        & (tab_info["baseline_coverage"] == 1)
    )

    # Note: sharey=False here because each panel displays a different physical parameter
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharex=True, constrained_layout=True)

    # Adopted the burnt-orange color from your 30% threshold palette for consistency
    color = "#CC6A56"

    # Explicitly blend RGB vectors to create a desaturated, neutral point color
    rgb_line = np.array(mcolors.to_rgb(color))
    rgb_neutral = np.array(mcolors.to_rgb("#F0F0F0"))  # Light neutral gray base
    pt_color = 0.25 * rgb_line + 0.75 * rgb_neutral  # 75% gray tint, 25% panel hue

    labels = ["alpha_0", "alpha_g_r", "t_rise"]

    for k, label in enumerate(labels):
        if idx_values is None:
            idx_value = None
        else:
            idx_value = idx_values[k]

        if idx_value is None:
            t_vals = ztf_lib.post_sample[label]
        else:
            t_vals = ztf_lib.post_sample[label][..., idx_value]

        idx_ztf = idx & np.isin(tab_info["ztfname"], ztf_lib.ztfid_lib)

        # 1. Cleaner Background: Vertical errors only, subtle panel color tint
        ax[k].errorbar(
            tab_info[idx_ztf]["x1"],
            t_vals.median(dim=("draw", "chain")).values,
            yerr=[
                t_vals.median(dim=("draw", "chain")).values
                - np.percentile(t_vals.values, 16, axis=(0, 1)),
                np.percentile(t_vals.values, 84, axis=(0, 1))
                - t_vals.median(dim=("draw", "chain")).values,
            ],
            fmt="none",
            ecolor=pt_color,
            elinewidth=0.5,
            alpha=0.1,
            zorder=1,
        )

        # 2. Scatter Points: No dark borders, soft color-blending density cloud
        ax[k].scatter(
            tab_info[idx_ztf]["x1"],
            t_vals.median(dim=("draw", "chain")).values,
            color=pt_color,
            edgecolor="none",
            s=50,
            alpha=0.4,
            zorder=2,
        )

        # 3. R segmented relation and its pointwise confidence band
        plot_relation(
            fits[label],
            ax=ax[k],
            x_grid=np.linspace(-3.3, 2.3, 100),
            color=color,
        )

        # Set specific y-axis labels and independent tick marks for each unique parameter
        if label == "t_rise":
            ax[k].set_ylabel(r"$t_{\mathrm{rise}}\,\,[\mathrm{day}]$")
            ax[k].yaxis.set_major_locator(plt.MultipleLocator(2))
            ax[k].yaxis.set_minor_locator(plt.MultipleLocator(0.5))
        elif label == "alpha_0":
            ax[k].set_ylabel(r"$\alpha_r$")
            ax[k].yaxis.set_major_locator(plt.MultipleLocator(0.5))
            ax[k].yaxis.set_minor_locator(plt.MultipleLocator(0.1))
        elif label == "alpha_g_r":
            ax[k].set_ylabel(r"$\alpha_g - \alpha_r$")
            ax[k].yaxis.set_major_locator(plt.MultipleLocator(0.5))
            ax[k].yaxis.set_minor_locator(plt.MultipleLocator(0.1))

        if threshold_text is not None:
            ax[k].text(
                0.06,
                0.94,
                threshold_text,
                transform=ax[k].transAxes,
                fontsize=18,
                verticalalignment="top",
                horizontalalignment="left",
            )

        ax[k].grid(True, linestyle=":", color="#CCCCCC", alpha=0.4, zorder=0)
        ax[k].set_xlabel(r"$x_1$")

    # Global X-axis styling across all shared panels
    ax[0].set_xlim(-3.25, 2.25)
    ax[0].xaxis.set_major_locator(plt.MultipleLocator(1))
    ax[0].xaxis.set_minor_locator(plt.MultipleLocator(0.2))

    return ax


def plot_segmented_check(
    ztf_lib, fits, *, idx_values: list[int] = None
):
    """Plot the 30% segmented check with independent per-outcome breakpoints."""

    if idx_values is None:
        idx_values = [1, None, None]
    ax = plot_corr_x1_for_three_params(
        ztf_lib, idx_values=idx_values, fits=fits, threshold_text=None
    )
    color = "#CC6A56"
    z68 = norm.ppf(0.84)
    for panel, label in zip(ax, ("alpha_0", "alpha_g_r", "t_rise")):
        broken = fits[label].broken
        half = z68 * broken.breakpoint.std_err
        panel.fill_between(
            [broken.breakpoint.value - half, broken.breakpoint.value + half],
            0.0,
            1.0,
            transform=panel.get_xaxis_transform(),
            color=color,
            alpha=0.14,
            linewidth=0,
            zorder=0,
        )
        change = broken.beta1_minus_beta2
        half_change = z68 * change.std_err
        panel.text(
            0.04,
            0.95,
            rf"$\Delta\beta={change.value:.2f}"
            rf"^{{+{half_change:.2f}}}_{{-{half_change:.2f}}}$",
            transform=panel.transAxes,
            ha="left",
            va="top",
            fontsize=11,
        )
    return ax


def format_estimate(estimate: Estimate, decimals: int = 2) -> str:
    """Format a fitted estimate with asymmetric confidence limits."""

    fmt = f"{{:.{decimals}f}}"
    value = estimate.value
    return (
        f"${fmt.format(value)}^{{+{fmt.format(estimate.ci_high - value)}}}"
        f"_{{-{fmt.format(value - estimate.ci_low)}}}$"
    )


def _format_pvalue(p: float) -> str:
    if p >= 0.001:
        return f"${p:.3f}$"
    if p <= 0.0:
        return "$<10^{-300}$"
    exponent = int(np.floor(np.log10(p)))
    mantissa = p / 10.0**exponent
    return (
        f"${mantissa:.1f}\\times10^{{{exponent}}}$"
    )


def save_to_latex_table(
    comparison_t_rise,
    comparison_alpha,
    comparison_alpha_g_r,
    filename="./paper/table_segmented.tex",
):
    """Write the segmented-fit parameter table, including BIC and Davies test."""

    runs = [comparison_t_rise, comparison_alpha, comparison_alpha_g_r]
    ci_level = runs[0].ci_level
    ci_percent = 100 * ci_level
    if any(fit.broken.intrinsic_scatter is None for fit in runs):
        raise ValueError(
            "The parameter table requires estimated intrinsic scatter."
        )

    def estimates(fit):
        return [
            fit.broken.intercept,
            fit.broken.slope_left,
            fit.broken.slope_right,
            fit.broken.beta1_minus_beta2,
            fit.broken.breakpoint,
        ]

    tex_params = [
        "\\beta_0",
        "\\beta_1",
        "\\beta_2",
        "\\beta_1 - \\beta_2",
        "x_b",
    ]
    rows = []
    for i, tex_p in enumerate(tex_params):
        row_vals = [
            format_estimate(estimates(fit)[i], decimals=2) for fit in runs
        ]
        rows.append(f"${tex_p}$ & " + " & ".join(row_vals) + " \\\\")

    rows.append(
        "$\\sigma_{\\mathrm{int}}$ & "
        + " & ".join(
            f"${fit.broken.intrinsic_scatter:.2f}$" for fit in runs
        )
        + " \\\\"
    )
    rows.append(
        "$\\mathrm{BIC}\\ (\\mathrm{linear})$ & "
        + " & ".join(f"${fit.bic_linear:.1f}$" for fit in runs)
        + " \\\\"
    )
    rows.append(
        "$\\mathrm{BIC}\\ (\\mathrm{one\\ break})$ & "
        + " & ".join(f"${fit.bic_broken:.1f}$" for fit in runs)
        + " \\\\"
    )
    rows.append(
        "$\\Delta\\mathrm{BIC}$ & "
        + " & ".join(f"${fit.delta_bic:+.1f}$" for fit in runs)
        + " \\\\"
    )
    rows.append(
        "$\\mathrm{AIC}\\ (\\mathrm{linear})$ & "
        + " & ".join(f"${fit.linear.aic:.1f}$" for fit in runs)
        + " \\\\"
    )
    rows.append(
        "$\\mathrm{AIC}\\ (\\mathrm{one\\ break})$ & "
        + " & ".join(f"${fit.broken.aic:.1f}$" for fit in runs)
        + " \\\\"
    )
    rows.append(
        "$\\Delta\\mathrm{AIC}$ & "
        + " & ".join(
            f"${fit.linear.aic - fit.broken.aic:+.1f}$" for fit in runs
        )
        + " \\\\"
    )
    rows.append(
        "$p_{\\mathrm{Davies}}$ & "
        + " & ".join(_format_pvalue(fit.davies.p_value) for fit in runs)
        + " \\\\"
    )

    data_rows = "\n".join(rows)
    latex_table = f"""\\begin{{deluxetable}}{{cccc}}
    \\tablecaption{{Weighted segmented-regression inference for the early-time properties -- $x_1$ relations, with a common intrinsic scatter estimated for each model. The last rows give BIC and AIC for the straight-line and one-break models, $\\Delta\\mathrm{{BIC}}=\\mathrm{{BIC}}_{{\\rm linear}}-\\mathrm{{BIC}}_{{\\rm one\\ break}}$ and $\\Delta\\mathrm{{AIC}}=\\mathrm{{AIC}}_{{\\rm linear}}-\\mathrm{{AIC}}_{{\\rm one\\ break}}$ (positive favours a break), and the Davies test for a change in slope. Entries are estimates with {ci_percent:g}\\% confidence intervals; the breakpoint interval is the score interval and $\\sigma_{{\\rm int}}$ is the estimated intrinsic scatter. The information criteria include the scatter parameter in the parameter count.
    \\label{{tab:segmented_broken_params}}}}
    \\tablehead{{
    \\colhead{{Parameter}} & \\colhead{{$t_\\mathrm{{rise}}$\\,[day]}} & \\colhead{{$\\alpha_r$}} & \\colhead{{$\\alpha_g - \\alpha_r$}}
    }}
    \\startdata
    {data_rows}
    \\enddata
    \\end{{deluxetable}}
    """

    with open(filename, "w") as f:
        f.write(latex_table)

    print(f"Success! Table successfully exported to {filename}")


def get_iau(source_id: str) -> str:
    cache = dict(
        ZTF18aceathd="SN2018ikr",
        ZTF20aaqpxtm="SN2020dgc",
    )
    if source_id in cache:
        return cache[source_id]
    url = "https://fritz.science/api/sources"
    # Add query parameters to filter by TNS names
    params = {
        "hasTNSname": "true",  # This ensures only sources with TNS names are queried
        "sourceID": source_id[2:],  # Remove the "SN" or "AT" prefix
    }
    try:
        response = requests.get(url, headers=HEADERS, params=params, timeout=10)
    except requests.RequestException as exc:
        print(f"Could not look up TNS name for {source_id}: {exc}")
        return None
    if response.status_code == 200:
        data = response.json()["data"]
        source = data["sources"]
        for src in source:
            if "tns_name" in src:
                # src["tns_name"] can be 2020aa, SN2020aa, AT2020aa, SN 2020aa, etc.
                tns_name = src["tns_name"].replace(" ", "")
                if tns_name.startswith("SN") or tns_name.startswith("AT"):
                    return tns_name
                else:
                    return f"SN{tns_name}"

        print(f"No SN source found for {source_id}")
        return None
    else:
        print(f"Failed to get ZTF ID for {source_id}")
        print(response.json())
        return None


def broken_linear(x, a1, b1, a2, b2):
    """Piecewise linear: (a1*x + b1) for x < 0, (a2*x + b2) for x >= 0"""
    return np.where(x < 0, a1 * x + b1, a2 * x + b2)


def linear_func(x, a, b):
    return a * x + b


def plot_corr_trise_vs_alphas(ztf_lib):
    """
    Plots t_rise - t_2.5% vs. alpha_r (left) and alpha_g - alpha_r (right).
    Bins the data based on t_rise - t_2.5% from 14 to 19.
    """
    fig, ax = plt.subplots(
        1, 2, figsize=(6.5, 3.5), sharex=False, sharey=True, constrained_layout=True
    )

    # 1. Calculate the y-axis values: t_rise - t_2.5% 
    # r-band corresponds to index 1 in the "filt" dimension
    t_rise_samples = ztf_lib.post_sample["t_from_thresh"][..., 1]
    y_med = t_rise_samples.median(dim=("draw", "chain")).values
    y_err_low = y_med - np.percentile(t_rise_samples.values, 16, axis=(0, 1))
    y_err_high = np.percentile(t_rise_samples.values, 84, axis=(0, 1)) - y_med

    # 2. Calculate the x-axis values
    alpha_r_samples = ztf_lib.post_sample["alpha_0"][..., 1]
    alpha_g_r_samples = (
        ztf_lib.post_sample["alpha_0"][..., 0]
        - ztf_lib.post_sample["alpha_0"][..., 1]
    )

    x_samples_list = [alpha_r_samples, alpha_g_r_samples]
    x_labels = [r"$\alpha_r$", r"$\alpha_g - \alpha_r$"]

    # 3. Setup binning on the y-axis (14 to 19, giving 5 bins)
    y_bins = np.arange(14, 19.1, 1)  # Bins: [14-15), [15-16), ..., [18-19]  
    # colors = sns.color_palette("blend:#4F8699,#F0D6BC", n_colors=2)

    for k, x_samples in enumerate(x_samples_list):
        # Calculate median and error for the x-axis variables
        x_med = x_samples.median(dim=("draw", "chain")).values
        x_err_low = x_med - np.percentile(x_samples.values, 16, axis=(0, 1))
        x_err_high = np.percentile(x_samples.values, 84, axis=(0, 1)) - x_med

        # Plot individual scatter points (background)
        ax[k].errorbar(
            x_med,
            y_med,
            xerr=[x_err_low, x_err_high],
            yerr=[y_err_low, y_err_high],
            fmt="o",
            color="0.9",
            alpha=0.5,
            elinewidth=0.5,
            markersize=5,
            zorder=1,
        )

        # Bin the x-data based on the y-median values
        m_bin_centers, c_bin_med, c_bin_err_low, c_bin_err_high = get_param_bins(
            t_vals=x_samples,
            param_vals=y_med,
            param_bins=y_bins,
            err_type="median",
        )

        # Plot binned medians
        ax[k].errorbar(
            c_bin_med,
            m_bin_centers,
            xerr=[c_bin_err_low, c_bin_err_high],
            fmt="s",
            color="#F0D6BC",
            markeredgecolor="k",
            ecolor="k",
            markersize=12,
            capsize=6,
            zorder=10,
        )

        # Formatting
        ax[k].set_xlabel(x_labels[k])
        ax[k].grid(True, linestyle=":", alpha=0.4)

    ax[0].set_ylabel(r"$t_{\mathrm{rise}} - t_{2.5\%, r}\,\mathrm{[day]}$")

    return ax


def plot_sub_near_Mch(ztf_lib, x_type="x1"):

    # --- Data Loading ---
    tab_full_lc = pd.read_csv("./data/Sarin2026_results.csv")
    tab_full_lc = tab_full_lc[tab_full_lc["flag"] == "ok"]

    # 3x3 layout: columns share x_1, rows share property ranges
    fig, ax = plt.subplots(
        3, 3, figsize=(12, 9), sharex=True, sharey="row", constrained_layout=True
    )

    # --- Color Setup ---
    color_sub = "#4daf4a"  # Sub-Mch (< 1.2 Msun)
    color_near = "#C64329"  # Near-Mch (1.2 - 1.5 Msun)
    color_super = "#d6ab2a"  # Super-Mch (> 1.5 Msun)

    # 1. Define quantities for rows
    t_rise = ztf_lib.post_sample["t_rise"]
    t_rise_from_2_5 = ztf_lib.post_sample["t_from_thresh"][..., 1]
    t_rise_r_2_5 = t_rise - t_rise_from_2_5
    alpha_r = ztf_lib.post_sample["alpha_0"][..., 1]
    g_minus_r = ztf_lib.post_sample["alpha_0"][..., 0] - alpha_r

    if x_type == "x1":
        # X-axis data (constant x1)
        x1_val = np.array(tab_info[idx_early]["x1"])
        x1_err = np.array(tab_info[idx_early]["x1_err"])
    elif x_type == "t_rise":
        # X-axis data (t_rise)
        x1_val = t_rise_from_2_5.median(dim=("draw", "chain")).values
        x1_err_low = x1_val - np.percentile(t_rise_from_2_5.values, 16, axis=(0, 1))
        x1_err_high = np.percentile(t_rise_from_2_5.values, 84, axis=(0, 1)) - x1_val
        # Keep them separated as components to handle masking cleanly

    # 2. Create Masks for Ejecta Mass Columns
    current_names = ztf_lib.ztfid_lib
    mej_lookup = tab_full_lc.set_index("name")["mej_median"]
    current_mej_values = mej_lookup.reindex(current_names).values

    mask_sub = current_mej_values < 1.2
    mask_near = (current_mej_values >= 1.2) & (current_mej_values <= 1.5)
    mask_super = current_mej_values > 1.5

    # 3. Structural Mapping configuration
    plot_configs = [
        {
            "data": t_rise,
            "label": r"$t_\mathrm{rise}$",
            "ylim": (14.5, 23.5),
            "major_loc": 2,
            "minor_loc": 0.4,
        },
        {
            "data": alpha_r,
            "label": r"$\alpha_r$",
            "ylim": (0.8, 3.3),
            "major_loc": 0.5,
            "minor_loc": 0.1,
        },
        {
            "data": g_minus_r,
            "label": r"$\alpha_g - \alpha_r$",
            "ylim": (-0.15, 0.55),
            "major_loc": 0.2,
            "minor_loc": 0.04,
        },
    ]

    mass_groups = [
        (mask_sub, color_sub, r"$M_\mathrm{ej} < 1.2$"),
        (mask_near, color_near, r"$1.2 \le M_\mathrm{ej} \le 1.5$"),
        (mask_super, color_super, r"$M_\mathrm{ej} > 1.5$"),
    ]

    # --- 4. Main Matrix Plotting Loop ---
    for row, config in enumerate(plot_configs):
        y_val_samples = config["data"]
        if x_type == "x1":  # Fixed string typo from "x_1"
            x_val_samples = np.random.normal(
                loc=x1_val,
                scale=x1_err,
                size=y_val_samples.shape,
            )
        elif x_type == "t_rise":
            x_val_samples = t_rise_from_2_5

        y_val = y_val_samples.median(dim=("draw", "chain")).values
        y_err_low = y_val - np.percentile(y_val_samples.values, 16, axis=(0, 1))
        y_err_high = np.percentile(y_val_samples.values, 84, axis=(0, 1)) - y_val

        for col, (mask, color, mass_lbl) in enumerate(mass_groups):
            ax_panel = ax[row, col]

            if np.sum(mask) == 0:
                ax_panel.grid(True, linestyle=":", alpha=0.4, zorder=0)
                continue

            # Safe slice handling for symmetric vs asymmetric x-errors
            if x_type == "x1":
                xerr_masked = x1_err[mask]
            elif x_type == "t_rise":
                xerr_masked = [x1_err_low[mask], x1_err_high[mask]]

            # i) Clean background error bars
            ax_panel.errorbar(
                x1_val[mask],
                y_val[mask],
                xerr=xerr_masked,
                yerr=[y_err_low[mask], y_err_high[mask]],
                fmt="none",
                ecolor="0.75",
                elinewidth=0.5,
                alpha=0.5,
                zorder=1,
                capsize=2,
            )

            # ii) Scatter points with boundary edge bleeding eliminated
            ax_panel.scatter(
                x1_val[mask],
                y_val[mask],
                color=color,
                edgecolor="white",
                s=80,
                # lw=1,
                alpha=0.8,
                zorder=2,
            )

            # iii) Clean, unstacked correlation annotations per panel
            if np.sum(mask) > 1:
                rho_posterior_list = []
                y_vals_np = y_val_samples.values
                x_vals_np = x_val_samples

                for c in range(y_val_samples.shape[0]):
                    for d in range(y_val_samples.shape[1]):
                        x_slice = x_vals_np[c, d, mask]
                        y_slice = y_vals_np[c, d, mask]
                        r, _ = pearsonr(x_slice, y_slice)
                        rho_posterior_list.append(r)

                rho_posterior = np.array(rho_posterior_list)
                r_val = np.median(rho_posterior)
                r_err_low = r_val - np.percentile(rho_posterior, 16)
                r_err_high = np.percentile(rho_posterior, 84) - r_val

                ax_panel.text(
                    0.08,
                    0.81,  # Shifted to bottom right to avoid parameter label clashes
                    rf"$\rho = {r_val:.2f}_{{-{r_err_low:.2f}}}^{{+{r_err_high:.2f}}}$",
                    transform=ax_panel.transAxes,
                    verticalalignment="bottom",
                    horizontalalignment="left",
                    color=color,
                    fontweight="bold",
                    fontsize=20,
                    bbox=dict(
                        facecolor="white",
                        alpha=0.75,  # Controls transparency
                        edgecolor="none",  # Removes the harsh box border
                        boxstyle="round,pad=0.2",  # Smooths the corners and adds clean padding
                    ),
                )

            # iv) Layout and Label Optimization
            ax_panel.grid(True, linestyle=":", alpha=0.4, zorder=0)
            ax_panel.set_ylim(config["ylim"])
            ax_panel.yaxis.set_major_locator(plt.MultipleLocator(config["major_loc"]))
            ax_panel.yaxis.set_minor_locator(plt.MultipleLocator(config["minor_loc"]))

            # Row/Column titles and axis ticks boundaries labels
            if row == 0:
                ax_panel.set_title(
                    rf"{mass_lbl}$\,{{M_\odot}}$",
                    fontweight="bold",
                    color=color,
                )
            if col == 0:
                ax_panel.set_ylabel(config["label"])
            if row == len(plot_configs) - 1:
                ax_panel.set_xlabel(
                    "$x_1$" if x_type == "x1" else r"$t_{2.5\%, r}\,\mathrm{[day]}$"
                )

    # Final tick formatting on shared X layout parameters
    if x_type == "x1":
        ax[-1, 0].set_xlim(-3.3, 2.3)
        ax[-1, 0].xaxis.set_major_locator(plt.MultipleLocator(1))
        ax[-1, 0].xaxis.set_minor_locator(plt.MultipleLocator(0.2))
        
    elif x_type == "t_rise":
        ax[-1, 0].xaxis.set_major_locator(plt.MultipleLocator(5))
        ax[-1, 0].xaxis.set_minor_locator(plt.MultipleLocator(1))

    return ax


def get_pearson_posterior(x_post, y_post):
    x = np.asarray(x_post)
    y = np.asarray(y_post)
    
    # If one of the inputs is 1D (like x1), broadcast it to match the posterior shape
    if x.ndim == 1 and y.ndim > 1:
        x = np.broadcast_to(x, y.shape)
    elif y.ndim == 1 and x.ndim > 1:
        y = np.broadcast_to(y, x.shape)
        
    # Center the data along the object dimension (axis=-1)
    x_c = x - np.mean(x, axis=-1, keepdims=True)
    y_c = y - np.mean(y, axis=-1, keepdims=True)
    
    # Compute the correlation coefficient
    covariance = np.sum(x_c * y_c, axis=-1)
    variance_x = np.sum(x_c**2, axis=-1)
    variance_y = np.sum(y_c**2, axis=-1)
    
    return covariance / np.sqrt(variance_x * variance_y)


def print_r_stats(label, name, r_post):
    med = np.median(r_post)
    low = med - np.percentile(r_post, 16)
    high = np.percentile(r_post, 84) - med
    print(f"{label}: rho({name}) = {med:.2f} +{high:.2f} -{low:.2f}")


def show_t_rise_alpha_r(ax, ztf_lib, **kwargs):
    t_rise = ztf_lib.post_sample["t_from_thresh"][..., 1]
    alpha_r = ztf_lib.post_sample["alpha_0"][..., 1]

    ax.errorbar(
        t_rise.median(dim=("draw", "chain")).values,
        alpha_r.median(dim=("draw", "chain")).values,
        xerr=[
            t_rise.median(dim=("draw", "chain")).values
            - np.percentile(t_rise.values, 16, axis=(0, 1)),
            np.percentile(t_rise.values, 84, axis=(0, 1))
            - t_rise.median(dim=("draw", "chain")).values,
        ],
        yerr=[
            alpha_r.median(dim=("draw", "chain")).values
            - np.percentile(alpha_r.values, 16, axis=(0, 1)),
            np.percentile(alpha_r.values, 84, axis=(0, 1))
            - alpha_r.median(dim=("draw", "chain")).values,
        ],
        fmt="o",
        **kwargs,
    )


def plot_pp_2d(
    pp_datasets,
    labels=None,
    colors=None,
    bw_adjust=1.0,
    figsize=(6.5, 6.5),
    alpha_1d=0.25,
    alpha_2d=0.12,
    lw=1.5,
):
    if isinstance(pp_datasets, xr.Dataset):
        pp_datasets = [pp_datasets]

    n_data = len(pp_datasets)

    if labels is None:
        labels = [None] * n_data
    if colors is None:
        colors = sns.color_palette("husl", n_data)

    flat = []
    for pp in pp_datasets:
        tr = pp["t_rise"].values.ravel()

        if "alpha_0" in pp:
            a0 = pp["alpha_0"].values[..., 1].ravel()
        else:
            a0 = None

        flat.append((tr, a0))

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1, 4],
        width_ratios=[4, 1],
    )

    # Simplified axes setup with proper sharing
    ax_bot = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_bot)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_bot)

    # 1, 2 sigma levels
    line_levels = [0.1353, 0.6065]
    fill_levels = [0.1353, 0.6065, 1.0]

    for k, (tr, a0) in enumerate(flat):
        if a0 is not None:
            # Top 1D KDE (t_rise)
            sns.kdeplot(
                x=tr,
                ax=ax_top,
                color=colors[k],
                fill=True,
                alpha=alpha_1d,
                bw_adjust=bw_adjust,
                lw=lw,
                label=labels[k],
            )

            # Right 1D KDE (alpha_r)
            sns.kdeplot(
                y=a0,
                ax=ax_right,
                color=colors[k],
                fill=True,
                alpha=alpha_1d,
                bw_adjust=bw_adjust,
                lw=lw,
            )

            # Bottom 2D KDE (t_rise vs alpha_r)
            sns.kdeplot(
                x=tr,
                y=a0,
                ax=ax_bot,
                color=colors[k],
                fill=True,
                alpha=alpha_2d,
                bw_adjust=bw_adjust,
                levels=fill_levels,
            )
            sns.kdeplot(
                x=tr,
                y=a0,
                ax=ax_bot,
                color=colors[k],
                fill=False,
                alpha=alpha_1d * 3,
                bw_adjust=bw_adjust,
                lw=lw,
                levels=line_levels,
            )

    # Formatting
    ax_bot.set_ylim(1, 5)
    ax_bot.set_xlabel(r"$t_\mathrm{rise}\,\mathrm{[day]}$")
    ax_bot.set_ylabel(r"$\alpha_r$")

    # Hide duplicate tick labels for shared axes
    ax_top.set_xlim(5, 35)
    ax_top.tick_params(labelbottom=False, bottom=False)
    ax_top.set_xlabel("")

    ax_right.tick_params(labelleft=False, left=False)
    ax_right.set_ylabel("")

    if any(labels):
        handles = [plt.Line2D([0], [0], color=colors[k], lw=3) for k in range(n_data)]
        ax_bot.legend(
            handles, labels, frameon=False, loc="upper left", handlelength=1.5
        )

    for ax in [ax_top, ax_bot, ax_right]:
        sns.despine(ax=ax)

    # Extra despining to clean up the marginal axes
    sns.despine(ax=ax_top, left=True)
    ax_top.tick_params(left=False, labelleft=False)
    ax_top.set_ylabel("")

    sns.despine(ax=ax_right, bottom=True)
    ax_right.tick_params(bottom=False, labelbottom=False)
    ax_right.set_xlabel("")

    return fig, (ax_top, ax_bot, ax_right)


def median_interval(samples):
    """Return median, lower error and upper error for an (..., obj) sample array.

    Percentiles are taken over the first two axes (chain, draw), matching the
    convention used throughout the original notebook.
    """
    values = np.asarray(samples.values if hasattr(samples, "values") else samples)
    med = np.median(values, axis=(0, 1))
    lo = med - np.percentile(values, 16, axis=(0, 1))
    hi = np.percentile(values, 84, axis=(0, 1)) - med
    return med, lo, hi


def x1_for_ztfids(ztfid_lib):
    """Look up x1 and x1_err in the standard DR2 table for a ZTF-ID list."""
    names = np.asarray(tab_info["ztfname"], dtype=str)
    index = {name: i for i, name in enumerate(names)}
    ids = np.asarray(list(ztfid_lib), dtype=str)
    try:
        positions = np.array([index[name] for name in ids], dtype=int)
    except KeyError as exc:
        raise KeyError(f"ZTF ID not found in DR2 table: {exc}") from exc
    return (
        np.asarray(tab_info["x1"])[positions],
        np.asarray(tab_info["x1_err"])[positions],
    )
