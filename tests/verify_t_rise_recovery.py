#!/usr/bin/env python3
"""Verify the canonical t_rise-last copula prior and analytical rise-time recovery.

The script checks the truncated-normal copula roundtrip, validates the
canonical Sigma/Corr ordering and alpha_0 lower bound in a saved posterior,
and compares the Rao-Blackwellized analytical t_rise posterior against an
exact one-dimensional numerical quadrature grid on stratified objects.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from astropy.table import Table
from jax.scipy.stats import norm

from snia_rise.constants import EPS
from snia_rise.model.lightcurve import SNLightCurveLib
from snia_rise.model.priors import (
    truncated_normal_icdf_from_unit_normal,
    truncated_normal_unit_normal_from_value,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POSTERIOR = (
    ROOT / "diagnostics_refactor/03fg_copula_posterior.nc"
)
DEFAULT_T0_TABLE = ROOT / "data/ztf_snia_dr2/tables/snia_data_basic_03fg.csv"
DEFAULT_FIGURE = Path(__file__).with_name("verify_t_rise_recovery.png")


def _flatten_array(value) -> np.ndarray:
    """Flatten chain/draw dimensions into one leading sample dimension."""
    if isinstance(value, xr.DataArray):
        dims = list(value.dims)
        if "chain" in dims and "draw" in dims:
            other = [d for d in dims if d not in ("chain", "draw")]
            data = np.asarray(value.transpose("chain", "draw", *other).values)
            return data.reshape((-1,) + data.shape[2:])
        return np.asarray(value.values)
    return np.asarray(value)


def _component_1d(value) -> np.ndarray:
    data = _flatten_array(value)
    if data.ndim > 1 and all(size == 1 for size in data.shape[1:]):
        data = data.reshape(data.shape[0])
    return np.asarray(data, dtype=np.float64)


def _component_2d(value) -> np.ndarray:
    data = _flatten_array(value)
    if data.ndim == 1:
        data = data[:, None]
    return np.asarray(data, dtype=np.float64)


def _load_t0_err(ds: xr.Dataset, table_path: Path | None) -> tuple[np.ndarray, list[str]]:
    """Return per-object t0_err in the rest-frame and optional object IDs."""
    n_obj = int(ds.sizes["obj"])
    obj_ids = (
        [str(v) for v in ds["obj"].values]
        if "obj" in ds.coords
        else [str(i) for i in range(n_obj)]
    )

    if "t0_err" in ds:
        t0_err = _flatten_array(ds["t0_err"]).astype(np.float64).reshape(-1)
        if t0_err.size == 1:
            t0_err = np.full(n_obj, t0_err[0])
        if t0_err.size != n_obj:
            raise ValueError(
                f"posterior t0_err has {t0_err.size} values for {n_obj} objects"
            )
        return t0_err, obj_ids

    if table_path is None:
        raise ValueError(
            "posterior has no t0_err variable; provide --t0-err-table in posterior object order"
        )
    table = Table.read(table_path, format="ascii.csv")
    if "t0_err" not in table.colnames:
        raise ValueError(f"{table_path} has no t0_err column")
    if len(table) != n_obj and "volume_limited" in table.colnames:
        volume_mask = np.asarray(table["volume_limited"]) == 1
        if int(np.sum(volume_mask)) == n_obj:
            table = table[volume_mask]
    if len(table) != n_obj:
        raise ValueError(
            f"t0_err table has {len(table)} rows for {n_obj} posterior objects; "
            "provide --t0-err-table filtered/reordered to the posterior object order"
        )

    t0_err = np.asarray(table["t0_err"], dtype=np.float64)
    for z_col in ("z", "redshift"):
        if z_col in table.colnames:
            t0_err = t0_err / (1.0 + np.asarray(table[z_col], dtype=np.float64))
            break

    for name_col in ("ztfname", "name", "object_id", "objid", "ztfid"):
        if name_col in table.colnames:
            ids = [str(v) for v in table[name_col]]
            if ids == obj_ids:
                return t0_err, obj_ids
            break
    return t0_err, obj_ids


def _load_posterior_arrays(posterior_path: Path):
    """Load Theta, Sigma, latent x scores, and t_rise_eff from a saved chain."""
    ds = xr.load_dataset(posterior_path)

    if "Theta" in ds:
        Theta = _flatten_array(ds["Theta"]).astype(np.float64)
    else:
        mean_t = _component_1d(ds["mean_t_rise"])
        mean_a = _component_2d(ds["mean_alpha_0"])
        mean_l = _component_2d(ds["mean_log_Aprime"])
        Theta = np.concatenate([mean_a, mean_l, mean_t[:, None]], axis=1)

    if "Sigma" in ds:
        Sigma = _flatten_array(ds["Sigma"]).astype(np.float64)
    else:
        sig_a = _component_2d(ds["sigma_alpha_0"])
        sig_l = _component_2d(ds["sigma_log_Aprime"])
        sig_t = _component_1d(ds["sigma_t_rise"])
        scales = np.concatenate([sig_a, sig_l, sig_t[:, None]], axis=1)
        if "Corr" in ds:
            corr = _flatten_array(ds["Corr"]).astype(np.float64)
            Sigma = scales[:, :, None] * scales[:, None, :] * corr
        else:
            d = scales.shape[1]
            Sigma = np.zeros((scales.shape[0], d, d), dtype=np.float64)
            idx = np.arange(d)
            Sigma[:, idx, idx] = scales**2

    if "x_k" in ds:
        x_k = _flatten_array(ds["x_k"]).astype(np.float64)
    else:
        alpha = _component_1d(ds["alpha_0"])
        alpha = _flatten_array(ds["alpha_0"]).astype(np.float64)
        log_amp = _flatten_array(ds["log_Aprime"]).astype(np.float64)
        n_alpha = alpha.shape[-1]
        n_log = log_amp.shape[-1]
        sigma_x = np.sqrt(
            np.diagonal(Sigma[:, :-1, :-1], axis1=1, axis2=2)
        )
        mu_x = Theta[:, :-1]
        n_extra = sigma_x.shape[-1] - n_alpha - n_log
        if n_extra != 0:
            raise ValueError(
                "This verification script expects no extra MVN alpha_1 block "
                "(curved alpha_1 is sampled separately)."
            )
        u_alpha = np.asarray(
            truncated_normal_unit_normal_from_value(
                alpha,
                loc=mu_x[:, None, :n_alpha],
                scale=sigma_x[:, None, :n_alpha],
                low=1.0 + EPS,
            )
        )
        u_log = (log_amp - mu_x[:, None, n_alpha:]) / sigma_x[
            :, None, n_alpha:
        ]
        x_k = np.concatenate([u_alpha, u_log], axis=-1)

    if "t_rise_eff" in ds:
        t_rise_eff = _flatten_array(ds["t_rise_eff"]).astype(np.float64)
    elif "t_fl" in ds:
        t_rise_eff = -_flatten_array(ds["t_fl"]).astype(np.float64)
    elif "t_rise" in ds:
        t_rise_eff = _flatten_array(ds["t_rise"]).astype(np.float64)
    else:
        raise ValueError("posterior has no t_rise_eff, t_fl, or t_rise variable")

    if t_rise_eff.ndim == 1:
        t_rise_eff = t_rise_eff[:, None]
    return Theta, Sigma, x_k, t_rise_eff, ds


def _conditional_posterior_moments(
    Theta, Sigma, x_k, t_rise_eff_k, t0_err_k
):
    """Conditional moments of intrinsic t_rise using canonical ordering."""
    Theta = jnp.asarray(Theta, dtype=jnp.float64)
    Sigma = jnp.asarray(Sigma, dtype=jnp.float64)
    x_k = jnp.asarray(x_k, dtype=jnp.float64)
    t_rise_eff_k = jnp.asarray(t_rise_eff_k, dtype=jnp.float64)
    t0_err_k = jnp.asarray(t0_err_k, dtype=jnp.float64)

    Sigma_xx = Sigma[:, :-1, :-1]
    Sigma_rx = Sigma[:, -1, :-1]
    Sigma_rr = Sigma[:, -1, -1]
    sigma_x = jnp.sqrt(jnp.diagonal(Sigma_xx, axis1=1, axis2=2))
    delta_x = sigma_x * x_k

    v = jnp.linalg.solve(Sigma_xx, delta_x[..., None])[..., 0]
    mu_r_given_x = Theta[:, -1] + jnp.einsum("sd,sd->s", Sigma_rx, v)
    w = jnp.linalg.solve(Sigma_xx, Sigma_rx[..., None])[..., 0]
    var_r_given_x = Sigma_rr - jnp.einsum("sd,sd->s", Sigma_rx, w)

    var_t0 = t0_err_k**2
    denom = var_r_given_x + var_t0
    safe_denom = jnp.where(denom > 0, denom, 1.0)
    mu_post = jnp.where(
        denom > 0,
        (var_r_given_x * t_rise_eff_k + var_t0 * mu_r_given_x)
        / safe_denom,
        t_rise_eff_k,
    )
    var_post = jnp.where(
        denom > 0,
        var_r_given_x * var_t0 / safe_denom,
        0.0,
    )
    return mu_post, var_post


def _pdf_moments(grid, pdf):
    """Return mean, std, and 16/50/84 percentiles from a grid PDF."""
    grid = jnp.asarray(grid, dtype=jnp.float64)
    pdf = jnp.asarray(pdf, dtype=jnp.float64)
    dt = grid[1] - grid[0]
    total = jnp.sum(pdf) * dt
    pdf = pdf / total
    mean = jnp.sum(grid * pdf) * dt
    std = jnp.sqrt(jnp.maximum(jnp.sum((grid - mean) ** 2 * pdf) * dt, 0.0))
    cdf = jnp.cumsum(pdf) * dt
    cdf = jnp.clip(cdf, 0.0, 1.0)
    probs = jnp.array([0.16, 0.5, 0.84], dtype=jnp.float64)
    quantiles = jnp.interp(probs, cdf, grid)
    return {
        "mean": float(mean),
        "std": float(std),
        "p16": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p84": float(quantiles[2]),
    }


def recover_t_rise_grid(
    Theta,
    Sigma,
    x_k,
    t_rise_eff_k,
    t0_err_k,
    n_grid=2000,
    max_width=None,
):
    """Exact 1D numerical-grid posterior of intrinsic t_rise."""
    Theta = jnp.asarray(Theta, dtype=jnp.float64)
    Sigma = jnp.asarray(Sigma, dtype=jnp.float64)
    x_k = jnp.asarray(x_k, dtype=jnp.float64)
    t_rise_eff_k = jnp.asarray(t_rise_eff_k, dtype=jnp.float64)
    t0_err_k = jnp.asarray(t0_err_k, dtype=jnp.float64)
    if not bool(jnp.all(t0_err_k > 0)):
        raise ValueError("t0_err_k must be positive for the grid evaluator")

    mu_post, var_post = _conditional_posterior_moments(
        Theta, Sigma, x_k, t_rise_eff_k, t0_err_k
    )
    sd_post = jnp.sqrt(var_post)
    if max_width is None:
        width = 6.0 * jnp.max(sd_post)
        width = jnp.maximum(width, jnp.max(jnp.abs(mu_post - t_rise_eff_k)))
    else:
        width = jnp.asarray(max_width, dtype=jnp.float64)

    lo = jnp.minimum(
        jnp.min(mu_post - width), jnp.min(t_rise_eff_k - width)
    )
    hi = jnp.maximum(
        jnp.max(mu_post + width), jnp.max(t_rise_eff_k + width)
    )
    grid = jnp.linspace(lo, hi, n_grid)
    dt = grid[1] - grid[0]

    # Evaluate the exact prior-conditional x likelihood on the grid for each
    # posterior draw.  The prior conditional of t_rise given the latent x
    # scores is Gaussian; combine it with the independent t0_err likelihood.
    Sigma_xx = Sigma[:, :-1, :-1]
    Sigma_rx = Sigma[:, -1, :-1]
    Sigma_rr = Sigma[:, -1, -1]
    sigma_x = jnp.sqrt(jnp.diagonal(Sigma_xx, axis1=1, axis2=2))
    delta_x = sigma_x * x_k
    v = jnp.linalg.solve(Sigma_xx, delta_x[..., None])[..., 0]
    mu_r = Theta[:, -1] + jnp.einsum("sd,sd->s", Sigma_rx, v)
    w = jnp.linalg.solve(Sigma_xx, Sigma_rx[..., None])[..., 0]
    var_r = Sigma_rr - jnp.einsum("sd,sd->s", Sigma_rx, w)
    var_r = jnp.maximum(var_r, 1e-30)

    log_prior = -0.5 * (
        (grid[None, :] - mu_r[:, None]) ** 2 / var_r[:, None]
    )
    log_like = -0.5 * (
        (t_rise_eff_k[:, None] - grid[None, :]) ** 2 / t0_err_k**2
    )
    log_joint = log_prior + log_like
    log_norm = jax.scipy.special.logsumexp(log_joint, axis=1) + jnp.log(dt)
    pdf_each = jnp.exp(log_joint - log_norm[:, None])
    pdf_grid = jnp.mean(pdf_each, axis=0)

    pdf_ana_rb = jnp.mean(
        norm.pdf(
            grid[None, :],
            loc=mu_post[:, None],
            scale=sd_post[:, None],
        ),
        axis=0,
    )
    # Normalize the analytical mixture once more on the grid.
    pdf_ana_rb = pdf_ana_rb / (jnp.sum(pdf_ana_rb) * dt)

    grid_moments = _pdf_moments(grid, pdf_grid)
    mean_ana_rb = jnp.mean(mu_post)
    var_ana_rb = jnp.mean(var_post + mu_post**2) - mean_ana_rb**2
    std_ana_rb = jnp.sqrt(jnp.maximum(var_ana_rb, 0.0))
    pdf_ana_moments = _pdf_moments(grid, pdf_ana_rb)

    return {
        "grid": grid,
        "pdf_grid": pdf_grid,
        "pdf_ana_rb": pdf_ana_rb,
        "dt": float(dt),
        "mean": grid_moments["mean"],
        "std": grid_moments["std"],
        "p16": grid_moments["p16"],
        "p50": grid_moments["p50"],
        "p84": grid_moments["p84"],
        "mean_ana_rb": float(mean_ana_rb),
        "std_ana_rb": float(std_ana_rb),
        "p16_ana_rb": pdf_ana_moments["p16"],
        "p50_ana_rb": pdf_ana_moments["p50"],
        "p84_ana_rb": pdf_ana_moments["p84"],
        "mu_post": np.asarray(mu_post),
        "sd_post": np.asarray(sd_post),
    }


def _select_objects(
    Theta,
    Sigma,
    x_k,
    t0_err,
    alpha_0,
    n_outliers=2,
):
    """Select stratified objects: t0_err extremes, x outliers, low alpha_0."""
    selected: dict[int, list[str]] = {}

    order = np.argsort(np.asarray(t0_err, dtype=float))
    candidates = {
        int(order[0]): "smallest t0_err",
        int(order[len(order) // 2]): "median t0_err",
        int(order[-1]): "largest t0_err",
    }
    for idx, label in candidates.items():
        selected.setdefault(idx, []).append(label)

    x_abs = np.mean(np.sum(np.abs(np.asarray(x_k)), axis=-1), axis=0)
    for rank, idx in enumerate(np.argsort(x_abs)[::-1][:n_outliers]):
        selected.setdefault(int(idx), []).append(f"x outlier {rank + 1}")

    alpha_med = np.median(np.asarray(alpha_0), axis=0)
    alpha_score = np.mean(alpha_med, axis=-1)
    for rank, idx in enumerate(np.argsort(alpha_score)[: max(1, n_outliers)]):
        selected.setdefault(int(idx), []).append(f"lowest alpha_0 {rank + 1}")

    return [(int(idx), "; ".join(labels)) for idx, labels in sorted(selected.items())]


def _tvd(pdf_a, pdf_b, dt):
    return float(0.5 * np.sum(np.abs(np.asarray(pdf_a) - np.asarray(pdf_b))) * dt)


def _kl(pdf_a, pdf_b, dt):
    a = np.asarray(pdf_a, dtype=float)
    b = np.asarray(pdf_b, dtype=float)
    mask = a > 0
    return float(np.sum(a[mask] * np.log(a[mask] / np.maximum(b[mask], 1e-300))) * dt)


def _save_figure(results, output_path: Path):
    if not results:
        return
    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(9, 3.2 * n), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, result in zip(axes, results):
        grid = np.asarray(result["grid"])
        ax.plot(grid, np.asarray(result["pdf_grid"]), label="exact grid")
        ax.plot(grid, np.asarray(result["pdf_ana_rb"]), "--", label="analytic RB")
        draws = np.asarray(result["draws_k"])
        ax.hist(
            draws,
            bins=60,
            density=True,
            histtype="step",
            label="MC draws",
        )
        ax.axvline(result["mean"], color="black", linewidth=1, label="grid mean")
        ax.set_title(f"obj {result['idx']} ({result['label']})")
        ax.set_xlabel("t_rise [days]")
        ax.set_ylabel("posterior density")
        ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _copula_roundtrip_test():
    """Unit-check forward/inverse truncated-normal copula roundtrip."""
    u = jnp.linspace(-8.0, 8.0, 4001)
    # Extreme negative lower bounds are the physical regime for alpha_0
    # (the population mean is above 1 + EPS).
    a_values = [-50.0, -20.0, -10.0, -8.0]
    for a in a_values:
        x = truncated_normal_icdf_from_unit_normal(u, 0.0, 1.0, a)
        u2 = truncated_normal_unit_normal_from_value(x, 0.0, 1.0, a)
        err = float(jnp.max(jnp.abs(u2 - u)))
        if err >= 1e-12:
            raise AssertionError(
                f"copula roundtrip failed for a={a}: max |du|={err}"
            )


def _ordering_and_alpha_test(ds):
    if "alpha_0_raw" in ds:
        raise AssertionError("alpha_0_raw must not be saved")
    if "alpha_0" not in ds:
        raise AssertionError("posterior has no alpha_0 variable")
    alpha = _flatten_array(ds["alpha_0"]).astype(np.float64)
    min_alpha = float(np.min(alpha))
    if not np.all(alpha > 1.0 + EPS):
        raise AssertionError(
            f"alpha_0 is not strictly above 1+EPS: min={min_alpha}"
        )
    if "Corr" in ds:
        corr = _flatten_array(ds["Corr"]).astype(np.float64)
        if np.max(np.abs(corr[:, -1, -1] - 1.0)) > 1e-6:
            raise AssertionError("Corr[-1, -1] is not one")
        if np.max(np.abs(corr - np.swapaxes(corr, 1, 2))) > 1e-6:
            raise AssertionError("Corr is not symmetric")
    if "Sigma" in ds:
        sigma = _flatten_array(ds["Sigma"]).astype(np.float64)
        if np.max(np.abs(sigma - np.swapaxes(sigma, 1, 2))) > 1e-4:
            raise AssertionError("Sigma is not symmetric")
        if "sigma_t_rise" in ds:
            sig_t = _component_1d(ds["sigma_t_rise"])
            ratio = sigma[:, -1, -1] / (sig_t**2)
            if not np.allclose(ratio, 1.0, rtol=1e-4, atol=1e-6):
                raise AssertionError(
                    "Sigma[-1, -1] does not match sigma_t_rise**2"
                )
    return min_alpha


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--posterior",
        type=Path,
        default=DEFAULT_POSTERIOR,
        help="Saved posterior .nc chain file",
    )
    parser.add_argument(
        "--t0-err-table",
        type=Path,
        default=DEFAULT_T0_TABLE,
        help="CSV table with t0_err (and z) in posterior object order",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FIGURE,
        help="Diagnostic comparison figure path",
    )
    parser.add_argument("--n-grid", type=int, default=2000)
    parser.add_argument("--n-outliers", type=int, default=2)
    return parser.parse_args(argv)


def main(argv=None):
    _copula_roundtrip_test()
    args = parse_args(argv)
    if args.n_grid < 1000:
        raise ValueError("--n-grid must be at least 1000")

    Theta, Sigma, x_k, t_rise_eff, ds = _load_posterior_arrays(args.posterior)
    posterior_ess = az.ess(ds, method="bulk")
    posterior_ess_values = []
    for name in posterior_ess.data_vars:
        posterior_ess_values.extend(
            float(v)
            for v in np.asarray(posterior_ess[name].values).reshape(-1)
            if np.isfinite(v)
        )
    posterior_min_ess = (
        min(posterior_ess_values) if posterior_ess_values else np.nan
    )
    t0_err, obj_ids = _load_t0_err(ds, args.t0_err_table)
    min_alpha = _ordering_and_alpha_test(ds)
    alpha_0 = _flatten_array(ds["alpha_0"]).astype(np.float64)

    n_draws, n_obj = t_rise_eff.shape
    print(
        f"Loaded {n_draws} posterior draws, {n_obj} objects; "
        f"strict alpha_0 min={min_alpha:.8f}"
    )

    dummy = SNLightCurveLib.__new__(SNLightCurveLib)
    dummy.post_sample = ds
    dummy.t0_err = t0_err
    t_rise_samples, mu_post, std_post = dummy.recover_true_t_rise(
        samples=ds,
        t0_err=t0_err,
        rng_seed=0,
    )
    mu_post = np.asarray(mu_post)
    std_post = np.asarray(std_post)
    t_rise_samples = np.asarray(t_rise_samples)

    selections = _select_objects(
        Theta,
        Sigma,
        x_k,
        t0_err,
        alpha_0,
        n_outliers=args.n_outliers,
    )

    header = (
        f"{'selection':<38} {'obj':>4} {'id':<12} {'t0_err':>8} "
        f"{'TVD':>10} {'KL':>10} {'|dmean|':>9} {'|dstd|':>9} "
        f"{'sd_ratio':>9} {'MC':>5}"
    )
    print("\n" + header)
    print("-" * len(header))

    results = []
    failed = []
    for idx, label in selections:
        grid_result = recover_t_rise_grid(
            Theta,
            Sigma,
            x_k[:, idx, :],
            t_rise_eff[:, idx],
            t0_err[idx],
            n_grid=args.n_grid,
        )
        grid = np.asarray(grid_result["grid"])
        pdf_grid = np.asarray(grid_result["pdf_grid"])
        pdf_ana = np.asarray(grid_result["pdf_ana_rb"])
        dt = float(grid_result["dt"])

        draws_k = t_rise_samples[:, idx]
        mean_draws = float(np.mean(draws_k))
        std_draws = float(np.std(draws_k))
        p_draws = np.percentile(draws_k, [16.0, 50.0, 84.0])

        tvd = _tvd(pdf_grid, pdf_ana, dt)
        kl = _kl(pdf_grid, pdf_ana, dt)
        dmean = abs(grid_result["mean"] - grid_result["mean_ana_rb"])
        dstd = abs(grid_result["std"] / grid_result["std_ana_rb"] - 1.0)

        recovered_cube = t_rise_samples.reshape(
            ds.sizes["chain"], ds.sizes["draw"], -1
        )
        recovered_da = xr.DataArray(
            recovered_cube[:, :, idx], dims=("chain", "draw")
        )
        recovered_ess = float(az.ess(recovered_da)["x"].values)
        if not np.isfinite(recovered_ess) or recovered_ess <= 0:
            recovered_ess = float(len(draws_k))
        if np.isfinite(posterior_min_ess):
            s_eff = min(recovered_ess, posterior_min_ess)
        else:
            s_eff = recovered_ess
        print(
            f"\nMC ESS[obj={idx}]: recovered={recovered_ess:.1f}, "
            f"posterior_min={posterior_min_ess:.1f}, using={s_eff:.1f}"
        )
        mc_tol = 2.0 / np.sqrt(s_eff)
        mc_ok = (
            abs(mean_draws - grid_result["mean"]) < mc_tol
            and abs(std_draws - grid_result["std"]) < mc_tol
            and np.all(
                np.abs(
                    p_draws
                    - np.array(
                        [
                            grid_result["p16"],
                            grid_result["p50"],
                            grid_result["p84"],
                        ]
                    )
                )
                < mc_tol
            )
        )

        print(
            f"{label[:38]:<38} {idx:4d} {obj_ids[idx][:12]:<12} "
            f"{t0_err[idx]:8.4f} {tvd:10.3e} {kl:10.3e} {dmean:9.4f} "
            f"{dstd:9.4f} {grid_result['std'] / grid_result['std_ana_rb']:9.4f} "
            f"{'OK' if mc_ok else 'FAIL':>5}"
        )

        passes = (
            tvd < 1e-4
            and kl < 1e-6
            and dmean < 1e-4
            and dstd < 1e-4
            and mc_ok
        )
        if not passes:
            failed.append((idx, label, tvd, kl, dmean, dstd, mc_ok))

        results.append(
            {
                **grid_result,
                "idx": idx,
                "label": label,
                "draws_k": draws_k,
                "tvd": tvd,
                "kl": kl,
                "dmean": dmean,
                "dstd": dstd,
                "mc_ok": mc_ok,
            }
        )

    print("\nPercentiles (p16/p50/p84) [days]:")
    print(
        f"{'obj':>4} {'grid':>26} {'analytic RB':>26} {'MC draws':>26}"
    )
    for result in results:
        grid_q = [result["p16"], result["p50"], result["p84"]]
        ana_q = [
            result["p16_ana_rb"],
            result["p50_ana_rb"],
            result["p84_ana_rb"],
        ]
        mc_q = np.percentile(result["draws_k"], [16.0, 50.0, 84.0])
        fmt = lambda xs: " ".join(f"{x:8.4f}" for x in xs)
        print(
            f"{result['idx']:4d} {fmt(grid_q):>26} "
            f"{fmt(ana_q):>26} {fmt(mc_q):>26}"
        )

    _save_figure(results, args.output)
    print(f"\nSaved diagnostic figure to {args.output}")
    if failed:
        for idx, label, tvd, kl, dmean, dstd, mc_ok in failed:
            print(
                f"FAIL obj {idx}: TVD={tvd:.3e}, KL={kl:.3e}, "
                f"|dmean|={dmean:.4g}, |dstd|={dstd:.4g}, MC_ok={mc_ok}"
            )
        raise SystemExit("Analytical-vs-grid quadrature checks failed.")
    print("All analytical-vs-grid quadrature checks passed.")


if __name__ == "__main__":
    main()
