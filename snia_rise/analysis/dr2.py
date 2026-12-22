"""Shared ZTF DR2 sample definitions and table helpers.

These helpers are shared by the focused DR2 notebooks without relying on
state from an earlier notebook.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DR2_DIR = PROJECT_ROOT / "data" / "ztf_snia_dr2"
DR2_TABLE = DR2_DIR / "tables" / "snia_data_basic_normal.csv"

CORE_FIT_VARIABLES = ("t_rise", "alpha_0", "Aprime", "log_Aprime")
POPULATION_VARIABLES = CORE_FIT_VARIABLES + (
    "mean_t_rise",
    "sigma_t_rise",
    "mean_alpha_0",
    "sigma_alpha_0",
    "mean_log_Aprime",
    "sigma_log_Aprime",
    "Corr",
    "Sigma",
)


def load_normal_table() -> Table:
    return Table.read(str(DR2_TABLE), format="ascii.csv")


tab_info = load_normal_table()
idx_early = (
    (tab_info["volume_limited"] == 1)
    & (tab_info["early_coverage"] == 1)
    & (tab_info["baseline_coverage"] == 1)
)
idx_baseline = (tab_info["volume_limited"] == 1) & (tab_info["baseline_coverage"] == 1)
idx_complete = tab_info["volume_limited"] == 1


def format_val(trace, decimals=3):
    """Return a median and 1-sigma LaTeX string."""
    trace = np.array(trace).flatten()
    med = np.percentile(trace, 50)
    err_low = med - np.percentile(trace, 16)
    err_high = np.percentile(trace, 84) - med

    fmt = f"{{:.{decimals}f}}"
    return f"${fmt.format(med)}^{{+{fmt.format(err_high)}}}_{{-{fmt.format(err_low)}}}$"


def format_val_with_significance(trace, ref_trace=None, decimals=3):
    """Return a median and 1-sigma string with 68/95% significance markup."""
    trace = np.array(trace).flatten()
    med = np.percentile(trace, 50)
    err_low = med - np.percentile(trace, 16)
    err_high = np.percentile(trace, 84) - med

    fmt = f"{{:.{decimals}f}}"
    med_str = fmt.format(med)
    hi_str = fmt.format(err_high)
    lo_str = fmt.format(err_low)

    val_str = f"${med_str}^{{+{hi_str}}}_{{-{lo_str}}}$"

    if ref_trace is not None:
        ref_trace = np.array(ref_trace).flatten()
        n_samples = max(len(trace), len(ref_trace))
        rng = np.random.default_rng(42)
        t_sample = rng.choice(trace, size=n_samples, replace=True)
        r_sample = rng.choice(ref_trace, size=n_samples, replace=True)
        diff = t_sample - r_sample

        p_lo_95 = np.percentile(diff, 2.5)
        p_hi_95 = np.percentile(diff, 97.5)
        p_lo_68 = np.percentile(diff, 16)
        p_hi_68 = np.percentile(diff, 84)

        if 0 < p_lo_95 or 0 > p_hi_95:
            return (
                f"$\\underline{{\\mathbf{{{med_str}}}}}^{{\\mathbf{{+{hi_str}}}}}"
                f"_{{\\mathbf{{-{lo_str}}}}}$"
            )
        elif 0 < p_lo_68 or 0 > p_hi_68:
            return (
                f"$\\mathbf{{{med_str}}}^{{\\mathbf{{+{hi_str}}}}}"
                f"_{{\\mathbf{{-{lo_str}}}}}$"
            )

    return val_str
