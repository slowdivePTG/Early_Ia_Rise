# Early_Ia_Rise

Hierarchical Bayesian modeling of early-time Type Ia supernova light curves.

## ZTF DR2 population analysis notebooks

The population and quality-cut analyses are split into focused notebooks:

- `ztf_dr2_sample_selection.ipynb` - constructs the derived DR2 sample tables and preprocessed light curves; run only when regenerating the input sample.
- `ztf_dr2_population.ipynb` - hierarchical-MVN population means, scatters, and correlations for the 50%, 40%, and 30% flux truncation thresholds, plus the population table and diagnostic figures.
- `ztf_dr2_quality_cuts.ipynb` - Early/Baseline/Complete quality-cut comparison, selection effects, and the broken-model x1 relation check.

These notebooks read the saved posterior chains through `load_posterior`; light curves are constructed only in the optional example cells of `ztf_dr2_population.ipynb` or when regenerating the sample.

## ZTF DR2 x1 analysis notebooks

The x1 analysis notebooks are:

- `ztf_dr2_x1_relations_bayes.ipynb` - joint hierarchical Bayesian fits with one shared `x_brk` for the three x1 relations, with BIC/AIC comparison; for the 30% MVN sample it includes joint fits of `t_rise_from` and `t_thresh` at 2.5% and 10% with the same priors as the other relations and one `x_brk` per threshold pair.
- `ztf_dr2_x1_relations_segmented.ipynb` - 30% independent R segmented-regression check for the hierarchical-MVN and population-prior samples.
- `ztf_dr2_x1_outliers_subsamples.ipynb` - linear/steep/long risers, ejecta-mass groups and the x1-divided samples.
- `ztf_dr2_peculiar.ipynb` - peculiar SN classes and the phase-space posterior-predictive diagram.

Use the lightweight analysis loader for these notebooks instead of building the
full `ZTFLib` object:

```python
from snia_rise.posterior import load_posterior
from snia_rise.ztf_lc import SampleConfig

lib = load_posterior(
    config=SampleConfig(source="DR2", volume_complete=True),
    early_threshold=0.30,
    ztfid_lib=tab_info["ztfname"][idx_early],  # e.g. the 272 early+baseline IDs
)
lib.post_sample["t_from_thresh"]
```

`load_posterior` reads only the requested object slice and posterior variables
and mirrors the post-sample subsetting rules of `extract_sublibrary`. Sampling
still uses `ZTFLib`.

Population priors live only in `snia_rise/resources/priors/`. The bulk fitter
takes a packaged profile name with `--prior-config`:

```bash
uv run ztf_snia_fit.py dr2 --model power_law --early_threshold 0.4 \
  --volume-complete --sn_type 03fg \
  --prior-config ztf-dr2-normal-frac40-mvn
```

Use `uv run snia-rise-fit --list-priors` to list the available profiles.

## Segmented regression

The 30% independent x1 check uses CRAN's `segmented` package through
`snia_rise.segmented`. R and the package are optional backend dependencies.
This interface fits one outcome at a time; `segmented` cannot estimate a
common free breakpoint across outcomes. The shared-breakpoint analysis is the
joint Bayesian model in `ztf_dr2_x1_relations_bayes.ipynb`.

One-time setup on this macOS machine:

```bash
brew install r
Rscript -e 'install.packages("segmented")'
uv sync --extra segmented
uv run python -m snia_rise.segmented doctor
```

If R cannot reach CRAN, download the current `segmented` source tarball from
CRAN and install it with `R CMD INSTALL <tarball>`.

```python
from snia_rise.segmented import fit_segmented

fit = fit_segmented(x, y, y_err=y_err, estimate_intrinsic_scatter=True)
print(fit.davies.p_value, fit.bic_linear, fit.bic_broken)
fit.to_json("fit.json")
```

The fit uses weighted least squares with weights
`1 / (y_err**2 + sigma_int**2)`. With `estimate_intrinsic_scatter=True`, the
common `sigma_int` is estimated separately for the linear and one-break models
by Gaussian maximum likelihood. `x` is fixed, so `y_err` does not represent the
`x1` measurement uncertainty. The breakpoint interval uses the score method by
default. `fit.selected_model` is the lower-BIC model, and `fit.delta_bic` is
`BIC(linear) - BIC(one break)`.

## Single-SN Fitting

Individual light curves are fit from a portable bundle containing:

- `manifest.yaml` with `schema_version` and `filter_order`
- `objects.ecsv` with one row per supernova
- `photometry.ecsv` with model-ready normalized photometry

For the early/late ZTF sample, first export a raw calibrated-photometry bundle:

```bash
export-ztf-early-late-bundle \
  --object ZTF24aahgaov \
  --include-external-gr \
  --output bundles/ZTF24aahgaov_raw
```

Then run SALT2 followed by BayeSN to estimate the maximum flux in each native
filter and create normalized rise-model photometry:

```bash
snia-rise-calibrate \
  --bundle bundles/ZTF24aahgaov_raw \
  --output bundles/ZTF24aahgaov_calibrated \
  --filter-yaml data/ztf_snia_early_late/bayesn_filters/external_filters.yaml \
  --salt2-model-dir data/ztf_snia_early_late/salt2_models/salt2-T21 \
  --sncosmo-filter-dir data/ztf_snia_early_late/sncosmo_filters
```

BayeSN peak-flux p16/median/p84 values are saved under `calibration/`, but the
rise model normalizes by the posterior median and does not add the correlated
normalization uncertainty to each epoch's independent photometric error.

List packaged population-prior profiles:

```bash
snia-rise-fit --list-priors
```

Fit one object from a bundle:

```bash
snia-rise-fit \
  --bundle bundles/ZTF24aahgaov_calibrated \
  --object ZTF24aahgaov \
  --prior ztf-dr2-normal-frac40-mvn \
  --output results/ZTF24aahgaov
```

Use a base unpooled prior instead of a population prior:

```bash
snia-rise-fit \
  --bundle bundles/SN_TEST \
  --prior-type maximum_entropy \
  --output results/SN_TEST
```

The output directory contains a copy of the selected input bundle, the resolved
prior, run settings, posterior inference NetCDF, a multiband light-curve
diagnostic (`light_curve.pdf`), and a compact summary table (`summary.ecsv`).
The summary table includes the posterior rise-time estimate (`t_rise`) in
rest-frame days, along with per-filter parameters such as `alpha_0` and
`Aprime`.

The same functionality is available from Python:

```python
from snia_rise import (
    calibrate_single_sn_bundle,
    export_ztf_early_late_bundle,
    fit_single_sn_bundle,
)

export_ztf_early_late_bundle(
    "data/ztf_snia_early_late",
    "ZTF24aahgaov",
    "bundles/ZTF24aahgaov_raw",
    include_external_gr=True,
)
calibrate_single_sn_bundle(
    "bundles/ZTF24aahgaov_raw",
    "bundles/ZTF24aahgaov_calibrated",
    filter_yaml="data/ztf_snia_early_late/bayesn_filters/external_filters.yaml",
    salt2_model_dir="data/ztf_snia_early_late/salt2_models/salt2-T21",
    sncosmo_filter_dir="data/ztf_snia_early_late/sncosmo_filters",
)
fit_single_sn_bundle(
    "bundles/ZTF24aahgaov_calibrated",
    "results/ZTF24aahgaov",
    prior="ztf-dr2-normal-frac40-mvn",
)
```
