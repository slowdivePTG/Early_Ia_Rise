import warnings

import arviz as az
import corner
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from numpyro import infer
from numpyro.infer.initialization import init_to_median
from sklearn.preprocessing import LabelEncoder

from .._utils import plt
from ..constants import EPS, T_PIVOT
from .model_structure import (
    f_t,
    hierarchical_model,
    pooled_model,
    unpooled_model,
)
from .priors import (
    truncated_normal_icdf_from_unit_normal,
    truncated_normal_unit_normal_from_value,
)


_INIT_DETERMINISTIC_SITES = {
    "t_rise_eff",
    "t_rise",
    "t_fl",
    "alpha_0",
    "log_Aprime",
    "Aprime",
    "Sigma",
    "Corr",
    "beta",
}


def _flatten_posterior_array(value):
    """Flatten chain/draw dimensions to one leading sample dimension."""
    if isinstance(value, xr.DataArray):
        dims = list(value.dims)
        if "chain" in dims and "draw" in dims:
            other = [d for d in dims if d not in ("chain", "draw")]
            data = np.asarray(value.transpose("chain", "draw", *other).values)
            return data.reshape((-1,) + data.shape[2:])
        return np.asarray(value.values)
    return np.asarray(value)


def _component_1d(value):
    data = _flatten_posterior_array(value)
    if data.ndim > 1 and all(size == 1 for size in data.shape[1:]):
        data = data.reshape(data.shape[0])
    return np.asarray(data, dtype=float)


def _component_2d(value):
    data = _flatten_posterior_array(value)
    if data.ndim == 1:
        data = data[:, None]
    return np.asarray(data, dtype=float)


def _sample_component(container, names):
    if container is None:
        return None
    for name in names:
        try:
            return container[name]
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _recover_true_t_rise_arrays(
    Theta, Sigma, u_x, t_rise_eff, t0_err, rng_seed=0
):
    """Exact Gaussian conditioning with native t_rise-last ordering.

    ``u_x`` contains unit-normal copula scores for the non-rise-time
    coordinates, ordered ``[alpha_0..., (alpha_1...), log_Aprime...]``.
    """
    Theta = jnp.asarray(Theta, dtype=jnp.float64)
    Sigma = jnp.asarray(Sigma, dtype=jnp.float64)
    u_x = jnp.asarray(u_x, dtype=jnp.float64)
    t_rise_eff = jnp.asarray(t_rise_eff, dtype=jnp.float64)
    t0_err = jnp.asarray(t0_err, dtype=jnp.float64)

    Sigma_xx = Sigma[..., :-1, :-1]
    Sigma_rx = Sigma[..., -1, :-1]
    Sigma_rr = Sigma[..., -1, -1]

    sigma_x = jnp.sqrt(
        jnp.diagonal(Sigma_xx, axis1=-2, axis2=-1)
    )  # (S, D - 1)
    delta_x = sigma_x[:, None, :] * u_x

    v = jnp.linalg.solve(
        Sigma_xx[:, None, :, :], delta_x[..., None]
    )[..., 0]
    mu_r_given_x = Theta[:, None, -1] + jnp.einsum(
        "sd,skd->sk", Sigma_rx, v
    )

    w = jnp.linalg.solve(
        Sigma_xx, Sigma_rx[..., None]
    )[..., 0]
    var_r_given_x = Sigma_rr - jnp.einsum("sd,sd->s", Sigma_rx, w)

    var_t0 = t0_err[None, :] ** 2
    denom = var_r_given_x[:, None] + var_t0
    safe_denom = jnp.where(denom > 0, denom, 1.0)
    var_post = jnp.where(
        denom > 0,
        (var_r_given_x[:, None] * var_t0) / safe_denom,
        0.0,
    )
    mu_post = jnp.where(
        denom > 0,
        (
            var_r_given_x[:, None] * t_rise_eff
            + var_t0 * mu_r_given_x
        )
        / safe_denom,
        t_rise_eff,
    )

    key = jax.random.PRNGKey(0 if rng_seed is None else rng_seed)
    sd_post = jnp.sqrt(var_post)
    t_rise_samples = mu_post + sd_post * jax.random.normal(key, mu_post.shape)
    return t_rise_samples, mu_post, sd_post

####################################################################################################
################# Class to organize the light curve data and perform MCMC sampling #################
####################################################################################################


class SNLightCurve(object):
    """
    Class to organize light curves of individual SNe
    """

    def __init__(
        self,
        lc_early: dict = {},
        lc_peak: dict = None,
        t0_err: float = None,
        ztfid: str = None,
        filt_classes_global: list = None,
        z: float = None,
    ) -> None:
        try:
            self.ID = ztfid
            self.z = None if z is None else float(z)
            self.t0_err_obs = None if t0_err is None else float(t0_err)
            self.t0_err = self.t0_err_obs
            # t0_err enters the model through rest-frame light-curve phases.
            if self.t0_err is not None and self.z is not None:
                self.t0_err = self.t0_err / (1.0 + self.z)

            # observations between 40% and 100% of max flux
            self.lc_early = self._init_lc_package(lc_early)
            self.n_obs = len(self.lc_early["phase"])

            fcqfid = self.lc_early["fcqfid"]
            filt = self.lc_early["filt"]

            # calculate number of unique fcqfid and filter and their indices
            fcqfid_encoder = LabelEncoder()
            self.idx_fcqfid = fcqfid_encoder.fit_transform(fcqfid)

            filt_encoder = LabelEncoder()
            if filt_classes_global is not None:
                filt_encoder.fit(filt_classes_global)
                self.idx_filt = filt_encoder.transform(filt)
            else:
                self.idx_filt = filt_encoder.fit_transform(filt)

            # observations between -100 days and peak
            self.lc_peak = self._init_lc_package(lc_peak, fcqfids=np.unique(fcqfid))

            if self.lc_peak is not None:
                fcqfid_peak = self.lc_peak["fcqfid"]
                filt_peak = self.lc_peak["filt"]
                self.idx_fcqfid_peak = fcqfid_encoder.transform(fcqfid_peak)
                self.idx_filt_peak = filt_encoder.transform(filt_peak)

            self.post_sample = None
        except:
            print(
                f"Error initializing SNLightCurve for {ztfid}. Please check the input data."
            )
            raise

    @staticmethod
    def _init_lc_package(lc, fcqfids: dict = None):
        """
        Initialize a light curve package.

        Parameters
        ----------
        lc : dict
            A dictionary containing the light curve data.

        Returns
        -------
        dict
            A dictionary containing the initialized light curve package.

        Raises
        ------
        AssertionError
            If 'phase', 'flux', or 'flux_err' columns are missing in the lc dictionary.
        AssertionError
            If the lengths of 'phase', 'flux', and 'flux_err' columns do not match.
        """

        if lc is None:
            return None
        assert "phase" in lc.keys(), "'phase' column required"
        assert "flux" in lc.keys(), "'flux' column required"
        assert "flux_err" in lc.keys(), "'flux_err' column required"
        phase = lc["phase"]
        flux = lc["flux"]
        flux_err = lc["flux_err"]
        assert len(phase) == len(flux) == len(flux_err), (
            "Lengths of the data columns do not match"
        )
        if "beta" in lc.keys():
            beta = lc["beta"]
            assert len(beta) == len(phase), "Lengths of the data columns do not match"
        else:
            beta = np.ones_like(phase)

        fcqfid = lc.get("fcqfid", np.ones_like(phase, dtype=int))
        filt = lc.get("filt", np.zeros_like(phase, dtype=int))

        if fcqfids is not None:
            # filter the fcqfid and filt based on the provided fcqfids
            mask = np.isin(fcqfid, fcqfids)
            phase = phase[mask]
            flux = flux[mask]
            flux_err = flux_err[mask]
            fcqfid = fcqfid[mask]
            filt = filt[mask]
            beta = beta[mask]

        return dict(
            phase=phase,
            flux=flux,
            flux_err=flux_err,
            fcqfid=fcqfid,
            filt=filt,
            beta=beta,
        )

    def sampling(
        self,
        num_samples: int = 1000,
        num_warmup: int = 3000,
        num_chains: int = 2,
        thinning: int = 1,
        random_seed: int = 11,
        prior_pred_samples: int = 500,
        prior_config: dict = {},
        nuts_params: dict = {},
    ):
        """
        Perform MCMC sampling using NUTS algorithm.
        """
        kernel = unpooled_model

        # Fix t0_err for unpooled model
        if self.t0_err is None:
            t0_err_model = np.array([0.0])
        else:
            t0_err_model = np.array([float(self.t0_err)])

        # Prepare inputs as JAX arrays
        running_params = {
            "t": jnp.array(self.lc_early["phase"]),
            "flux": jnp.array(self.lc_early["flux"]),
            "flux_err": jnp.array(self.lc_early["flux_err"]),
            "beta": jnp.array(self.lc_early["beta"]),
            "t0_err": jnp.array(t0_err_model),
            "idx_obj": jnp.zeros_like(self.idx_fcqfid, dtype=int),
            "idx_fcqfid": jnp.array(self.idx_fcqfid),
            "idx_filt": jnp.array(self.idx_filt),
            "n_global_filt": prior_config.get("n_global_filt", len(np.unique(self.idx_filt))),
        }

        # --- DEFINE DIMENSIONS AND COORDINATES ---
        # This ensures ArviZ names the dimensions correctly (obj, filt, fcqfid)
        # instead of generic names like dim_0, dim_1.
        dims = {
            "t_rise": ["obj"],
            "t_rise_eff": ["obj"],
            "t_fl": ["obj"],
            "z_t0": ["obj"],
            "alpha_0": ["obj", "filt"],
            "Aprime": ["obj", "filt"],
            "log_Aprime": ["obj", "filt"],
            "alpha_1": ["obj", "filt"],
            "C": ["fcqfid"],
            "beta": ["fcqfid"],
            "t_thresh": ["obj"],
        }

        # Local coordinates for this specific object run
        n_filt_model = prior_config.get("n_global_filt", len(np.unique(self.idx_filt)))
        coords = {
            "obj": [0],
            "filt": np.arange(n_filt_model),
            "fcqfid": np.arange(len(np.unique(self.idx_fcqfid))),
        }

        # Standard MCMC
        self.sampler = infer.MCMC(
            infer.NUTS(
                kernel,
                init_strategy=init_to_median_with_alpha0(alpha_0_init=2.0),
                # dense_mass=True,
                **nuts_params,
            ),
            num_warmup=num_warmup,
            num_samples=num_samples * thinning,
            num_chains=num_chains,
            thinning=thinning,
            progress_bar=True,
            chain_method="vectorized",  # Forced
        )

        self.sampler.run(
            jax.random.PRNGKey(random_seed),
            **running_params,
            prior_config=prior_config,
        )

        prior_pred = infer.Predictive(kernel, num_samples=prior_pred_samples)(
            jax.random.PRNGKey(1919810 + random_seed),
            **running_params,
            prior_config=prior_config,
        )
        post_pred = infer.Predictive(kernel, self.sampler.get_samples())(
            jax.random.PRNGKey(114514 + random_seed),
            **running_params,
            prior_config=prior_config,
        )

        # PASS DIMS/COORDS TO ARVIZ
        self.inf_data = az.from_numpyro(
            self.sampler,
            prior=prior_pred,
            posterior_predictive=post_pred,
            dims=dims,
            coords=coords,
        )
        self.post_sample = self.drop_nuisances(self.inf_data.posterior)

    @staticmethod
    def drop_nuisances(sample: xr.DataArray | None):
        """Drop nuisance parameters from a per-object posterior sample."""

        return SNLightCurveLib.drop_nuisances(sample)

    def plot_lc(
        self,
        save: bool = False,
        filename: str = None,
        offset: float = 30,
        post_pred_samples: int = 25,
        ax=None,
    ):
        """
        Plot the light curve and the inferred model.

        Parameters
        ----------
        save : bool, optional
            Save the figure if True (default: False).
        filename : str, optional, default=self.ID
            Filename to save the figure.
        offset : float, optional, default=30
            Offset to separate g & r light curves in the plot.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, a new figure and axes will be created.

        Returns
        -------
        None
        """

        colors = np.array(["#0072B2", "#D55E00", "tab:cyan", "tab:orange"])
        n_color = len(np.unique(self.idx_filt))

        if ax is None:
            _, ax = plt.subplots(
                figsize=(8, 2.25 * max(n_color, 2)),
                sharex=True,
                sharey=True,
                constrained_layout=True,
            )

        post_sample = self.post_sample
        if post_sample is None:
            base_ = np.zeros_like(self.lc_early["flux"])
            beta_ = np.ones_like(self.lc_early["flux"])

            warnings.warn("No posterior samples available.")
        else:
            base_ = np.median(post_sample["C"][:, :, self.idx_fcqfid], axis=(0, 1))
            # beta_ = np.median(post_sample["beta"][:, :, self.idx_fcqfid], axis=(0, 1))
            beta_ = self.lc_early["beta"]
            t_fl = np.ravel(post_sample["t_fl"])

            p16, p84 = np.percentile(t_fl, [16, 84])
            ax.axvspan(p16, p84, color="#B9C1C3", alpha=0.25, zorder=-1)

            idx_post_check = np.random.choice(len(t_fl), post_pred_samples)

        for k, flt in enumerate(np.sort(np.unique(self.idx_filt))):
            for j, fcqfid in enumerate(np.unique(self.idx_fcqfid)):
                idx = (self.idx_filt == flt) & (self.idx_fcqfid == fcqfid)
                if idx.sum() == 0:
                    continue
                ax.errorbar(
                    self.lc_early["phase"][idx],
                    self.lc_early["flux"][idx]
                    - base_[idx]
                    - (k - 0.5 * (n_color - 1)) * offset,
                    yerr=self.lc_early["flux_err"][idx] * beta_[idx],
                    color="w",
                    markeredgecolor=colors[k],
                    ecolor=colors[k],
                    fmt="o",
                    markersize=10,
                    zorder=10,
                )
                if self.lc_peak is not None:
                    idx_peak = (self.idx_filt_peak == flt) & (
                        self.idx_fcqfid_peak == fcqfid
                    )
                    ax.errorbar(
                        self.lc_peak["phase"][idx_peak],
                        self.lc_peak["flux"][idx_peak]
                        - base_[idx][0]
                        - (k - 0.5 * (n_color - 1)) * offset,
                        yerr=self.lc_peak["flux_err"][idx_peak] * beta_[idx][0],
                        color="w",
                        markeredgecolor=colors[k],
                        ecolor=colors[k],
                        fmt="o",
                        alpha=0.25,
                        markersize=10,
                        zorder=10,
                    )

            ax.set_xlim(-31, +1)
            ax.set_ylim(-offset * (max(n_color, 2) - 1), 100 + offset)

            if post_sample is not None:
                amp_prime_ = np.ravel(post_sample["Aprime"][..., k])
                alpha_0_ = np.ravel(post_sample["alpha_0"][..., k])
                if "alpha_1" in post_sample.keys():
                    alpha_1_ = np.ravel(post_sample["alpha_1"][..., k])
                else:
                    alpha_1_ = np.zeros_like(alpha_0_)
                t_pred = jnp.linspace(-35, 1, 500)
                for i in idx_post_check:
                    ax.plot(
                        t_pred,
                        f_t(
                            t_pred,
                            t_fl[i],
                            0,
                            amp_prime_[i],
                            alpha_0_[i],
                            alpha_1_[i],
                            t_pivot=T_PIVOT,
                        )
                        - (k - 0.5 * (n_color - 1)) * offset,
                        color="0.5",
                        alpha=0.2,
                        lw=1,
                        zorder=-1,
                    )

        ax.set_xlabel(r"$t - T_{B, \mathrm{max}}\ [\mathrm{restframe\ d}]$")
        ax.set_ylabel(r"$f + \mathrm{offset}$")
        ax.xaxis.set_major_locator(plt.MultipleLocator(5))
        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
        ax.yaxis.set_major_locator(plt.MultipleLocator(25))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
        ax.set_title(self.ID)

        if save:
            if filename is None:
                filename = self.ID
            plt.savefig(filename + ".pdf")

    def plot_corner(self, save: bool = False, filename: str = None, **kwargs):
        """
        Plot the corner plot of the posterior samples.

        Parameters
        ----------
        save : bool, optional
            Save the figure if True (default: False).
        filename : str, optional, default=self.ID
            Filename to save the figure.

        Returns
        -------
        None
        """

        var_names = kwargs.pop("var_names", ["t_rise", "Aprime", "alpha_0"])
        if "alpha_1" in self.post_sample.keys() and "alpha_1" not in var_names:
            var_names.append("alpha_1")

        corner.corner(
            self.post_sample,
            show_titles=True,
            title_kwargs={"fontsize": 12},
            quantiles=[0.16, 0.5, 0.84],
            title_quantiles=[0.16, 0.5, 0.84],
            **kwargs,
            var_names=var_names,
        )

        if save:
            if filename is None:
                filename = self.ID
            plt.savefig(filename + "_corner.pdf", bbox_inches="tight")


class SNLightCurveLib(object):
    """
    Class to organize a library of light curves of SNe Ia
    """

    def __init__(
        self,
        lc_early_lib: list = None,
        lc_peak_lib: list = None,
        ztfid_lib: list = None,
        t0_err: list = None,
        sampling_model: str = "hierarchical",
        z: list = None,
    ) -> None:
        self.lc_library: list[SNLightCurve] = []
        self.ztfid_lib: list = ztfid_lib if ztfid_lib is not None else []
        self.model_structure = sampling_model

        self.phase, self.flux, self.flux_err, self.beta = [], [], [], []
        self.idx_filt = np.array([], dtype=int)
        self.idx_fcqfid = np.array([], dtype=int)
        self.idx_obj = np.array([], dtype=int)

        self.inf_data = None
        self.post_sample: xr.DataArray = None
        self.prior_sample: xr.DataArray = None

        if lc_early_lib is None:
            return

        if z is None:
            z_lib = [None] * len(lc_early_lib)
        else:
            z_array = np.asarray(z, dtype=float)
            if z_array.ndim == 0:
                z_lib = [float(z_array)] * len(lc_early_lib)
            else:
                z_lib = z_array.reshape(-1).tolist()
            if len(z_lib) != len(lc_early_lib):
                raise ValueError("z must have one value per object")
        if t0_err is None:
            t0_err = [None] * len(lc_early_lib)

        # Determine global filter classes from the union across all objects
        all_filt_ids = np.unique(np.concatenate([
            lc.get("filt", np.array([])) for lc in lc_early_lib if lc is not None
        ]))
        filt_classes_global = sorted(all_filt_ids) if len(all_filt_ids) > 0 else None
        self.n_filt_global = len(filt_classes_global) if filt_classes_global is not None else 0

        if (lc_peak_lib is not None) and (ztfid_lib is not None):
            for k, lc_early in enumerate(lc_early_lib):
                self.lc_library.append(
                    SNLightCurve(
                        lc_early=lc_early,
                        lc_peak=lc_peak_lib[k],
                        ztfid=ztfid_lib[k],
                        t0_err=t0_err[k],
                        filt_classes_global=filt_classes_global,
                        z=z_lib[k],
                    )
                )
        elif lc_peak_lib is not None:
            for k, lc_early in enumerate(lc_early_lib):
                self.lc_library.append(
                    SNLightCurve(
                        lc_early=lc_early,
                        lc_peak=lc_peak_lib[k],
                        t0_err=t0_err[k],
                        filt_classes_global=filt_classes_global,
                        z=z_lib[k],
                    )
                )
        elif ztfid_lib is not None:
            for k, lc_early in enumerate(lc_early_lib):
                self.lc_library.append(
                    SNLightCurve(
                        lc_early=lc_early,
                        ztfid=ztfid_lib[k],
                        t0_err=t0_err[k],
                        filt_classes_global=filt_classes_global,
                        z=z_lib[k],
                    )
                )
        else:
            for k, lc_early in enumerate(lc_early_lib):
                self.lc_library.append(
                    SNLightCurve(
                        lc_early=lc_early,
                        t0_err=t0_err[k],
                        filt_classes_global=filt_classes_global,
                        z=z_lib[k],
                    )
                )

        t0_err_children = [lc.t0_err for lc in self.lc_library]
        if any(value is not None for value in t0_err_children):
            if not all(value is not None for value in t0_err_children):
                raise ValueError("t0_err must be provided for all objects or for none")
            self.t0_err = np.array(t0_err_children, dtype=float)
        else:
            self.t0_err = None

        # Identify n_filt: number of filter slots globally
        n_filt = self.n_filt_global

        for k, lc in enumerate(self.lc_library):
            if lc.n_obs == 0:
                print(f"Warning: Light curve {lc.ID} has no observations. Skipping...")
                continue
            # concatenate the indices
            self.idx_filt = np.append(self.idx_filt, lc.idx_filt)
            self.idx_fcqfid = np.append(
                self.idx_fcqfid, lc.idx_fcqfid + len(np.unique(self.idx_fcqfid))
            )
            self.idx_obj = np.append(self.idx_obj, np.full(lc.n_obs, k))

            # concatenate the light curve data
            self.phase = np.append(self.phase, lc.lc_early["phase"])
            self.flux = np.append(self.flux, lc.lc_early["flux"])
            self.flux_err = np.append(self.flux_err, lc.lc_early["flux_err"])
            self.beta = np.append(self.beta, lc.lc_early["beta"])

        n_obj = len(np.unique(self.idx_obj))
        n_fcqfid = len(np.unique(self.idx_fcqfid))

        if len(self.idx_obj) > 0 and n_obj != self.idx_obj.max() + 1:
            print(
                f"Warning: {len(self.lc_library) - n_obj} SNe have no data within the epoch range. Re-indexing idx_obj..."
            )
            valid_idx = np.unique(self.idx_obj)
            self._obs_valid_idx = valid_idx
            self.lc_library = [self.lc_library[i] for i in valid_idx]
            if len(self.ztfid_lib) > 0:
                self.ztfid_lib = [self.ztfid_lib[i] for i in valid_idx]
            if self.t0_err is not None:
                self.t0_err = self.t0_err[valid_idx]
            _, self.idx_obj = np.unique(self.idx_obj, return_inverse=True)

        if len(self.idx_fcqfid) > 0 and n_fcqfid != self.idx_fcqfid.max() + 1:
            print("Warning: Indexing gap found in idx_fcqfid. Re-indexing...")
            _, self.idx_fcqfid = np.unique(self.idx_fcqfid, return_inverse=True)

        # Filter indices use global encoding by design — gaps are expected and preserved.
        print("Number of objects:", n_obj)
        print("Number of unique fcqfid:", len(np.unique(self.idx_fcqfid)))
        print("Number of filters:", n_filt)
        print("Number of total observations:", len(self.phase))
        print("Light curves compiled...")

    @staticmethod
    def decode_sample(
        sample: xr.DataArray, f_thresh=0.025, t_pivot=T_PIVOT
    ) -> xr.DataArray:
        """
        Decode the posterior samples of each light curve from the packed hierarchical model.

        Parameters
        ----------
        sample : xr.DataArray
            The prior/posterior samples to decode.

        Returns
        -------
        None
        """

        # Decode Corr, Variance matrices if present
        if ("Corr" in sample) and ("Sigma" in sample):
            n_filt = sample.sizes.get("filt", 0)
            if n_filt > 0:
                for i in range(n_filt):
                    sample[f"corr_t_rise_alpha_flt{i + 1}"] = sample["Corr"][
                        ..., -1, i
                    ]
                    sample[f"corr_t_rise_log_Aprime_flt{i + 1}"] = sample["Corr"][
                        ..., -1, n_filt + i
                    ]
                    sample[f"corr_alpha_log_Aprime_flt{i + 1}"] = sample["Corr"][
                        ..., i, n_filt + i
                    ]
                    for j in range(i + 1, n_filt):
                        sample[f"corr_alpha_flt{i + 1}_flt{j + 1}"] = sample["Corr"][
                            ..., i, j
                        ]
                        sample[f"corr_t_rise_alpha_flt{i + 1}-flt{j + 1}"] = (
                            sample["Sigma"][..., -1, i]
                            - sample["Sigma"][..., -1, j]
                        ) / (
                            sample["Sigma"][..., -1, -1]
                            * (
                                sample["Sigma"][..., i, i]
                                + sample["Sigma"][..., j, j]
                                - 2 * sample["Sigma"][..., i, j]
                            )
                        ) ** 0.5

            sample = sample.drop_vars(["Sigma"])

        # Post-calculate population-level parameters if not sampled directly
        if "mean_t_rise" not in sample:
            sample["mean_t_rise"] = sample["t_rise"].mean(dim="obj")
            sample["sigma_t_rise"] = sample["t_rise"].std(dim="obj", ddof=1)

        # Post-calculate differences between filters for mean_alpha_0 (color evolution)
        if "obj" in sample["alpha_0"].dims:
            if "mean_alpha_0" not in sample:
                sample["mean_alpha_0"] = sample["alpha_0"].mean(dim="obj")
                sample["sigma_alpha_0"] = sample["alpha_0"].std(dim="obj", ddof=1)
            if "mean_log_Aprime" not in sample and "log_Aprime" in sample:
                sample["mean_log_Aprime"] = sample["log_Aprime"].mean(dim="obj")
                sample["sigma_log_Aprime"] = sample["log_Aprime"].std(dim="obj", ddof=1)

            n_filt = sample.sizes["filt"]
            for j in range(n_filt):
                if f"corr_t_rise_alpha_flt{j + 1}" not in sample:
                    sample[f"corr_t_rise_alpha_flt{j + 1}"] = xr.corr(
                        sample["t_rise"],
                        sample["alpha_0"][..., j],
                        dim="obj",
                    )
                if (
                    f"corr_t_rise_log_Aprime_flt{j + 1}" not in sample
                    and "log_Aprime" in sample
                ):
                    sample[f"corr_t_rise_log_Aprime_flt{j + 1}"] = xr.corr(
                        sample["t_rise"],
                        sample["log_Aprime"][..., j],
                        dim="obj",
                    )
                if (
                    f"corr_alpha_log_Aprime_flt{j + 1}" not in sample
                    and "log_Aprime" in sample
                ):
                    sample[f"corr_alpha_log_Aprime_flt{j + 1}"] = xr.corr(
                        sample["alpha_0"][..., j],
                        sample["log_Aprime"][..., j],
                        dim="obj",
                    )
                for k in range(j + 1, n_filt):
                    if f"corr_alpha_flt{j + 1}_flt{k + 1}" not in sample:
                        sample[f"corr_alpha_flt{j + 1}_flt{k + 1}"] = xr.corr(
                            sample["alpha_0"][..., j],
                            sample["alpha_0"][..., k],
                            dim="obj",
                        )
                        sample[f"mean_alpha_flt{j + 1}-flt{k + 1}"] = (
                            sample["alpha_0"][..., j] - sample["alpha_0"][..., k]
                        ).mean(dim="obj")
                        sample[f"sigma_alpha_flt{j + 1}-flt{k + 1}"] = (
                            sample["alpha_0"][..., j] - sample["alpha_0"][..., k]
                        ).std(dim="obj", ddof=1)
                    else:
                        sample[f"mean_alpha_flt{j + 1}-flt{k + 1}"] = (
                            sample["mean_alpha_0"][..., j]
                            - sample["mean_alpha_0"][..., k]
                        )
                        sample[f"sigma_alpha_flt{j + 1}-flt{k + 1}"] = (
                            sample["sigma_alpha_0"][..., j] ** 2
                            + sample["sigma_alpha_0"][..., k] ** 2
                            - 2
                            * sample["sigma_alpha_0"][..., j]
                            * sample["sigma_alpha_0"][..., k]
                            * sample[f"corr_alpha_flt{j + 1}_flt{k + 1}"]
                        ) ** (1 / 2)
                    if f"corr_t_rise_alpha_flt{j + 1}-flt{k + 1}" not in sample:
                        sample[f"corr_t_rise_alpha_flt{j + 1}-flt{k + 1}"] = xr.corr(
                            sample["t_rise"],
                            sample["alpha_0"][..., j] - sample["alpha_0"][..., k],
                            dim="obj",
                        )

        # Post-calculate t_thresh
        exponent = sample["alpha_0"]  # only for power-law model right now
        log_t_thresh = (
            np.log10(f_thresh * 100) - np.log10(sample["Aprime"])
        ) / exponent
        sample["t_thresh"] = 10**log_t_thresh * t_pivot
        sample["t_from_thresh"] = sample["t_rise"] - sample["t_thresh"]

        return sample

    def decode_prior_sample(self):
        """
        Decode the prior samples of each light curve from the packed hierarchical model.

        Returns
        -------
        None
        """
        if self.prior_sample is None:
            print("Inference data not yet available.")
            return

        prior_sample = self.decode_sample(self.prior_sample)
        self.prior_sample = self.drop_nuisances(prior_sample)

    def decode_post_sample(self, model_structure: str = "hierarchical"):
        """
        Decode the posterior samples of each light curve from the packed hierarchical model.

        Parameters
        ----------
        model_structure : str, optional
            Type of model used for the MCMC sampling (default: "hierarchical").
            Options:  "pooled", "unpooled", "hierarchical"
            Note: All hierarchical variants ("mvn", "independent", "tfl_only")
                use the same data structure

        Returns
        -------
        None
        """
        if self.post_sample is None:
            print("Inference data not yet available.")
            return

        self.post_sample = self.decode_sample(self.post_sample)

        # Decode the posterior samples for each light curve
        for k, lc in enumerate(self.lc_library):
            lc.post_sample = {}

            # Parameters common to all unique fcqfid in this object
            fcqfid_in_obj = np.unique(self.idx_fcqfid[self.idx_obj == k])
            lc.post_sample["C"] = self.post_sample["C"][..., fcqfid_in_obj]
            # lc.post_sample["beta"] = self.post_sample["beta"][..., fcqfid_in_obj]

            # Parameters specific to each filter used by this object
            filt_in_obj = np.unique(self.idx_filt[self.idx_obj == k])

            # A: (n_chains, n_samples, n_obj, n_filt)
            lc.post_sample["Aprime"] = self.post_sample["Aprime"][..., k, filt_in_obj]
            if "log_Aprime" in self.post_sample.keys():
                lc.post_sample["log_Aprime"] = self.post_sample["log_Aprime"][
                    ..., k, filt_in_obj
                ]

            # t_fl: (n_chains, n_samples, n_obj)
            lc.post_sample["t_rise"] = self.post_sample["t_rise"][..., k]
            if "t_rise_eff" in self.post_sample:
                lc.post_sample["t_rise_eff"] = self.post_sample["t_rise_eff"][..., k]
            lc.post_sample["t_fl"] = self.post_sample["t_fl"][..., k]
            if "t_thresh" in self.post_sample.keys():
                lc.post_sample["t_thresh"] = self.post_sample["t_thresh"][
                    ..., k, filt_in_obj
                ]
            if "t_from_thresh" in self.post_sample.keys():
                lc.post_sample["t_from_thresh"] = self.post_sample["t_from_thresh"][
                    ..., k, filt_in_obj
                ]

            if model_structure == "pooled":  # Pooled:  all objects share alpha_0
                # alpha_0: (n_chains, n_samples, n_filt)
                lc.post_sample["alpha_0"] = self.post_sample["alpha_0"]
                # alpha_1: (n_chains, n_samples, n_filt)
                if "alpha_1" in self.post_sample.keys():
                    lc.post_sample["alpha_1"] = self.post_sample["alpha_1"]

            else:  # Unpooled or Hierarchical (all variants:  mvn, independent, tfl_only)
                # alpha_0: (n_chains, n_samples, n_obj, n_filt)
                lc.post_sample["alpha_0"] = self.post_sample["alpha_0"][
                    ..., k, filt_in_obj
                ]
                # alpha_1: (n_chains, n_samples, n_obj, n_filt)
                if "alpha_1" in self.post_sample.keys():
                    lc.post_sample["alpha_1"] = self.post_sample["alpha_1"][
                        ..., k, filt_in_obj
                    ]

            lc.post_sample = xr.Dataset(lc.post_sample)
            if "fcqfid" in lc.post_sample.dims:
                lc.post_sample = lc.post_sample.assign_coords(
                    fcqfid=np.arange(len(fcqfid_in_obj))
                )
            if "filt" in lc.post_sample.dims:
                lc.post_sample = lc.post_sample.assign_coords(
                    filt=np.arange(len(filt_in_obj))
                )

    def append(self, lc_lib: "SNLightCurveLib"):
        """
        Append another SNLightCurveLib to the current one.

        Parameters
        ----------
        lc_lib : SNLightCurveLib
            The SNLightCurveLib to append.

        Returns
        -------
        None
        """
        if not isinstance(lc_lib, SNLightCurveLib):
            raise TypeError("lc_lib must be an instance of SNLightCurveLib")

        # concatenate the indices and light curve data
        n_obj_current = len(np.unique(self.idx_obj))
        if n_obj_current == 0:
            # Copy directly if the current library is empty
            self.idx_filt = lc_lib.idx_filt
            self.idx_fcqfid = lc_lib.idx_fcqfid
            self.idx_obj = lc_lib.idx_obj
            self.phase = lc_lib.phase
            self.flux = lc_lib.flux
            self.flux_err = lc_lib.flux_err
            self.beta = lc_lib.beta
            self.t0_err = lc_lib.t0_err

        else:
            for k, lc in enumerate(lc_lib.lc_library):
                self.idx_filt = np.append(self.idx_filt, lc.idx_filt)

                self.idx_fcqfid = np.append(
                    self.idx_fcqfid,
                    lc.idx_fcqfid + len(np.unique(self.idx_fcqfid)),
                )
                self.idx_obj = np.append(
                    self.idx_obj, np.full_like(lc.idx_filt, len(self.lc_library) + k)
                )
                self.phase = np.append(self.phase, lc.lc_early["phase"])
                self.flux = np.append(self.flux, lc.lc_early["flux"])
                self.flux_err = np.append(self.flux_err, lc.lc_early["flux_err"])
                self.beta = np.append(self.beta, lc.lc_early["beta"])
                assert (self.t0_err is None) == (lc.t0_err is None), (
                    "t0_err presence mismatch"
                )
                if self.t0_err is None:
                    self.t0_err = None
                else:
                    self.t0_err = np.append(self.t0_err, lc.t0_err)

            n_obj = len(np.unique(self.idx_obj))
            n_fcqfid = len(np.unique(self.idx_fcqfid))
            n_filt = getattr(self, 'n_filt_global', len(np.unique(self.idx_filt)))

            assert n_obj == self.idx_obj.max() + 1, "Indexing error: idx_obj"
            assert n_fcqfid == self.idx_fcqfid.max() + 1, "Indexing error: idx_fcqfid"
            # Filter indices use global encoding by design; gaps are expected
            print("Number of objects:", n_obj)
            print("Number of unique fcqfid:", len(np.unique(self.idx_fcqfid)))
            print("Number of filters:", n_filt)
            print("Number of total observations:", len(self.phase))
            print("Light curves appended...")

        self.lc_library.extend(lc_lib.lc_library)
        self.ztfid_lib.extend(lc_lib.ztfid_lib)

    def extract_sublibrary(self, mask: list) -> "SNLightCurveLib":
        """
        Extract a sub-library from the current SNLightCurveLib object.

        Parameters
        ----------
        mask : list or np.ndarray
            A boolean array of the same length as the number of objects in the library.

        Returns
        -------
        SNLightCurveLib
            A new SNLightCurveLib object containing the selected SNe.
        """
        assert len(mask) == len(self.lc_library), (
            "Mask length must match the number of objects in the library."
        )

        lc_early_lib = [lc.lc_early for i, lc in enumerate(self.lc_library) if mask[i]]
        lc_peak_lib = [lc.lc_peak for i, lc in enumerate(self.lc_library) if mask[i]]
        ztfid_lib = (
            [self.ztfid_lib[i] for i in range(len(self.ztfid_lib)) if mask[i]]
            if len(self.ztfid_lib) > 0
            else None
        )
        t0_err = (
            [self.t0_err[i] for i in range(len(self.t0_err)) if mask[i]]
            if self.t0_err is not None
            else None
        )

        new_lib = SNLightCurveLib(
            lc_early_lib=lc_early_lib,
            lc_peak_lib=lc_peak_lib,
            ztfid_lib=ztfid_lib,
            t0_err=t0_err,
            sampling_model=self.model_structure,
        )

        obj_idx = np.where(mask)[0]

        if hasattr(self, "params_true") and self.params_true is not None:
            new_lib.params_true = {
                k: [v[i] for i in obj_idx] for k, v in self.params_true.items()
            }

        # Determine the original fcqfid and filt indices that are kept
        kept_fcqfid = []
        kept_filt = []
        for i in obj_idx:
            obj_mask = self.idx_obj == i
            kept_fcqfid.extend(self.idx_fcqfid[obj_mask])
            kept_filt.extend(self.idx_filt[obj_mask])

        kept_fcqfid = np.unique(kept_fcqfid).astype(int)
        kept_filt = np.unique(kept_filt).astype(int)

        def subset_dataset(ds):
            if ds is None:
                return None
            ds_sub = ds.copy()
            if "obj" in ds_sub.dims:
                ds_sub = ds_sub.isel(obj=obj_idx)
            if "fcqfid" in ds_sub.dims:
                ds_sub = ds_sub.isel(fcqfid=kept_fcqfid)
            if "filt" in ds_sub.dims:
                ds_sub = ds_sub.isel(filt=kept_filt)

            if "obj" in ds_sub.dims:
                ds_sub = ds_sub.assign_coords(obj=np.arange(ds_sub.sizes["obj"]))
            if "fcqfid" in ds_sub.dims:
                ds_sub = ds_sub.assign_coords(fcqfid=np.arange(ds_sub.sizes["fcqfid"]))
            if "filt" in ds_sub.dims:
                ds_sub = ds_sub.assign_coords(filt=np.arange(ds_sub.sizes["filt"]))

            for dim in ["obj", "fcqfid", "filt"]:
                if dim in ds_sub.coords and dim not in ds.coords:
                    ds_sub = ds_sub.drop_vars(dim)

            vars_to_drop = [
                var
                for var in ds_sub.data_vars
                if var.startswith("mean_")
                or var.startswith("sigma_")
                or var.startswith("corr_")
            ]
            if vars_to_drop:
                ds_sub = ds_sub.drop_vars(vars_to_drop)

            return ds_sub

        new_lib.post_sample = subset_dataset(self.post_sample)
        new_lib.prior_sample = subset_dataset(self.prior_sample)

        if new_lib.post_sample is not None:
            new_lib.decode_post_sample(model_structure=self.model_structure)

        if new_lib.prior_sample is not None:
            new_lib.decode_prior_sample()

        if new_lib.post_sample is not None and len(new_lib.idx_fcqfid) > 0:
            assert new_lib.post_sample.sizes.get("fcqfid", 0) == len(
                np.unique(new_lib.idx_fcqfid)
            ), "fcqfid dimension mismatch between post_sample and idx_fcqfid"
            assert new_lib.post_sample.sizes.get("obj", 0) == len(new_lib.lc_library), (
                "obj dimension mismatch between post_sample and lc_library"
            )
            assert new_lib.post_sample.sizes.get("filt", 0) == len(
                np.unique(new_lib.idx_filt)
            ), "filt dimension mismatch between post_sample and idx_filt"

        return new_lib

    def _sampling_unpooled(
        self,
        num_samples: int,
        num_warmup: int,
        num_chains: int,
        thinning: int,
        random_seed: int,
        prior_config: dict,
        nuts_params: dict,
    ):
        """Perform sampling for unpooled model using parallel processing."""
        from joblib import Parallel, delayed

        # Inject global filter count for per-SN fits
        prior_config = dict(prior_config)
        prior_config["n_global_filt"] = getattr(self, 'n_filt_global', 0)

        run_params = {
            "num_samples": num_samples,
            "num_warmup": num_warmup,
            "num_chains": num_chains,
            "thinning": thinning,
            "random_seed": random_seed,
            "prior_config": prior_config,
        }

        print(f"Parallelizing fits across {len(self.lc_library)} objects...")

        def _run_fit(lc, seed_offset):
            local_params = run_params.copy()
            local_params["random_seed"] += seed_offset
            lc.sampling(**local_params, nuts_params=nuts_params)

            # Clear heavy objects for clean pickling
            if hasattr(lc, "sampler"):
                lc.sampler = None
            if hasattr(lc, "inf_data"):
                lc.inf_data = None

            return lc

        num_devices = jax.local_device_count()
        print(f"Using {num_devices} devices for parallel processing.")
        results = Parallel(n_jobs=num_devices)(
            delayed(_run_fit)(lc, i) for i, lc in enumerate(self.lc_library)
        )

        self.lc_library = results
        self.aggregate_samples()

    def _run_warmup(
        self,
        kernel,
        running_params: dict,
        prior_config: dict,
        num_warmup: int,
        rng_key,
        model_structure: str,
    ):
        """Run the optional SA warmup and return the main sampler initialization."""

        use_sa_warmup = bool(prior_config.get("use_sa_warmup", True))
        if use_sa_warmup and "hierarchical" in model_structure:
            num_sa = int(
                prior_config.get(
                    "sa_warmup_steps",
                    max(200, int(num_warmup)),
                )
            )
            print(f"\nSimulated Annealing warmup ({num_sa} samples)...")

            rng_key, sa_key = jax.random.split(rng_key)

            sampler_sa = infer.MCMC(
                infer.SA(
                    kernel,
                    init_strategy=init_to_median_with_alpha0(alpha_0_init=2.0),
                    dense_mass=False,
                ),
                num_warmup=0,
                num_samples=num_sa,
                num_chains=1,
                chain_method="sequential",
            )
            sampler_sa.run(sa_key, **running_params, prior_config=prior_config)

            samples_sa = sampler_sa.get_samples()
            if num_sa < 1:
                init_strategy_main = init_to_median_with_alpha0(alpha_0_init=2.0)
            else:
                late_frac = (0.2, 0.1)
                start = int(np.floor((1.0 - late_frac[0]) * num_sa))
                start = int(np.clip(start, 0, max(num_sa - 1, 0)))
                end = int(np.floor((1.0 - late_frac[1]) * num_sa))
                end = int(np.clip(end, 0, max(num_sa - 1, 0)))
                if end <= start:
                    start = max(0, num_sa - 1)
                    end = num_sa

                # Evaluate the exact joint density over the late SA window and
                # start from its highest-density draw.  Deterministic sites are
                # diagnostics, not latent coordinates.
                sample_values_sa = {
                    k: jnp.asarray(v)
                    for k, v in samples_sa.items()
                    if k not in _INIT_DETERMINISTIC_SITES
                }
                late_params = {
                    k: v[start:end] for k, v in sample_values_sa.items()
                }
                model_kwargs = dict(running_params)
                model_kwargs["prior_config"] = prior_config

                from numpyro.infer.util import log_density

                def _joint_log_density(params):
                    log_joint, _ = log_density(kernel, (), model_kwargs, params)
                    return log_joint

                log_densities = jax.vmap(_joint_log_density)(late_params)
                finite = jnp.isfinite(log_densities)
                if not jnp.any(finite):
                    raise ValueError("No finite SA log densities in late window")
                rep_idx = start + int(
                    jnp.argmax(jnp.where(finite, log_densities, -jnp.inf))
                )

                init_values_warmup = {
                    k: v[rep_idx] for k, v in sample_values_sa.items()
                }
                for k, v in init_values_warmup.items():
                    if not jnp.all(jnp.isfinite(v)):
                        raise ValueError(f"Non-finite value found in {k}")

                init_strategy_main = infer.init_to_value(values=init_values_warmup)

            del sampler_sa, samples_sa

        else:
            init_strategy_main = init_to_median_with_alpha0(alpha_0_init=2.0)

        return init_strategy_main, rng_key

    def _run_main_sampling(
        self,
        kernel,
        running_params: dict,
        prior_config: dict,
        num_samples: int,
        num_warmup: int,
        num_chains: int,
        thinning: int,
        chain_method: str,
        nuts_params: dict,
        init_strategy_main,
        model_structure: str,
        rng_key,
    ):
        """Run the main NUTS sampling."""
        print("\nMain sampling...")

        if model_structure == "hierarchical_mvn":
            dense_mass_site = [
                (
                    "mean_t_rise",
                    "mean_alpha_0",
                    "mean_log_Aprime",
                    "sigma_t_rise",
                    "sigma_alpha_0",
                    "sigma_log_Aprime",
                    "chol_corr",
                )
            ]
        else:
            dense_mass_site = []

        mass_matrix_setting = prior_config.get(
            "mass_matrix",
            prior_config.get("dense_mass", "hyper"),
        )
        if isinstance(mass_matrix_setting, (list, tuple)):
            dense_mass = list(mass_matrix_setting)
        elif isinstance(mass_matrix_setting, bool):
            dense_mass = mass_matrix_setting
        else:
            mass_matrix_label = str(mass_matrix_setting).lower()
            if mass_matrix_label in ("hyper", "hyperparameters", "site", "default"):
                dense_mass = dense_mass_site
            elif mass_matrix_label in ("diagonal", "diag", "false", "none"):
                dense_mass = False
            elif mass_matrix_label in ("full", "dense", "true"):
                dense_mass = True
            else:
                raise ValueError(
                    f"Unknown mass_matrix setting {mass_matrix_setting!r}; "
                    "use 'hyper', 'diagonal', or 'full'."
                )

        rng_key, main_key = jax.random.split(rng_key)
        init_jitter_scale = float(prior_config.get("init_jitter_scale", 0.0))
        init_params = None
        if init_jitter_scale > 0 and num_chains > 1:
            from numpyro.infer.util import initialize_model

            model_kwargs = dict(running_params)
            model_kwargs["prior_config"] = prior_config
            init_key, main_key, jitter_key = jax.random.split(main_key, 3)
            model_info = initialize_model(
                init_key,
                kernel,
                init_strategy=init_strategy_main,
                model_args=(),
                model_kwargs=model_kwargs,
            )
            base_z = model_info.param_info.z
            chain_keys = jax.random.split(jitter_key, num_chains)

            def _jitter_leaf(leaf):
                leaf = jnp.asarray(leaf)
                noise = jax.vmap(
                    lambda key: jax.random.normal(key, jnp.shape(leaf))
                )(chain_keys)
                return leaf[None, ...] + init_jitter_scale * noise

            init_params = jax.tree.map(_jitter_leaf, base_z)

        self.sampler = infer.MCMC(
            infer.NUTS(
                kernel,
                init_strategy=init_strategy_main,
                dense_mass=dense_mass,
                **nuts_params,
            ),
            num_warmup=num_warmup,
            num_samples=num_samples * thinning,
            thinning=thinning,
            num_chains=num_chains,
            chain_method=chain_method,
        )
        self.sampler.run(
            main_key,
            **running_params,
            prior_config=prior_config,
            extra_fields=(
                "num_steps",
                "energy",
                "accept_prob",
                "diverging",
                "adapt_state.step_size",
            ),
            init_params=init_params,
        )

        return rng_key

    def _check_sampler_health(self, nuts_params: dict):
        """Check sampler diagnostics and report health status."""
        extra = self.sampler.get_extra_fields(group_by_chain=True)

        def _as_chain_matrix(values):
            arr = np.asarray(values)
            if arr.ndim == 0:
                return arr.reshape(1, 1)
            if arr.ndim == 1:
                return arr.reshape(1, -1)
            if arr.ndim > 2:
                return arr.reshape(arr.shape[0], -1)
            return arr

        num_steps = _as_chain_matrix(extra["num_steps"])
        accept_probs = _as_chain_matrix(extra["accept_prob"])
        energies = _as_chain_matrix(extra["energy"])
        if "diverging" in extra:
            diverging = _as_chain_matrix(extra["diverging"]).astype(bool)
        else:
            diverging = np.zeros_like(num_steps, dtype=bool)

        n_chains = num_steps.shape[0]
        div_by_chain = np.sum(diverging, axis=1).astype(int)
        accept_by_chain = np.mean(accept_probs, axis=1)
        max_steps_by_chain = np.max(num_steps, axis=1)
        depth_by_chain = np.log2(np.maximum(max_steps_by_chain, 1))
        ebfmi_by_chain = []
        for chain_idx in range(n_chains):
            energy_chain = energies[chain_idx].astype(float)
            energy_var = np.var(energy_chain)
            energy_diff = np.diff(energy_chain)
            ebfmi_by_chain.append(
                float(np.var(energy_diff) / energy_var)
                if energy_var > 0 and energy_diff.size > 0
                else np.nan
            )
        ebfmi_by_chain = np.asarray(ebfmi_by_chain)

        raw_step_size = extra.get("adapt_state.step_size", None)
        if raw_step_size is None:
            step_by_chain = np.full(n_chains, np.nan)
        else:
            raw_step_size = np.asarray(raw_step_size, dtype=float)
            if raw_step_size.ndim == 1:
                if raw_step_size.size == n_chains:
                    step_by_chain = raw_step_size
                elif raw_step_size.size == n_chains * num_steps.shape[1]:
                    step_by_chain = raw_step_size.reshape(
                        n_chains, num_steps.shape[1]
                    )[:, -1]
                else:
                    step_by_chain = np.full(n_chains, np.nan)
            else:
                reshaped = raw_step_size.reshape(raw_step_size.shape[0], -1)
                step_by_chain = reshaped[:, -1]

        median_steps_by_chain = np.median(num_steps, axis=1)
        p95_steps_by_chain = np.percentile(num_steps, 95, axis=1)
        max_steps_limit = 2 ** nuts_params.get("max_tree_depth", 10) - 1
        saturation_by_chain = np.mean(
            num_steps >= max_steps_limit, axis=1
        )

        print("\n--- Sampler Health Check ---")
        print("\nPer-chain diagnostics:")
        print(
            f"{'chain':>5} {'divergences':>12} {'mean_accept':>12} "
            f"{'median_steps':>13} {'p95_steps':>10} {'sat_frac':>9} "
            f"{'max_steps':>10} {'max_depth':>10} {'EBFMI':>9} "
            f"{'step_size':>10}"
        )
        for chain_idx in range(n_chains):
            print(
                f"{chain_idx:5d} {int(div_by_chain[chain_idx]):12d} "
                f"{accept_by_chain[chain_idx]:12.3f} "
                f"{median_steps_by_chain[chain_idx]:13.1f} "
                f"{p95_steps_by_chain[chain_idx]:10.1f} "
                f"{saturation_by_chain[chain_idx]:9.4f} "
                f"{int(max_steps_by_chain[chain_idx]):10d} "
                f"{depth_by_chain[chain_idx]:10.2f} "
                f"{ebfmi_by_chain[chain_idx]:9.3f} "
                f"{step_by_chain[chain_idx]:10.3g}"
            )
        total_divergences = int(np.sum(div_by_chain))
        avg_accept = float(np.mean(accept_by_chain))
        min_accept = float(np.min(accept_by_chain))
        finite_ebfmi = ebfmi_by_chain[np.isfinite(ebfmi_by_chain)]
        min_ebfmi = float(np.min(finite_ebfmi)) if finite_ebfmi.size > 0 else np.nan

        # Flag A: Max Tree Depth (Truncation)
        pct_at_limit = float(np.mean(num_steps >= max_steps_limit) * 100)
        print(
            f"\n   Overall: divergences={total_divergences}, "
            f"mean_accept={avg_accept:.3f}, "
            f"max_steps={int(np.max(max_steps_by_chain))} "
            f"(depth={np.log2(max(float(np.max(max_steps_by_chain)), 1)):.2f}), "
            f"min_EBFMI={min_ebfmi:.3f}, pct_at_limit={pct_at_limit:.2f}%"
        )
        if total_divergences > 0:
            print(
                f"⚠️  WARNING: {total_divergences} divergences detected "
                f"on chains {np.where(div_by_chain > 0)[0].tolist()}."
            )
        if pct_at_limit > 5:
            print(
                f"⚠️  WARNING: {pct_at_limit:.1f}% of samples hit max_tree_depth ({max_steps_limit} steps)."
            )
            print(
                "   The sampler is being truncated. Increase max_tree_depth or reparameterize."
            )

        # Flag B: E-BFMI (Energy Flow)
        if finite_ebfmi.size > 0 and min_ebfmi < 0.3:
            print(f"⚠️  WARNING: Low E-BFMI ({min_ebfmi:.2f}).")
            print(
                "   The sampler is struggling to explore the tails. Check for high correlations."
            )

        # Flag C: Acceptance Rate
        if min_accept < 0.5:
            print(
                f"⚠️  WARNING: Low acceptance probability on at least one chain "
                f"(min={min_accept:.2f}, mean={avg_accept:.2f})."
            )
            print("   The sampler is 'stuck' or the step size is too large.")

        # Flag D: R_hat / ESS (Convergence)
        rhat_data = az.rhat(self.post_sample)
        ess_bulk_data = az.ess(self.post_sample, method="bulk")
        ess_tail_data = az.ess(self.post_sample, method="tail")

        def _diag_entries(diag_ds):
            for var_name in diag_ds.data_vars:
                da = diag_ds[var_name]
                values = np.asarray(da.values, dtype=float)
                if values.ndim == 0:
                    yield (var_name, "", float(values))
                    continue
                dims = list(da.dims)
                coord_values = {
                    dim: (
                        np.asarray(da.coords[dim].values)
                        if dim in da.coords
                        else None
                    )
                    for dim in dims
                }
                for index in np.ndindex(values.shape):
                    parts = []
                    for dim, coord_idx in zip(dims, index):
                        coords = coord_values[dim]
                        if coords is not None and coord_idx < len(coords):
                            parts.append(f"{dim}={coords[coord_idx]}")
                        else:
                            parts.append(f"{dim}[{coord_idx}]")
                    yield var_name, "[" + ",".join(parts) + "]", float(values[index])

        rhat_map = {
            (name, label): value
            for name, label, value in _diag_entries(rhat_data)
        }
        ess_bulk_map = {
            (name, label): value
            for name, label, value in _diag_entries(ess_bulk_data)
        }
        ess_tail_map = {
            (name, label): value
            for name, label, value in _diag_entries(ess_tail_data)
        }
        entries = []
        for (name, label), rhat_value in rhat_map.items():
            if not np.isfinite(rhat_value):
                continue
            entries.append(
                (
                    name,
                    label,
                    float(rhat_value),
                    float(ess_bulk_map.get((name, label), np.nan)),
                    float(ess_tail_map.get((name, label), np.nan)),
                )
            )

        per_object_names = {"t_rise_eff", "alpha_0", "log_Aprime", "C"}

        def _is_per_object(name):
            if name in per_object_names:
                return True
            return "obj" in self.post_sample[name].dims

        hyper_entries = sorted(
            [entry for entry in entries if not _is_per_object(entry[0])],
            key=lambda entry: entry[2],
            reverse=True,
        )
        object_entries = sorted(
            [entry for entry in entries if _is_per_object(entry[0])],
            key=lambda entry: entry[2],
            reverse=True,
        )

        def _print_worst(section_entries, title, n_show=8):
            print(f"\nWorst-converging {title} (Rhat / ESS):")
            print(f"{'parameter':<42} {'Rhat':>8} {'ESS_bulk':>10} {'ESS_tail':>10}")
            if not section_entries:
                print("  (none)")
                return
            for name, label, rhat_value, bulk_value, tail_value in section_entries[:n_show]:
                print(
                    f"{name + label:<42} {rhat_value:8.4f} "
                    f"{bulk_value:10.1f} {tail_value:10.1f}"
                )

        _print_worst(hyper_entries, "hyperparameters")
        _print_worst(object_entries, "per-object parameters")

        max_rhat = max(entry[2] for entry in entries) if entries else np.nan
        n_bad_rhat = sum(entry[2] > 1.01 for entry in entries)
        hyper_max = hyper_entries[0][2] if hyper_entries else np.nan
        object_max = object_entries[0][2] if object_entries else np.nan
        print(
            f"\n   Max Rhat: hyperparameters={hyper_max:.4f}, "
            f"per-object={object_max:.4f}; entries>1.01={n_bad_rhat}"
        )
        if n_bad_rhat > 0:
            print(f"⚠️  WARNING: High R_hat detected (max = {max_rhat:.4f}).")
            if hyper_entries and hyper_entries[0][2] > 1.01:
                name, label, rhat_value, _, _ = hyper_entries[0]
                print(
                    f"   Worst hyperparameter: {name + label} "
                    f"(Rhat={rhat_value:.4f})"
                )
            if object_entries and object_entries[0][2] > 1.01:
                name, label, rhat_value, _, _ = object_entries[0]
                print(
                    f"   Worst per-object parameter: {name + label} "
                    f"(Rhat={rhat_value:.4f})"
                )
            print(
                "   Chains have not converged. Consider increasing num_warmup or num_samples."
            )

        healthy = (
            total_divergences == 0
            and pct_at_limit <= 5
            and min_accept >= 0.5
            and (not np.isfinite(min_ebfmi) or min_ebfmi >= 0.3)
            and max_rhat <= 1.01
        )
        if healthy:
            print("✅ All NUTS diagnostics look healthy.")

    def sampling(
        self,
        num_samples: int = 1000,
        num_warmup: int = 3000,
        num_chains: int = 2,
        thinning: int = 1,
        random_seed: int = 11,
        prior_config: dict = {},
        nuts_params: dict = {},
    ):
        """
        Perform MCMC sampling using NUTS algorithm.

        Parameters
        ----------
        num_samples : int, optional
            Number of samples to draw from the posterior distribution (default: 1000).
        num_warmup : int, optional
            Number of warmup samples to discard (default: 3000).
        num_chains : int, optional
            Number of chains to run (default: 2).
        thinning : int, optional
            Thinning factor for MCMC samples (default: 1).
        random_seed : int, optional
            Random seed for reproducibility (default: 11).
        prior_pred_samples : int, optional
            Number of samples to draw from the prior predictive distribution (default: 500).
        prior_config : dict, optional
            Dictionary containing the prior information for the model.
        nuts_params : dict, optional
            Dictionary containing the parameters for infer.NUTS.

        Returns
        -------
        None

        """
        from .._utils import (
            extract_coords_dims_from_model,
            get_recommended_chain_method,
        )

        model_structure = self.model_structure

        assert model_structure in [
            "pooled",
            "unpooled",
            "hierarchical",
            "hierarchical_mvn",
        ], f"Invalid model structure: {model_structure}"

        if model_structure == "unpooled":
            print("Using unpooled model for sampling...")
            kernel = unpooled_model
        elif model_structure == "pooled":
            print("Using pooled model for sampling...")
            kernel = pooled_model
        elif model_structure == "hierarchical":
            print("Using hierarchical model for sampling...")
            prior_config["correlation_structure"] = "independent"
            kernel = hierarchical_model
        elif model_structure == "hierarchical_mvn":
            print("Using hierarchical mvn model for sampling...")
            prior_config["correlation_structure"] = "mvn"
            kernel = hierarchical_model
        else:
            raise ValueError(
                "Invalid model structure. Options: 'pooled', 'unpooled', 'hierarchical' (as well as '_mvn')"
            )

        from .priors import summarize_priors

        n_filt = getattr(self, 'n_filt_global', len(np.unique(self.idx_filt)))
        n_obj = len(np.unique(self.idx_obj))
        summarize_priors(model_structure, prior_config, n_filt, n_obj)

        running_params = {
            "t": self.phase,
            "flux": self.flux,
            "flux_err": self.flux_err,
            "beta": self.beta,
            "t0_err": self.t0_err
            if self.t0_err is not None
            else jnp.zeros(n_obj),
            "idx_obj": self.idx_obj,
            "idx_fcqfid": self.idx_fcqfid,
            "idx_filt": self.idx_filt,
            "n_global_filt": n_filt,
        }

        rng_key = jax.random.PRNGKey(random_seed)

        platform = jax.default_backend()
        chain_method = get_recommended_chain_method(platform, num_chains)

        if model_structure == "unpooled":
            self._sampling_unpooled(
                num_samples,
                num_warmup,
                num_chains,
                thinning,
                random_seed,
                prior_config,
                nuts_params,
            )
            return

        # Run the SA warmup stage for hierarchical models.
        init_strategy_main, rng_key = self._run_warmup(
            kernel,
            running_params,
            prior_config,
            num_warmup,
            rng_key,
            model_structure,
        )

        # Run main sampling
        rng_key = self._run_main_sampling(
            kernel,
            running_params,
            prior_config,
            num_samples,
            num_warmup,
            num_chains,
            thinning,
            chain_method,
            nuts_params,
            init_strategy_main,
            model_structure,
            rng_key,
        )

        inf_data = az.from_numpyro(self.sampler)
        self.post_sample = self.drop_nuisances(inf_data.posterior.astype("float32"))

        # Check sampler health
        self._check_sampler_health(nuts_params)

    @staticmethod
    def drop_nuisances(sample: xr.DataArray | None):
        NUISANCES = ["alpha-", "theta", "chol_corr", "z_t0"]
        if sample is not None:
            vars_to_remove = [
                var
                for var in sample
                if var in NUISANCES or "raw" in var or var.startswith("_")
            ]
            sample = sample.drop_vars(vars_to_remove)
        return sample

    def recover_true_t_rise(
        self,
        samples=None,
        t0_err=None,
        rng_seed=0,
        *,
        Theta=None,
        Sigma=None,
        x_k=None,
        t_rise_eff=None,
    ):
        """
        Recover posterior draws and conditional moments of the intrinsic
        per-object rise times from the population Gaussian prior and the
        measured (noisy) rise times.

        Parameters
        ----------
        samples : xarray.Dataset, mapping, or sequence, optional
            Saved posterior samples. If None, uses ``self.post_sample``. A
            Dataset or mapping may provide ``Theta``, ``Sigma``, ``x_k``, and
            ``t_rise_eff`` directly, or the hierarchical posterior variables
            from which they are assembled. A sequence may provide those four
            arrays positionally, optionally followed by ``t0_err``.
        t0_err : array_like, shape (n_obj,), optional
            Peak-epoch uncertainty in the same frame as ``t_rise_eff``. If
            omitted, uses ``self.t0_err``.
        rng_seed : int, optional
            Seed for the conditional posterior draws.
        Theta, Sigma, x_k, t_rise_eff : array_like, optional
            Explicit arrays overriding values taken from ``samples``.
            ``Theta`` and ``Sigma`` use canonical t_rise-last ordering
            ``[alpha_0..., (alpha_1...), log_Aprime..., t_rise]``.  ``x_k``
            contains the corresponding unit-normal copula scores for all
            non-t_rise coordinates.

        Returns
        -------
        t_rise_samples : jnp.ndarray, shape (S, n_obj)
            Posterior draws of the intrinsic rise times.
        mu_post : jnp.ndarray, shape (S, n_obj)
            Conditional posterior means.
        sd_post : jnp.ndarray, shape (S, n_obj)
            Conditional posterior standard deviations.
        """
        source = samples if samples is not None else self.post_sample

        if isinstance(source, (tuple, list)):
            if len(source) not in (4, 5):
                raise ValueError(
                    "samples sequence must contain (Theta, Sigma, x_k, "
                    "t_rise_eff), optionally followed by t0_err"
                )
            if Theta is None:
                Theta = source[0]
            if Sigma is None:
                Sigma = source[1]
            if x_k is None:
                x_k = source[2]
            if t_rise_eff is None:
                t_rise_eff = source[3]
            if len(source) == 5 and t0_err is None:
                t0_err = source[4]
            source = None

        if Theta is None:
            raw = _sample_component(source, ("Theta", "theta"))
            if raw is not None:
                Theta = _flatten_posterior_array(raw)
            else:
                mean_t = _sample_component(source, ("mean_t_rise",))
                mean_a = _sample_component(source, ("mean_alpha_0",))
                mean_l = _sample_component(source, ("mean_log_Aprime",))
                if mean_t is None or mean_a is None or mean_l is None:
                    raise ValueError(
                        "samples must provide Theta or mean_t_rise, "
                        "mean_alpha_0, and mean_log_Aprime"
                    )
                mean_t = _component_1d(mean_t)
                mean_a = _component_2d(mean_a)
                mean_l = _component_2d(mean_l)
                Theta = np.concatenate(
                    [mean_a, mean_l, mean_t[:, None]], axis=1
                )
        Theta = _flatten_posterior_array(Theta)

        if Sigma is None:
            raw = _sample_component(source, ("Sigma",))
            if raw is not None:
                Sigma = _flatten_posterior_array(raw)
            else:
                sig_t = _sample_component(source, ("sigma_t_rise",))
                sig_a = _sample_component(source, ("sigma_alpha_0",))
                sig_l = _sample_component(source, ("sigma_log_Aprime",))
                if sig_t is None or sig_a is None or sig_l is None:
                    raise ValueError(
                        "samples must provide Sigma, Corr with sigma "
                        "components, or sigma_t_rise, sigma_alpha_0, and "
                        "sigma_log_Aprime"
                    )
                sig_t = _component_1d(sig_t)
                sig_a = _component_2d(sig_a)
                sig_l = _component_2d(sig_l)
                sigma = np.concatenate(
                    [sig_a, sig_l, sig_t[:, None]], axis=1
                )
                corr_raw = _sample_component(source, ("Corr", "corr"))
                if corr_raw is not None:
                    corr = _flatten_posterior_array(corr_raw)
                    Sigma = sigma[:, :, None] * sigma[:, None, :] * corr
                else:
                    n_dim = sigma.shape[1]
                    Sigma = np.zeros(
                        (sigma.shape[0], n_dim, n_dim), dtype=float
                    )
                    idx = np.arange(n_dim)
                    Sigma[:, idx, idx] = sigma**2
        Sigma = _flatten_posterior_array(Sigma)

        if x_k is None:
            raw = _sample_component(source, ("x_k", "x"))
            if raw is not None:
                x_k = _flatten_posterior_array(raw)
            else:
                alpha = _sample_component(source, ("alpha_0",))
                log_amp = _sample_component(source, ("log_Aprime",))
                if alpha is None and log_amp is None:
                    amp = _sample_component(source, ("Aprime",))
                    if amp is not None:
                        log_amp = np.log(_flatten_posterior_array(amp))
                if alpha is None or log_amp is None:
                    raise ValueError(
                        "samples must provide x_k or alpha_0 and log_Aprime"
                    )
                alpha = _flatten_posterior_array(alpha)
                log_amp = _flatten_posterior_array(log_amp)
                mu_x = Theta[:, :-1]
                sigma_x = np.sqrt(
                    np.diagonal(Sigma[:, :-1, :-1], axis1=1, axis2=2)
                )
                n_alpha = alpha.shape[-1]
                n_log = log_amp.shape[-1]
                n_extra = sigma_x.shape[-1] - n_alpha - n_log
                if n_extra < 0:
                    raise ValueError(
                        "Posterior dimension does not fit alpha_0/log_Aprime arrays"
                    )

                mu_alpha = mu_x[:, None, :n_alpha]
                sigma_alpha = sigma_x[:, None, :n_alpha]
                u_alpha = np.asarray(
                    truncated_normal_unit_normal_from_value(
                        alpha,
                        loc=mu_alpha,
                        scale=sigma_alpha,
                        low=1.0 + EPS,
                    )
                )
                parts = [u_alpha]
                if n_extra > 0:
                    alpha_1 = _sample_component(source, ("alpha_1",))
                    if alpha_1 is None:
                        raise ValueError(
                            "samples must provide alpha_1 for curved-power-law models"
                        )
                    alpha_1 = _flatten_posterior_array(alpha_1)
                    sl = slice(n_alpha, n_alpha + n_extra)
                    parts.append(
                        (alpha_1 - mu_x[:, None, sl])
                        / sigma_x[:, None, sl]
                    )
                log_slice = slice(n_alpha + n_extra, n_alpha + n_extra + n_log)
                parts.append(
                    (log_amp - mu_x[:, None, log_slice])
                    / sigma_x[:, None, log_slice]
                )
                x_k = np.concatenate(parts, axis=-1)
        x_k = _flatten_posterior_array(x_k)

        if t_rise_eff is None:
            raw = _sample_component(source, ("t_rise_eff",))
            if raw is not None:
                t_rise_eff = _flatten_posterior_array(raw)
            else:
                t_fl_raw = _sample_component(source, ("t_fl",))
                if t_fl_raw is not None:
                    t_rise_eff = -_flatten_posterior_array(t_fl_raw)
                else:
                    tr = _sample_component(source, ("t_rise",))
                    if tr is None:
                        raise ValueError(
                            "samples must provide t_rise_eff, t_fl, or t_rise"
                        )
                    t_rise_eff = _flatten_posterior_array(tr)
        t_rise_eff = _flatten_posterior_array(t_rise_eff)
        if t_rise_eff.ndim == 1:
            t_rise_eff = t_rise_eff[:, None]
        n_obj = t_rise_eff.shape[1]
        floor_hits = np.asarray(t_rise_eff) <= EPS * 1.01
        if np.any(floor_hits):
            warnings.warn(
                f"{int(np.sum(floor_hits))} post-warmup draws have "
                f"t_rise_eff <= EPS * 1.01",
                RuntimeWarning,
                stacklevel=2,
            )

        if t0_err is None:
            t0_err = getattr(self, "t0_err", None)
        if t0_err is None:
            t0_err = np.zeros(n_obj, dtype=float)
        t0_err = np.asarray(
            _flatten_posterior_array(t0_err), dtype=float
        ).reshape(-1)
        if t0_err.size == 1:
            t0_err = np.full(n_obj, t0_err[0])
        if t0_err.size != n_obj:
            raise ValueError(
                f"t0_err shape {t0_err.shape} does not match n_obj={n_obj}"
            )

        return _recover_true_t_rise_arrays(
            Theta,
            Sigma,
            x_k,
            t_rise_eff,
            t0_err,
            rng_seed=rng_seed,
        )

    def generate_posterior_predictive(self, n_total=1000, rng_seed=None):
        """
        Sample from the population-level hyperprior distribution.

        Randomly selects `n_total` posterior draws of the hyperparameters
        (means, covariances), and for each draws one (t_rise, alpha_0) pair
        from the inferred population distribution.

        Only valid for hierarchical models.

        Parameters
        ----------
        n_total : int, optional
            Number of samples to draw from the population distribution.
            Default: 1000.
        rng_seed : int, optional
            Seed for numpy random number generator for reproducibility.

        Returns
        -------
        xr.Dataset
            Dataset with dimensions (sample, [filt]) containing:
            - t_rise : (sample,) — rise time, clipped at EPS
            - alpha_0 : (sample, filt) — power-law index per filter,
              clipped at 1+EPS.

        Raises
        ------
        ValueError
            If no posterior samples exist, or if the model is unpooled/pooled.

        Notes
        -----
        - For hierarchical (independent): draws from MVN with diagonal covariance
        - For hierarchical_mvn: draws from full MVN using the posterior covariance
        - The returned ``t_rise`` draws are intrinsic population rise times.
          For predictions of observed light curves relative to the SALT2 peak
          time, use ``t_rise_eff`` from ``post_sample``; physical parameter
          summaries should use the recovered intrinsic values from
          :meth:`recover_true_t_rise`.
        """
        if self.post_sample is None:
            raise ValueError("No posterior samples found. Run sampling() first.")

        if self.model_structure in ("pooled", "unpooled"):
            raise ValueError(
                "Posterior predictives are only available for hierarchical models. "
                f"Current model: {self.model_structure}"
            )

        # Determine correlation structure
        if self.model_structure == "hierarchical_mvn":
            correlation_structure = "mvn"
        else:
            correlation_structure = "independent"

        n_chain = self.post_sample.sizes["chain"]
        n_draw = self.post_sample.sizes["draw"]

        # Determine number of filters from post_sample or fallback to idx_filt
        n_filt = self.post_sample.sizes.get("filt", 0) or len(np.unique(self.idx_filt))

        # Extract population mean and std for t_rise
        if "mean_t_rise" in self.post_sample:
            mean_t_rise = self.post_sample["mean_t_rise"].values
        else:
            mean_t_rise = self.post_sample["t_rise"].mean(dim="obj").values

        if "sigma_t_rise" in self.post_sample:
            sigma_t_rise = self.post_sample["sigma_t_rise"].values
        else:
            sigma_t_rise = self.post_sample["t_rise"].std(dim="obj", ddof=1).values

        # Extract population mean and std for alpha_0
        if "mean_alpha_0" in self.post_sample:
            mean_alpha_0 = self.post_sample["mean_alpha_0"].values
        else:
            mean_alpha_0 = self.post_sample["alpha_0"].mean(dim="obj").values

        if "sigma_alpha_0" in self.post_sample:
            sigma_alpha_0 = self.post_sample["sigma_alpha_0"].values
        else:
            sigma_alpha_0 = self.post_sample["alpha_0"].std(dim="obj", ddof=1).values

        rng = np.random.default_rng(rng_seed)
        d = 1 + n_filt
        sub_idx = list(range(n_filt)) + [-1]

        # Build the latent correlation matrix for [alpha_0..., t_rise].
        if correlation_structure == "independent":
            corr = np.broadcast_to(
                np.eye(d), (n_chain, n_draw, d, d)
            ).copy()
        elif "Corr" in self.post_sample:
            raw = self.post_sample["Corr"].values
            corr = raw[:, :, sub_idx][:, :, :, sub_idx]
        elif "Sigma" in self.post_sample:
            raw = self.post_sample["Sigma"].values
            cov_sub = raw[:, :, sub_idx][:, :, :, sub_idx]
            scales = np.concatenate(
                [sigma_alpha_0, sigma_t_rise[..., None]], axis=-1
            )
            corr = cov_sub / (
                scales[..., :, None] * scales[..., None, :]
            )
        else:
            corr = np.broadcast_to(
                np.eye(d), (n_chain, n_draw, d, d)
            ).copy()
            for j in range(n_filt):
                key = f"corr_t_rise_alpha_flt{j + 1}"
                if key in self.post_sample:
                    v = self.post_sample[key].values
                    corr[:, :, -1, j] = v
                    corr[:, :, j, -1] = v
            for i in range(n_filt):
                for j in range(i + 1, n_filt):
                    key = f"corr_alpha_flt{i + 1}_flt{j + 1}"
                    if key in self.post_sample:
                        v = self.post_sample[key].values
                        corr[:, :, i, j] = v
                        corr[:, :, j, i] = v

        # Flatten chain × draw → (n_post, d) and (n_post, d, d)
        n_post = n_chain * n_draw
        mean_alpha_flat = mean_alpha_0.reshape(n_post, n_filt)
        sigma_alpha_flat = sigma_alpha_0.reshape(n_post, n_filt)
        mean_t_flat = mean_t_rise.reshape(n_post)
        sigma_t_flat = sigma_t_rise.reshape(n_post)
        corr_flat = corr.reshape(n_post, d, d)

        # Randomly select n_total draws
        idx = rng.choice(n_post, size=n_total, replace=n_total > n_post)
        corr_sel = corr_flat[idx]
        corr_sel = corr_sel + 1e-8 * np.eye(d)
        L = np.linalg.cholesky(corr_sel)
        z = rng.normal(size=(n_total, d))
        u = np.einsum("ni,nij->nj", z, L.transpose(0, 2, 1))

        alpha_0_pp = np.asarray(
            truncated_normal_icdf_from_unit_normal(
                u[:, :n_filt],
                loc=mean_alpha_flat[idx],
                scale=sigma_alpha_flat[idx],
                low=1.0 + EPS,
            )
        )
        t_rise_pp = np.clip(
            mean_t_flat[idx] + sigma_t_flat[idx] * u[:, -1],
            EPS,
            None,
        )

        # Package as xarray Dataset
        coords = {"sample": np.arange(n_total)}
        data_vars = {
            "t_rise": (("sample",), t_rise_pp),
        }
        if alpha_0_pp is not None:
            filt_coords = (
                self.post_sample.coords["filt"].values
                if "filt" in self.post_sample.coords
                else np.arange(n_filt)
            )
            data_vars["alpha_0"] = (("sample", "filt"), alpha_0_pp)
            coords["filt"] = filt_coords

        return xr.Dataset(data_vars=data_vars, coords=coords)

    def save_post_sample(self, file_path: str):
        """
        Save the posterior sample to a netCDF file with metadata attributes.

        Parameters
        ----------
        file_path : str
            Path for the output ``.nc`` file.
        """
        ds = xr.Dataset(self.post_sample)
        ds.attrs["pop_prior"] = self.pop_prior if self.pop_prior else ""
        if "obj" in ds.dims and len(getattr(self, "ztfid_lib", [])) == ds.sizes["obj"]:
            ds = ds.assign_coords(
                obj_id=("obj", np.asarray(self.ztfid_lib, dtype=str))
            )
        ds.to_netcdf(file_path)
        print(f"Saved posterior samples to: {file_path}")

    def _population_prior_prefix(self):
        """Return the dataset/model prefix used by packaged prior profiles."""
        config = getattr(self, "config", None)
        early_threshold = getattr(self, "early_threshold", None)
        if config is None or early_threshold is None:
            return ""

        source = str(getattr(config, "source", "")).lower()
        if not source:
            return ""
        source_tag = {
            "dr2": "dr2",
            "edr": "edr",
            "early_late": "early-late",
        }.get(source, source.replace("_", "-"))
        sn_type = str(getattr(config, "sn_type", "normal")).lower()
        sn_type = sn_type.replace("_", "-")

        parts = ["ztf", source_tag]
        if source == "dr2":
            parts.append(sn_type)
        elif sn_type != "normal":
            parts.append(sn_type)
        frac = int(round(float(early_threshold) * 100))
        parts.append(f"frac{frac}")
        return "-".join(parts) + "-"

    def _population_prior_filter_order(self):
        """Return filter labels for metadata in exported prior profiles."""
        ps = self.post_sample
        mapping = {0: "ztfg", 1: "ztfr", 2: "ztfi"}
        if ps is not None and "filt" in ps.coords:
            values = ps.coords["filt"].values
            if values.dtype.kind in ("U", "S", "O"):
                return [str(v) for v in values]
            return [
                mapping.get(int(v), f"filt_{int(v)}")
                for v in values
            ]
        n_filt = ps.sizes.get("filt", 2) if ps is not None else 2
        return [mapping.get(i, f"filt_{i}") for i in range(n_filt)]

    def export_population_prior(
        self,
        file_path: str,
        include_corr: bool = True,
        base_dir: str = None,
        description: str | None = None,
    ):
        """
        Export the population-level posterior as a YAML config file,
        suitable for use as a population-informed prior via
        ``--prior-config`` or as a packaged ``--prior`` resource.

        Extracts chain-median values for the mean and sigma of each
        population parameter.  If a full ``Corr`` matrix is present
        in the posterior, it is exported as well.

        Parameters
        ----------
        file_path : str
            Filename for the output YAML file (e.g. ``"mvn.yaml"``).  The
            filename is the profile suffix only; a dataset prefix such as
            ``"ztf-dr2-normal-frac40-"`` is prepended automatically when the
            library metadata are available.
        include_corr : bool
            Whether to include the correlation matrix (default ``True``).
        base_dir : str, optional
            Directory in which to write the YAML file.  If ``None``,
            *file_path* is used as-is apart from the automatic prefix.
        description : str, optional
            Human-readable description stored in the profile.
        """
        from pathlib import Path

        import yaml

        if self.post_sample is None:
            raise ValueError("No posterior samples available to export.")

        ps = self.post_sample
        n_filt = ps.sizes.get("filt", 2)

        pop = {}

        # t_rise
        if "mean_t_rise" in ps and "sigma_t_rise" in ps:
            pop["t_rise"] = {
                "mean": float(ps["mean_t_rise"].median()),
                "sigma": float(ps["sigma_t_rise"].median()),
            }

        # alpha_0 (per filter)
        if "mean_alpha_0" in ps and "sigma_alpha_0" in ps:
            pop["alpha_0"] = {
                "mean": ps["mean_alpha_0"]
                .median(dim=("draw", "chain"))
                .values.tolist(),
                "sigma": ps["sigma_alpha_0"]
                .median(dim=("draw", "chain"))
                .values.tolist(),
            }

        # log_Aprime (per filter)
        if "mean_log_Aprime" in ps and "sigma_log_Aprime" in ps:
            pop["log_Aprime"] = {
                "mean": ps["mean_log_Aprime"]
                .median(dim=("draw", "chain"))
                .values.tolist(),
                "sigma": ps["sigma_log_Aprime"]
                .median(dim=("draw", "chain"))
                .values.tolist(),
            }

        # Correlation matrix
        if include_corr and "Corr" in ps:
            corr_med = ps["Corr"].median(dim=("draw", "chain")).values
            pop["corr"] = corr_med.tolist()

        source_path = Path(file_path)
        filename = source_path.name
        prefix = self._population_prior_prefix()
        if prefix and not filename.startswith(prefix):
            filename = f"{prefix}{filename}"

        if base_dir is not None:
            output_path = Path(base_dir) / filename
        else:
            output_path = source_path.with_name(filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        config = {
            "schema_version": 1,
            "name": output_path.stem,
            "description": description or "Exported population prior profile.",
            "rise_model": getattr(self, "rise_model", "power_law"),
            "filter_order": self._population_prior_filter_order(),
            "population_priors": pop,
        }

        with open(output_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        print(f"Population prior config saved to {output_path}")
        return output_path

    def drop_bad_chains(
        self,
        n_thresh: int = 1,
        sigma_thresh: float = 3.0,
        iterative: bool = True,
        max_iters: int = 5,
        var_thresh: float = 1e-8,
        stuck_percentile: float = 0.5,
    ):
        """
        Identify and drop bad chains iteratively using:
        (i) Z-score thresholding of parameter means; and
        (ii) detection of chains with extremely low within-chain variance (stuck chains); and
        (iii) a Gaussian z-test over per-chain dispersion across chains to reject variance outliers.

        Parameters
        ----------
        n_thresh : int, optional
            Minimum number of parameters that must flag a chain as bad for it to be dropped (default: 1).
        sigma_thresh : float, optional
            Z-score threshold for flagging bad chains (default: 3.0).
        iterative : bool, optional
            If True, repeat detection and removal until no new bad chains are found or max_iters is reached (default: True).
        max_iters : int, optional
            Maximum number of iterations when iterative=True (default: 5).
        var_thresh : float, optional
            Absolute variance threshold below which a chain is considered stuck (default: 1e-8).
        stuck_percentile : float, optional
            Additionally mark chains stuck if their median std across parameters is below this percentile (0-100) of all chains (default: 0.5).
        """
        import numpy as np
        from astropy.stats import mad_std

        # Candidate parameters to evaluate
        params = [
            k
            for k in self.post_sample.data_vars.keys()
            if "mean" in k or "sigma" in k or "corr" in k
        ]

        def find_bad_chains(ds):
            bad_chains_accum = []

            # (A) Mean-shift detection via robust Z-scores
            for param in params:
                dims_to_reduce = [d for d in ds[param].dims if d != "chain"]
                means = ds[param].median(dim=dims_to_reduce).values  # per-chain means
                robust_scale = mad_std(means)
                # Guard against zero scale
                if robust_scale == 0 or not np.isfinite(robust_scale):
                    # If no dispersion, treat large deviations from global mean cautiously
                    z_scores = np.zeros_like(means)
                else:
                    z_scores = (means - np.mean(means)) / robust_scale

                bad_chains = np.where(np.abs(z_scores) > sigma_thresh)[0]
                if len(bad_chains) > 0:
                    print(f"⚠️  WARNING: found {len(bad_chains)} bad chains for {param}")
                    print(f"    Suspected bad chain indices: {bad_chains}")

                bad_chains_accum = np.append(bad_chains_accum, bad_chains)

            # (B) Stuck-chain detection via extremely low within-chain variance
            # Compute per-chain std across draws for each param, then aggregate by median across params
            per_param_std = []
            for param in params:
                # std over draws per chain -> (chain,)
                dims_to_reduce = [d for d in ds[param].dims if d != "chain"]
                stds = (
                    ds[param].std(dim=dims_to_reduce).values
                )  # per-chain std across all non-chain axes
                per_param_std.append(stds)
            if len(per_param_std) > 0:
                per_param_std = np.vstack(per_param_std)  # (n_params, n_chains)
                median_chain_std = np.median(per_param_std, axis=0)  # (n_chains,)

                # Absolute threshold
                stuck_abs = np.where(median_chain_std < np.sqrt(var_thresh))[0]

                # Percentile-based threshold (guard against degenerate distribution)
                finite_stds = median_chain_std[np.isfinite(median_chain_std)]
                if finite_stds.size > 0:
                    perc_val = np.percentile(finite_stds, stuck_percentile)
                    stuck_pct = np.where(median_chain_std <= perc_val)[0]
                else:
                    stuck_pct = np.array([], dtype=int)

                stuck_chains = np.unique(np.concatenate([stuck_abs, stuck_pct]))
                if len(stuck_chains) > 0:
                    print(
                        f"⚠️  WARNING: found {len(stuck_chains)} stuck chains (low variance)"
                    )
                    print(f"    Suspected stuck chain indices: {stuck_chains}")

                bad_chains_accum = np.append(bad_chains_accum, stuck_chains)

            # (C) Gaussian z-test on per-chain dispersion across chains
            if len(per_param_std) > 0:
                # Use median std per chain across parameters as a dispersion metric
                dispersion = median_chain_std
                disp_scale = np.std(dispersion)
                if disp_scale == 0 or not np.isfinite(disp_scale):
                    z_var = np.zeros_like(dispersion)
                else:
                    z_var = (dispersion - np.mean(dispersion)) / disp_scale
                var_outliers = np.where(np.abs(z_var) > sigma_thresh)[0]
                if len(var_outliers) > 0:
                    print(
                        f"⚠️  WARNING: found {len(var_outliers)} variance outlier chains (z-test)"
                    )
                    print(
                        f"    Suspected variance outlier chain indices: {var_outliers}"
                    )
                bad_chains_accum = np.append(bad_chains_accum, var_outliers)

            # Consolidate by requiring a chain to be flagged more than n_thresh times
            if len(bad_chains_accum) == 0:
                return np.array([], dtype=int)

            counts = np.bincount(bad_chains_accum.astype(int))
            flagged = np.where(counts > n_thresh)[0]
            return flagged.astype(int)

        it = 0
        total_removed = []
        while True:
            it += 1
            ds = self.post_sample
            flagged = find_bad_chains(ds)

            # Stop if nothing to remove
            if flagged.size == 0:
                if it == 1:
                    print("    No bad or stuck chains detected.")
                else:
                    print("    No additional bad or stuck chains detected.")
                break

            # Drop flagged chains
            before = list(ds.chain.values)
            to_keep = [c for c in before if c not in flagged]
            self.post_sample = ds.sel(chain=to_keep)
            total_removed.extend(flagged.tolist())
            print(
                f"    Iteration {it}: deleted {len(flagged)} bad/stuck chains -> remaining {len(to_keep)} chains"
            )

            # Stop if not iterative or reached max iterations
            if not iterative or it >= max_iters:
                break

        if len(total_removed) > 0:
            unique_removed = np.unique(np.array(total_removed, dtype=int))
            print(f"    Total deleted {len(unique_removed)} chains: {unique_removed}")

    def drop_chains(self, chain_ids):
        """
        Drop specified chains from the dataset.
        """
        self.post_sample = self.post_sample.drop_sel(chain=chain_ids)

    def aggregate_samples(self):
        """
        Aggregate the posterior samples from individual light curves into a single
        xarray.Dataset, creating a data structure comparable to the hierarchical model output.
        This method is intended for use with unpooled models where each light curve
        is sampled independently.
        """
        # Identify nuisance parameters which are handled differently from physics parameters.
        # Nuisance parameters are stacked along 'fcqfid', while physics parameters are stacked along 'obj'.
        nuisance_vars = ["C", "beta"]
        # Variables to exclude from aggregation
        exclude_vars = ["flux"]

        def _aggregate_samples(sample_attr: str):
            """Helper function to aggregate either 'post_sample' or 'prior_sample'."""
            # Filter for light curves that have the specified sample attribute
            valid_lcs = [
                lc
                for lc in self.lc_library
                if hasattr(lc, sample_attr) and getattr(lc, sample_attr) is not None
            ]

            if not valid_lcs:
                print(f"No {sample_attr} found to aggregate.")
                return None

            # Get variable names from first valid light curve
            all_vars = list(getattr(valid_lcs[0], sample_attr).data_vars)
            # Filter out nuisance and excluded variables
            physics_vars = [
                v for v in all_vars if v not in nuisance_vars and v not in exclude_vars
            ]

            physics_datasets = []
            nuisance_datasets = []

            # Process each light curve's sample
            for i, lc in enumerate(valid_lcs):
                sample = getattr(lc, sample_attr)

                # Extract physics parameters
                ds_phys = sample[physics_vars]

                # If obj dimension exists with size > 1, select only the first element (unpooled should have size 1)
                if "obj" in ds_phys.dims and ds_phys.sizes["obj"] > 1:
                    # This shouldn't happen for unpooled, but handle it just in case
                    ds_phys = ds_phys.isel(obj=0)

                # If obj dimension exists with size 1, squeeze it out
                if "obj" in ds_phys.dims and ds_phys.sizes["obj"] == 1:
                    ds_phys = ds_phys.squeeze("obj", drop=True)

                # Now expand with a fresh obj dimension
                ds_phys = ds_phys.expand_dims(dim={"obj": 1}).assign_coords(obj=[i])

                physics_datasets.append(ds_phys)

                # Extract nuisance parameters if they exist
                lc_nuisance_vars = [
                    v for v in nuisance_vars if v in sample and v not in exclude_vars
                ]
                if lc_nuisance_vars:
                    nuisance_datasets.append(sample[lc_nuisance_vars])

            # Concatenate all physics datasets along the 'obj' dimension
            aggregated_physics = xr.concat(
                physics_datasets,
                dim="obj",
                coords="all",
                compat="override",
                join="outer",
            )

            # Transpose each variable to put 'obj' in the correct position
            transposed_vars = {}
            for var in aggregated_physics.data_vars:
                dims = list(aggregated_physics[var].dims)
                if "obj" in dims:
                    # Remove 'obj' from current position
                    dims.remove("obj")

                    # If variable has 'filt' dimension, obj should be second-to-last
                    # Otherwise, obj should be last
                    if "filt" in dims:
                        # Insert 'obj' before 'filt' (second-to-last)
                        filt_idx = dims.index("filt")
                        dims.insert(filt_idx, "obj")
                    else:
                        # Append 'obj' as last dimension
                        dims.append("obj")

                    transposed_vars[var] = aggregated_physics[var].transpose(*dims)
                else:
                    transposed_vars[var] = aggregated_physics[var]

            aggregated_physics = xr.Dataset(transposed_vars)

            # If nuisance parameters were found, concatenate them and merge with physics parameters
            if nuisance_datasets:
                aggregated_nuisance = xr.concat(
                    nuisance_datasets,
                    dim="fcqfid",
                    coords="all",
                    compat="override",
                    join="outer",
                )
                result = xr.merge([aggregated_physics, aggregated_nuisance])
            else:
                result = aggregated_physics

            print(
                f"{sample_attr} aggregation complete. Final Dimensions: {result.sizes}"
            )
            return result

        # Aggregate posteriors
        aggregated_post = _aggregate_samples("post_sample")
        if aggregated_post is not None:
            self.post_sample = self.decode_sample(aggregated_post)

    def bootstrap_weighted_mean(
        self, n_bootstrap: int = 2000, rng_seed: int = None, debug: bool = False
    ):
        """
        Estimate the population weighted mean via inverse-variance-weighted bootstrapping.

        For each key parameter (t\\_rise, alpha\\_0, log\\_Aprime), the 68% ETI
        (P84 -- P16) is computed from each object's per-object posterior.  The
        inverse-square of this width defines the per-object weight for that
        parameter.  A bootstrap then resamples objects with probability
        proportional to these weights and computes the simple mean of their
        posterior draws, repeated ``n_bootstrap`` times.

        The resulting bootstrap distributions are stored in ``self.post_sample``
        as new variables prefixed with ``weighted_``.  When ``debug=True`` the
        per-object ETI widths and normalized weights are also stored.

        Parameters
        ----------
        n_bootstrap : int
            Number of bootstrap iterations (default 2000).
        rng_seed : int or None
            Seed for the RNG (default None).
        debug : bool
            If True, store per-object ETI widths and weights as diagnostic
            variables in ``self.post_sample``.
        """
        import numpy as np

        if self.model_structure != "unpooled":
            raise ValueError(
                "bootstrap_weighted_mean is only available for unpooled models. "
                f"Current model: {self.model_structure}"
            )

        if self.post_sample is None:
            raise ValueError("No post_sample found. Run aggregate_samples() first.")

        rng = np.random.default_rng(rng_seed)

        if "obj" not in self.post_sample.dims or self.post_sample.sizes["obj"] == 0:
            raise ValueError(
                "post_sample has no obj dimension. Run aggregate_samples() first."
            )
        n_obj = self.post_sample.sizes["obj"]

        # Key parameters (log_Aprime may be absent for curved/broken models)
        key_params = [
            p for p in ["t_rise", "alpha_0", "log_Aprime"] if p in self.post_sample
        ]
        n_filt = self.post_sample.sizes.get("filt", 0)

        # ── Helper: bootstrap one parameter array ──
        def _bs_one(arr):
            """Bootstrap one parameter.
            arr : (n_obj, n_total) or (n_obj, n_total, n_filt)
            Returns (eti, weight, bstr) with shapes:
              eti/weight : (n_obj,) or (n_obj, n_filt)
              bstr       : (n_bootstrap,) or (n_bootstrap, n_filt)
            """
            is_scalar = arr.ndim == 2
            n_obj_local, n_total = arr.shape[:2]
            lo = np.percentile(arr, 16, axis=1)
            hi = np.percentile(arr, 84, axis=1)
            eti = hi - lo
            w = 1.0 / eti**2
            w[~np.isfinite(w)] = 0.0
            s = w.sum(axis=0, keepdims=True)
            s[s == 0] = 1.0
            weight = w / s
            if is_scalar:
                out = np.empty(n_bootstrap)
                for b in range(n_bootstrap):
                    sel = rng.choice(n_obj_local, size=n_obj_local, p=weight)
                    di = rng.integers(0, n_total, size=n_obj_local)
                    out[b] = np.mean(arr[sel, di])
            else:
                n_flt = arr.shape[2]
                out = np.empty((n_bootstrap, n_flt))
                for f in range(n_flt):
                    if weight[:, f].sum() == 0:
                        out[:, f] = np.nan
                        continue
                    wf = weight[:, f]
                    for b in range(n_bootstrap):
                        sel = rng.choice(n_obj_local, size=n_obj_local, p=wf)
                        di = rng.integers(0, n_total, size=n_obj_local)
                        out[b, f] = np.mean(arr[sel, di, f])
            return eti, weight, out

        # ── Pre-collect key-parameter draws & bootstrap ──
        eti = {}
        weight = {}
        bstr = {}
        for p in key_params:
            vals = []
            for k in range(n_obj):
                arr = self.post_sample[p].isel(obj=k).values
                if p == "t_rise":
                    vals.append(arr.ravel())
                else:
                    vals.append(arr.reshape(-1, n_filt))
            eti[p], weight[p], bstr[p] = _bs_one(np.array(vals))

        # ── t_from_thresh ──
        has_tfth = "t_from_thresh" in self.post_sample
        if has_tfth:
            vals = [
                self.post_sample["t_from_thresh"].isel(obj=k).values.reshape(-1, n_filt)
                for k in range(n_obj)
            ]
            eti_tfth, weight_tfth, bstr_tfth = _bs_one(np.array(vals))

        # ── alpha_j - alpha_k for colors (j < k) ──
        has_alpha_pairs = n_filt >= 2 and "alpha_0" in self.post_sample
        if has_alpha_pairs:
            alpha_pairs = [(j, k) for j in range(n_filt) for k in range(j + 1, n_filt)]
            eti_ajk_list = []
            weight_ajk_list = []
            bstr_ajk_list = []
            for j, k in alpha_pairs:
                vals = [
                    (
                        self.post_sample["alpha_0"]
                        .isel(obj=idx)
                        .values.reshape(-1, n_filt)[:, j]
                        - self.post_sample["alpha_0"]
                        .isel(obj=idx)
                        .values.reshape(-1, n_filt)[:, k]
                    )
                    for idx in range(n_obj)
                ]
                eti_ajk, w_ajk, bstr_ajk = _bs_one(np.array(vals))
                eti_ajk_list.append(eti_ajk)
                weight_ajk_list.append(w_ajk)
                bstr_ajk_list.append(bstr_ajk)

        # ── Store in self.post_sample ──
        self.post_sample = self.post_sample.assign_coords(
            bootstrap=np.arange(n_bootstrap)
        )

        for p in key_params:
            if p == "t_rise":
                self.post_sample[f"weighted_{p}"] = (("bootstrap",), bstr[p])
            else:
                self.post_sample[f"weighted_{p}"] = (("bootstrap", "filt"), bstr[p])

        if has_tfth:
            self.post_sample["weighted_t_from_thresh"] = (
                ("bootstrap", "filt"),
                bstr_tfth,
            )

        if has_alpha_pairs:
            for (j, k), b in zip(alpha_pairs, bstr_ajk_list):
                self.post_sample[f"weighted_alpha_{j + 1}_{k + 1}"] = (
                    ("bootstrap",),
                    b,
                )

        if debug:
            for p in key_params:
                if p == "t_rise":
                    self.post_sample[f"eti_{p}"] = (("obj",), eti[p])
                    self.post_sample[f"weight_{p}"] = (("obj",), weight[p])
                else:
                    self.post_sample[f"eti_{p}"] = (("obj", "filt"), eti[p])
                    self.post_sample[f"weight_{p}"] = (("obj", "filt"), weight[p])
            if has_tfth:
                self.post_sample["eti_t_from_thresh"] = (("obj", "filt"), eti_tfth)
                self.post_sample["weight_t_from_thresh"] = (
                    ("obj", "filt"),
                    weight_tfth,
                )
            if has_alpha_pairs:
                for (j, k), e, w in zip(alpha_pairs, eti_ajk_list, weight_ajk_list):
                    self.post_sample[f"eti_alpha_{j + 1}_{k + 1}"] = (("obj",), e)
                    self.post_sample[f"weight_alpha_{j + 1}_{k + 1}"] = (("obj",), w)

        if debug:
            print(f"Bootstrap weighted mean complete ({n_bootstrap} iterations).")
            print(f"  Parameters: {key_params}")
            print("  Diagnostics (ETI widths, weights) stored.")

    def plot_corner(
        self,
        save: bool = False,
        filename: str = None,
        var_names: list = ["mean_alpha_0", "sigma_alpha_0"],
        **kwargs,
    ):
        corner.corner(
            self.post_sample[var_names],
            show_titles=True,
            title_kwargs={"fontsize": 12},
            quantiles=[0.16, 0.5, 0.84],
            title_quantiles=[0.16, 0.5, 0.84],
            **kwargs,
        )

        if save:
            if filename is None:
                filename = self.ID
            plt.savefig(filename + "_corner.pdf", bbox_inches="tight")

    def plot_trace(self):
        """
        Arviz plot_trace wrapper.
        """

        az.plot_trace(
            self.post_sample,
            sorted(
                [var for var in self.post_sample if "mean" in var or "sigma" in var]
            ),
        )

    def show_summary(self, **kwargs):
        """
        Arviz summary wrapper.
        """

        stat_focus = kwargs.pop("stat_focus", "median")
        hdi_prob = kwargs.pop("hdi_prob", 0.95)

        return az.summary(
            self.post_sample,
            sorted(
                [
                    var
                    for var in self.post_sample
                    if (
                        ("mean" in var or "sigma" in var or "corr" in var)
                        and "chain" in self.post_sample[var].dims
                        and "draw" in self.post_sample[var].dims
                        and "Aprime" not in var
                    )
                ]
            ),
            stat_focus=stat_focus,
            hdi_prob=hdi_prob,
            **kwargs,
        )

    def compare_true_vs_fitted_params(self, band: str = "r"):
        """
        Compare true vs fitted parameters for a specific band.

        Parameters
        ----------
        lib : SNLightCurveLib
            Light curve library with posterior samples and true parameters.
        band : str
            Band to plot for alpha_0. Must be "g" or "r".
        """
        import statsmodels.api as sm

        assert band in ["g", "r"], "band must be 'g' or 'r'"
        assert hasattr(self, "params_true"), "true parameters not found"

        fig, axs = plt.subplots(
            2,
            2,
            figsize=(12, 6),
            constrained_layout=True,
            gridspec_kw={"height_ratios": [1, 0.35]},
        )
        ax = [axs[0, 0], axs[0, 1]]
        ax_res = [axs[1, 0], axs[1, 1]]

        for k, varname in enumerate(["alpha_0", "t_rise"]):
            # Extract true parameters
            if varname == "alpha_0":
                true_vals = np.asarray(self.params_true["alpha_0"])
            else:
                true_vals = np.asarray(self.params_true["t_rise"])

            # Posterior medians and uncertainties
            if varname == "alpha_0":
                band_idx = 0 if band == "g" else 1

                # Handle different model structures
                if self.model_structure == "pooled":
                    # Pooled:  alpha_0 is shared across all objects
                    # Shape: (n_chains, n_samples, n_filt)
                    post_alpha = self.post_sample[varname][:, :, band_idx]

                    # Replicate for all objects
                    fitted_vals = np.full(len(true_vals), np.median(post_alpha))
                    percentiles = np.percentile(post_alpha, (16, 84))
                    fitted_vals_down = np.full(
                        len(true_vals), np.abs(percentiles[0] - fitted_vals[0])
                    )
                    fitted_vals_up = np.full(
                        len(true_vals), percentiles[1] - fitted_vals[0]
                    )

                else:  # hierarchical (mvn, independent)
                    # Hierarchical:  alpha_0 per object, per filter
                    # Shape: (n_chains, n_samples, n_obj, n_filt)
                    # Select filters for this band
                    post_alpha = self.post_sample[varname][..., band_idx]

                    # Now post_alpha_avg has shape (n_chains, n_samples, n_obj)
                    fitted_vals = np.median(post_alpha, axis=(0, 1))
                    percentiles = np.percentile(post_alpha, (16, 84), axis=(0, 1))
                    fitted_vals_down = np.abs(percentiles[0] - fitted_vals)
                    fitted_vals_up = percentiles[1] - fitted_vals

            else:  # t_rise
                # Shape: (n_chains, n_samples, n_obj)
                fitted_vals = np.median(self.post_sample[varname], axis=(0, 1))
                percentiles = np.percentile(
                    self.post_sample[varname], (16, 84), axis=(0, 1)
                )
                fitted_vals_down = np.abs(percentiles[0] - fitted_vals)
                fitted_vals_up = percentiles[1] - fitted_vals

            fitted_vals_std = 0.5 * (fitted_vals_up + fitted_vals_down)

            # For plotting ranges
            min_val = np.round(np.min(true_vals), 1) - 0.1
            max_val = np.round(np.max(true_vals), 1) + 0.1

            # Scatter with error bars
            ax[k].errorbar(
                true_vals,
                fitted_vals,
                yerr=[fitted_vals_down, fitted_vals_up],
                alpha=0.5,
                color="#4F6D7A",
                fmt="o",
                linewidth=0.75,
            )

            # 1: 1 line
            ax[k].plot(
                [min_val, max_val],
                [min_val, max_val],
                color="k",
                linestyle="--",
                zorder=0,
            )

            # -------- Weighted linear regression (WLS) --------
            weights = 1.0 / fitted_vals_std**2

            X = sm.add_constant(true_vals)  # add intercept
            wls_model = sm.WLS(fitted_vals, X, weights=weights)
            results = wls_model.fit()

            slope = results.params[1]
            intercept = results.params[0]

            reg_x = np.linspace(min_val, max_val, 200)
            reg_y = intercept + slope * reg_x

            ax[k].plot(
                reg_x,
                reg_y,
                color="#4F6D7A",
                linestyle="--",
                zorder=1,
            )

            print(f"WLS fit for {varname} ({band}-band, {self.model_structure}):")
            print(f"  Slope: {slope:.3f}, Intercept: {intercept:.3f}")

            # -------- Residuals / pulls --------
            pulls = (fitted_vals - true_vals) / fitted_vals_std

            ax_res[k].scatter(
                true_vals,
                pulls,
                alpha=0.5,
                color="#4F6D7A",
            )
            ax_res[k].axhline(0, color="k", linestyle="--", zorder=0)
            ax_res[k].fill_between(
                [min_val, max_val], 1, -1, color="gray", alpha=0.2, zorder=-1
            )

            # Axis formatting
            ax[k].set_xticks([])
            ax_res[k].set_ylabel(r"$\mathrm{Pull}$")
            ax_res[k].set_ylim(-3.5, 3.5)
            ax[k].set_xlim(min_val, max_val)
            ax[k].set_ylim(
                min_val - 0.1 * (max_val - min_val),
                max_val + 0.1 * (max_val - min_val),
            )
            ax_res[k].set_xlim(min_val, max_val)

        # Global labels
        ax[0].set_ylabel(rf"$\widehat{{\alpha}}_{band}$")
        ax[1].set_ylabel(r"$\widehat{t}_\mathrm{fl}\ [\mathrm{days}]$")
        ax_res[0].set_xlabel(rf"$\alpha_{band}$")
        ax_res[1].set_xlabel(r"$t_\mathrm{fl}\ [\mathrm{days}]$")

        return fig, axs


def init_to_median_with_alpha0(site=None, alpha_0_init=2.0):
    """
    Custom initialization strategy that uses median for most parameters
    but sets alpha_0 (and related alpha parameters) to a specific value.

    Parameters
    ----------
    site : dict, optional
        Site dictionary from NumPyro
    alpha_0_init : float, optional
        Initial value for alpha_0 parameter (default: 2.0)

    Returns
    -------
    init_fn : callable or array
        Initialization function compatible with NumPyro NUTS
    """
    from functools import partial

    if site is None:
        return partial(init_to_median_with_alpha0, alpha_0_init=alpha_0_init)

    # Override alpha_0 related parameters
    if (
        site["type"] == "sample"
        and not site["is_observed"]
        and site["name"] in ["alpha_0", "mean_alpha_0"]
    ):
        # Get the shape from the site
        sample_shape = site["kwargs"].get("sample_shape", ())
        param_shape = site["fn"].shape()
        full_shape = sample_shape + param_shape

        # Return constant value with the correct shape
        return jnp.full(full_shape, alpha_0_init)

    # For all other parameters, use median initialization
    return init_to_median(site)
