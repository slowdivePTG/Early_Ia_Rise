"""Lightweight access to saved ZTF posterior samples.

This module reads posterior samples that were produced by :class:`ZTFLib`
without rebuilding the light-curve library. Sampling should still use
``ZTFLib``; analysis notebooks can use :func:`load_posterior` to load only the
objects and variables they actually need.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import xarray as xr

from .model.lightcurve import SNLightCurveLib
from .ztf_lc import SampleConfig, posterior_file_path


# These are enough to reconstruct t_thresh/t_from_thresh.  More variables can
# be requested explicitly with ``variables=...``.
CORE_VARIABLES = ("t_rise", "alpha_0", "Aprime")
SUMMARY_VARIABLES = (
    "mean_t_rise",
    "sigma_t_rise",
    "mean_alpha_0",
    "sigma_alpha_0",
    "Corr",
)

# decode_sample derives these from the core variables.
DERIVED_VARIABLES = {"t_thresh", "t_from_thresh"}


def object_ids_sidecar_path(path: str | Path) -> Path:
    """Path of the small JSON file used to backfill IDs for legacy files."""

    return Path(str(path) + ".ids.json")


def _validate_object_selection(obj_ids, ztfid_lib, mask, n_obj):
    """Return the positional indices selected from a posterior dataset."""

    if ztfid_lib is not None and mask is not None:
        raise ValueError("Provide either ztfid_lib or mask, not both.")

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (n_obj,):
            raise ValueError(
                f"mask has shape {mask.shape}, expected ({n_obj},)."
            )
        indices = np.flatnonzero(mask)
        if obj_ids is None:
            return indices, None
        return indices, np.asarray(obj_ids)[indices]

    if ztfid_lib is None:
        return np.arange(n_obj), obj_ids

    requested = np.asarray(ztfid_lib, dtype=str).ravel()
    if obj_ids is None:
        if len(requested) == n_obj:
            # The caller supplied the complete ordered object list, which is
            # also the mapping.  This is useful for old files without obj_id.
            return np.arange(n_obj), requested
        raise ValueError(
            "This posterior file has no 'obj_id' coordinate, so a subset of "
            "ZTF IDs cannot be mapped to object indices. Pass the complete "
            "ordered list, a boolean mask, or backfill obj_id metadata first."
        )

    in_file = np.isin(obj_ids, requested)
    missing = sorted(set(requested) - set(np.asarray(obj_ids)[in_file]))
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Requested ZTF IDs not found in posterior: {preview}")
    return np.flatnonzero(in_file), np.asarray(obj_ids)[in_file]


def _drop_stale_aggregates(ds):
    """Drop aggregate fields belonging to the old (larger) object sample."""

    stale = [
        name
        for name in ds.data_vars
        if name.startswith(("mean_", "sigma_", "corr_"))
    ]
    if stale:
        ds = ds.drop_vars(stale)
    return ds


def _subset_post_sample(post_sample, indices):
    """Select object indices and rebuild object-level derived fields."""

    indices = np.asarray(indices, dtype=int)
    if indices.size == 0:
        raise ValueError("The object selection is empty.")
    if np.any((indices < 0) | (indices >= post_sample.sizes["obj"])):
        raise IndexError("Object index out of range.")

    sub = post_sample.isel(obj=indices, drop=True)
    sub = _drop_stale_aggregates(sub)
    sub = sub.assign_coords(obj=np.arange(sub.sizes["obj"]))

    if "fcqfid" in sub.dims:
        raise NotImplementedError(
            "Object subsetting of fcqfid-indexed posterior variables is not "
            "supported without a light-curve index. Select object-level "
            "analysis variables instead."
        )

    if all(name in sub for name in CORE_VARIABLES):
        sub = SNLightCurveLib.decode_sample(sub)
    return sub


class PosteriorLibrary(SNLightCurveLib):
    """Analysis-only view of a saved posterior sample.

    It deliberately has no light-curve collection.  Use :class:`ZTFLib` if you
    need to sample a model or access the raw light curves.
    """

    def __init__(
        self,
        post_sample: xr.Dataset,
        ztfid_lib: Iterable[str] | None = None,
        *,
        config: SampleConfig | None = None,
        early_threshold: float | None = None,
        rise_model: str = "power_law",
        sampling_model: str = "hierarchical_mvn",
        pop_prior_config: str | None = None,
        pop_prior: str | None = None,
        path: Path | None = None,
    ) -> None:
        super().__init__(sampling_model=sampling_model)
        self.post_sample = post_sample
        self.ztfid_lib = [] if ztfid_lib is None else list(ztfid_lib)
        self.config = config
        self.early_threshold = early_threshold
        self.rise_model = rise_model
        self.pop_prior_config = pop_prior_config
        self.pop_prior = pop_prior
        self.post_sample_path = None if path is None else Path(path)

        n_filt = int(post_sample.sizes.get("filt", 0))
        self.n_filt_global = n_filt
        self.idx_filt = np.arange(n_filt, dtype=int)

    def subset(self, mask=None, *, ztfid_lib=None) -> "PosteriorLibrary":
        """Return a cheaper view containing a subset of objects.

        Stale aggregate fields (``mean_*``, ``sigma_*``, derived ``corr_*``)
        from the parent sample are dropped and recomputed for the subset.
        """

        obj_ids = self.post_sample.coords.get("obj_id")
        if obj_ids is not None:
            obj_ids = np.asarray(obj_ids.values, dtype=str)
        elif len(self.ztfid_lib) == self.post_sample.sizes.get("obj", 0):
            obj_ids = np.asarray(self.ztfid_lib, dtype=str)

        indices, selected_ids = _validate_object_selection(
            obj_ids, ztfid_lib, mask, self.post_sample.sizes.get("obj", 0)
        )
        sub = _subset_post_sample(self.post_sample, indices)
        if selected_ids is not None:
            sub = sub.assign_coords(
                obj_id=("obj", np.asarray(selected_ids, dtype=str))
            )
        return PosteriorLibrary(
            sub,
            ztfid_lib=selected_ids,
            config=self.config,
            early_threshold=self.early_threshold,
            rise_model=self.rise_model,
            sampling_model=self.model_structure,
            pop_prior_config=self.pop_prior_config,
            pop_prior=self.pop_prior,
            path=self.post_sample_path,
        )

    def extract_sublibrary(self, mask) -> "PosteriorLibrary":
        """Compatibility alias for :meth:`subset`."""

        return self.subset(mask=mask)


def load_posterior(
    *,
    config: SampleConfig | None = None,
    early_threshold: float | None = None,
    rise_model: str = "power_law",
    sampling_model: str = "hierarchical_mvn",
    pop_prior_config: str | None = None,
    path: str | Path | None = None,
    ztfid_lib: Iterable[str] | None = None,
    mask=None,
    variables: Iterable[str] | None = None,
    decode: bool = True,
) -> PosteriorLibrary:
    """Load a saved ZTF posterior without constructing light curves.

    Parameters
    ----------
    config, early_threshold, rise_model, sampling_model, pop_prior_config
        Same selection arguments as :class:`ZTFLib`.  They determine the
        canonical posterior filename.
    path
        Explicit posterior file, bypassing the filename lookup.
    ztfid_lib, mask
        Optional object subset.  ``ztfid_lib`` requires the file to contain an
        ``obj_id`` coordinate (or to be the complete ordered list).
    variables
        Allow-list of posterior variables to read.  Defaults to
        ``t_rise``, ``alpha_0`` and ``Aprime``; the derived threshold times and
        basic population summaries are then added by ``decode_sample``.
    decode
        Run :meth:`SNLightCurveLib.decode_sample` after loading.  Set to
        ``False`` when reading only population summary fields.
    """

    if path is None:
        if config is None or early_threshold is None:
            raise ValueError(
                "pass either path or config and early_threshold"
            )
        path = posterior_file_path(
            config,
            early_threshold,
            rise_model=rise_model,
            sampling_model=sampling_model,
            pop_prior_config=pop_prior_config,
        )
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    requested = list(CORE_VARIABLES if variables is None else variables)
    load_names = [name for name in requested if name not in DERIVED_VARIABLES]

    with xr.open_dataset(path) as ds:
        n_obj = ds.sizes.get("obj", 0)
        obj_ids = None
        if "obj_id" in ds.coords or "obj_id" in ds.variables:
            obj_ids = np.asarray(ds["obj_id"].values, dtype=str)
        elif object_ids_sidecar_path(path).is_file():
            with open(object_ids_sidecar_path(path), "r") as f:
                obj_ids = np.asarray(json.load(f), dtype=str)
            if obj_ids.shape != (n_obj,):
                raise ValueError(
                    f"Object-ID sidecar for {path.name} has length "
                    f"{len(obj_ids)}, expected {n_obj}."
                )

        indices, selected_ids = _validate_object_selection(
            obj_ids, ztfid_lib, mask, n_obj
        )

        unknown = [name for name in load_names if name not in ds.variables]
        if unknown:
            raise KeyError(
                f"Variables not found in {path.name}: {', '.join(unknown)}"
            )
        sub = ds[load_names]
        if indices.size != n_obj:
            sub = sub.isel(obj=indices, drop=True)
        sub = sub.load()

    if indices.size != n_obj:
        sub = _drop_stale_aggregates(sub)
        sub = sub.assign_coords(obj=np.arange(sub.sizes["obj"]))
        if decode and not all(name in sub for name in CORE_VARIABLES):
            raise ValueError(
                "decode=True after subsetting requires t_rise, alpha_0 and "
                "Aprime in variables (or in the loaded data)."
            )

    if decode:
        if all(name in sub for name in CORE_VARIABLES):
            sub = SNLightCurveLib.decode_sample(sub)
        else:
            raise ValueError(
                "decode=True requires the CORE_VARIABLES: "
                f"{', '.join(CORE_VARIABLES)}."
            )

    if indices.size == n_obj:
        selected_ids = obj_ids
        if selected_ids is None and ztfid_lib is not None:
            # Legacy files without obj_id still have a meaningful ordered
            # object list when the caller supplies the complete list.
            selected_ids = np.asarray(list(ztfid_lib), dtype=str)
    elif selected_ids is None and ztfid_lib is not None:
        selected_ids = np.asarray(list(ztfid_lib), dtype=str)

    pop_prior = sub.attrs.get("pop_prior")
    return PosteriorLibrary(
        sub,
        ztfid_lib=selected_ids,
        config=config,
        early_threshold=early_threshold,
        rise_model=rise_model,
        sampling_model=sampling_model,
        pop_prior_config=pop_prior_config,
        pop_prior=pop_prior,
        path=path,
    )
