"""Functions used to apply Fermi level corrections to data."""

import dask.array
import numexpr as ne
import numpy as np
import pint_xarray
import xarray as xr

from peaks.core.utils.interpolation import (
    _dask_interp_kwargs,
    _dask_safe,
    _fast_bilinear_interpolate_rectilinear,
)
from peaks.core.utils.misc import analysis_warning, dequantify


def _get_EF_at_theta_par0(da):
    """Gets the kinetic energy of the DataArray corresponding to the Fermi level at theta_par=0.
    The `EF_correction` attribute (or `EF` coordinate for an hv scan) must be set first, e.g. by
    :func:`_add_estimated_EF`.

    Parameters
    ----------
    da : xarray.DataArray
        Data to use.

    Returns
    -------
    float or np.ndarray
        Kinetic energy of the Fermi level at the given theta_par value(s).
    """
    # Get EF_correction, estimating if not present
    if "hv" not in da.dims:
        EF_fn = da.metadata.get_EF_correction()
        if isinstance(EF_fn, dict):
            return EF_fn["c0"]
        else:
            return EF_fn
    else:  # For photon energy scan, we need this from the coords
        return da.coords["EF"].data  # EF vs hv


def _get_E_shift_at_theta_par(da, theta_par, Ek=None):
    """Gets the energy shift that should be applied to a kinetic energy to correct for the curvature of the Fermi
    level as a function of theta_par. The `EF_correction` attribute should be set first.
    Uses numexpr to allow for fast evaluation even over large theta_par grids.

    Parameters
    ----------
    da : xarray.DataArray
        Underlying data
    theta_par : float or np.ndarray
        Theta_par value to extract the shift at.
    Ek : float or np.ndarray, optional
        Kinetic energy value(s) to apply the shift to. If not provided, the raw shift will be returned.

    Returns
    -------
    float or np.ndarray
        Energy shift of the Fermi level at the given theta_par value(s).
    """
    # Get EF_correction
    EF_fn = da.metadata.get_EF_correction()
    if isinstance(EF_fn, dict) and len(EF_fn) > 1:  # Theta-par-dep EF correction
        shift_str = ""
        for i in range(1, len(EF_fn)):
            shift_str += f"+ {str(EF_fn[f'c{i}'])} * theta_par ** {i}"
        if Ek is not None:
            shift_str += "+ Ek"
        return ne.evaluate(shift_str)
    else:
        if Ek is not None:
            return Ek
        else:
            return np.zeros_like(theta_par)


def _flatten_EF(da):
    """Removes curvature in the Fermi edge from a dispersion or other data.

    Parameters
    ----------
    da : xarray.DataArray
        Data to remove curvature from. Should have an EF_correction attribute set in the metadata.

    Returns
    -------
    xarray.DataArray
        Data with curvature removed.

    """
    # Get theta_par-dependent shift of EF
    EF_shift = _get_E_shift_at_theta_par(
        da,
        da.theta_par.data,
    )

    # Get new energy scale (ensure ordered low to high)
    EK_old = np.sort(da.eV.data)

    # Work out new energy scale
    dE = (EK_old[-1] - EK_old[0]) / (len(EK_old) - 1)
    EF_shift_min, EF_shift_max = np.min(EF_shift), np.max(EF_shift)
    if EF_shift_min < 0:
        EK_new = np.arange(EK_old[0], EK_old[-1] - EF_shift_min, dE)
    else:
        EK_new = np.arange(EK_old[0] - EF_shift_max, EK_old[-1], dE)

    # Calculate interpolation target
    Ek_values = EK_new[:, np.newaxis] + EF_shift[np.newaxis, :]
    theta_par_values = np.broadcast_to(da.theta_par.data[np.newaxis, :], Ek_values.shape)

    # Interpolate onto new energy scale
    interpolated_data = xr.apply_ufunc(
        _dask_safe(_fast_bilinear_interpolate_rectilinear),
        Ek_values,
        theta_par_values,
        da.eV.data,
        da.theta_par.data,
        dequantify(da),
        input_core_dims=[
            ["eV", "theta_par"],
            ["eV", "theta_par"],
            ["eV"],
            ["theta_par"],
            ["eV", "theta_par"],
        ],
        output_core_dims=[["eV", "theta_par"]],
        exclude_dims={"eV"},
        vectorize=True,
        dask="parallelized",
        **_dask_interp_kwargs(da, eV=EK_new.size),
        keep_attrs=True,
    )
    # Update co-ords for new EK values
    interpolated_data.coords.update({"eV": EK_new.flatten()})

    # Update metadata
    old_EF_correction_attrs = da.metadata.get_EF_correction()
    new_EF_correction_attrs = old_EF_correction_attrs["c0"]
    interpolated_data.metadata.calibration._set(
        "EF_correction", new_EF_correction_attrs, add_history=False
    )
    interpolated_data.history._add(
        f"Data interpolated to remove curavature of the Fermi edge from correction {old_EF_correction_attrs}. "
        f"New EF_correction set to {new_EF_correction_attrs}."
    )
    return interpolated_data.pint.quantify(eV=da.eV.units)


def _get_wf(da):
    """Gets the relevant work function to use for the data processing. The Fermi level and photon energy must be
    set first, e.g. by :func:`_add_estimated_EF` and :func:`_add_estimated_hv`.

    Parameters
    ----------
    da : xarray.DataArray
        Data to extract the work function from.

    Returns
    -------
    wf : float or np.ndarray
        Work function to use for the data processing. Will be an array if an hv scan passed
    """
    # Get EF values
    Ek_at_EF = _get_EF_at_theta_par0(da)

    # Get photon energy
    if "hv" in da.dims:
        hv = da.hv.data
    else:
        hv = da.metadata.photon.hv.to("eV").magnitude

    return hv - Ek_at_EF


def _get_BE_scale(da):
    r"""Gets the relevant binding energy scale from the kinetic energy scale, padding to account for any theta-par
    dependence of the Fermi level on the detector and any shift of EF within the detector for hv-dep data.

    Parameters
    ----------
    da : xarray.DataArray
        Data for extracting BE scale from

    Returns
    -------
    tuple
        (start, end, step) of the binding energy scale. Step is the same as the input data.
        Convention is used for negative values below Fermi level (i.e. :math:`\\omega=E-E_F` returned).
    """
    # Function implementation

    # Get current scales
    theta_par = da.theta_par.data
    # Work out theta_par-dep EF shift
    EF_shift = _get_E_shift_at_theta_par(da, theta_par)

    # Get current energy scale, taking a single hv if a hv scan
    if "hv" in da.dims:
        hv0 = da.hv.data[0]
        disp = da.disp_from_hv(hv0)
        EF_values = da.EF.sel(hv=hv0).data + EF_shift
    else:
        disp = da
        EF_values = _get_EF_at_theta_par0(da) + EF_shift
    eV = disp.eV.data
    eV_step = (eV[-1] - eV[0]) / (len(eV) - 1)

    # Work out new energy range, padding to avoid loosing real data at the edges due to theta_par dependence
    Emin, Emax = np.min(eV), np.max(eV)
    EF_min, EF_max = np.min(EF_values), np.max(EF_values)
    BE_min, BE_max = Emin - EF_max, Emax - EF_min

    # If hv scan, add extra padding to account for shift in EF on detector with hv
    if "hv" in da.dims:
        KE_shift_vs_hv = da.KE_delta.data - da.KE_delta.data[0]
        EF_shift_vs_hv = da.EF.data - da.EF.data[0]
        shift_on_detector = KE_shift_vs_hv - EF_shift_vs_hv
        if min(shift_on_detector) < 0:
            BE_max += np.abs(min(shift_on_detector))
        if max(shift_on_detector) > 0:
            BE_min -= max(shift_on_detector)

    return BE_min, BE_max + eV_step, eV_step


# Fermi level estimates of lazily loaded data, so that repeat calls (e.g. several k_convert of the same data) do not
# re-read the whole file. Keyed by the dask array name, which is unique to the data and how it was loaded.
_estimated_EF_cache = {}
_ESTIMATED_EF_CACHE_SIZE = 32


def _estimate_EF_cached(da):
    """`da.estimate_EF()`, remembered for dask-backed `da` (only in this cache, not in the metadata)."""
    data = getattr(da.data, "magnitude", da.data)
    if not isinstance(data, dask.array.Array):
        return da.estimate_EF()
    key = (
        data.name,
        str(da.metadata.analyser.scan.eV_type),
        *(
            np.asarray(da[dim].pint.magnitude).tobytes()
            for dim in ("eV", "hv")
            if dim in da.dims
        ),
    )
    if key not in _estimated_EF_cache:
        if len(_estimated_EF_cache) >= _ESTIMATED_EF_CACHE_SIZE:
            _estimated_EF_cache.pop(next(iter(_estimated_EF_cache)))  # drop the oldest
        _estimated_EF_cache[key] = da.estimate_EF()
    return (
        np.copy(_estimated_EF_cache[key])
        if "hv" in da.dims
        else _estimated_EF_cache[key]
    )


def _add_estimated_EF(da):
    """Adds estimated Fermi level to :class:`xarray.DataArray` attributes if existing EF correction is not present.

    Parameters
    ----------
    da : xarray.DataArray
        Data to add estimated Fermi level to.

    Returns
    -------
    xarray.DataArray
        The data (sharing the data array with `da`, which is not changed) with the estimated Fermi level added to
        its attributes or coordinates as appropriate, or `da` itself if a Fermi level is already set.

    """
    # Check no existing EF correction exists
    if da.metadata.calibration.EF_correction is not None:
        if "hv" in da.dims and "EF" not in da.coords:
            pass
        else:
            return da
    elif "hv" in da.dims and "EF" in da.coords:
        return da

    # Estimate EF and add to data attributes
    estimated_EF = _estimate_EF_cached(da)
    if estimated_EF is None:
        raise ValueError(
            "No Fermi level correction is set and the Fermi level could not be estimated from the data (no Fermi "
            "edge found). Set it first, e.g. da = da.metadata.assign_EF_correction(EF) with EF the kinetic energy of the "
            "Fermi level, or with the result of fit_gold."
        )
    da = da.copy(deep=False)
    if "hv" not in da.dims:
        # without the setter's own record: the one below says where the value came from
        da.metadata.calibration._set("EF_correction", estimated_EF, add_history=False)
        estimated_EF_str = f"{estimated_EF} eV"
    else:
        da.coords.update({"EF": ("hv", estimated_EF)})
        estimated_EF_str = (
            f"{estimated_EF[0]:.2f}-{estimated_EF[-1]:.2f} eV (hv dependent)"
        )

    # Update history and warning
    update_str = (
        f"EF_correction set from automatic estimation of Fermi level to: {estimated_EF_str}. "
        f"NB may not be accurate."
    )
    analysis_warning(update_str, "warning", "Analysis warning")
    da.history._add(update_str)
    return da


def _add_estimated_hv(da):
    """Adds estimated photon energy to :class:`xarray.DataArray` attributes if existing hv value is not set.

    Parameters
    ----------
    da : :class:`xarray.DataArray`
        Data to add estimated photon energy to.

    Returns
    -------
    xarray.DataArray
        The data (sharing the data array with `da`, which is not changed) with the estimated photon energy (and
        Fermi level if that was not set) added to its attributes, or `da` itself if a photon energy is already set.

    """
    # Check no existing hv value exists
    if "hv" in da.dims or da.metadata.photon.hv is not None:
        return da

    # Check if EF correction is present and estimate if not
    da = _add_estimated_EF(da).copy(deep=False)
    EF = da.metadata.get_EF_correction()
    if isinstance(EF, dict):
        EF = EF["c0"]

    if EF > 16.5 and EF < 17:  # Likely to be He-I
        hv_est = 21.2182
        hv_est_str = str(hv_est) + " eV (He I)."
    elif EF > 1 and EF < 2:  # Likely to be 6.05 eV laser
        hv_est = 6.05
        hv_est_str = str(hv_est) + " eV (6 eV laser)."
    elif EF > 6 and EF < 7:  # Likely to be 11 eV laser
        hv_est = 10.897
        hv_est_str = str(hv_est) + " eV (11 eV laser)."
    else:  # Estimate from EF_est
        hv_est = EF + 4.4  # Taking 4.4 eV as a reasonable work function
        hv_est_str = str(hv_est) + " eV."

    # add_history=False: the generic "manually set" record would be misleading for an estimate
    da.metadata.photon._set(
        "hv", hv_est * pint_xarray.unit_registry.eV, add_history=False
    )

    # Update history and warning
    update_str = (
        f"hv set from automatic estimation of photon energy to: {hv_est_str} "
        f"Check for accuracy."
    )
    analysis_warning(update_str, "warning", "Analysis warning")
    da.history._add(update_str)
    return da
