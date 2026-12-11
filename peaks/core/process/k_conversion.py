"""Functions used to apply k-space conversions to data."""

import copy

import numba_progress
import numexpr as ne
import numpy as np
import pint
import pint_xarray
import xarray as xr
from scipy.constants import angstrom, electron_volt, hbar, m_e
from tqdm.auto import tqdm

from peaks.core.fileIO.base_data_classes.base_data_class import BaseDataLoader
from peaks.core.process.fermi_level_correction import (
    _add_estimated_EF,
    _add_estimated_hv,
    _get_BE_scale,
    _get_E_shift_at_theta_par,
    _get_wf,
)
from peaks.core.utils.interpolation import (
    _dask_interp_kwargs,
    _dask_safe,
    _fast_bilinear_interpolate,
    _fast_bilinear_interpolate_rectilinear,
    _fast_trilinear_interpolate,
    _fast_trilinear_interpolate_rectilinear,
    _is_linearly_spaced,
    _result_dtype,
)
from peaks.core.utils.misc import analysis_warning, dequantify, read_only_result

ureg = pint_xarray.unit_registry

# Calculate kvac_const
KVAC_CONST = (2 * m_e / (hbar**2)) ** 0.5 * (electron_volt**0.5) * angstrom
PI = np.pi


# --------------------------------------------------------- #
# Mapping functions: angle -> k-space (in plane)            #
# following conventions and nomenclature of Ishida and Shin #
# Rev. Sci. Instrum. 89 (2018) 043903.                      #
# --------------------------------------------------------- #


def ensure_radians(func):
    """Decorator stripping units from any :class:`pint.Quantity` args after angular checking."""

    def wrapper(*args, **kwargs):
        processed_args = []
        for arg in args:
            if isinstance(arg, pint.Quantity):
                if arg.dimensionality != ureg.radian.dimensionality:
                    raise ValueError("All angles must be in radians.")
                else:
                    processed_args.append(arg.magnitude)
            else:
                processed_args.append(arg)

        processed_kwargs = {}
        for key, arg in kwargs.items():
            if isinstance(arg, pint.Quantity):
                if arg.dimensionality != ureg.radian.dimensionality:
                    raise ValueError("All angles must be in radians.")
                else:
                    processed_kwargs[key] = arg.magnitude
            else:
                processed_kwargs[key] = arg

        return func(*processed_args, **processed_kwargs)

    return wrapper


def _f_dispatcher(
    ana_type, Ek, alpha, beta, beta_0, chi, chi_0, delta, delta_0, xi, xi_0
):
    if ana_type == "I":
        return _fI(alpha, beta - beta_0, delta - delta_0, xi - xi_0, Ek)
    elif ana_type == "II":
        return _fII(alpha, beta - beta_0, delta - delta_0, xi - xi_0, Ek)
    elif ana_type == "Ip":
        return _fIp(alpha, beta, delta - delta_0, xi - xi_0, chi - chi_0, Ek)
    elif ana_type == "IIp":
        return _fIIp(alpha, beta, delta - delta_0, xi - xi_0, chi - chi_0, Ek)


def _f_inv_dispatcher(
    ana_type, Ek, kx, ky, beta_0, chi, chi_0, delta, delta_0, xi, xi_0
):
    if ana_type == "I":
        return _fI_inv(kx, ky, delta - delta_0, xi - xi_0, Ek, beta_0)
    elif ana_type == "II":
        return _fII_inv(kx, ky, delta - delta_0, xi - xi_0, Ek, beta_0)
    elif ana_type == "Ip":
        return _fIp_inv(kx, ky, delta - delta_0, xi - xi_0, chi - chi_0, Ek)
    elif ana_type == "IIp":
        return _fIIp_inv(kx, ky, delta - delta_0, xi - xi_0, chi - chi_0, Ek)


def _fI(alpha, beta_, delta_, xi_, Ek):  # Type I, no deflector
    """Convert angles to k-space for a type-I analyser with no deflector,
    following the conventions and nomenclature of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    alpha : float or np.ndarray
        theta_par angle (analyser slit angle, rad)
    beta_ : float or np.ndaarray
        polar angle - reference angle (rad)
    delta_ : float
        azi angle - reference angle (rad)
    xi_ : float or np.ndarray
        tilt angle - reference angle (rad)
    Ek : float or np.nadarray
        Kinetic energy (eV)

    Returns
    -------
    kx : float or np.ndarray
        k-vector along analyser slit (1/A)
    ky : float or np.ndarray
        k-vector perp to analyser slit (1/A)
    """
    # k_vacuum from KE
    kvac_str = "KVAC_CONST * sqrt(Ek)"

    # Mapping functions
    kx = ne.evaluate(
        f"{kvac_str} * (((sin(delta_) * sin(beta_) + cos(delta_) * sin(xi_) * cos(beta_)) * cos(alpha)) "
        "- (cos(delta_) * cos(xi_) * sin(alpha)))"
    )
    ky = ne.evaluate(
        f"{kvac_str} * (((-cos(delta_) * sin(beta_) + sin(delta_) * sin(xi_) * cos(beta_)) * cos(alpha)) "
        "- (sin(delta_) * cos(xi_) * sin(alpha)))"
    )

    return kx, ky


def _fII(alpha, beta_, delta_, xi_, Ek):  # Type II, no deflector
    """Convert angles to k-space for a type-II analyser with no deflector,
    following the conventions and nomenclature of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
       alpha : float or np.ndarray
           theta_par angle (analyser slit angle, rad)
       beta_ : float or np.ndarray
           tilt angle - reference angle (rad)
       delta_ : float
           azi angle - reference angle (rad)
       xi_ : float or np.ndarray
           polar angle - reference angle (rad)
       Ek : float or np.ndarray
           Kinetic energy (eV)

    Returns
    -------
       kx : float or np.ndarray
           k-vector perp to analyser slit (1/A)
       ky : float or np.ndarray
           k-vector along analyser slit (1/A)
    """
    # k_vacuum from KE
    kvac_str = "KVAC_CONST * sqrt(Ek)"

    # Mapping functions
    kx = ne.evaluate(
        f"{kvac_str} * (((sin(delta_) * sin(xi_)) + (cos(delta_) * sin(beta_) * cos(xi_))) * cos(alpha) - "
        "((sin(delta_) * cos(xi_) - (cos(delta_) * sin(beta_) * sin(xi_))) * sin(alpha)))"
    )
    ky = ne.evaluate(
        f"{kvac_str} * (((-cos(delta_) * sin(xi_)) + (sin(delta_) * sin(beta_) * cos(xi_))) * cos(alpha) + "
        "((cos(delta_) * cos(xi_) + (sin(delta_) * sin(beta_) * sin(xi_))) * sin(alpha)))"
    )

    return kx, ky


def _fIp(alpha, beta, delta_, xi_, chi_, Ek):  # Type I with deflector
    """
    Convert angles to k-space for a type-I analyser with deflector, following the conventions and nomenclature of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    alpha : float or np.ndarray
        theta_par angle (analyser slit angle) + defl_par (deflector angle along the slit) (rad)
    beta : float or np.ndarray
        defl_perp (deflector angle perpendicular to the slit, rad)
    delta_ : float
        azi angle - reference angle (rad)
    xi_ : float or np.ndarray
        tilt angle - reference angle (rad)
    chi_ : float or np.ndarray
        polar angle - reference angle (rad)
    Ek : float or np.ndarray
        Kinetic energy (eV)

    Returns
    -------
    kx : float or np.ndarray
        k-vector along analyser slit (1/A)
    ky : float or np.ndarray
        k-vector perp to analyser slit (1/A)
    """
    # k_vacuum from KE
    kvac_str = "KVAC_CONST * sqrt(Ek)"

    # Mapping functions
    # sinc(sqrt(alpha^2 + beta^2)) -> 1 on the analyser axis (alpha = beta = 0), where the literal form is 0/0
    sinc_a2b2_str = (
        "where(alpha**2 + beta**2 > 0, "
        "sin(sqrt(alpha**2 + beta**2)) / sqrt(alpha**2 + beta**2), 1.0)"
    )
    kx = ne.evaluate(
        f"{kvac_str} * ("
        "(((-alpha * cos(delta_) * cos(xi_)) + (beta * sin(delta_) * cos(chi_)) "
        f"- (beta * cos(delta_) * sin(xi_) * sin(chi_))) * {sinc_a2b2_str}) + "
        "(((sin(delta_) * sin(chi_)) + (cos(delta_) * sin(xi_) * cos(chi_))) * cos(sqrt(alpha**2 + beta**2)))"
        ")"
    )
    ky = ne.evaluate(
        f"{kvac_str} * ("
        "(((-alpha * sin(delta_) * cos(xi_)) - (beta * cos(delta_) * cos(chi_)) "
        f"- (beta * sin(delta_) * sin(xi_) * sin(chi_))) * {sinc_a2b2_str}) - "
        "(((cos(delta_) * sin(chi_)) - (sin(delta_) * sin(xi_) * cos(chi_))) * cos(sqrt(alpha**2 + beta**2)))"
        ")"
    )

    return kx, ky


def _fIIp(alpha, beta, delta_, xi_, chi_, Ek):  # Type II with deflector
    """
    Convert angles to k-space for a type-II analyser with deflector, following the conventions and nomenclature of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    alpha : float or np.ndarray
        theta_par angle (analyser slit angle) + defl_par (deflector angle along the slit) (rad)
    beta : float or np.ndarray
        defl_perp (deflector angle perpendicular to the slit, rad)
    delta_ : float
        azi angle - reference angle (rad)
    xi_ : float or np.ndarray
        tilt angle - reference angle (rad)
    chi_ : float or np.ndarray
        polar angle - reference angle (rad)
    Ek : float or np.ndarray
        Kinetic energy (eV)

    Returns
    -------
    kx : float or np.ndarray
        k-vector perp to analyser slit (1/A)
    ky : float or np.ndarray
        k-vector along analyser slit (1/A)
    """
    # k_vacuum from KE
    kvac_str = "KVAC_CONST * sqrt(Ek)"

    # Mapping function
    # sinc(sqrt(alpha^2 + beta^2)) -> 1 on the analyser axis (alpha = beta = 0), where the literal form is 0/0
    sinc_a2b2_str = (
        "where(alpha**2 + beta**2 > 0, "
        "sin(sqrt(alpha**2 + beta**2)) / sqrt(alpha**2 + beta**2), 1.0)"
    )
    kx = ne.evaluate(
        f"{kvac_str} * ("
        "(((-beta * cos(delta_) * cos(xi_)) - (alpha * sin(delta_) * cos(chi_)) "
        f"+ (alpha * cos(delta_) * sin(xi_) * sin(chi_))) * {sinc_a2b2_str}) + "
        "(((sin(delta_) * sin(chi_)) + (cos(delta_) * sin(xi_) * cos(chi_))) * cos(sqrt(alpha**2 + beta**2)))"
        ")"
    )
    ky = ne.evaluate(
        f"{kvac_str} * ("
        "(((-beta * sin(delta_) * cos(xi_)) + (alpha * cos(delta_) * cos(chi_)) "
        f"+ (alpha * sin(delta_) * sin(xi_) * sin(chi_))) * {sinc_a2b2_str}) - "
        "(((cos(delta_) * sin(chi_)) - (sin(delta_) * sin(xi_) * cos(chi_))) * cos(sqrt(alpha**2 + beta**2)))"
        ")"
    )

    return kx, ky


# Inverse mapping functions for converting between angle and k-space: k --> angle


def _fI_inv(kx, ky, delta_, xi, Ek, beta_0):  # Type I, no deflector
    """
    Convert k-space to angles for a type-I analyser with no deflector, following the conventions and nomenclature
    of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    kx : float or np.ndarray
        k-vector along analyser slit (1/A)
    ky : float or np.ndarray
        k-vector perp to analyser slit (1/A)
    delta_ : float
        azi angle - reference angle (rad)
    xi : float
        tilt angle (rad)
    Ek : float
        Kinetic energy (eV)
    beta_0 : float, optional
        polar angle offset

    Returns
    -------
    alpha : float or np.ndarray
        theta_par angle (analyser slit angle, rad)
    beta : float or np.ndarray
        polar angle (rad)
    """
    # k_vacuum from KE
    kvac_str = "(KVAC_CONST * sqrt(Ek))"

    # Mapping function (include convert to degrees directly for speed)
    alpha = ne.evaluate(
        f"arcsin((sin(xi) * sqrt({kvac_str}**2 - kx**2 - ky**2) - cos(xi) * (kx * cos(delta_) + ky * sin(delta_))) "
        f"/ {kvac_str})"
    )

    beta = ne.evaluate(
        "(beta_0 + (arctan((kx * sin(delta_) - ky * cos(delta_)) /"
        " (kx * sin(xi) * cos(delta_) + ky * sin(xi) * sin(delta_) "
        f"+ cos(xi) * sqrt({kvac_str}**2 - kx**2 - ky**2)))))"
    )

    return alpha, beta


def _fII_inv(kx, ky, delta_, xi, Ek, beta_0):  # Type I, no deflector
    """
    Convert k-space to angles for a type-II analyser with no deflector, following the conventions and nomenclature of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    kx : float or np.ndarray
        k-vector perp to analyser slit (1/A)
    ky : float or np.ndarray
        k-vector along analyser slit (1/A)
    delta_ : float
        azi angle - reference angle (rad)
    xi : float
        polar angle (rad)
    Ek : float or np.ndarray
        Kinetic energy (eV)
    beta_0 : float, optional
        tilt angle offset

    Returns
    -------
    alpha : float or np.ndarray
        theta_par angle (analyser slit angle, rad)
    beta : float or np.ndarray
        tilt angle (rad)
    """
    # k_vacuum from KE
    kvac_str = "(KVAC_CONST * sqrt(Ek))"

    # Mapping function (include convert to degrees directly for speed)
    alpha = ne.evaluate(
        f"arcsin((sin(xi) * sqrt({kvac_str}**2 - ((kx * sin(delta_) - ky * cos(delta_))**2)) "
        f"- cos(xi) * (kx * sin(delta_) - ky * cos(delta_))) / {kvac_str})"
    )
    beta = ne.evaluate(
        f"(beta_0 + arctan((kx * cos(delta_) + ky * sin(delta_)) / sqrt({kvac_str}**2 - kx**2 - ky**2)))"
    )

    return alpha, beta


def _tij(ij):
    """
    Defines the inverse of the rotation matrix T_rot to obtain the elements of the inverse functions of type I' and II'
     manipulators, Eqn A9 of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    ij : int
        Index to return.

    Returns
    -------
    str
        String representation of relevant element of T_rot^-1 for passing to ne.evaluate().
    """
    expressions = {
        11: "cos(xi_) * cos(delta_)",
        12: "cos(xi_) * sin(delta_)",
        13: "-sin(xi_)",
        21: "(sin(chi_) * sin(xi_) * cos(delta_)) - (cos(chi_) * sin(delta_))",
        22: "(sin(chi_) * sin(xi_) * sin(delta_)) + (cos(chi_) * cos(delta_))",
        23: "sin(chi_) * cos(xi_)",
        31: "(cos(chi_) * sin(xi_) * cos(delta_)) + (sin(chi_) * sin(delta_))",
        32: "(cos(chi_) * sin(xi_) * sin(delta_)) - (sin(chi_) * cos(delta_))",
        33: "cos(chi_) * cos(xi_)",
    }

    return expressions[ij]


def _fIp_inv(kx, ky, delta_, xi_, chi_, Ek):  # Type I, with deflector
    """
    Convert k-space to angles for a type-I analyser with deflector, following the conventions and nomenclature of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    kx : float or np.ndarray
        k-vector along analyser slit (1/A)
    ky : float or np.ndarray
        k-vector perp to analyser slit (1/A)
    delta_ : float
        azi angle (rad), relative to 'normal' emission
    xi_ : float
        tilt angle (rad), relative to normal emission
    chi_ : float
        polar angle (rad), relative to normal emission
    Ek : float
        Kinetic energy (eV)

    Returns
    -------
    alpha : float or np.ndarray
        theta_par angle (analyser slit angle, rad)
    beta : float or np.ndarray
        polar angle (rad)
    """
    # k_vacuum from KE
    kvac_str = "(KVAC_CONST * sqrt(Ek))"
    k2p_str = f"sqrt({kvac_str}**2 - kx**2 - ky**2)"

    # Mapping functions
    arg1_str = (
        f"(({_tij(31)}) * kx) + (({_tij(32)}) * ky) + (({_tij(33)}) * ({k2p_str}))"
    )
    arg2_str = (
        f"(({_tij(11)}) * kx) + (({_tij(12)}) * ky) + (({_tij(13)}) * ({k2p_str}))"
    )
    arg3_str = (
        f"(({_tij(21)}) * kx) + (({_tij(22)}) * ky) + (({_tij(23)}) * ({k2p_str}))"
    )

    # arccos(u)/sqrt(1-u^2) -> 1 as u -> 1: take that limit on the analyser axis (and where rounding gives u > 1)
    ratio_str = (
        f"where(({kvac_str})**2 - ({arg1_str})**2 > 0, "
        f"arccos(({arg1_str}) / ({kvac_str})) / sqrt(({kvac_str})**2 - ({arg1_str})**2), "
        f"1 / ({kvac_str}))"
    )

    alpha = ne.evaluate(f"-({arg2_str}) * {ratio_str}")
    beta = ne.evaluate(f"-({arg3_str}) * {ratio_str}")

    return alpha, beta


def _fIIp_inv(kx, ky, delta_, xi_, chi_, Ek):  # Type II, with deflector
    """
    Convert k-space to angles for a type-II analyser with deflector, following the conventions and nomenclature of Ishida and Shin, Rev. Sci. Instrum. 89 (2018) 043903.

    Parameters
    ----------
    kx : float or np.ndarray
        k-vector perp to analyser slit (1/A)
    ky : float or np.ndarray
        k-vector along analyser slit (1/A)
    delta_ : float
        azi angle (rad), relative to 'normal' emission
    xi_ : float
        tilt angle (rad), relative to normal emission
    chi_ : float
        polar angle (rad), relative to normal emission
    Ek : float
        Kinetic energy (eV)

    Returns
    -------
    alpha : float or np.ndarray
        theta_par angle (analyser slit angle, rad)
    beta : float or np.ndarray
        mapping angle (rad)
    """
    # k_vacuum from KE
    kvac_str = "(KVAC_CONST * sqrt(Ek))"
    k2p_str = f"sqrt({kvac_str}**2 - kx**2 - ky**2)"

    # Mapping functions
    arg1_str = (
        f"(({_tij(31)}) * kx) + (({_tij(32)}) * ky) + (({_tij(33)}) * ({k2p_str}))"
    )
    arg2_str = (
        f"(({_tij(21)}) * kx) + (({_tij(22)}) * ky) + (({_tij(23)}) * ({k2p_str}))"
    )
    arg3_str = (
        f"(({_tij(11)}) * kx) + (({_tij(12)}) * ky) + (({_tij(13)}) * ({k2p_str}))"
    )

    # arccos(u)/sqrt(1-u^2) -> 1 as u -> 1: take that limit on the analyser axis (and where rounding gives u > 1)
    ratio_str = (
        f"where(({kvac_str})**2 - ({arg1_str})**2 > 0, "
        f"arccos(({arg1_str}) / ({kvac_str})) / sqrt(({kvac_str})**2 - ({arg1_str})**2), "
        f"1 / ({kvac_str}))"
    )

    alpha = ne.evaluate(f"({arg2_str}) * {ratio_str} ")
    beta = ne.evaluate(f"-({arg3_str}) * {ratio_str} ")

    return alpha, beta


def _f_kz(Ek, k_along_slit, k_perp_slit, V0):
    """Forward transform to kz.

    Parameters
    ----------
    Ek : float or np.ndarray
        Kinetic energy (eV).
    k_along_slit : float or np.ndarray
        k-vector along analyser slit (1/A).
    k_perp_slit : float or np.ndarray
        k-vector perp to analyser slit (1/A).
    V0 : float
        Inner potential (eV).

    Returns
    -------
    kz : float or np.ndarray
        k-vector for out-of-plan direction (1/A).
    """
    return ne.evaluate(
        "KVAC_CONST * sqrt(Ek + V0 - ((k_along_slit**2 + k_perp_slit**2)/(KVAC_CONST**2)))"
    )


def _f_inv_kz(kz, k_along_slit, k_perp_slit, V0, BE, wf):
    """Inverse transform from kz.

    Parameters
    ----------
    kz : float or np.ndarray
        k-vector for out-of-plan direction (1/A).
    k_along_slit : float or np.ndarray
        k-vector along analyser slit (1/A).
    k_perp_slit : float or np.ndarray
        k-vector perp to analyser slit (1/A).
    V0 : float
        Inner potential (eV).
    BE : float or np.ndarray
        Binding energy (eV).
    wf : float
        Work function (eV).

    Returns
    -------
    hv : float or np.ndarray
        Photon energy (eV).
    """
    return ne.evaluate(
        "(kz**2 + k_along_slit**2 + k_perp_slit**2) / (KVAC_CONST**2) - V0 + wf - BE"
    )


# --------------------------------------------------------- #
#      Helper functions for k-space conversion              #
# --------------------------------------------------------- #
def _reshape_for_2d(arr1, arr2):
    """
    Reshape arrays to make them broadcastable for 2D interpolation methods.

    Parameters
    ----------
    arr1 : np.ndarray
        First array to reshape.
    arr2 : np.ndarray
        Second array to reshape.

    Returns
    -------
    np.ndarray
        Reshaped array 1.
    np.ndarray
        Reshaped array 2.
    """
    arr1 = np.asarray(arr1).reshape(-1, 1)
    arr2 = np.asarray(arr2).reshape(1, -1)

    return arr1, arr2


def _reshape_for_3d(arr1, arr2, arr3):
    """
    Reshape arrays to make them broadcastable for 3D interpolation methods.

    Parameters
    ----------
    arr1 : np.ndarray
        First array to reshape.
    arr2 : np.ndarray
        Second array to reshape.
    arr3 : np.ndarray
        Third array to reshape.

    Returns
    -------
    np.ndarray
        Reshaped array 1.
    np.ndarray
        Reshaped array 2.
    np.ndarray
        Reshaped array 3.
    """
    arr1 = np.asarray(arr1).reshape(-1, 1, 1)
    arr2 = np.asarray(arr2).reshape(1, -1, 1)
    arr3 = np.asarray(arr3).reshape(1, 1, -1)

    return arr1, arr2, arr3


# Target number of output points per slab for the slab-wise interpolations below. The temporary coordinate grids are
# several float64 arrays of this many points, so this bounds the working memory whatever the size of the data.
_SLAB_POINTS = 2**22


def _slab_slices(n, points_per_item):
    """Slices splitting an axis of length `n` into slabs of about `_SLAB_POINTS` output points."""
    step = max(1, _SLAB_POINTS // max(1, points_per_item))
    return [slice(start, min(start + step, n)) for start in range(0, n, step)]


def _interpolate_3d_in_slabs(
    KE,
    kx,
    ky,
    eV_coords,
    alpha_coords,
    beta_coords,
    values,
    *,
    interpolation_fn,
    f_inv_kwargs,
    EF_shell,
    mean_over_eV=False,
    progress_proxy=None,
):
    """Interpolate mapping data onto a (KE, kx, ky) grid, one slab of energies at a time.

    The (energy, alpha, beta) position of each output point is worked out and interpolated slab by slab, so the
    full-size coordinate grids are never held in memory. Each output point is still converted exactly once.

    Parameters
    ----------
    KE, kx, ky : np.ndarray
        1D axes of the output grid: kinetic energy without the Fermi-level curvature correction, and k values.
    eV_coords, alpha_coords, beta_coords : np.ndarray
        1D coordinates of `values`.
    values : np.ndarray
        Data to interpolate, with dimensions (eV, alpha, beta).
    progress_proxy : numba_progress.ProgressBar, optional
        Progress bar updated by the interpolator.
    interpolation_fn : callable
        Trilinear interpolator to use.
    f_inv_kwargs : dict
        Analyser type and reference angles, passed to `_f_inv_dispatcher`.
    EF_shell : xarray.DataArray
        Empty array carrying the metadata of the data, for the Fermi-level curvature correction.
    mean_over_eV : bool, optional
        If True, return the mean over energy (ignoring NaNs), accumulated slab by slab, with shape (kx, ky).

    Returns
    -------
    np.ndarray
        Interpolated data with shape (KE, kx, ky), or (kx, ky) if `mean_over_eV`.
    """
    KE, kx, ky = _reshape_for_3d(KE, kx, ky)
    shape = (KE.size, kx.size, ky.size)
    dtype = _result_dtype(values)
    if mean_over_eV:
        total = np.zeros(shape[1:])
        count = np.zeros(shape[1:], dtype=np.int64)
    else:
        result = np.empty(shape, dtype)

    for sl in _slab_slices(shape[0], shape[1] * shape[2]):
        slab_shape = (sl.stop - sl.start, *shape[1:])
        alpha, beta = _f_inv_dispatcher(Ek=KE[sl], kx=kx, ky=ky, **f_inv_kwargs)
        Ek_new = _get_E_shift_at_theta_par(
            EF_shell, alpha * 180 / np.pi, np.broadcast_to(KE[sl], slab_shape)
        )
        slab = interpolation_fn(
            Ek_new,
            np.broadcast_to(alpha, slab_shape),
            np.broadcast_to(beta, slab_shape),
            eV_coords,
            alpha_coords,
            beta_coords,
            values,
            progress_proxy,
        )
        if mean_over_eV:
            valid = ~np.isnan(slab)
            total += np.where(valid, slab, 0).sum(axis=0)
            count += valid.sum(axis=0)
        else:
            result[sl] = slab

    if mean_over_eV:
        with np.errstate(invalid="ignore"):  # 0/0 -> NaN where no energy is in range
            result = (total / count).astype(dtype, copy=False)
    return result


def _interpolate_kz_in_slabs(
    kz,
    BE,
    k_along_slit,
    hv_coords,
    eV_coords,
    k_coords,
    values,
    *,
    k_perp_slit,
    V0,
    wf,
    progress_proxy=None,
):
    """Interpolate (hv, eV, k) data onto a (kz, BE, k) grid, one slab of kz values at a time.

    As `_interpolate_3d_in_slabs`: the photon energy of each output point is worked out slab by slab.
    """
    kz, BE, k_along_slit = _reshape_for_3d(kz, BE, k_along_slit)
    shape = (kz.size, BE.size, k_along_slit.size)
    result = np.empty(shape, _result_dtype(values))

    for sl in _slab_slices(shape[0], shape[1] * shape[2]):
        slab_shape = (sl.stop - sl.start, *shape[1:])
        hv_values = _f_inv_kz(kz[sl], k_along_slit, k_perp_slit, V0, BE, wf)
        result[sl] = _fast_trilinear_interpolate(
            hv_values,
            np.broadcast_to(BE, slab_shape),
            np.broadcast_to(k_along_slit, slab_shape),
            hv_coords,
            eV_coords,
            k_coords,
            values,
            progress_proxy,
        )
    return result


def _get_k_along_slit(kx, ky, ana_type):
    if ana_type in ["I", "Ip"]:
        return kx
    elif ana_type in ["II", "IIp"]:
        return ky
    else:
        raise ValueError(f"Invalid analyser type: {ana_type}")


def _get_k_perpto_slit(kx, ky, ana_type):
    if ana_type in ["I", "Ip"]:
        return ky
    elif ana_type in ["II", "IIp"]:
        return kx
    else:
        raise ValueError(f"Invalid analyser type: {ana_type}")


def get_kpar_cut(
    hv=21.2,
    Eb=0,
    theta_par_range=(-15, 15),
    polar=0,
    tilt=0,
    defl_perp=0,
    ana_type="I",
):
    """Extract the k_par cut along the analyser slit for a given set of angle parameters.

    Parameters
    ----------
    hv : float, optional
        Photon energy (eV) (default=21.2 eV).
    Eb : float, optional
        Binding energy (eV) (positive for below the Fermi level, default=0).
    theta_par_range : tuple, optional
        Range of theta_par values to calculate over in the form (start, stop);
        default=(-15, 15)).
    polar : float, optional
        Polar angle (deg) (default=0).
    tilt : float, optional
        Tilt angle (deg) (default=0).
    defl_perp : float, optional
        Deflector angle perpendicular to the slit (deg) (default=0).
    ana_type : str, optional
        Analyser type, one of I, II, Ip, IIp (default='I').
    """
    # Force deflector type if non-zero deflector angle
    if defl_perp and not ana_type.endswith("p"):
        ana_type = ana_type + "p"

    alpha = np.radians(np.linspace(*theta_par_range, 101))
    if ana_type == "I":
        beta, xi = np.radians(polar), np.radians(tilt)
        chi = None
    elif ana_type == "II":
        beta, xi = np.radians(tilt), np.radians(polar)
        chi = None
    else:
        beta, xi, chi = np.radians(defl_perp), np.radians(tilt), np.radians(polar)

    # Calculate kpar
    Ek = hv - 4.35 - Eb
    kx, ky = _f_dispatcher(ana_type, Ek, alpha, beta, 0, chi, 0, 0, 0, xi, 0)

    return kx, ky


def get_kz_cut(
    hv=21.2,
    Eb=0,
    polar_or_tilt=0,
    theta_par_range=(-15, 15),
    V0=None,
):
    """Extract the kz-dep of the cut along the analyser slit for given parameters.

    Parameters
    ----------
    hv : float, optional
        Photon energy (eV) (default=21.2 eV).
    Eb : float, optional
        Binding energy (eV) (positive for below the Fermi level, default=0).
    theta_par_range : tuple, optional
        Range of theta_par values to calculate over in the form (start, stop);
        default=(-15, 15)).
    polar_or_tilt : float, optional
        Angle offset in direction along the slit (deg) (default=0).
    V0 : float, optional
        Inner potential (eV) (default=12).
    """
    if V0 is None:
        V0 = 12
        analysis_warning(
            f"No inner potential provided, defaulting to V0={V0} eV.",
            "warning",
            "Missing inner potential",
        )
    # Calculate for a type I analyser
    alpha = np.radians(np.linspace(*theta_par_range, 101))

    # Calculate kpar
    Ek = hv - 4.35 - Eb
    kx, ky = _f_dispatcher(
        "I", Ek, alpha, 0, 0, 0, 0, 0, 0, np.radians(polar_or_tilt), 0
    )
    kz = _f_kz(Ek, kx, ky, V0)

    return kx, kz


# --------------------------------------------------------- #
#      Main k-space conversion functions                    #
# --------------------------------------------------------- #


@read_only_result
def k_convert(
    da,
    eV=None,
    eV_slice=None,
    kx=None,
    ky=None,
    kz=None,
    return_kz_scan_in_hv=False,
    quiet=False,
):
    """Perform k-conversion of angle dispersion or mapping data.

    Parameters
    ----------
    da : xarray.DataArray
        Data to convert to k-space.
    eV : slice, optional
        Binding energy range to calculate over for the final converted data in the form slice(start, stop, step).
        If not provided, the full energy range of the data will be used.
        Only energies within the limits of the data will be considered.
    eV_slice : float or tuple, optional
        Optional argument to return a single slice in energy, optionally integrated over some range, akin to the MDC
        method. Should be specified as a tuple of (energy, width) where energy is the central energy to integrate over
        and width is the total width of the integration window. Takes precedence over eV if provided.
    kx : slice, optional
        kx range to calculate over for the final converted data in the form slice(start, stop, step).
        Use `None` for any componet you do not wish to restrict, e.g. `(None,None,0.01)` to set the step size to 0.01.
        Only considered if kx is a dispersive direction of the data.
        Only kx values within the limits of the data will be considered.
        If not provided, the full kx range of the data will be used.
    ky : slice, optional
        ky range to calculate over for the final converted data in the form slice(start, stop, step).
        See Also: kx.
    kz : slice, optional
        kz range to calculate over for the final converted data in the form slice(start, stop, step).
        See Also: kx.
    return_kz_scan_in_hv : bool, optional
        If True, returns the converted data as (hv, eV, k_||) not (kz, eV, k_||).
    quiet : bool, optional
        If True, suppresses warnings and hides progress bar after k-space conversion completion.

    Returns
    -------
    xarray.DataArray
        Data converted to k-space.
    """
    # Parse basic data properties
    loader = BaseDataLoader.get_loader(da.metadata.scan.loc)
    angles = loader._get_angles_Ishida_Shin(da, quiet=quiet)  # Get angles for k-conv
    # Ensure all angles are in radians, da energies are in eV and then dequantify
    unit_stripped_angles = {
        axis: (angle.to("rad").magnitude if isinstance(angle, pint.Quantity) else angle)
        for axis, angle in angles.items()
    }
    angles = unit_stripped_angles
    da = da.pint.to({"hv": "eV", "eV": "eV"})
    # Dequantify without .pint.dequantify(), which copies the data. The attrs are deep-copied on
    # purpose: the EF/hv estimates written to da's metadata below must not reach the caller's data
    # (.pint.to also copies them, but only incidentally)
    units = da.pint.units or da.attrs.get("units")
    da = xr.DataArray(
        da.pint.magnitude,
        coords=da.coords.to_dataset().pint.dequantify().coords,
        dims=da.dims,
        name=da.name,
        attrs=copy.deepcopy(da.attrs) | ({} if units is None else {"units": str(units)}),
    )

    # Make a progressbar
    pb_steps = 3
    if "hv" in da.dims and not return_kz_scan_in_hv:
        pb_steps += 1
    pbar = tqdm(
        total=pb_steps,
        desc="Converting data to k-space - initialising",
        leave=not quiet,
    )

    # Get relevant energy scale information, estimating EF and hv if not set
    da = _add_estimated_hv(_add_estimated_EF(da))
    wf = _get_wf(da)  # Work fn, array if hv scan else single value
    if "hv" in da.dims:
        hv = da.hv.data
    else:
        hv = da.metadata.photon.hv.to("eV").magnitude

    BE_scale = _get_BE_scale(da)  # Tuple of start, stop, step
    # Restrict to manual energy range if specified
    if eV is not None:
        BE_scale = (
            np.max([eV.start if eV.start is not None else float("-inf"), BE_scale[0]]),
            np.min([eV.stop if eV.stop is not None else float("inf"), BE_scale[1]]),
            eV.step if eV.step is not None else BE_scale[2],
        )
    if eV_slice is not None:  # Get the full slice
        BE_scale = (
            eV_slice[0] - eV_slice[1] / 2,
            eV_slice[0] + eV_slice[1] / 2,
            BE_scale[2],
        )

    # Get bounds of data for k-conversion - use highest hv for hv scan
    if "hv" in da.dims and hv[-1] > hv[0]:
        EK_range = [hv[-1] + BE_scale[0] - wf[-1], hv[-1] + BE_scale[1] - wf[-1]]
    elif "hv" in da.dims and hv[-1] < hv[0]:
        EK_range = [hv[0] + BE_scale[0] - wf[0], hv[0] + BE_scale[1] - wf[0]]
    else:
        EK_range = [hv + BE_scale[0] - wf, hv + BE_scale[1] - wf]
    alpha_range = np.asarray(
        [
            np.min(angles["alpha"]),
            angles["xi_0"],
            np.max(angles["alpha"]),
        ]
    )

    # Check if a 2D or 3D conversion is required & reshape arrays to make them broadcastable
    if np.min(angles["beta"]) != np.max(angles["beta"]):
        beta_range = np.asarray([np.min(angles["beta"]), np.max(angles["beta"])])
        n_interpolation_dims = 3
        EK_range, alpha_range, beta_range = _reshape_for_3d(
            EK_range, alpha_range, beta_range
        )
    else:
        n_interpolation_dims = 2
        EK_range, alpha_range = _reshape_for_2d(EK_range, alpha_range)
        beta_range = angles["beta"]

    # Get k-space values corresponding to extremes of range
    kx_, ky_ = _f_dispatcher(
        ana_type=angles["type"],
        Ek=EK_range,
        alpha=alpha_range,
        beta=beta_range,
        beta_0=angles["beta_0"],
        chi=angles["chi"],
        chi_0=angles["chi_0"],
        delta=angles["delta"],
        delta_0=angles["delta_0"],
        xi=angles["xi"],
        xi_0=angles["xi_0"],
    )

    # Determine ranges
    k_along_slit = _get_k_along_slit(kx_, ky_, angles["type"])
    default_k_step = np.ptp(k_along_slit) / (len(angles["alpha"]) - 1)
    kx_range = (np.min(kx_), np.max(kx_) + default_k_step, default_k_step)
    ky_range = (np.min(ky_), np.max(ky_) + default_k_step, default_k_step)

    # Restrict to manual k ranges if specified and if a relevant axis
    if kx is not None and (n_interpolation_dims == 3 or angles["type"] in ["I", "Ip"]):
        kx_range = (
            np.max([kx.start if kx.start is not None else float("-inf"), kx_range[0]]),
            np.min([kx.stop if kx.stop is not None else float("inf"), kx_range[1]]),
            kx.step if kx.step is not None else kx_range[2],
        )
    if ky is not None and (n_interpolation_dims == 3 or angles["type"] in ["II", "IIp"]):
        ky_range = (
            np.max([ky.start if ky.start is not None else float("-inf"), ky_range[0]]),
            np.min([ky.stop if ky.stop is not None else float("inf"), ky_range[1]]),
            ky.step if ky.step is not None else ky_range[2],
        )

    # Make the arrays of required angle and energy values
    kx_values = np.arange(*kx_range)
    ky_values = np.arange(*ky_range)

    if "hv" not in da.dims:
        KE_values_no_curv = np.arange(*BE_scale) + hv - wf
    else:
        # For an hv scan, need to extract different KE values for each hv value,
        # but then flatten them for interpolation as we still only need bilinear interpolation
        KE_values_no_curv = (
            np.arange(*BE_scale).reshape(1, -1) + hv.reshape(-1, 1) - wf.reshape(-1, 1)
        )
        KE_values_no_curv_shape = KE_values_no_curv.shape  # Keep for later
        KE_values_no_curv = KE_values_no_curv.flatten()

    # Create meshgrid of angle and energy values for the interpolation
    if n_interpolation_dims == 3:
        KE_values_no_curv, kx_values, ky_values = _reshape_for_3d(
            KE_values_no_curv, kx_values, ky_values
        )
    else:
        if angles["type"] in ["II", "IIp"]:
            # Take the average k value of the perp to slit direction
            kx_values = np.mean(kx_values)
            KE_values_no_curv, ky_values = _reshape_for_2d(KE_values_no_curv, ky_values)
        else:
            KE_values_no_curv, kx_values = _reshape_for_2d(KE_values_no_curv, kx_values)
            ky_values = np.mean(ky_values)

    pbar.update(1)
    pbar.set_description_str(
        "Converting data to k-space - calculating inverse angle transformations"
    )

    f_inv_kwargs = {
        key: angles[key]
        for key in ("beta_0", "chi", "chi_0", "delta", "delta_0", "xi", "xi_0")
    }
    f_inv_kwargs["ana_type"] = angles["type"]

    def _new_grid_2d(KE):
        """KE values including curvature correction, and angles, for each point of a new (KE, k_||) grid."""
        alpha, _ = _f_inv_dispatcher(Ek=KE, kx=kx_values, ky=ky_values, **f_inv_kwargs)
        n_k = _get_k_along_slit(kx_values, ky_values, angles["type"]).size
        Ek_new = _get_E_shift_at_theta_par(
            da, alpha * 180 / np.pi, np.broadcast_to(KE.reshape(-1, 1), (KE.size, n_k))
        )
        return Ek_new, alpha

    # Get the new grid for a single dispersion. To limit memory use, it is instead worked out per photon energy
    # for hv scans, and slab by slab during the interpolation for 3D data.
    if n_interpolation_dims == 2 and "hv" not in da.dims:
        Ek_new, alpha = _new_grid_2d(KE_values_no_curv)

    # Interpolate onto the desired range
    pbar.update(1)
    pbar.set_description_str("Converting data to k-space - interpolating")
    # Check if we can use the faster rectilinear methods
    is_rectilinear = True
    for i in ["eV", "theta_par"]:
        if not _is_linearly_spaced(
            da[i].data, tol=(da[i].data[1] - da[i].data[0]) * 1e-3
        ):
            is_rectilinear = False

    if n_interpolation_dims == 2:
        if is_rectilinear:
            interpolation_fn = _fast_bilinear_interpolate_rectilinear
        else:
            interpolation_fn = _fast_bilinear_interpolate

        k_along_slit_label = _get_k_along_slit("kx", "ky", angles["type"])

        # Deal with any sign changes required for theta_par scale conventions and any stacked axes
        loader._get_sign_convention("theta_par")

        if "hv" in da.dims:
            interpolated_data = []
            Ek_new_range = [np.inf, -np.inf]  # Range of KE values over the whole scan
            for i, hv in enumerate(da.hv.data):
                data_hv = da.disp_from_hv(hv)
                start_index = i * KE_values_no_curv_shape[1]
                end_index = start_index + KE_values_no_curv_shape[1]
                Ek_new, alpha = _new_grid_2d(KE_values_no_curv[start_index:end_index])
                Ek_new_range = [
                    min(Ek_new_range[0], np.min(Ek_new)),
                    max(Ek_new_range[1], np.max(Ek_new)),
                ]
                interpolated_data_hv_slice = xr.apply_ufunc(
                    _dask_safe(interpolation_fn),
                    Ek_new,
                    alpha,
                    data_hv.eV.data,
                    angles["alpha"],
                    data_hv,
                    input_core_dims=[
                        ["eV", k_along_slit_label],
                        ["eV", k_along_slit_label],
                        ["eV"],
                        ["theta_par"],
                        ["eV", "theta_par"],
                    ],
                    output_core_dims=[["eV", k_along_slit_label]],
                    exclude_dims={"eV"},
                    vectorize=True,
                    dask="parallelized",
                    **_dask_interp_kwargs(data_hv, eV=end_index - start_index),
                    keep_attrs=True,
                )
                interpolated_data.append(interpolated_data_hv_slice)
            interpolated_data = xr.concat(interpolated_data, dim="hv")
            # The scan's attrs, not the first slice's (disp_from_hv sets that slice's photon.hv
            # and adds a history record)
            interpolated_data.attrs = dict(da.attrs)
            # Add co-ordinates
            interpolated_data.coords.update(
                {
                    k_along_slit_label: _get_k_along_slit(
                        kx_values, ky_values, angles["type"]
                    ).squeeze(),
                    "eV": np.arange(*BE_scale),
                    "hv": da.hv.data,
                }
            )
            interpolated_data = interpolated_data.pint.quantify(
                {k_along_slit_label: "1/angstrom", "eV": "eV", "hv": "eV"}
            )

        else:
            interpolated_data = xr.apply_ufunc(
                _dask_safe(interpolation_fn),
                Ek_new,
                alpha,
                da.eV.data,
                angles["alpha"],
                da,
                input_core_dims=[
                    ["eV", k_along_slit_label],
                    ["eV", k_along_slit_label],
                    ["eV"],
                    ["theta_par"],
                    ["eV", "theta_par"],
                ],
                output_core_dims=[["eV", k_along_slit_label]],
                exclude_dims={"eV"},
                vectorize=True,
                dask="parallelized",
                **_dask_interp_kwargs(da, eV=Ek_new.shape[0]),
                keep_attrs=True,
            )
            # Add co-ordinates
            interpolated_data.coords.update(
                {
                    k_along_slit_label: _get_k_along_slit(
                        kx_values, ky_values, angles["type"]
                    ).squeeze(),
                    "eV": np.arange(*BE_scale),
                }
            )
            interpolated_data = interpolated_data.pint.quantify(
                {k_along_slit_label: "1/angstrom", "eV": "eV"}
            )
        # Add the perpendicular momentum to the data attributes
        interpolated_data.attrs[_get_k_perpto_slit("kx", "ky", angles["type"])] = (
            _get_k_perpto_slit(kx_values, ky_values, angles["type"]).squeeze()
        )
    else:  # Should be Fermi map
        # Other angular dimension - assume the only remaining dimension
        other_dim = list(set(da.dims) - set(["eV", "theta_par"]))[0]

        # Check linearity of remaining dimension
        is_rectilinear = is_rectilinear and _is_linearly_spaced(
            da[other_dim].data,
            tol=(da[other_dim].data[1] - da[other_dim].data[0]) * 1e-3,
        )

        if is_rectilinear:
            interpolation_fn = _fast_trilinear_interpolate_rectilinear
        else:
            interpolation_fn = _fast_trilinear_interpolate

        # For a single energy slice, average over energy slab by slab rather than building the full cube
        mean_over_eV = eV_slice is not None
        out_dims = ["kx", "ky"] if mean_over_eV else ["eV", "kx", "ky"]
        with numba_progress.ProgressBar(
            total=KE_values_no_curv.size * kx_values.size * ky_values.size,
            dynamic_ncols=True,
            delay=0.2,
            desc="Interpolating onto new grid",
            leave=False,
        ) as nb_pbar:
            interpolated_data = xr.apply_ufunc(
                _dask_safe(_interpolate_3d_in_slabs),
                KE_values_no_curv.ravel(),
                kx_values.ravel(),
                ky_values.ravel(),
                da.eV.data,
                angles["alpha"],
                angles["beta"],
                da,
                kwargs={
                    "interpolation_fn": interpolation_fn,
                    "f_inv_kwargs": f_inv_kwargs,
                    "EF_shell": xr.DataArray(0.0, attrs=da.attrs),
                    "mean_over_eV": mean_over_eV,
                    "progress_proxy": nb_pbar,  # as a keyword: dask would wrap a positional argument in an array
                },
                input_core_dims=[
                    ["eV"],
                    ["kx"],
                    ["ky"],
                    ["eV"],
                    ["theta_par"],
                    [other_dim],
                    ["eV", "theta_par", other_dim],
                ],
                output_core_dims=[out_dims],
                exclude_dims={"eV"},
                vectorize=da.ndim
                > 3,  # only needed (and only copies the output) with extra dimensions
                dask="parallelized",
                **_dask_interp_kwargs(
                    da, **({} if mean_over_eV else {"eV": KE_values_no_curv.size})
                ),
                keep_attrs=True,
            ).transpose(
                ...,
                *[
                    dim
                    for dim in (
                        _get_k_perpto_slit("kx", "ky", angles["type"]),
                        "eV",
                        _get_k_along_slit("kx", "ky", angles["type"]),
                    )
                    if dim in out_dims
                ],
            )
        new_coords = {
            "kx": kx_values.squeeze(),
            "eV": np.arange(*BE_scale),
            "ky": ky_values.squeeze(),
        }
        new_units = {"kx": "1/angstrom", "eV": "eV", "ky": "1/angstrom"}
        interpolated_data.coords.update({dim: new_coords[dim] for dim in out_dims})
        interpolated_data = interpolated_data.pint.quantify(
            {dim: new_units[dim] for dim in out_dims}
        )

    if "hv" in da.dims and not return_kz_scan_in_hv:
        # If hv scan and if required, do kz-interpolation step to return the data in the form (kz, eV, k_||)
        pbar.update(1)
        pbar.set_description_str("Converting data to k-space - converting to kz")
        # Convert to kz
        interpolated_data = _convert_to_kz(interpolated_data, kz, wf, Ek_new_range)

    # Update the energy type in data attributes
    interpolated_data.metadata.analyser.scan._set("eV_type", "Binding Energy")

    # Update the history
    hist_str = "Converted to k-space using the following parameters: "
    reference_angles = {k: v for k, v in angles.items() if ("_0" in k and v is not None)}
    hist_str += f"Reference angles: {reference_angles}, "
    if "hv" in da.dims:
        hist_str += f"Inner potential: {da.metadata.calibration.V0 or 12 * ureg('eV')}, "
    hist_str += f"Time taken: {pbar.format_dict['elapsed']:.2f}s."
    interpolated_data.history._add(hist_str)

    if eV_slice is not None:
        # Fermi maps are already averaged, slab by slab
        if "eV" in interpolated_data.dims:
            interpolated_data = interpolated_data.mean("eV")
        interpolated_data.history._add(
            f"Data integrated in energy about {eV_slice[0]} eV +/- {eV_slice[1] / 2} eV."
        )

    pbar.update(1)
    pbar.set_description_str("Converting data to k-space - complete")

    if pbar.format_dict["elapsed"] < 0.2:  # Hide if only ran for a short time
        pbar.leave = False
    pbar.close()

    return interpolated_data.pint.quantify()


def _convert_to_kz(da, kz, wf, Ek_range):
    # Get relevant parameters
    k_along_slit_str = list(set(da.dims) - {"hv", "eV"})[0]
    k_perp_slit_str = "ky" if k_along_slit_str == "kx" else "kx"
    k_perp_slit = da.attrs.get(k_perp_slit_str, 0)
    k_along_slit = da[k_along_slit_str].data
    V0 = da.metadata.calibration.V0
    if V0 is None:
        V0 = 12 * ureg("eV")
        analysis_warning(
            f"No inner potential provided, defaulting to V0={V0}.",
            "warning",
            "Missing inner potential",
        )
    V0 = V0.to("eV").magnitude

    # Get kz values corresponding to the extremes of the range
    kz_ = _f_kz(
        np.asarray(Ek_range).reshape(-1, 1),
        np.asarray([min(k_along_slit), 0, max(k_along_slit)]).reshape(1, -1),
        k_perp_slit,
        V0,
    )
    # Determine the kz values to interpolate onto, including manual range if specified
    default_k_step = (np.nanmax(kz_) - np.nanmin(kz_)) / (
        2 * len(da.hv)
    )  # Default is based on 0.5 step from the number of hv points
    kz_range = (np.nanmin(kz_), np.nanmax(kz_), default_k_step)
    # Restrict to manual kz range if specified
    if kz is not None:
        kz_range = (
            np.max([kz.start if kz.start is not None else float("-inf"), kz_range[0]]),
            np.min([kz.stop if kz.stop is not None else float("inf"), kz_range[1]]),
            kz.step if kz.step is not None else kz_range[2],
        )
    kz_values = np.arange(kz_range[0], kz_range[1] + kz_range[2], kz_range[2])

    # Get true hv values accounting for the change which was previously encoded in an effective wf change
    wf_diff = wf - wf[0]
    true_hv = da.hv.data + wf_diff

    # Do the interpolation, data originally [hv, eV, k_||]. The inverse transform to get the required hv values for
    # each point of the new [kz, eV, k_||] grid is done slab by slab, taking the first work function value for this
    # hv scale (its variation is accounted for in true_hv).
    with numba_progress.ProgressBar(
        total=kz_values.size * da.eV.size * k_along_slit.size,
        dynamic_ncols=True,
        delay=0.2,
        desc="Interpolating onto kz grid",
        leave=False,
    ) as nb_pbar:
        interpolated_data = xr.apply_ufunc(
            _dask_safe(_interpolate_kz_in_slabs),
            kz_values,
            da.eV.data,
            k_along_slit,
            true_hv,
            da.eV.data,
            k_along_slit,
            dequantify(da),
            kwargs={
                "k_perp_slit": k_perp_slit,
                "V0": V0,
                "wf": wf[0],
                "progress_proxy": nb_pbar,  # as a keyword: dask would wrap a positional argument in an array
            },
            input_core_dims=[
                ["kz"],
                ["eV"],
                [k_along_slit_str],
                ["hv"],
                ["eV"],
                [k_along_slit_str],
                ["hv", "eV", k_along_slit_str],
            ],
            output_core_dims=[["kz", "eV", k_along_slit_str]],
            exclude_dims={},
            vectorize=da.ndim
            > 3,  # only needed (and only copies the output) with extra dimensions
            dask="parallelized",
            **_dask_interp_kwargs(da),
            keep_attrs=True,
        )

        # Add the kz axis to the data
        interpolated_data.coords.update(
            {
                "kz": kz_values.squeeze(),
            }
        )

    return interpolated_data.pint.quantify({"kz": "1/angstrom"})
