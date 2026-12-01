import dask as da
import dill
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from tqdm.auto import tqdm

from peaks.core.fitting.models import LinearDosFermiModel
from peaks.core.utils.misc import analysis_warning

# Called after each slice is fitted, e.g. by the fit panel to show progress (raise to
# stop the fit). Kept when the accessors reload this module.
_slice_callbacks = globals().get("_slice_callbacks", [])


def fit(
    data_array,
    model,
    params,
    independent_var=None,
    sequential=True,
    reverse_sequential_fit_order=False,
    sequential_start=None,
    method="leastsq",
    fit_kws=None,
    sequential_dim=None,
):
    """
    Fit an :class:`lmfit.Model` to an :class:`xarray.DataArray`, specifying the co-ordinate correspinding to
    the indepednent variable. Fit broadcasts along other dimensions. Returns the results of the fit as a
    :class:`xarray.DataArray` with uncertainties and the full :class:`lmfit.ModelResult`.

    Parameters
    ----------
    data_array: xarray.DataArray
          The data to fit the model to.
    model: lmfit.Model
        The model to fit to the data.
    params: lmfit.Parameters or xarray.DataArray
        Initial parameters for the model fitting. For different starting values on each slice, pass an
        :class:`xarray.DataArray` of :class:`lmfit.Parameters` (all with the same parameter names) along the
        non-independent dimension(s), e.g. from :func:`keyframe_params`; slices are then fitted independently
        (``sequential`` is ignored).
    independent_var: str, optional
         The name of the dimension that represents the independent variable. If the data_array only has a single
         dimension, then this parameter can be omitted, but if the data_array has multiple dimensions, then it
         must be included.
    sequential: bool
        If True, and `data_array` is 2D, use the results of the previous fit to update the starting parameters
        for the next iteration. Assumes that the initial parameters are for the first slice
        (i.e. `data_array.isel(dim=0)` slice) along the non-independent dimension, or for the slice given by
        `sequential_start`.
        Defaults to True.
        If False, fit the model to the entire data array at once.
    reverse_sequential_fit_order: bool
        Use to reverse the order of a sequential fit along the non-independent dimension, i.e. start from the
        last slice. Defaults to False.
    sequential_start: dict, optional
        For a sequential fit, the slice to start from, as ``{dim: value}`` for the non-independent dimension
        (the nearest slice is used), e.g. ``{"eV": 105.0}``; with `sequential_dim`, along those dimensions
        (e.g. ``{"x1": -643, "x2": 1871}``; others start at their first slice). The initial parameters are for this slice; the fit
        proceeds from it to the end of the data, then from it back to the start. Defaults to the first slice.
        Cannot be combined with `reverse_sequential_fit_order`.
    sequential_dim: str or list of str, optional
        For data with more than two dimensions, the dimension to fit sequentially along (starting from the
        first slice, or from `sequential_start`), separately at every position of the other non-independent
        dimensions; e.g. ``"eV"`` to fit the MDCs of each dispersion of a spatial map sequentially in energy, or
        ``"x2"`` to fit the EDCs of a spatial map sequentially across it. Several dimensions fit outwards across
        them all: e.g. ``("x2", "x1")`` fits along ``x2`` through the start, and each row along ``x1`` outwards
        from there, its first fit starting from the neighbouring row's fit, so every position starts from a
        fitted neighbour. For 2D data it is the non-independent
        dimension (and can be omitted).
    method: str, optional
        The fitting method passed to :meth:`lmfit.model.Model.fit`, e.g. ``"least_squares"`` or ``"nelder"``.
        Defaults to ``"leastsq"`` (Levenberg-Marquardt). Its numerical derivatives use steps relative to each
        parameter's value, so a parameter that lands almost exactly on zero (e.g. a band centre at normal emission
        in a sequential fit) can freeze for the following slices; ``"least_squares"`` does not have this problem.
    fit_kws: dict, optional
        Options for the fitting method, passed to :meth:`lmfit.model.Model.fit`.

    Returns
    -------
    xarray.DataSet
        A DataSet containing the best-fit parameters, their uncertainties, and the :class:`lmfit.ModelResult` object,
        in the order of the data (computed, for lazily loaded data). Slices whose fit fails (e.g. too few points after masking) are NaN, with a
        warning; if every slice fails, the error is raised.
    """
    per_slice = isinstance(params, xr.DataArray)
    template = params.values.flat[0] if per_slice else params
    n_params = len(template)
    failures = []

    def fit_func(y, x, initial_params):
        result = fit_slice(y, x, initial_params)
        for callback in _slice_callbacks:
            callback()
        return result

    def fit_slice(y, x, initial_params):
        try:
            result = model.fit(
                y, params=initial_params, x=x, method=method, fit_kws=fit_kws
            )
        except Exception as e:
            failures.append(e)
            return np.array([np.nan] * (2 * n_params) + [None], dtype=object)
        best_values = np.array([result.params[param].value for param in result.params])
        uncertainties = np.array(
            [
                (
                    result.params[param].stderr
                    if result.params[param].stderr is not None
                    else np.nan
                )
                for param in result.params
            ]
        )
        return np.concatenate([best_values, uncertainties, [result]])

    # Dequantify the data array
    data_array = data_array.pint.dequantify()

    # Check independent_var is a valid dimension if supplied and set if None
    if independent_var is not None:
        if independent_var not in data_array.dims:
            raise ValueError(
                f"Independent variable {independent_var} is not a valid dimension of the data array."
                f"Expected one of {data_array.dims}"
            )
    else:
        if data_array.ndim != 1:
            raise ValueError(
                "Data array has multiple dimensions. Please specify the independent variable using the "
                "`independent_var` argument."
            )
        else:
            independent_var = data_array.dims[0]
    if per_slice and independent_var in params.dims:
        raise ValueError(
            "Per-slice `params` must not vary along the independent variable."
        )

    seq_dims = [sequential_dim] if isinstance(sequential_dim, str) else sequential_dim
    if seq_dims is not None:
        seq_dims = list(seq_dims)
        allowed = [d for d in data_array.dims if d != independent_var]
        if (
            not seq_dims
            or len(set(seq_dims)) < len(seq_dims)
            or not set(seq_dims) <= set(allowed)
        ):
            raise ValueError(
                f"`sequential_dim` should be one or more different dimensions other than the "
                f"independent variable, from {allowed}."
            )
    if data_array.ndim > 2 and sequential and not per_slice and seq_dims is None:
        sequential = False
        analysis_warning(
            "Sequential fitting of data with more than two dimensions needs `sequential_dim`. "
            "Defaulting to non-sequential.",
            title="Analysis info",
            warn_type="info",
        )
    sequential = sequential and data_array.ndim >= 2 and not per_slice
    if sequential_start is not None and not sequential:
        raise ValueError("`sequential_start` applies only to a sequential fit.")

    def fit_outwards(data, dims, params, starts, progress):
        """Fit along ``dims[0]`` from its start slice, each slice from its neighbour's fit.

        With further ``dims``, each slice along ``dims[0]`` is fitted outwards along
        those in turn, from its start, which is seeded by the neighbouring slice's fit
        there: every position starts from a fitted neighbour.
        """
        seq_dim, rest = dims[0], dims[1:]
        n, start = data.sizes[seq_dim], starts[seq_dim]
        # Fit from the start slice to the end, then from the start back to the beginning
        order = list(range(start, n)) + list(range(start - 1, -1, -1))
        fit_results = {}
        start_params = params
        quiet = not progress or bool(_slice_callbacks)  # shown elsewhere
        for i in tqdm(order, desc="Fitting", disable=quiet):
            if i == start - 1:
                params = start_params
            piece = data.isel({seq_dim: i})
            if rest:
                results_subset = fit_outwards(piece, rest, params, starts, False)
                at_start = results_subset.isel({d: starts[d] for d in rest})
            else:
                results_subset = at_start = xr.apply_ufunc(
                    fit_func,
                    piece,
                    data.coords[independent_var],
                    kwargs={"initial_params": params},
                    input_core_dims=[[independent_var], [independent_var]],
                    output_core_dims=[["fit_params"]],
                    vectorize=True,
                    output_dtypes=[object],
                    keep_attrs=False,
                )
            fit_results[i] = results_subset

            # Update the initial parameters for the next iteration (unless this slice failed)
            model_result = at_start.isel(fit_params=-1).item()
            if model_result is not None:
                params = model_result.params
                if i == start:
                    start_params = params
        # Concatenate the results along the sequential dimension, in the order of the data
        return xr.concat([fit_results[i] for i in range(n)], dim=seq_dim)

    # Sequential fitting, updating params each iteration
    if sequential:
        if isinstance(data_array.data, da.array.core.Array):
            raise ValueError(
                "Dask arrays are not supported for sequential fitting. Either set `sequential=False` or load your "
                "data into memory first with ``.compute()``"
            )
        seq_dims = seq_dims or [next(d for d in data_array.dims if d != independent_var)]
        if sequential_start is not None:
            if reverse_sequential_fit_order:
                raise ValueError(
                    "Use either `sequential_start` or `reverse_sequential_fit_order`, not both."
                )
            if not set(sequential_start) <= set(seq_dims):
                raise ValueError(
                    f"`sequential_start` should be a dict with keys among {seq_dims} (the "
                    f"sequential dimensions)."
                )
        starts = {}
        for d in seq_dims:
            if sequential_start is not None and d in sequential_start:
                coord = data_array[d].values
                starts[d] = int(np.argmin(np.abs(coord - float(sequential_start[d]))))
            else:
                starts[d] = (
                    data_array.sizes[d] - 1 if reverse_sequential_fit_order else 0
                )
        others = [
            d for d in data_array.dims if d != independent_var and d not in seq_dims
        ]
        if not others:
            results = fit_outwards(data_array, seq_dims, params, starts, progress=True)
        else:  # separately at every position of the other dimensions
            shape = [data_array.sizes[d] for d in others]
            pieces = np.empty(shape, dtype=object)
            positions = list(np.ndindex(*shape))
            quiet = bool(_slice_callbacks)
            for index in tqdm(positions, desc="Fitting positions", disable=quiet):
                position = data_array.isel(dict(zip(others, index, strict=True)))
                pieces[index] = fit_outwards(
                    position, seq_dims, params, starts, progress=False
                )
            results = xr.combine_nested(pieces.tolist(), concat_dim=others)
    else:
        # Apply the fitting function across all dimensions except the independent variable
        args = [data_array, data_array.coords[independent_var]]
        core_dims = [[independent_var], [independent_var]]
        kwargs = {}
        if per_slice:
            if isinstance(data_array.data, da.array.core.Array):
                # dask cannot choose chunks for an object array: match the data's
                params = params.chunk({d: data_array.chunksizes[d] for d in params.dims})
            args.append(params)
            core_dims.append([])
        else:
            kwargs["initial_params"] = params
        results = xr.apply_ufunc(
            fit_func,
            *args,
            kwargs=kwargs,
            input_core_dims=core_dims,
            output_core_dims=[["fit_params"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[object],
            dask_gufunc_kwargs={
                "output_sizes": {"fit_params": n_params * 2 + 1},
                "allow_rechunk": True,
            },
            keep_attrs=False,
        )

    if isinstance(results.data, da.array.core.Array):
        results = results.compute()  # fits in parallel; failures are known only after

    if failures:
        n_slices = results.size // (2 * n_params + 1)
        if len(failures) >= n_slices:
            raise failures[0]
        analysis_warning(
            f"The fit failed for {len(failures)} of {n_slices} slices, which are NaN in the result. "
            f"First error: {failures[0]}",
            title="Analysis warning",
            warn_type="warning",
        )

    # Create parameter names, adding "_stderr" for uncertainties, and "model_result" for the serialized data
    param_names = list(template.keys())
    all_param_names = (
        param_names + [f"{name}_stderr" for name in param_names] + ["fit_model"]
    )

    # Add the parameter names to the dataarray
    results = results.assign_coords({"fit_params": ("fit_params", all_param_names)})

    # Parse these as a dataset
    results_ds = xr.Dataset()

    # Iterate over all_param_names and assign each corresponding value from results to the new dataset,
    # ensuring dtype of float if not the fit model
    for i, param_name in enumerate(all_param_names):
        data_var = results.isel(fit_params=i).drop_vars("fit_params")
        if param_name != "fit_model":
            data_var = data_var.astype(np.float64)
        results_ds[param_name] = data_var

    results_ds.attrs["independent_var"] = independent_var
    return results_ds


def interpolate_keyframes(x, positions, values, bounds=(-np.inf, np.inf)):
    """Values at ``x``, linear between keyframes and extrapolated linearly beyond them.

    Beyond the first and last keyframes the line through the two nearest continues;
    the result is kept within ``bounds`` (e.g. a parameter's min and max).
    """
    order = np.argsort(positions)
    xs = np.asarray(positions, dtype=float)[order]
    ys = np.asarray(values, dtype=float)[order]
    x = np.asarray(x, dtype=float)
    out = np.interp(x, xs, ys)
    if len(xs) > 1:
        low, high = x < xs[0], x > xs[-1]
        out[low] = ys[0] + (x[low] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
        out[high] = ys[-1] + (x[high] - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return np.clip(out, *bounds)


def interpolate_keyframes_nd(points, positions, values, bounds=(-np.inf, np.inf)):
    """Values at ``points`` (one row per point), interpolated between keyframes in several dimensions.

    Linear between the keyframes (by triangulation) and the nearest keyframe's value outside them; with
    keyframes along a line (e.g. only two), linear along it (extrapolated as by `interpolate_keyframes`)
    and constant across it. The result is kept within ``bounds``.
    """
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    points = np.asarray(points, dtype=float)
    positions = np.asarray(positions, dtype=float)
    values = np.asarray(values, dtype=float)
    # Scale each dimension by its extent, so that "nearest" does not depend on the units
    scale = np.ptp(points, axis=0)
    scale[scale == 0] = 1
    points, positions = points / scale, positions / scale
    centred = positions - positions.mean(axis=0)
    rank = np.linalg.matrix_rank(centred) if len(positions) > 1 else 0
    if rank == 0:  # one keyframe (or all at the same place)
        out = np.full(len(points), values.mean())
    elif rank == 1:  # along a line
        direction = np.linalg.svd(centred)[2][0]
        out = interpolate_keyframes(points @ direction, positions @ direction, values)
    elif rank == points.shape[1]:
        out = LinearNDInterpolator(positions, values)(points)
        outside = np.isnan(out)
        out[outside] = NearestNDInterpolator(positions, values)(points[outside])
    else:  # shortcut: e.g. coplanar keyframes in 3D; interpolate in their subspace if needed
        out = NearestNDInterpolator(positions, values)(points)
    return np.clip(out, *bounds)


def keyframe_params(params, keyframes, coord):
    """Per-slice starting parameters, interpolated linearly between keyframes.

    Use with :func:`fit` to give each slice of 2D data its own starting values, e.g. to follow a dispersing band,
    and fit all slices independently (in parallel for lazily loaded data). Keyframes can also be set at
    positions in several dimensions, e.g. across a spatial map.

    Parameters
    ----------
    params : lmfit.Parameters
        Parameters for the model, giving bounds, vary, constraints, and the values of any parameter not in the
        keyframes.
    keyframes : dict
        ``{coord_value: {param_name: value}}``: the starting values at a few slices. Values are interpolated
        linearly between keyframes and extrapolated linearly beyond the first and last ones, within each
        parameter's bounds. Constrained parameters are set by their expressions. For several coordinates, the
        keys are tuples of positions, in the order of ``coord``; values are then interpolated between the
        keyframes (by triangulation), take the nearest keyframe's values outside them, and with keyframes along
        a line (e.g. two), vary along it only (see :func:`interpolate_keyframes_nd`).
    coord : xarray.DataArray or list of xarray.DataArray
        The 1D co-ordinate of the non-independent dimension, e.g. ``data["eV"]``, or several, e.g.
        ``[data["x1"], data["x2"]]`` for a spatial map.

    Returns
    -------
    xarray.DataArray
        :class:`lmfit.Parameters` along ``coord`` (or over all of them), to pass as ``params`` to :func:`fit`.

    Examples
    --------
    Example usage is as follows::

        params = model.make_params()  # ... set bounds etc.
        keyframes = {
            105.02: {"p0_center": 3.1, "p0_sigma": 0.2},
            104.90: {"p0_center": 4.5, "p0_sigma": 0.3},
        }
        params_per_slice = keyframe_params(params, keyframes, data["eV"])
        fit_result = data.fit(model, params_per_slice, independent_var="theta_par")

        # Across a spatial map, from keyframes at three positions (x1, x2)
        keyframes = {
            (-650, 1855): {"p0_center": 75.2},
            (-638, 1855): {"p0_center": 75.4},
            (-644, 1868): {"p0_center": 75.3},
        }
        params_per_position = keyframe_params(params, keyframes, [data["x1"], data["x2"]])
        fit_result = data.fit(model, params_per_position, independent_var="eV")
    """
    coords = [coord] if isinstance(coord, xr.DataArray) else list(coord)
    grids = np.meshgrid(
        *(np.asarray(c.values, dtype=float) for c in coords), indexing="ij"
    )
    points = np.stack([g.ravel() for g in grids], axis=-1)
    names = {name for frame in keyframes.values() for name in frame}
    values = {}  # parameter -> its starting value at each slice
    for name in names:
        if params[name].expr:
            continue  # set by its expression
        known = [
            (np.atleast_1d(k).astype(float), f[name])
            for k, f in keyframes.items()
            if name in f
        ]
        positions, ys = zip(*known, strict=True)
        bounds = (params[name].min, params[name].max)
        if len(coords) == 1:
            values[name] = interpolate_keyframes(
                points[:, 0], [p[0] for p in positions], ys, bounds
            )
        else:
            values[name] = interpolate_keyframes_nd(points, positions, ys, bounds)
    per_slice = np.empty(len(points), dtype=object)
    for i in range(len(points)):
        slice_params = params.copy()
        for name, v in values.items():
            slice_params[name].set(value=float(v[i]))
        per_slice[i] = slice_params
    shape = [c.size for c in coords]
    return xr.DataArray(
        per_slice.reshape(shape),
        coords={c.name: c.values for c in coords},
        dims=[c.name for c in coords],
    )


def fit_gold(data, EF_correction_type="poly4", **kwargs):
    """
    Helper function for fitting a gold reference scan to a standard LinearDosFermiModel with parameters:
    - Fermi level (EF)
    - Temperature (T)
    - DOS slope (dos_slope)
    - DOS intercept (dos_intercept)
    - Background slope (bg_slope)
    - Background intercept (bg_intercept)
    - Gaussian convolution (sigma_conv).

    Parameters
    ----------
    data_array : xarray.DataArray
        The gold reference data to fit.

    EF_correction_type : str, optional
        The type of Fermi level correction to determine for 2D data. Options are:
        - 'poly4' (default): Fit a 4th order polynomial to the extracted Fermi level from all slices along the
        non-independent dimension.
        - 'poly3': Fit a 3rd order polynomial to the extracted Fermi level values.
        - 'quadratic': Fit a quadratic to the extracted Fermi level values.
        - 'linear': Fit a linear function to the extracted Fermi level values.
        - 'average': Average the extracted Fermi level values from all slices

    **kwargs : optional
        Additional keyword arguments to initialise paramaeter values

    Returns
    -------
    xarray.DataSet
        A DataSet containing the best-fit parameters, their uncertainties, and the :class:`lmfit.ModelResult` object.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Load the gold reference data
        gold_data = pks.load(gold_scan)

        # Fit the gold reference data, initialising the background slope to 0
        gold_fit = pks.fit_gold(gold_data, bg_slope=0)

    """
    data = data.pint.dequantify()
    if data.ndim > 2:
        raise ValueError("Expected 1D or 2D DataArray to be supplied.")
    if "eV" not in data.dims:
        raise ValueError("Supplied data must include a dimension of 'eV'")

    gold_model = LinearDosFermiModel()
    if data.ndim == 1:
        params = gold_model.guess(data, **kwargs)
        fit_result = data.fit(gold_model, params)
        fit_result.plot_fit(show_components=False)
        results_text = (
            f"Fermi energy: {str(np.round(fit_result['EF'].data, 3))} ± "
            f"{str(np.round(fit_result['EF_stderr'].data, 3))} eV,  "
            f"Resolution: {str(np.round(fit_result['sigma_conv'].data, 3))} ± "
            f"{str(np.round(fit_result['sigma_conv_stderr'].data, 3))} eV"
        )
        fit_result.attrs["EF_correction"] = float(fit_result["EF"])

    elif data.ndim == 2:
        other_dim = list(set(data.dims) - set(["eV"]))[0]
        first_slice = data.isel({other_dim: 0})
        params = gold_model.guess(first_slice, **kwargs)
        fit_result = data.fit(gold_model, params, independent_var="eV")

        # Fit the Fermi level correction
        if EF_correction_type == "poly4":
            _order = 4
        elif EF_correction_type == "poly3":
            _order = 3
        elif EF_correction_type == "quadratic":
            _order = 2
        elif EF_correction_type == "linear":
            _order = 1
        elif EF_correction_type == "average":
            _order = 0
        EF_correction_fit = fit_result["EF"].quick_fit.poly(_order)

        if EF_correction_type == "average":
            EF_correction = float(EF_correction_fit["c0"])
            results_text = (
                f"Average Fermi level correction: {np.round(EF_correction, 3)}"
            )
        else:
            EF_correction = {
                f"c{i}": float(EF_correction_fit[f"c{i}"]) for i in range(_order + 1)
            }
            results_text = (
                f"Polynomial Fermi level correction (order {_order}): "
                + ", ".join(
                    [f"{key}: {np.round(val, 6)}" for key, val in EF_correction.items()]
                )
            )

        fit_result.attrs["EF_correction"] = EF_correction
        res_av = np.round(fit_result["sigma_conv"].mean().data, 3)
        results_text += f";   Average resolution: {res_av} eV"

        # Make some plots
        fig = plt.figure(figsize=(8, 5))
        gs = fig.add_gridspec(3, 2, width_ratios=[1, 1], height_ratios=[1, 2, 2])
        ax1 = fig.add_subplot(gs[:, 0])
        data.plot(ax=ax1, add_colorbar=False)
        fit_result["EF"].plot(ax=ax1)
        ax1.set_ylabel("eV")

        ax2 = fig.add_subplot(gs[0, 1])
        EF_correction_fit.fit_model.data[()].plot_residuals(ax=ax2)
        ax2.xaxis.set_visible(False)
        ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)
        EF_correction_fit.fit_model.data[()].plot_fit(ax=ax3)
        ax3.xaxis.set_visible(False)
        ax3.set_title("")
        ax3.set_ylabel("Fermi level (eV)")
        ax4 = fig.add_subplot(gs[2, 1], sharex=ax2)
        fit_result["sigma_conv"].plot(ax=ax4)
        ax4.set_title("Resolution")
        ax4.axhline(res_av, color="r", ls="--")

        plt.tight_layout()
        plt.show()

    analysis_warning(results_text, "success", "Au fitting results")
    return fit_result


def _estimate_EF(y, x):
    """
    Estimate the Fermi level from the first negative peak in the first derivative of the data.

    Parameters
    ----------
    y : numpy.ndarray
        The data array to estimate the Fermi level from.
    x : numpy.ndarray
        The corresponding x-axis values.

    Returns
    -------
    float
        The estimated Fermi level.
    """

    def noise_level(y):
        # Calculate the average of nearest neighbour differences to evaluate the noise level of a signal
        NNdist = [abs(y[i] - y[i - 1]) for i in range(1, len(y))]
        noise = np.average(NNdist)
        return noise

    # Smooth the data and compute its derivative
    sigma_px = 0.01 / (abs(x[-1] - x[0]) / len(x))
    deriv = np.gradient(gaussian_filter1d(y, sigma=sigma_px), x)
    y_filtered = -gaussian_filter1d(deriv, 2)
    noise = noise_level(y_filtered)

    # Find all the peaks with prominence >= 2.5 * noise level and with width at least 3 points
    peaks_index, _ = find_peaks(y_filtered, prominence=noise * 2.5, width=3)
    EF = np.round(x[peaks_index].max(), 3)  # Estimated EF
    return EF


def estimate_EF(da):
    """Make an approximate guess for the Fermi level from the corresponding peak in the derivative of the data.

    :::{warning}
    This is only a very approximate method for use in making estiamtes to feed into fit functions and GUIs etc.
    It should not be used as a true determination of the Fermi level.
    :::

    Parameters
    ----------
    data: xarray.DataArray
        The data to estimate the Fermi level from.

    Returns
    -------
    float
        The estimated Fermi level.
    """
    if "eV" not in da.dims:
        raise ValueError("Data must have an 'eV' dimension to estimate the Fermi level.")

    # Check for an hv scan
    if "hv" in da.dims and "kinetic" in da.metadata.analyser.scan.eV_type.lower():
        # Iterate through the photon energies and estimate at each
        EF_values = []
        for hv in da.hv.data:
            data_hv = da.disp_from_hv(hv=hv)
            EF = _estimate_EF(data_hv.DOS().fillna(0).data, data_hv.eV.data)
            EF_values.append(EF)
        EF_data = xr.DataArray(EF_values, dims=["hv"], coords={"hv": da.hv.data})
        # Fit the result to a 2nd order polynomial
        fit_order = 3
        fit_result = EF_data.quick_fit.poly(fit_order)
        fit_model = fit_result.fit_model.data[()]
        params = {
            f"c{i}": f"{fit_model.params[f'c{i}'].value:.5f}"
            for i in range(fit_order + 1)
        }
        analysis_warning(
            f"Estimated Fermi level correction across the photon energy range via an order {fit_order} polynomial fit as {params}",
            "info",
            "Analysis info",
        )
        fit_result.plot_fit(ylabel="$E_\\mathrm{F}$ (eV)", xlabel="$h\\nu$ (eV)")
        # Back-calculate the Fermi level from the fit at each photon energy
        EF_values_out = fit_model.eval(x=EF_data.hv.data)
        return EF_values_out
    else:
        try:
            return _estimate_EF(da.DOS().fillna(0).pint.dequantify().data, da.eV.data)
        except Exception:
            return None


def save_fit(fit_result, filename):
    """
    Save the results of a fit.

    Parameters
    ----------
    fit_result : xarray.DataSet
        The results of the fit to save.
    filename : str
        The name of the file to save the fit results to.

    Returns
    -------
    None
    """
    result_as_dict = fit_result.to_dict()
    with open(filename, "wb") as f:
        dill.dump(result_as_dict, f, protocol=-1)


def load_fit(filename):
    """
    Load the results of a fit from a netCDF file.

    Parameters
    ----------
    filename : str
        The name of the file to load the fit results from.

    Returns
    -------
    xarray.DataSet
        The results of the fit.
    """
    with open(filename, "rb") as f:
        result_as_dict = dill.load(f)
    return xr.Dataset.from_dict(result_as_dict)
