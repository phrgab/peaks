"""Methods for numba-accelerated bilinear and trilinear interpolation."""

import threading
from functools import partial

import numba
import numpy as np
from numba import njit, prange, types
from numba.extending import overload

PARALLEL_MODE = True


@njit
def _lower_idx(coords, x):
    """Index of the grid point below x (general grid); x exactly on coords[0] is in range."""
    i = np.searchsorted(coords, x) - 1
    if i == -1 and x == coords[0]:
        i = 0
    return i


@njit
def _lower_idx_rectilinear(x, x0, step, n):
    """Index of the grid point below x (linearly spaced grid); points within 1e-9 px of either edge are in range."""
    f = (x - x0) / step
    # floor, not int(): int() truncates towards zero, so points just below x0 would be extrapolated
    i = int(np.floor(f))
    if i == n - 1 and f - i < 1e-9:
        i = n - 2
    elif i == -1 and f > -1e-9:
        i = 0
    return i


def _result_dtype(orig_values):
    """Dtype of interpolated `orig_values`: float32 for float32 data, otherwise float64."""
    return np.float32 if orig_values.dtype == np.float32 else np.float64


def _empty_result(n_points, orig_values):
    """Empty 1D result array: float32 for float32 `orig_values`, otherwise float64."""
    return np.empty(n_points, _result_dtype(orig_values))


@overload(_empty_result)
def _empty_result_numba(n_points, orig_values):
    # Keep float32 data as float32 (halves the output size); integers must be promoted to hold NaN
    dtype = np.float32 if orig_values.dtype == types.float32 else np.float64
    return lambda n_points, orig_values: np.empty(n_points, dtype)


def _dask_interp_kwargs(data, **output_sizes):
    """Keywords for `xr.apply_ufunc` so the interpolators accept dask-backed `data`.

    `output_sizes` gives the new length of each output core dimension whose size changes: dask needs these (and the
    output dtype) up front, where numpy input does not.
    """
    return {
        "output_dtypes": [_result_dtype(data)],
        "dask_gufunc_kwargs": {"output_sizes": output_sizes, "allow_rechunk": True},
    }


_numba_lock = threading.Lock()


def _run_sharing_numba_threads(fn, *args, **kwargs):
    try:
        workqueue = numba.threading_layer() == "workqueue"
    except ValueError:  # no parallel function has run yet, so the layer is not known
        workqueue = True
    # numba's workqueue layer aborts the process on concurrent calls, so they must queue there
    has_lock = _numba_lock.acquire(blocking=workqueue)
    num_threads = numba.get_num_threads()
    try:
        if not has_lock:
            numba.set_num_threads(1)
        return fn(*args, **kwargs)
    finally:
        numba.set_num_threads(num_threads)
        if has_lock:
            _numba_lock.release()


def _dask_safe(fn):
    """Wrap a numba-parallel `fn` for `xr.apply_ufunc`, where dask may call it from several threads at once.

    One call at a time keeps all the numba threads; calls made while it runs use a single thread each, leaving the
    parallelism to dask rather than oversubscribing the cores.
    """
    return partial(_run_sharing_numba_threads, fn)


def _is_linearly_spaced(array, tol=1e-8):
    """
    Check if a numpy array is linearly spaced within some numerical precision.

    Parameters
    ----------
    array : np.ndarray
        The input array to check.
    tol : float
        The numerical tolerance for checking linear spacing.

    Returns
    -------
    bool
        True if the array is linearly spaced within the given tolerance, False otherwise.
    """
    if len(array) < 2:
        return True

    # Calculate the differences between consecutive elements
    diffs = np.diff(array)

    # Check if all differences are approximately equal within the given tolerance
    return np.all(np.abs(diffs - diffs[0]) <= tol)


@njit(parallel=PARALLEL_MODE, cache=True)
def _fast_linear_interpolate(desired_pos, orig_coords, orig_values):
    """
    Perform numba-accelerated linear interpolation on a 1D array of values.

    Parameters
    ----------
    desired_pos : np.ndarray
        The desired positions for interpolation.
    orig_coords : np.ndarray
        The original coordinates. These should be monotonic but need not be linearly spaced.
    orig_values : np.ndarray
        The values at the original coordinates.

    Returns
    -------
    np.ndarray
        The interpolated values at the desired positions.
    """
    # Check if the original coordinates are decreasing and reverse them if necessary
    if orig_coords[0] > orig_coords[-1]:
        orig_coords = orig_coords[::-1]
        orig_values = orig_values[::-1]

    # Flatten the desired positions
    desired_pos = desired_pos.flatten()
    n_points = desired_pos.size
    result = _empty_result(n_points, orig_values)

    for idx in prange(n_points):
        x = desired_pos[idx]

        # Find the indices of the grid points surrounding x
        x1_idx = _lower_idx(orig_coords, x)
        x2_idx = x1_idx + 1

        # Boundary check to ensure we do not go out of bounds
        if x1_idx < 0 or x2_idx >= len(orig_coords):
            result[idx] = np.nan
            continue

        # Coordinates for surrounding points
        x1 = orig_coords[x1_idx]
        x2 = orig_coords[x2_idx]

        # Values at surrounding points
        Q1 = orig_values[x1_idx]
        Q2 = orig_values[x2_idx]

        # Perform linear interpolation
        result[idx] = (Q1 * (x2 - x) + Q2 * (x - x1)) / (x2 - x1)

    return result


@njit(parallel=PARALLEL_MODE, cache=True)
def _fast_linear_interpolate_rectilinear(desired_pos, orig_coords, orig_values):
    """
    Perform numba-accelerated linear interpolation on a 1D array of values assuming a linearly spaced input grid.

    Parameters
    ----------
    desired_pos : np.ndarray
        The desired positions for interpolation.
    orig_coords : np.ndarray
        The original coordinates. These must be linearly spaced.
    orig_values : np.ndarray
        The values at the original coordinates.

    Returns
    -------
    np.ndarray
        The interpolated values at the desired positions.
    """
    # Check if the original coordinates are decreasing and reverse them if necessary
    if orig_coords[0] > orig_coords[-1]:
        orig_coords = orig_coords[::-1]
        orig_values = orig_values[::-1]

    # Flatten the desired positions
    desired_pos = desired_pos.flatten()
    n_points = desired_pos.size
    result = _empty_result(n_points, orig_values)

    # Calculate the step size
    step = (orig_coords[-1] - orig_coords[0]) / (len(orig_coords) - 1)

    for idx in prange(n_points):
        x = desired_pos[idx]

        # Calculate the indices of the grid points surrounding x
        x1_idx = _lower_idx_rectilinear(x, orig_coords[0], step, len(orig_coords))
        x2_idx = x1_idx + 1

        # Boundary check to ensure we do not go out of bounds
        if x1_idx < 0 or x2_idx >= len(orig_coords):
            result[idx] = np.nan
            continue

        # Coordinates for surrounding points
        x1 = orig_coords[x1_idx]
        x2 = orig_coords[x2_idx]

        # Values at surrounding points
        Q1 = orig_values[x1_idx]
        Q2 = orig_values[x2_idx]

        # Perform linear interpolation
        result[idx] = (Q1 * (x2 - x) + Q2 * (x - x1)) / (x2 - x1)

    return result


@njit(parallel=PARALLEL_MODE, cache=True)
def _fast_bilinear_interpolate(
    desired_pos_dim0,
    desired_pos_dim1,
    orig_coords_dim0,
    orig_coords_dim1,
    orig_values,
):
    """
    Perform numba-accelerated bilinear interpolation on a 2D grid of values.

    Parameters
    ----------
    desired_pos_dim0 : np.ndarray
        The desired positions along the first dimension.
    desired_pos_dim1 : np.ndarray
        The desired positions along the second dimension.
        Should have the same shape as `desired_pos_dim0`.
    orig_coords_dim0 : np.ndarray
        The original coordinates along the first dimension.
        These should be monotonic but need not be linearly spaced.
    orig_coords_dim1 : np.ndarray
        The original coordinates along the second dimension.
        These should be monotonic but need not be linearly spaced.
    orig_values : np.ndarray
        The values at the original grid points.

    Returns
    -------
    np.ndarray
        The interpolated values at the desired positions.
    """
    # Check if the original coordinates are decreasing and reverse them if necessary
    if orig_coords_dim0[0] > orig_coords_dim0[-1]:
        orig_coords_dim0 = orig_coords_dim0[::-1]
        orig_values = orig_values[::-1, :]
    if orig_coords_dim1[0] > orig_coords_dim1[-1]:
        orig_coords_dim1 = orig_coords_dim1[::-1]
        orig_values = orig_values[:, ::-1]

    # Flatten the desired positions
    desired_shape = desired_pos_dim0.shape  # Store for later
    desired_pos_dim0 = desired_pos_dim0.flatten()
    desired_pos_dim1 = desired_pos_dim1.flatten()

    n_points = desired_pos_dim0.size
    result = _empty_result(n_points, orig_values)

    for idx in prange(n_points):
        x = desired_pos_dim0[idx]
        y = desired_pos_dim1[idx]

        # Find the indices of the grid points surrounding (x, y)
        x1_idx = _lower_idx(orig_coords_dim0, x)
        x2_idx = x1_idx + 1
        y1_idx = _lower_idx(orig_coords_dim1, y)
        y2_idx = y1_idx + 1

        # Boundary check to ensure we do not go out of bounds
        if (
            x1_idx < 0
            or x2_idx >= len(orig_coords_dim0)
            or y1_idx < 0
            or y2_idx >= len(orig_coords_dim1)
        ):
            result[idx] = np.nan
            continue

        # Coordinates for surrounding points
        x1 = orig_coords_dim0[x1_idx]
        x2 = orig_coords_dim0[x2_idx]
        y1 = orig_coords_dim1[y1_idx]
        y2 = orig_coords_dim1[y2_idx]

        # Values at surrounding points
        Q11 = orig_values[x1_idx, y1_idx]
        Q12 = orig_values[x1_idx, y2_idx]
        Q21 = orig_values[x2_idx, y1_idx]
        Q22 = orig_values[x2_idx, y2_idx]

        # Perform bilinear interpolation
        result[idx] = (
            Q11 * (x2 - x) * (y2 - y)
            + Q21 * (x - x1) * (y2 - y)
            + Q12 * (x2 - x) * (y - y1)
            + Q22 * (x - x1) * (y - y1)
        ) / ((x2 - x1) * (y2 - y1))

    return result.reshape(desired_shape)


@njit(parallel=PARALLEL_MODE, cache=True)
def _fast_bilinear_interpolate_rectilinear(
    desired_pos_dim0,
    desired_pos_dim1,
    orig_coords_dim0,
    orig_coords_dim1,
    orig_values,
):
    """
    Perform numba-accelerated bilinear interpolation on a rectilinear 2D grid of values.

    Parameters
    ----------
    desired_pos_dim0 : np.ndarray
        The desired positions along the first dimension.
    desired_pos_dim1 : np.ndarray
        The desired positions along the second dimension.
        Should have the same shape as `desired_pos_dim0`.
    orig_coords_dim0 : np.ndarray
        The original coordinates along the first dimension.
        These must be linearly spaced.
    orig_coords_dim1 : np.ndarray
        The original coordinates along the second dimension.
        These must be linearly spaced.
    orig_values : np.ndarray
        The values at the original grid points.

    Returns
    -------
    np.ndarray
        The interpolated values at the desired positions.
    """
    # Check if the original coordinates are decreasing and reverse them if necessary
    if orig_coords_dim0[0] > orig_coords_dim0[-1]:
        orig_coords_dim0 = orig_coords_dim0[::-1]
        orig_values = orig_values[::-1, :]
    if orig_coords_dim1[0] > orig_coords_dim1[-1]:
        orig_coords_dim1 = orig_coords_dim1[::-1]
        orig_values = orig_values[:, ::-1]

    # Flatten the desired positions
    desired_shape = desired_pos_dim0.shape  # Store for later
    desired_pos_dim0 = desired_pos_dim0.flatten()
    desired_pos_dim1 = desired_pos_dim1.flatten()

    n_points = desired_pos_dim0.size
    result = _empty_result(n_points, orig_values)

    # Calculate the step sizes
    step_dim0 = (orig_coords_dim0[-1] - orig_coords_dim0[0]) / (
        len(orig_coords_dim0) - 1
    )
    step_dim1 = (orig_coords_dim1[-1] - orig_coords_dim1[0]) / (
        len(orig_coords_dim1) - 1
    )

    for idx in prange(n_points):
        x = desired_pos_dim0[idx]
        y = desired_pos_dim1[idx]

        # Calculate the indices of the grid points surrounding (x, y)
        x1_idx = _lower_idx_rectilinear(
            x, orig_coords_dim0[0], step_dim0, len(orig_coords_dim0)
        )
        x2_idx = x1_idx + 1
        y1_idx = _lower_idx_rectilinear(
            y, orig_coords_dim1[0], step_dim1, len(orig_coords_dim1)
        )
        y2_idx = y1_idx + 1

        # Boundary check to ensure we do not go out of bounds
        if (
            x1_idx < 0
            or x2_idx >= len(orig_coords_dim0)
            or y1_idx < 0
            or y2_idx >= len(orig_coords_dim1)
        ):
            result[idx] = np.nan
            continue

        # Coordinates for surrounding points
        x1 = orig_coords_dim0[x1_idx]
        x2 = orig_coords_dim0[x2_idx]
        y1 = orig_coords_dim1[y1_idx]
        y2 = orig_coords_dim1[y2_idx]

        # Values at surrounding points
        Q11 = orig_values[x1_idx, y1_idx]
        Q12 = orig_values[x1_idx, y2_idx]
        Q21 = orig_values[x2_idx, y1_idx]
        Q22 = orig_values[x2_idx, y2_idx]

        # Perform bilinear interpolation
        result[idx] = (
            Q11 * (x2 - x) * (y2 - y)
            + Q21 * (x - x1) * (y2 - y)
            + Q12 * (x2 - x) * (y - y1)
            + Q22 * (x - x1) * (y - y1)
        ) / ((x2 - x1) * (y2 - y1))

    return result.reshape(desired_shape)


@njit(parallel=PARALLEL_MODE, cache=True)
def _fast_trilinear_interpolate(
    desired_pos_dim0,
    desired_pos_dim1,
    desired_pos_dim2,
    orig_coords_dim0,
    orig_coords_dim1,
    orig_coords_dim2,
    orig_values,
    progress_proxy=None,
):
    """
    Perform numba-accelerated trilinear interpolation on a 3D grid of values.

    Parameters
    ----------
    desired_pos_dim0 : np.ndarray
        The desired positions along the first dimension.
    desired_pos_dim1 : np.ndarray
        The desired positions along the second dimension.
        Should have the same shape as `desired_pos_dim0`.
    desired_pos_dim2 : np.ndarray
        The desired positions along the third dimension.
        Should have the same shape as `desired_pos_dim0`.
    orig_coords_dim0 : np.ndarray
        The original coordinates along the first dimension.
        These should be monotonic but need not be linearly spaced.
    orig_coords_dim1 : np.ndarray
        The original coordinates along the second dimension.
        These should be monotonic but need not be linearly spaced.
    orig_coords_dim2 : np.ndarray
        The original coordinates along the third dimension.
        These should be monotonic but need not be linearly spaced.
    orig_values : np.ndarray
        The values at the original grid points.
    progress_proxy : ProgressProxy, optional
        A numba-progress ProgressBar proxy to update the progress of the interpolation.

    Returns
    -------
    np.ndarray
      The interpolated values at the desired positions.
    """
    # Check if the original coordinates are decreasing and reverse them if necessary
    if orig_coords_dim0[0] > orig_coords_dim0[-1]:
        orig_coords_dim0 = orig_coords_dim0[::-1]
        orig_values = orig_values[::-1, :, :]
    if orig_coords_dim1[0] > orig_coords_dim1[-1]:
        orig_coords_dim1 = orig_coords_dim1[::-1]
        orig_values = orig_values[:, ::-1, :]
    if orig_coords_dim2[0] > orig_coords_dim2[-1]:
        orig_coords_dim2 = orig_coords_dim2[::-1]
        orig_values = orig_values[:, :, ::-1]

    # Flatten the desired positions
    desired_shape = desired_pos_dim0.shape  # Store for later
    desired_pos_dim0 = desired_pos_dim0.flatten()
    desired_pos_dim1 = desired_pos_dim1.flatten()
    desired_pos_dim2 = desired_pos_dim2.flatten()

    n_points = desired_pos_dim0.size
    result = _empty_result(n_points, orig_values)

    for idx in prange(n_points):
        if progress_proxy is not None and (idx % 100 == 0 or idx == n_points - 1):
            progress_proxy.update(100)

        x = desired_pos_dim0[idx]
        y = desired_pos_dim1[idx]
        z = desired_pos_dim2[idx]

        # Find the indices of the grid points surrounding (x, y, z)
        x1_idx = _lower_idx(orig_coords_dim0, x)
        x2_idx = x1_idx + 1
        y1_idx = _lower_idx(orig_coords_dim1, y)
        y2_idx = y1_idx + 1
        z1_idx = _lower_idx(orig_coords_dim2, z)
        z2_idx = z1_idx + 1

        # Boundary check to ensure we do not go out of bounds
        if (
            x1_idx < 0
            or x2_idx >= len(orig_coords_dim0)
            or y1_idx < 0
            or y2_idx >= len(orig_coords_dim1)
            or z1_idx < 0
            or z2_idx >= len(orig_coords_dim2)
        ):
            result[idx] = np.nan
            continue

        # Coordinates for surrounding points
        x1 = orig_coords_dim0[x1_idx]
        x2 = orig_coords_dim0[x2_idx]
        y1 = orig_coords_dim1[y1_idx]
        y2 = orig_coords_dim1[y2_idx]
        z1 = orig_coords_dim2[z1_idx]
        z2 = orig_coords_dim2[z2_idx]

        # Values at surrounding points
        Q111 = orig_values[x1_idx, y1_idx, z1_idx]
        Q112 = orig_values[x1_idx, y1_idx, z2_idx]
        Q121 = orig_values[x1_idx, y2_idx, z1_idx]
        Q122 = orig_values[x1_idx, y2_idx, z2_idx]
        Q211 = orig_values[x2_idx, y1_idx, z1_idx]
        Q212 = orig_values[x2_idx, y1_idx, z2_idx]
        Q221 = orig_values[x2_idx, y2_idx, z1_idx]
        Q222 = orig_values[x2_idx, y2_idx, z2_idx]

        # Perform trilinear interpolation
        result[idx] = (
            Q111 * (x2 - x) * (y2 - y) * (z2 - z)
            + Q211 * (x - x1) * (y2 - y) * (z2 - z)
            + Q121 * (x2 - x) * (y - y1) * (z2 - z)
            + Q221 * (x - x1) * (y - y1) * (z2 - z)
            + Q112 * (x2 - x) * (y2 - y) * (z - z1)
            + Q212 * (x - x1) * (y2 - y) * (z - z1)
            + Q122 * (x2 - x) * (y - y1) * (z - z1)
            + Q222 * (x - x1) * (y - y1) * (z - z1)
        ) / ((x2 - x1) * (y2 - y1) * (z2 - z1))

    return result.reshape(desired_shape)


@njit(parallel=PARALLEL_MODE, cache=True)
def _fast_trilinear_interpolate_rectilinear(
    desired_pos_dim0,
    desired_pos_dim1,
    desired_pos_dim2,
    orig_coords_dim0,
    orig_coords_dim1,
    orig_coords_dim2,
    orig_values,
    progress_proxy=None,
):
    """
    Perform numba-accelerated trilinear interpolation on a rectilinear 3D grid of values.

    Parameters
    ----------
    desired_pos_dim0 : np.ndarray
        The desired positions along the first dimension.
    desired_pos_dim1 : np.ndarray
        The desired positions along the second dimension.
        Should have the same shape as `desired_pos_dim0`.
    desired_pos_dim2 : np.ndarray
        The desired positions along the third dimension.
        Should have the same shape as `desired_pos_dim0`.
    orig_coords_dim0 : np.ndarray
        The original coordinates along the first dimension.
        These must be linearly spaced.
    orig_coords_dim1 : np.ndarray
        The original coordinates along the second dimension.
        These must be linearly spaced.
    orig_coords_dim2 : np.ndarray
        The original coordinates along the third dimension.
        These must be linearly spaced.
    orig_values : np.ndarray
        The values at the original grid points.
    progress_proxy : ProgressProxy, optional
        A numba-progress ProgressBar proxy to update the progress of the interpolation.

    Returns
    -------
    np.ndarray
        The interpolated values at the desired positions.
    """
    # Check if the original coordinates are decreasing and reverse them if necessary
    if orig_coords_dim0[0] > orig_coords_dim0[-1]:
        orig_coords_dim0 = orig_coords_dim0[::-1]
        orig_values = orig_values[::-1, :, :]
    if orig_coords_dim1[0] > orig_coords_dim1[-1]:
        orig_coords_dim1 = orig_coords_dim1[::-1]
        orig_values = orig_values[:, ::-1, :]
    if orig_coords_dim2[0] > orig_coords_dim2[-1]:
        orig_coords_dim2 = orig_coords_dim2[::-1]
        orig_values = orig_values[:, :, ::-1]

    # Flatten the desired positions
    desired_shape = desired_pos_dim0.shape  # Store for later
    desired_pos_dim0 = desired_pos_dim0.flatten()
    desired_pos_dim1 = desired_pos_dim1.flatten()
    desired_pos_dim2 = desired_pos_dim2.flatten()

    n_points = desired_pos_dim0.size
    result = _empty_result(n_points, orig_values)

    # Calculate the step sizes
    step_dim0 = (orig_coords_dim0[-1] - orig_coords_dim0[0]) / (
        len(orig_coords_dim0) - 1
    )
    step_dim1 = (orig_coords_dim1[-1] - orig_coords_dim1[0]) / (
        len(orig_coords_dim1) - 1
    )
    step_dim2 = (orig_coords_dim2[-1] - orig_coords_dim2[0]) / (
        len(orig_coords_dim2) - 1
    )

    for idx in prange(n_points):
        if progress_proxy is not None and (idx % 100 == 0 or idx == n_points - 1):
            progress_proxy.update(100)

        x = desired_pos_dim0[idx]
        y = desired_pos_dim1[idx]
        z = desired_pos_dim2[idx]

        # Calculate the indices of the grid points surrounding (x, y, z)
        x1_idx = _lower_idx_rectilinear(
            x, orig_coords_dim0[0], step_dim0, len(orig_coords_dim0)
        )
        x2_idx = x1_idx + 1
        y1_idx = _lower_idx_rectilinear(
            y, orig_coords_dim1[0], step_dim1, len(orig_coords_dim1)
        )
        y2_idx = y1_idx + 1
        z1_idx = _lower_idx_rectilinear(
            z, orig_coords_dim2[0], step_dim2, len(orig_coords_dim2)
        )
        z2_idx = z1_idx + 1

        # Boundary check to ensure we do not go out of bounds
        if (
            x1_idx < 0
            or x2_idx >= len(orig_coords_dim0)
            or y1_idx < 0
            or y2_idx >= len(orig_coords_dim1)
            or z1_idx < 0
            or z2_idx >= len(orig_coords_dim2)
        ):
            result[idx] = np.nan
            continue

        # Coordinates for surrounding points
        x1 = orig_coords_dim0[x1_idx]
        x2 = orig_coords_dim0[x2_idx]
        y1 = orig_coords_dim1[y1_idx]
        y2 = orig_coords_dim1[y2_idx]
        z1 = orig_coords_dim2[z1_idx]
        z2 = orig_coords_dim2[z2_idx]

        # Values at surrounding points
        Q111 = orig_values[x1_idx, y1_idx, z1_idx]
        Q112 = orig_values[x1_idx, y1_idx, z2_idx]
        Q121 = orig_values[x1_idx, y2_idx, z1_idx]
        Q122 = orig_values[x1_idx, y2_idx, z2_idx]
        Q211 = orig_values[x2_idx, y1_idx, z1_idx]
        Q212 = orig_values[x2_idx, y1_idx, z2_idx]
        Q221 = orig_values[x2_idx, y2_idx, z1_idx]
        Q222 = orig_values[x2_idx, y2_idx, z2_idx]

        # Perform trilinear interpolation
        result[idx] = (
            Q111 * (x2 - x) * (y2 - y) * (z2 - z)
            + Q211 * (x - x1) * (y2 - y) * (z2 - z)
            + Q121 * (x2 - x) * (y - y1) * (z2 - z)
            + Q221 * (x - x1) * (y - y1) * (z2 - z)
            + Q112 * (x2 - x) * (y2 - y) * (z - z1)
            + Q212 * (x - x1) * (y2 - y) * (z - z1)
            + Q122 * (x2 - x) * (y - y1) * (z - z1)
            + Q222 * (x - x1) * (y - y1) * (z - z1)
        ) / ((x2 - x1) * (y2 - y1) * (z2 - z1))

    return result.reshape(desired_shape)
