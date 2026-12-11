"""Functions that apply general operations on data."""

from itertools import combinations

import dask.array
import matplotlib.pyplot as plt
import numpy as np
import pint
import pint_xarray
import xarray as xr
from IPython.display import clear_output
from numpy.fft import fft2, fftshift, ifft2, ifftshift
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.filters import apply_hysteresis_threshold
from skimage.registration import phase_cross_correlation

from peaks.core.fitting.models import _shirley_bg
from peaks.core.metadata.base_metadata_models import _replace_model
from peaks.core.metadata.metadata_methods import compare_metadata
from peaks.core.process.fermi_level_correction import _flatten_EF
from peaks.core.utils.datatree_utils import get_list_of_DataArrays_from_DataTree
from peaks.core.utils.interpolation import (
    _dask_interp_kwargs,
    _dask_safe,
    _fast_bilinear_interpolate_rectilinear,
    _fast_linear_interpolate,
)
from peaks.core.utils.misc import (
    analysis_warning,
    dequantify,
    dequantify_quantify_wrapper,
    read_only_result,
)

ureg = pint_xarray.unit_registry


@read_only_result
def norm(data, dim=None, **kwargs):
    """Function to apply a normalisation to data.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be normalised.

    dim : str, optional
         Normalise data by an integrated DC along direction defined by dim, e.g. dim='eV' would normalise the data by an
         integrated MDC. Set dim='all' to normalise by the mean of the data. Defaults to None where the data is
         normalised to unity (i.e. normalised by the maximum value). Takes precedence over keyword arguments.

    **kwargs : slice, optional
        Slice to normalise by. E.g. eV=slice(105, 105.1) normalises by an integrated MDC defined by the eV slice given.
        Multiple slices can be defined to define a ROI to normalise by.

    Returns
    -------
    norm_data : xarray.DataArray
        The normalised data.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Load data
        disp = pks.load('disp.ibw')

        # Normalise the dispersion to unity
        disp_norm = disp.norm()

        # Normalise the dispersion by an integrated MDC
        disp_norm = disp.norm('eV')

        # Normalise the dispersion by an integrated EDC
        disp_norm = disp.norm('theta_par')

        # Normalise the dispersion by an EDC slice in the background
        disp_norm = disp.norm(theta_par=slice(15, 15.5))

        # Normalise by a region in the backgroun
        disp_norm = disp.norm(eV=slice(105, 105.1), theta_par=slice(-12, -8))

    """
    # Each operation below returns a new array, so the input is never changed (and no full copy is needed)
    norm_data = data

    # If a dim has been provided, either normalise by the mean value of the data, or by an integrated DC
    if dim:
        # If dim is 'all', normalise by the mean value of the data
        if dim == "all":
            # Normalise by the mean value of the data
            norm_mean = norm_data.mean()
            norm_data = norm_data / norm_mean

            # Update analysis history
            norm_data.history._add(f"Data normalised by its mean value of {norm_mean}")

        # If not, normalise data by integrated DC along specified dim
        else:
            # Ensure dim is a valid dimension
            if dim not in norm_data.dims:
                raise Exception(
                    "{dim} is not a valid dimension of the inputted DataArray.".format(
                        dim=dim
                    )
                )

            # Normalise data by integrated DC along dim
            int_data = norm_data.mean(dim)
            norm_data = norm_data / int_data

            # Update analysis history
            norm_data.history._add(
                "Data normalised an integrated DC along {dim}".format(dim=dim)
            )

    # If no dim and no *kwargs have been provided, normalise to unity
    elif not dim and not kwargs:
        # Normalise data to unity
        norm_data = norm_data / norm_data.max()

        # Update analysis history
        norm_data.history._add("Data normalised to unity")

    # If kwargs have been provided, normalise by the slice defined in kwargs
    else:
        norm_slice = norm_data.sel(kwargs).mean(list(kwargs))
        norm_data = norm_data / norm_slice

        # Update analysis history
        norm_data.history._add(
            f"Data normalised by an integrated DC defined by the slice {slice}"
        )

    return norm_data


@read_only_result
def bgs(
    data,
    subtraction=None,
    num_avg=3,
    offset_start=0,
    offset_end=0,
    max_iterations=50,
    **kwargs,
):
    """Function to subtract a background from data.

    Parameters
    ----------
    data : xarray.DataArray
        The data from which a background will be subtracted.

    subtraction : pint.Quantity, int, float, str
        The type of background to subtract:

            Set to a int/float to subtract that number, in the same units as the data e.g. subtraction=3.4. Pass a
            pint.Quantity to subtract a value with units, e.g. subtraction=3.4*pks.ureg('kcount/s').

            Set to 'all' to subtract the mean of the data.

            Set to a str of a valid dimension to subtract an integrated DC along the direction defined by the dimension,
            e.g. subtraction='eV' would subtract an integrated MDC.

            Set to 'Shirley' to subtract a Shirley background, e.g. subtraction='Shirley'. Additional arguments num_avg,
            offset_start, offset_end and max_iterations can be defined to optimise the Shirley background.

            Takes precedence over keyword arguments.

    num_avg : int, optional
        Shirley background optimisation parameter. The number of points to consider when calculating the average value
        of the data start and end points. Useful for noisy data. Defaults to 3.

    offset_start : float, optional
        Shirley background optimisation parameter. The offset to subtract from the data start value. Useful when data
        range does not completely cover the start (left) tail of the peak. Defaults to 0.

    offset_end : float, optional
        Shirley background optimisation parameter. The offset to subtract from the data end value. Useful when data
        range does not completely cover the end (right) tail of the peak. Defaults to 0.

    max_iterations : int, optional
        Shirley background optimisation parameter. The maximum number of iterations to allow for convergence of Shirley
        background. Defaults to 50.

    **kwargs : slice, optional
        Slice to define background for subtraction by. E.g. eV=slice(105, 105.1) subtracts an integrated MDC defined
        by the eV slice given. Multiple slices can be defined to define a ROI to subtract the mean of.

    Returns
    -------
    bgs_data : xarray.DataArray
        The background subtracted data.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        disp = load('disp1.xy')

        S2p_XPS = load('XPS1.ibw').DOS()

        # Subtract a constant background of 3.5 from the data
        bgs_disp = disp.bgs(3.5)

        # Subtract a constant background equal to the mean value of the data from the data
        disp_norm = disp.bgs('all')

        # Subtract a background equal to an integrated MDC from the data
        disp_norm = disp.bgs('eV')

        # Subtract a background equal to an integrated EDC from the data
        disp_norm = disp.bgs('theta_par')

        # Subtract a Shirley background from the data
        bgs_S2p_XPS = S2p_XPS.bgs('Shirley')

        # Subtract a Shirley background from the data, using 3 points to calculate the average value of the data start
        # and end points
        bgs_S2p_XPS = S2p_XPS.bgs('Shirley', num_avg=3)

    """
    # Check a subtraction argument has been inputted
    if not subtraction and not kwargs:
        raise Exception(
            "No background subtraction argument has been inputted. Please specify either via the subtraction"
            " argument or by defining at least one slice in the kwargs with a dimension keyword."
        )
    # Each operation below returns a new array, so the input is never changed (and no full copy is needed)
    bgs_data = data

    # If subtraction is an int or float, perform a constant background subtraction by a user-defined amount
    if isinstance(subtraction, (int, float, pint.Quantity)):
        if not isinstance(subtraction, pint.Quantity):
            # Parse the units from the data
            subtraction = subtraction * data.data.units
        if np.issubdtype(data.dtype, np.floating):  # keep e.g. float32 data as float32
            subtraction = subtraction.to(data.data.units)
            subtraction = ureg.Quantity(
                np.asarray(subtraction.magnitude, dtype=data.dtype), subtraction.units
            )

        # Subtract a constant background from the data
        bgs_data = bgs_data - subtraction

        # Update analysis history
        bgs_data.history._add(
            "A constant background of {val} has been subtracted from the data".format(
                val=str(subtraction)
            )
        )

    # If subtraction is a str, there a few options of what the desired operation is.
    elif isinstance(subtraction, str):
        # If subtraction is 'Shirley'
        if subtraction == "Shirley":
            if "eV" not in bgs_data.dims:
                raise ValueError(
                    "Shirley background subtraction can only be performed on data with an 'eV' dimension."
                )

            # Calculate the Shirley background using the function _Shirley
            units = bgs_data.data.units
            Shirley_bkg = _shirley_bg(
                bgs_data.DOS().pint.dequantify(),  # Mean over all non-energy dimensions
                num_avg=num_avg,
                offset_start=offset_start,
                offset_end=offset_end,
                max_iterations=max_iterations,
            )
            if np.issubdtype(
                bgs_data.dtype, np.floating
            ):  # keep e.g. float32 data as float32
                Shirley_bkg = np.asarray(Shirley_bkg, dtype=bgs_data.dtype)
            Shirley_bkg = xr.DataArray(
                Shirley_bkg, dims="eV", coords={"eV": bgs_data.coords["eV"]}
            ).pint.quantify(units)
            # Subtract the Shirley background from the data
            bgs_data = bgs_data - Shirley_bkg

            # Update analysis history
            bgs_data.history._add(
                "A Shirley background has been subtracted from the data"
            )

        # If subtraction is 'all'
        elif subtraction == "all":
            # Subtract a constant background equal to the mean value of the data from the data
            bgs_data = bgs_data - bgs_data.data.mean()

            # Update analysis history
            bgs_data.history._add(
                "A constant background equal to the mean value of the data has been subtracted from the data"
            )

        # If subtraction is a valid dimension of the data
        elif subtraction in bgs_data.dims:
            # Integrate data along dimension defined by subtraction
            int_data = bgs_data.mean(subtraction)

            # Subtract data by integrated DC
            bgs_data = bgs_data - int_data

            # Update analysis history
            bgs_data.history._add(
                "A background equal to an integrated DC along {subtraction} has been subtracted from the data".format(
                    subtraction=subtraction
                )
            )

        # Inputted argument for subtraction is not valid. Raise an error
        else:
            raise Exception(
                f"Subtraction type {subtraction} is not a valid argument. Expected int, float, 'all', 'Shirley', or a "
                f"valid dimension of the inputted DataArray, or for the subtraction to be defined by keyword arguemnts."
            )

    elif subtraction is None and kwargs:
        # If kwargs have been provided, subtract data dedined by the slice defined in kwargs
        bg_slice = bgs_data.sel(kwargs).mean(list(kwargs))
        bgs_data = bgs_data - bg_slice

        # Update analysis history
        bgs_data.history._add(
            f"Data subtracted by an integrated DC defined by the slice {slice}"
        )
    # Invalid data type for subtraction. Raise an error
    else:
        raise Exception(
            "Invalid data type for subtraction. Please pass a pint.Quantity, int, float, 'all', 'Shirley', or a "
            "valid dimension of the inputted DataArray to the `subtraction` argument, or supply valid slices as "
            "keyword arguemnts."
        )

    return bgs_data


@read_only_result
def bin_data(data, binning=None, boundary="trim", **binning_kwargs):
    """Shortcut function to bin data. Thin wrapper around :class:`xarray.DataArray.coarsen` but also with updating
    analysis history.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be binned.

    binning : int, optional
        Size of bins to apply to all dimensions. Defaults to None (dimension-specific binning_kwargs must be defined).
        Takes priority over use of binning_kwargs.

    boundary : str, optional
        Determines how to handle boundaries. Defaults to 'trim' where bins are trimmed to fit the data.
        Other options are 'exact' and 'pad'; see :class:`xarray.DataArray.coarsen` for more information.

    **binning_kwargs : int, optional
        Used to define dimension-specific binning in the format dim = bin_size, e.g. theta_par = 2.

    Returns
    -------
    binned_data : xarray.DataArray
        The binned data.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        disp = pks.load('disp.ibw')

        # Bin dispersion using bin sizes of 2 in both dimensions.
        disp_binned1 = disp.bin_data(2)

        # Bin dispersion using a bin size of 2 along theta_par, and a bin size of 3 along eV.
        disp_binned2 = disp.bin_data(theta_par=2, eV=3)

    """
    # If binning argument is defined, apply same size bins to all dimensions
    if binning:
        # If binning argument is not an integer, raise an error
        if not isinstance(binning, int):
            raise Exception("Binning value must be an integer.")

        # Overwrite any binning_kwargs since binning takes priority
        binning_kwargs = {}

        # Loop through all dimensions and define bin size in binning_kwargs
        for dim in data.dims:
            binning_kwargs[dim] = binning

    # If binning argument is not defined, get dimension-specific bins from binning_kwargs
    else:
        # If no binning_kwargs are supplied, raise an error
        if len(binning_kwargs) == 0:
            raise Exception(
                "No binning parameters set. Define either binning or binning_kwargs arguments."
            )

        # Loop through all items in binning_kwargs to ensure dictionary keys are valid dimensions and dictionary values
        # are integers, if not raise an error.
        for dim in binning_kwargs:
            if dim not in data.dims:
                raise Exception(
                    "{dim} is not a valid dimension of the inputted DataArray.".format(
                        dim=dim
                    )
                )
            if not isinstance(binning_kwargs[dim], int):
                raise Exception("Binning values must be integers.")

    # Apply binning to data
    binned_data = data.coarsen(binning_kwargs, boundary=boundary).mean()

    # Update analysis history
    binned_data = binned_data.history.assign(
        f"Binned data using the bins: {binning_kwargs}, boundary={boundary}"
    )

    return binned_data


@read_only_result
def bin_spectra(data, binning=2, boundary="trim"):
    """Shortcut to .bin_data where spectral dimensions (energy, angle or k along slit) are attempted to be
    automatically determined and binned with the factor set in binning. All other dimensions are left as they are.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be binned.

    binning : int, optional
        The factor by which to bin the spectral dimensions. Defaults to 2.

    boundary : str, optional
        Determines how to handle boundaries. Defaults to 'trim' where bins are trimmed to fit the data.
        Other options are 'exact' and 'pad'; see :class:`xarray.DataArray.coarsen` for more information.

    Returns
    -------
    binned_data : xarray.DataArray
        The binned data.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        disp = pks.load('disp.ibw')

        # Bin dispersion by a factor of 2 along the spectral dimensions
        disp_binned = disp.bin_spectra()

    See Also
    --------
    :meth:`xarray.DataArray.bin_data`

    """
    # Get the spectral dimensions
    spectral_dims = set(data.dims).intersection({"eV", "theta_par", "k_par"})

    # If no spectral dimensions are found, raise an error
    if len(spectral_dims) == 0:
        raise Exception("No spectral dimensions found in the inputted DataArray.")

    # Define the binning_kwargs
    binning_kwargs = {dim: binning for dim in spectral_dims}

    # Apply binning to data
    binned_data = data.bin_data(**binning_kwargs, boundary=boundary)

    return binned_data


@read_only_result
def smooth(data, **smoothing_kwargs):
    """Function to smooth data by applying a Gaussian smoothing operator.

    Parameters
    ----------
    data : xarray.DataArray
        The data to smooth.

    **smoothing_kwargs : pint.Quantity, float
        Axes to smooth over in the format axis=FWHM, where FWHM is the relevant FWHM of the Gaussian for convolution
        in this direction, e.g. eV=0.1*pks.ureg('eV'). If a float with no unit is passed, the FWHM is assumed to be in
        the same units as the axis.

    Returns
    -------
    smoothed_data : xarray.DataArray
        The smoothed data.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        disp = pks.load('disp.ibw')

        EDC1 = disp.EDC()

        # Smooth the dispersion by Gaussian filters with FWHMs for the theta_par and eV axes of 0.5 deg and 0.2 eV
        disp_smooth = disp.smooth(theta_par=0.5, eV=0.2)

        # Smooth the EDC by a Gaussian filter with FWHM for the eV axis of 0.2 eV
        EDC1_smooth = EDC1.smooth(eV=0.1)

    """
    # Check that some axes to smooth over were passed
    if len(smoothing_kwargs) == 0:
        raise Exception("Function requires axes to be smoothed over to be defined.")

    # Ensure units, getting from data axis if not passed and transforming to axis units if passed as a pint Quantity
    smoothing_kwargs_with_units = {}
    axis_units = {}
    for key, dim in smoothing_kwargs.items():
        axis_unit = data[key].units
        if isinstance(axis_unit, str):
            axis_units[key] = ureg(axis_unit)
        elif not isinstance(axis_unit, (pint.Unit, type(None))):
            raise TypeError(
                "Axis units must be a pint.Unit, str or None, not {type}".format(
                    type=type(axis_unit)
                )
            )
        axis_units[key] = axis_unit
        if isinstance(dim, pint.Quantity):
            smoothing_kwargs_with_units[key] = dim.to(axis_unit)
        else:
            smoothing_kwargs_with_units[key] = dim * axis_unit

    # Define the start of the analysis history update string
    hist = "Data smoothed with the following FWHMs along given axes: "

    # Make the sigma array (used to store standard deviations) as zeros, then update using supplied definitions
    sigma = np.zeros(len(data.dims))

    # Iterate through coordinates and determine the standard deviations in pixels from the DataArray axis scaling
    for count, dim in enumerate(data.dims):
        if dim not in smoothing_kwargs:  # No broadening for this dimension
            sigma[count] = 0
        else:  # Determine broadening in pixels from axis scaling
            delta = (
                abs(data[dim].data[1] - data[dim].data[0]) * axis_units[dim]
            )  # Pixel size in relevant units for axis
            # Must convert smoothing factor from FWHM to standard deviation (in pixels)
            sigma_px = (
                smoothing_kwargs_with_units[dim] / delta / 2.35482005
            )  # Coordinate sigma in pixels
            if not sigma_px.dimensionless:
                raise Exception(
                    "Units conversion error. Check passed arguments are compatible with the axis units."
                )
            sigma[count] = sigma_px.magnitude  # Update standard deviations array
            hist += (
                str(dim) + ": " + str(smoothing_kwargs_with_units[dim]) + ", "
            )  # Update analysis history string
            smoothing_kwargs.pop(
                dim
            )  # Remove this axis from smoothing_kwargs for consistency check later

    # Apply gaussian convolution to raw DataArray data
    array = data.data.magnitude
    if isinstance(array, dask.array.Array):
        # Smooth chunk by chunk, keeping the data lazy. Along a smoothed axis split into chunks, each chunk is
        # extended by the filter's reach (scipy truncates the Gaussian at 4 sigma) into its neighbours, so the result
        # matches smoothing the whole array; the array's own edges are left to gaussian_filter as usual.
        depth = {
            axis: int(4 * s + 0.5) if s and len(array.chunks[axis]) > 1 else 0
            for axis, s in enumerate(sigma)
        }
        array_sm = array.map_overlap(
            gaussian_filter, depth=depth, boundary="none", sigma=sigma, dtype=array.dtype
        )
    else:
        array_sm = gaussian_filter(array, sigma)

    # New DataArray with the smoothed data, re-applying the units (`array * units` would cast float32 to float64)
    smoothed_data = data.copy(data=ureg.Quantity(array_sm, data.data.units))

    # Check that all supplied smoothing_kwargs are used, giving a warning if not (this occurs if an axis does not exist)
    if len(smoothing_kwargs) != 0:
        analysis_warning(
            "Not all supplied axes are coordinates of DataArray: {coords} have been ignored.".format(
                coords=str(smoothing_kwargs)
            ),
            title="Analysis info",
            warn_type="danger",
        )

    # Update the analysis history
    smoothed_data.history._add(hist[:-2])

    return smoothed_data


@read_only_result
@dequantify_quantify_wrapper
def rotate(data, rotation, **centre_kwargs):
    """Function to rotate 2D or 3D data around a given centre of rotation.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be rotated.

    rotation : int, float
        The rotation angle in degrees.

    **centre_kwargs : float, optional
        Used to define centre of rotation in the format dim=coord,
        e.g. theta_par=1.2 sets the theta_par centre as 1.2.
        Default centre of rotation is (0, 0).
        If data is 3D, assumes that the eV dimension is not to be rotated. To specify a
        different behaviour or if there is no eV dimenison, must pass the centre_kwargs.


    Returns
    -------
    rotated_data : xarray.DataArray
        The rotated data.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        FM = load('FM.zip')

        FS1 = FM.FS(E=78.45, dE=0.01)

        # Rotate Fermi surface around a (0,0) centre of rotation by 13 degrees
        FS1_rotated_1 = FS1.rotate(13)

        # Rotate Fermi surface around a (theta_par=5, ana_polar=5) centre of rotation by 50 degrees
        FS1_rotated_2 = FS1.rotate(50, theta_par=5, ana_polar=5)

    """
    # If the rotation is a multiple of 360, no need to do anything
    if rotation % 360 == 0:
        return data.copy()  # a copy, so writing into the result cannot change the input

    # Check data is 2D or 3D
    if len(data.dims) not in [2, 3]:
        raise Exception("Function only acts on 2D or 3D data.")

    # Check user-defined centre of rotations
    for dim in centre_kwargs.keys():
        if dim not in data.dims:
            raise Exception(f"{dim} is not a valid dimension of the inputted DataArray.")

    # Get the relevant dimensions and centre of rotation
    if len(data.dims) == 2:
        rot_dims = data.dims
    elif "eV" in data.dims and "eV" not in centre_kwargs:
        rot_dims = [dim for dim in data.dims if dim != "eV"]
    else:
        rot_dims = list(centre_kwargs.keys())
    centres = [centre_kwargs.get(dim, 0) for dim in rot_dims]

    if len(rot_dims) != 2:
        raise Exception(
            "Cannot parse rotation dimensions. Please specify the rotation centres as \
`dim0=value0, dim1=value1` where dim0 and dim1 are the names of the relevant dimension."
        )

    # Prepare to interpolate data onto expanded coordinate grid determined by rotation
    def _rot_point(dim0, dim1, cen, angle):
        """Rotate a point around a centre while preserving xarray's (dim0, dim1) notation.

        Parameters
        ----------
        dim0 : float or np.ndarray
            The first coordinate (typically y-axis).

        dim1 : float or np.ndarray
            The second coordinate (typically x-axis).

        cen : tuple
            The centre of rotation as (dim0_centre, dim1_centre).

        angle : float
            The angle of rotation in degrees.

        Returns
        -------
        new_dim0, new_dim1 : tuple
            The rotated coordinates (dim0, dim1).
        """
        angle_r = np.radians(angle)
        c = np.cos(angle_r)
        s = np.sin(angle_r)

        new_dim1 = (
            cen[1]  # Center along dim1 (x-axis)
            - (s * (dim0 - cen[0]))  # Y transformation
            + (c * (dim1 - cen[1]))  # X transformation
        )
        new_dim0 = (
            cen[0]  # Center along dim0 (y-axis)
            + (c * (dim0 - cen[0]))  # Y transformation
            + (s * (dim1 - cen[1]))  # X transformation
        )

        return new_dim0, new_dim1  # Keep (dim0, dim1) order

    # Calculate the new limits of the rotated data
    dim0_range = np.array([data[rot_dims[0]].min(), data[rot_dims[0]].max()])
    dim1_range = np.array([data[rot_dims[1]].min(), data[rot_dims[1]].max()])
    corners = _rot_point(dim0_range[None, :], dim1_range[:, None], centres, rotation)

    # Define new coordinates for rotated data
    new_coord0 = np.arange(
        np.min(corners[0]),
        np.max(corners[0]),
        data[rot_dims[0]].data[1] - data[rot_dims[0]].data[0],
    )
    new_coord1 = np.arange(
        np.min(corners[1]),
        np.max(corners[1]),
        data[rot_dims[1]].data[1] - data[rot_dims[1]].data[0],
    )

    # Inverse transform to get the old co-ordinate values for the rotated data
    new_dim0_vals, new_dim1_vals = _rot_point(
        new_coord0[:, None], new_coord1[None, :], centres, -rotation
    )

    # Interpolate inputted data onto the expanded coordinate grids
    interpolated_data = (
        xr.apply_ufunc(
            _dask_safe(_fast_bilinear_interpolate_rectilinear),
            new_dim0_vals,
            new_dim1_vals,
            data.coords[rot_dims[0]],
            data.coords[rot_dims[1]],
            data,
            input_core_dims=[
                [rot_dims[0], rot_dims[1]],
                [rot_dims[0], rot_dims[1]],
                [rot_dims[0]],
                [rot_dims[1]],
                rot_dims,
            ],
            output_core_dims=[rot_dims],
            vectorize=True,
            exclude_dims=set(rot_dims),
            dask="parallelized",
            **_dask_interp_kwargs(
                data, **{rot_dims[0]: new_coord0.size, rot_dims[1]: new_coord1.size}
            ),
            keep_attrs=True,
        )
        .assign_coords(
            {
                rot_dims[0]: new_coord0,
                rot_dims[1]: new_coord1,
            }
        )
        .transpose(*data.dims)
    )
    # Ensure the name, units and attributes are retained
    interpolated_data.attrs = data.attrs.copy()

    interpolated_data.name = data.name
    for dim in rot_dims:
        if "units" in data.coords[dim].attrs:
            interpolated_data.coords[dim].attrs["units"] = data.coords[dim].attrs[
                "units"
            ]

    # Update analysis history
    interpolated_data.history._add(f"Rotated data by {rotation} degrees")

    return interpolated_data


@read_only_result
def sym(data, flipped=False, fillna=True, **sym_kwarg):
    """Function which primarily applies a symmetrisation of data around a given axis.
    It can alternatively be used to simply flip data around a given axis.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be symmetrised.

    flipped : bool, optional
        Whether to return the flipped data rather than the sum of the original and
        flipped data. Defaults to False.

    fillna : bool, optional
        Whether to fill NaNs with 0s. NaNs occur for regions where the original and
        flipped data do not overlap. If fillna=True, regions without overlap will appear
        with half intensity (since only one of the original or flipped data contributes).
        Defaults to True.

    **sym_kwarg : float, optional
        Axis to symmetrise about in the format axis=value, where value is coordinate
        value around which the symmetrisation is performed, passed as a float of
        pint.Quantity e.g. theta_par=1.4, eV=16.8*pks.ureg('eV').
        Defaults to eV=0.

    Returns
    -------
    sym_data : xarray.DataArray
        The symmetrised (or simply flipped) data.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        disp = pks.load('disp.ibw')

        # Symmetrise the dispersion about theta_par=3
        disp_sym = disp.sym(theta_par=3)

        # Flip the dispersion about theta_par=3
        disp_sym = disp.sym(theta_par=3, flipped=True)

    """
    sym_data = data

    # Check that more than one sym_kwarg has not been passed. If so, raise an error
    if len(sym_kwarg) > 1:  # Check only called with single axis kwarg
        raise Exception("Function can only be called with single axis.")

    # If no axis has been provided in sym_kwarg, set to the default symmetrisation axis
    # and coordinate of eV=0
    if len(sym_kwarg) == 0:
        sym_kwarg = {"eV": 0}

    # Get provided axis and coordinate to perform symmetrisation around
    sym_axis = next(iter(sym_kwarg))
    sym_coord = sym_kwarg[sym_axis]

    # Check that provided axis is a valid dimension of inputted DataArray,
    # if not raise an error
    if sym_axis not in sym_data.dims:
        raise Exception(
            "Provided symmetrisation axis is not a valid dimension of inputted DataArray."
        )
    if isinstance(sym_coord, pint.Quantity):
        # If a pint.Quantity is passed, convert to the units of the axis
        sym_coord = sym_coord.to(sym_data[sym_axis].units).magnitude

    # Check if the symmetrisation coordinate is within the range of the inputted
    # DataArray, if not raise an error
    if sym_coord < min(sym_data[sym_axis].data) or sym_coord > max(
        sym_data[sym_axis].data
    ):
        raise Exception(
            f"Provided symmetrisation coordinate ({sym_axis}={sym_coord}) is not within \
the coordinate range of the inputted DataArray"
        )

    # Generate flipped axis DataArray which maps the original axis to the flipped axis
    flipped_axis_values = (2 * sym_coord) - sym_data[sym_axis].data
    flipped_axis_xarray = xr.DataArray(
        flipped_axis_values, dims=[sym_axis], coords={sym_axis: sym_data[sym_axis].data}
    )

    # Flip the inputted DataArray by interpolating it onto the flipped axis
    flipped_data = dequantify(sym_data).interp({sym_axis: flipped_axis_xarray})
    if hasattr(sym_data.data, "units"):
        flipped_data = flipped_data.pint.quantify(sym_data.data.units)

    # Fill NaNs with 0s if requested
    if fillna:
        flipped_data = flipped_data.fillna(0)

    # If only the flipped data is requested
    if flipped:
        # Assign sym_data to just the flipped data
        sym_data = flipped_data
        # Update the analysis history
        sym_data.history._add(f"Flipped data about {sym_kwarg}")

    # If the full symmetrisation is requested
    else:
        # Sum the original and flipped data, into a copy so the input is not overwritten
        sym_data = sym_data.copy(deep=True)
        sym_data += flipped_data
        # Update the analysis history
        sym_data.history._add(f"Symmetrised data about {sym_kwarg}")

    return sym_data


@read_only_result
@dequantify_quantify_wrapper
def sym_nfold(data, nfold, expand=True, fillna=True, feather=0.1, **centre_kwargs):
    """Function to perform an n-fold symmetrisation of data around a centre coordinate.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be symmetrised.

    nfold : int
        The rotation order.

    expand : bool, optional
        Whether to expand the coordinate grid to view all symmetrised data.

    fillna : bool, optional
        Whether to fill NaNs with 0s. When the data is rotated, the coordinate grid is
        expanded. As such there will be regions with NaNs on the new coordinate grid.
        Setting `fillna=False` means such regions remain NaNs, leading to a loss of data
        when the different rotations are summed during the symmetrisation. Setting
        `fillna=True` sets the NaNs to 0, but when the different rotations are summed
        during the symmetrisation, such regions are scaled to allow for a consistent
        intensity of the symmetrised data. Some NaNs will remain for regions of the new
        coordinate grid where there is no data. Defaults to True

    feather : float, optional
        Width over which each rotated copy is blended out towards the edges of its
        measured (non-NaN) region, as a fraction of the smaller of the two rotated
        dimensions of the input data. The rotated copies are then combined as a
        weighted mean, which avoids steps in intensity where the number of
        overlapping copies changes. Regions further than this from the edges of all
        copies are a plain mean of the copies. Only used if `fillna=True`. Set to 0
        for hard edges; in this case values of exactly 0 are also treated as missing
        data. Defaults to 0.1

    **centre_kwargs : float, optional
        Used to define centre of rotation used for the symmetrisation in the format
        `dim=coord`, e.g. `theta_par=1.2` sets the theta_par centre as 1.2.
        Default centre of rotation is (0, 0).
        If data is 3D, assumes that the eV dimension is not to be rotated. To specify a
        different behaviour or if there is no eV dimenison, must pass the centre_kwargs.

    Returns
    -------
    sym_data : xarray.DataArray
        The symmetrised data.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        FM1 = load('FM1.zip')
        FS1 = FM1.MDC(E=75.62, dE=0.02)

        # Perform a 3-fold symmetrisation of the Fermi surface around a (0,0) centre of
        # rotation
        FS1_sym = FS1.sym_nfold(nfold=3)

        # Perform a 3-fold symmetrisation of the Fermi surface around a
        # (theta_par=3, ana_polar=5) centre of rotation, restricting the coordinate grid
        # of the output to that of the input, and not replacing NaNs.
        FS1_sym = FS1.sym_nfold(theta_par=3, ana_polar=5, expand=False, fillna=False)

    """
    # Check data is 2D or 3D
    if len(data.dims) not in [2, 3]:
        raise Exception("Function only acts on 2D or 3D data.")

    # Check user-defined centre of rotations
    for dim in centre_kwargs.keys():
        if dim not in data.dims:
            raise Exception(f"{dim} is not a valid dimension of the inputted DataArray.")

    # Get the relevant dimensions
    if len(data.dims) == 2:
        rot_dims = data.dims
    elif "eV" in data.dims and "eV" not in centre_kwargs:
        rot_dims = [dim for dim in data.dims if dim != "eV"]
    else:
        rot_dims = list(centre_kwargs.keys())

    if len(rot_dims) != 2:
        raise Exception(
            "Cannot parse rotation dimensions. Please specify the rotation centres as \
`dim0=value0, dim1=value1` where dim0 and dim1 are the names of the relevant dimension."
        )

    # Get dimensions of inputted data
    dim0 = rot_dims[0]
    dim1 = rot_dims[1]

    # Determine the rotations that will be applied and summed to produce symmetrised data
    rotation_values = np.linspace(0, 360, nfold + 1)[0:-1]

    # Define lists to store rotated data, and coordinate limits
    rotated_data = []

    data_to_be_symmetrised = data

    # Perform the required rotations, determine coordinate limits of each rotated data
    for rotation in rotation_values:
        rotated_data.append(data_to_be_symmetrised.rotate(rotation, **centre_kwargs))

    # Determine the coordinate limits desired for the data
    if expand:
        dim0_min = np.min([np.min(data[dim0].data) for data in rotated_data])
        dim0_max = np.max([np.max(data[dim0].data) for data in rotated_data])
        dim1_min = np.min([np.min(data[dim1].data) for data in rotated_data])
        dim1_max = np.max([np.max(data[dim1].data) for data in rotated_data])
        dim0_values = np.arange(
            dim0_min,
            dim0_max,
            data_to_be_symmetrised[dim0].data[1] - data_to_be_symmetrised[dim0].data[0],
        )
        dim1_values = np.arange(
            dim1_min,
            dim1_max,
            data_to_be_symmetrised[dim1].data[1] - data_to_be_symmetrised[dim1].data[0],
        )
    else:
        dim0_values = data_to_be_symmetrised[dim0].data
        dim1_values = data_to_be_symmetrised[dim1].data

    # Define list to store interpolate rotated data, and the sum of the feather weights
    interp_rotated_data = []
    weight_sum = 0

    # Interpolate rotated data onto extremal coordinate grid
    for i, entry in enumerate(rotated_data):
        entry = dequantify(entry)
        if i == 0 and not expand:  # No interp needed for the first array in this case
            current_rotated_data = entry
        else:
            current_rotated_data = (
                xr.apply_ufunc(
                    _dask_safe(_fast_bilinear_interpolate_rectilinear),
                    dim0_values[:, None] * np.ones_like(dim1_values),
                    dim1_values[None, :] * np.ones_like(dim0_values)[:, None],
                    entry[dim0].data,
                    entry[dim1].data,
                    entry,
                    input_core_dims=[
                        [dim0, dim1],
                        [dim0, dim1],
                        [dim0],
                        [dim1],
                        [dim0, dim1],
                    ],
                    output_core_dims=[[dim0, dim1]],
                    vectorize=True,
                    exclude_dims=set([dim0, dim1]),
                    dask="parallelized",
                    **_dask_interp_kwargs(
                        entry, **{dim0: dim0_values.size, dim1: dim1_values.size}
                    ),
                    keep_attrs=True,
                )
                .assign_coords(
                    {
                        rot_dims[0]: dim0_values,
                        rot_dims[1]: dim1_values,
                    }
                )
                .transpose(*data.dims)
            )

        # If feathering, weight each rotated copy by a ramp from 0 at the edge of its
        # valid region to 1 at the feather width inside, and sum the weights so that
        # we can form the weighted mean later
        if fillna and feather:
            edge_distance = xr.apply_ufunc(  # in pixels
                # Pad so that the edge of the grid also counts as an edge of the data
                lambda valid: distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1],
                current_rotated_data.notnull(),
                input_core_dims=[[dim0, dim1]],
                output_core_dims=[[dim0, dim1]],
                vectorize=True,
                dask="parallelized",
                output_dtypes=[float],
            ).transpose(*data.dims)
            width = feather * min(data.sizes[dim0], data.sizes[dim1])
            current_weights = (edge_distance / width).clip(0, 1).astype(data.dtype)
            current_rotated_data = current_rotated_data.fillna(0)
            current_rotated_data.data = (current_rotated_data * current_weights).data
            weight_sum = weight_sum + current_weights
        # Otherwise, if fillna=True, fill NaNs with 0 and make/update a NaN_counter so
        # that we can rescale the data accordingly later
        elif fillna:
            current_rotated_data = current_rotated_data.fillna(0)
            current_NaN_counter = (
                dequantify(current_rotated_data).where(current_rotated_data == 0, -1) + 1
            )  # 1 where a nan has been filled, as 0 elsewhere
            if i == 0:
                NaN_counter = current_NaN_counter
            else:
                NaN_counter += current_NaN_counter

        interp_rotated_data.append(current_rotated_data)

    # Sum the rotated data to get the symmetrised data
    sym_data = _sum_or_subtract_data(interp_rotated_data)

    # Remove sum_data analysis_history entry, and clear warning
    # (given during sum_data since analysis_history attrs will differ)
    _replace_model(sym_data, "_analysis_history", lambda h: h.records.pop())
    clear_output()

    # Sort out naming and units
    sym_data.name = f"{data.name}-sym-{nfold}-fold"
    for dim in rot_dims:
        if "units" in data.coords[dim].attrs:
            sym_data.coords[dim].attrs["units"] = data.coords[dim].attrs["units"]

    # Rescale data by the summed weights (or according to the NaN_counter) so regions
    # are of consistent intensity
    if fillna and feather:
        sym_data.data = (sym_data / weight_sum.where(weight_sum > 0).data).data
    elif fillna:
        sym_data.data = (sym_data / (nfold - NaN_counter).data).data

    # Update analysis history
    sym_data.history._add(
        f"Symmetrised data using a {nfold}-fold rotation about centre \
{dim0}={centre_kwargs.get(dim0, 0)}, {dim1}={centre_kwargs.get(dim1, 0)}"
    )

    return sym_data


def _degrid_harmonics(peak_height, peaks):
    """Region of the FFT around the harmonics of the mesh, predicted from the lattice of the strongest peaks.

    Parameters
    ----------
    peak_height : numpy.ndarray
        The (centred) FFT magnitude relative to its local background.

    peaks : numpy.ndarray
        Boolean mask of the peaks identified in peak_height.

    Returns
    -------
    harmonics : numpy.ndarray or None
        Boolean mask of the points within 10 pixels of a predicted harmonic, or None if the peaks do not form a
        lattice.
    """
    centre = np.array(peak_height.shape) // 2
    labels, n_peaks = ndimage.label(peaks)
    index = np.arange(1, n_peaks + 1)

    # Vectors from the FFT centre to the 12 strongest peaks in one half of the FFT (the other half is its mirror)
    vectors = (
        np.array(ndimage.maximum_position(peak_height, labels, index)).reshape(-1, 2)
        - centre
    )
    strength = ndimage.sum(peak_height, labels, index)
    half = (vectors[:, 0] > 0) | ((vectors[:, 0] == 0) & (vectors[:, 1] > 0))
    vectors = vectors[half][np.argsort(strength[half])[::-1][:12]]

    # The reciprocal basis of the mesh is the pair of peaks which puts the most peaks on distinct points of its
    # lattice (if equal, that with the smallest cell, which predicts the most harmonics). Require at least 5 (the pair
    # and 3 more), which unrelated peaks are unlikely to reach by chance
    best, basis = (4, -np.inf), None
    for pair in combinations(vectors, 2):
        pair = np.array(pair)
        cell = abs(np.linalg.det(pair))
        if cell < 0.2 * np.prod(np.linalg.norm(pair, axis=1)):
            continue  # (Nearly) collinear
        orders = vectors @ np.linalg.inv(pair)
        on_lattice = (np.abs(orders - orders.round()) < 0.06).all(axis=1)
        n_on_lattice = len(np.unique(orders[on_lattice].round(), axis=0))
        if (n_on_lattice, -cell) > best:
            best = (n_on_lattice, -cell)
            # Refine the basis using all of the peaks on its lattice
            basis = np.linalg.lstsq(
                orders[on_lattice].round(), vectors[on_lattice], rcond=None
            )[0]
    if basis is None:
        return None

    # Mark all points of the lattice (other than the origin) that are within the FFT, and the region around them
    max_order = int(max(peak_height.shape) / np.linalg.norm(basis, axis=1).min()) + 1
    orders = np.mgrid[-max_order : max_order + 1, -max_order : max_order + 1]
    orders = orders.reshape(2, -1).T
    points = np.rint(orders[orders.any(axis=1)] @ basis + centre).astype(int)
    points = points[((points >= 0) & (points < peak_height.shape)).all(axis=1)]
    harmonics = np.zeros(peak_height.shape, dtype=bool)
    harmonics[tuple(points.T)] = True
    y, x = np.ogrid[-10:11, -10:11]
    return ndimage.binary_dilation(harmonics, structure=x**2 + y**2 <= 100)


@read_only_result
@dequantify_quantify_wrapper
def degrid(data, width=0.1, height=0.1, cutoff=4, reference=None):
    """Function which removes a mesh grid from 2D data by filtering its fast Fourier transform (FFT).

    The mesh is a multiplicative transmission pattern, so the filtering is performed on the logarithm of the data
    (homomorphic filtering), where the mesh becomes additive and is confined to sharp Fourier peaks even where the
    underlying spectrum has sharp features (e.g. bands or a Fermi edge). Fourier peaks are identified relative to the
    local background of the FFT magnitude, and are removed together with their shoulders. If the strongest peaks
    form a lattice (as those of a periodic mesh do), the thresholds are halved around its predicted harmonics. For
    Fourier-based mesh removal in ARPES see Liu et al., J. Electron Spectrosc. Relat. Phenom. 260, 147255 (2022),
    https://doi.org/10.1016/j.elspec.2022.147255.

    The mesh must be much finer than the image: its Fourier peaks must lie outside the central low-frequency region.

    Parameters
    ----------
    data : xarray.DataArray
        The data to remove a mesh grid from. Must be 2D unless a reference is given.

    width : float, optional
        The width (as a fraction of the total width) of the central low-frequency region of the FFT (which defines most
        of the important data information) that is excluded from filtering analysis. Defaults to 0.1 (i.e 10 %).

    height : float, optional
        The height (as a fraction of the total height) of the central low-frequency region of the FFT (which defines
        most of the important data information) that is excluded from filtering analysis. Defaults to 0.1 (i.e. 10 %).

    cutoff : int, float, optional
        Data points (outside the central low-frequency region) of the FFT with a magnitude larger than cutoff
        multiples of the local background of the FFT magnitude are removed, together with any connected points above
        cutoff / 2 multiples of it. Defaults to 4.

    reference : xarray.DataArray, optional
        A 2D image, with dimensions and shape matching two of the dimensions of the data, to extract the mesh pattern
        from (as the reference divided by the degridded reference). The data are then divided by this pattern,
        broadcasting over any dimensions not in the reference. The mesh is left uncorrected where the degridded
        reference is below 20 % of the mean of the reference. Use for data with more than two dimensions, or for
        data with sharp features or low counts: a reference in which the mesh is the same but the features are
        smeared out, e.g. the mean of a map over its scan dimension, gives a cleaner mesh pattern. Defaults to None.

    Returns
    -------
    degrid_data : xarray.DataArray
        The data with the mesh grid removed.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM1.ibw')
        disp = SM.tot(spatial_int=True)

        # Remove the mesh grid from the dispersion using the default settings
        degrid_disp = disp.degrid()

        # Remove the mesh grid from the dispersion, excluding a larger central low-frequency region and considering
        # points above a lower cutoff intensity
        degrid_disp = disp.degrid(width=0.2, height=0.2, cutoff=3.2)

        # Remove the mesh grid from every slice of a Fermi map, using the mesh pattern extracted from its mean
        FM = load('FM1.ibw')
        degrid_FM = FM.degrid(reference=FM.mean('polar'))

    """
    if reference is not None:
        if (
            len(reference.dims) != 2
            or not set(reference.dims) <= set(data.dims)
            or any(reference.sizes[dim] != data.sizes[dim] for dim in reference.dims)
        ):
            raise ValueError(
                f"Reference must be 2D, with dimensions {reference.dims} {tuple(reference.shape)} matching those of "
                f"the data {data.dims} {tuple(data.shape)}."
            )
        # Bare values only: reference attrs would otherwise conflict with (and drop) the data's metadata on division
        ref = dequantify(reference).drop_attrs()
        degrid_ref = degrid(reference, width, height, cutoff)
        degrid_ref = dequantify(degrid_ref).drop_attrs()
        # The mesh pattern, set to 1 (no correction) where the reference is too weak to define it
        mesh = (ref / degrid_ref).where(degrid_ref > 0.2 * abs(ref).mean(), 1)

        # Divide by the bare Variable: broadcasts by dim name without aligning coords
        degrid_data = data / mesh.variable
        # assign (not add): the arithmetic result shares its history object with the input data
        return degrid_data.history.assign(
            "Data has been degridded by dividing by the mesh pattern extracted from a reference"
        )

    # Ensure data is a 2D scan, if not raise an error
    if len(data.dims) == 2:
        data_to_degrid = data
    else:
        raise Exception(
            "Inputted data must be a 2D scan. For data with more dimensions, pass a 2D reference to extract the mesh "
            "from, e.g. the mean of the data over its scan dimension: data.degrid(reference=data.mean('polar'))."
        )

    # The mesh is multiplicative, so filter the log of the data. The offset keeps the argument positive and stops
    # noise in dark regions dominating (a large offset recovers the linear, i.e. additive, filter)
    values = np.asarray(data_to_degrid.data, dtype=float)
    offset = 0.2 * np.abs(values).mean() - min(values.min(), 0)
    if offset <= 0:
        raise Exception("Inputted data must not be zero everywhere.")

    # Perform fast Fourier transform (FFT) of the log of data_to_degrid
    FFT = fft2(np.log(values + offset))

    # Rearrange the FFT by shifting the zero-frequency component to the centre of the np.array (equivalent to changing
    # range from (0, 2 Pi) to (-Pi, Pi) since FFT is periodic according to period defined by grid size). Useful for
    # visualisation and data manipulation
    FFT = fftshift(FFT)

    # Define n1 and n2 values, the discrete coordinates in FFT space
    n1_values = np.linspace(0, FFT.shape[0] - 1, FFT.shape[0])
    n2_values = np.linspace(0, FFT.shape[1] - 1, FFT.shape[1])

    # Shift n1 and n2 values in accordance with fftshift
    if len(n1_values) % 2 == 0:
        n1_values -= (FFT.shape[0]) / 2
    else:
        n1_values -= (FFT.shape[0] - 1) / 2

    if len(n2_values) % 2 == 0:
        n2_values -= (FFT.shape[1]) / 2
    else:
        n2_values -= (FFT.shape[1] - 1) / 2

    # Represent the magnitude of the FFT as an xarray.DataArray for plotting/manipulation purposes.
    FFT_DataArray = xr.DataArray(
        abs(FFT), dims=("n1", "n2"), coords={"n1": n1_values, "n2": n2_values}
    )

    # Define the centre region that we want to leave untouched
    n1_centre = [-1 * FFT.shape[0] * width / 2, FFT.shape[0] * width / 2]
    n2_centre = [-1 * FFT.shape[1] * height / 2, FFT.shape[1] * height / 2]

    # Get FFT_DataArray with just the central low-frequency region (which defines most of the important information)
    centre_FFT_DataArray = (
        FFT_DataArray.sel(
            n1=slice(n1_centre[0], n1_centre[1]), n2=slice(n2_centre[0], n2_centre[1])
        )
        .interp({"n1": n1_values, "n2": n2_values})
        .fillna(0)
    )

    # Subtract the central low-frequency region from FFT_DataArray, leaving the not so important information which we
    # can filter
    centre_subtracted_FFT_DataArray = FFT_DataArray - centre_FFT_DataArray

    # Local background of the FFT magnitude: a 10 pixel Gaussian smooth of its log, which the mesh peaks barely shift
    background = np.exp(
        gaussian_filter(
            np.log(np.maximum(FFT_DataArray.data, np.finfo(float).tiny)),
            10,
            mode="wrap",
        )
    )
    peak_height = centre_subtracted_FFT_DataArray.data / background

    # Ensure n=0 components are unaffected by excluding them from the peak search
    peak_height[int(np.where(n1_values == 0)[0].item())] = 0
    peak_height[:, int(np.where(n2_values == 0)[0].item())] = 0

    # Identify the mesh peaks as any points above the cutoff, and any points above cutoff / 2 connected to them (the
    # shoulders of the mesh peaks)
    peaks = apply_hysteresis_threshold(peak_height, cutoff / 2, cutoff)

    # The mesh is periodic, so its peaks lie on a lattice: halve the thresholds around the predicted harmonics
    harmonics = _degrid_harmonics(peak_height, peaks)
    if harmonics is not None:
        peaks |= apply_hysteresis_threshold(
            np.where(harmonics, peak_height, 0), cutoff / 4, cutoff / 2
        )

    # Create a filter where the mesh peaks are assigned to 0. All other points are assigned to 1
    FFT_filter = xr.DataArray(
        np.where(peaks, 0, 1),
        dims=("n1", "n2"),
        coords={"n1": n1_values, "n2": n2_values},
    )

    # Define degrid_data, and assign its contents to the inverse of the log transform of the data, with the FFT
    # multiplied by the filter to remove the mesh Fourier peaks
    # The filtering works in double precision: keep float32 data as float32
    dtype = np.result_type(data_to_degrid.dtype, np.float32)
    degrid_data = data_to_degrid.copy(
        data=(np.exp(ifft2(ifftshift(FFT * FFT_filter.data)).real) - offset).astype(
            dtype, copy=False
        )
    )

    # Update the analysis history
    degrid_data.history._add(
        "Data has been degridded by removing intense high frequency Fourier components "
        "of the log of the data"
    )

    # Determine the grid that was removed by calculating the difference between the inputted and degridded data
    grid = data_to_degrid - degrid_data

    # Set up a subplot to plot the Fourier analysis
    fig, axes = plt.subplots(figsize=(15, 4), ncols=4)

    # Plot the magnitude of the FFT, and the central low-frequency region that is excluded from filtering analysis
    FFT_DataArray.plot(
        ax=axes[0], y="n2", robust=True, add_colorbar=False, cmap="binary"
    )
    axes[0].plot(
        [n1_centre[0], n1_centre[1]],
        [n2_centre[0], n2_centre[0]],
        c="yellow",
        linewidth=2,
    )
    axes[0].plot(
        [n1_centre[0], n1_centre[1]],
        [n2_centre[1], n2_centre[1]],
        c="yellow",
        linewidth=2,
    )
    axes[0].plot(
        [n1_centre[0], n1_centre[0]],
        [n2_centre[0], n2_centre[1]],
        c="yellow",
        linewidth=2,
    )
    axes[0].plot(
        [n1_centre[1], n1_centre[1]],
        [n2_centre[0], n2_centre[1]],
        c="yellow",
        linewidth=2,
    )
    axes[0].set_title("Log of data transformed to \nFourier space")

    # Plot the FFT with the central central low-frequency region removed
    centre_subtracted_FFT_DataArray.plot(
        ax=axes[1], y="n2", robust=True, add_colorbar=False, cmap="binary"
    )
    axes[1].set_title("Important low frequency data \nnot considered for filter")

    # Plot the filter
    FFT_filter.plot(ax=axes[2], y="n2", add_colorbar=False, cmap="binary_r")
    axes[2].set_title(
        "Filter: peaks above local background \nand predicted mesh harmonics"
    )

    # Plot the FFT multiplied by the filter (thus with intense high frequency Fourier components removed)
    (FFT_DataArray * FFT_filter).plot(
        ax=axes[3], y="n2", robust=True, add_colorbar=False, cmap="binary"
    )
    axes[3].set_title("Apply filter to remove \nthe mesh peaks")

    plt.tight_layout()

    # Set up a subplot to plot the results of the degridding
    fig, axes = plt.subplots(figsize=(15, 7), ncols=3)

    # Plot the inputted data
    data_to_degrid.plot(ax=axes[0], add_colorbar=False, cmap="binary")
    axes[0].set_title("Input data")

    # Plot the degridded data on the colour scale of the inputted data (it can go slightly negative in dark regions,
    # which would otherwise switch xarray to a colour scale centred on 0)
    degrid_data.plot(
        ax=axes[1],
        add_colorbar=False,
        cmap="binary",
        vmin=float(data_to_degrid.min()),
        vmax=float(data_to_degrid.max()),
    )
    axes[1].set_title("Degridded data")

    # Plot the difference between the inputted and degridded data, representing the mesh grid removed
    grid.plot(ax=axes[2], add_colorbar=False, cmap="binary")
    axes[2].set_title("Difference")

    plt.tight_layout()

    return degrid_data


def _sum_or_subtract_data(data, _sum=True, quiet=False):
    """Function to sum or subtract two or more DataArrays together, maintaining the metadata.
    If the metadata of the DataArrays differ, that of the first inputted DataArray will be used.
    If the coordinate grids of the DataArrays differ, all DataArrays will be interpolated onto the
    coordinate grid of the first inputted DataArray.
    If in subtract mode, only two DataArrays can be inputted.

    Parameters
    ----------
    data : list or xarray.DataTree
        Any number of :class:`xarray.DataArray` items to sum together, either passed as a list or
        as a tree containing the relevant dataarrays.

    _sum : bool, optional
        Whether to sum or subtract the inputted DataArrays. Defaults to True (sum).

    quiet : bool, optional
        Whether to suppress warnings. Defaults to False.

    Returns
    -------
    summed_data : xarray.DataArray
        The single summed :class:`xarray.DataArray`.

    """
    # If data is a DataTree, convert to a list
    if isinstance(data, xr.DataTree):
        data = get_list_of_DataArrays_from_DataTree(data)

    # Get the number of inputted DataArrays
    num_data = len(data)

    if not _sum and num_data != 2:
        raise Exception(
            "Data subtraction only accepts two DataArrays or a DataTree with two leaves."
        )

    data_0_data = data[0]

    # Copy the attributes of the first DataArray
    data_0_attrs = data_0_data.attrs.copy()

    # Remove scan_name from the attributes, and assign scan name to data_0_name
    data_0_name = data_0_data.metadata.scan.name

    # Remove history from the attributes
    data_history = []
    data_history.append(data_0_attrs.pop("_analysis_history", "NONE"))

    # Variable used to use to store the summed DataArray data (will be updated with other DataArrays)
    summed_data = data_0_data.copy(deep=True)

    # Variable used to use to store the summed DataArray name (will be updated with other DataArrays)
    summed_name = data_0_name

    # Flags used to determine whether the analysis history is updated with a caution informing the user of an
    # attributes/coordinates mismatch between the inputted DataArrays
    attrs_warn_flag = False
    coords_warn_flag = False

    # Iterate through the rest of the inputted DataArrays and sum together
    for i in range(1, num_data):
        # Get current DataArray information
        current_data = data[i]
        current_name = current_data.metadata.scan.name

        # Store the history of the current DataArray
        data_history.append(current_data.attrs.get("_analysis_history", "NONE"))

        # Ensure that the dimensions of the current DataArray match those of the first DataArray, raise an error if not
        if current_data.dims != data_0_data.dims:
            raise Exception("Inputted DataArrays must have the same dimensions.")

        # Ensure that the coordinates of the current DataArray match those of the first DataArray. If not, interpolate
        # the current DataArray onto the coordinate grid of the first DataArray
        for dim in current_data.dims:  # Loop through dimensions
            # Check if the coordinates of the current dimension do not match that of the first DataArray
            if (len(current_data[dim]) != len(data_0_data[dim])) or not (
                current_data[dim].data == data_0_data[dim].data
            ).all():
                # Interpolate the current DataArray onto the current dimension coordinate grid of the first DataArray
                original_units = (
                    current_data.data.units
                    if hasattr(current_data.data, "units")
                    else None
                )  # Store units before interpolation
                current_data = current_data.interp({dim: data_0_data[dim]})
                if original_units is not None:
                    current_data.data = ureg.Quantity(
                        current_data.data, original_units
                    )  # Restore units after interpolation
                coords_warn_flag = True  # Update warning flag
                # Display warning informing the user of the interpolation
                warning_str = (
                    "The {dim} coordinates of scan {current_name} do not match those of scan {data_0_name}. "
                    "Interpolated scan {current_name} onto the {dim} coordinate grid of scan {"
                    "data_0_name}."
                ).format(dim=dim, current_name=current_name, data_0_name=data_0_name)
                analysis_warning(
                    warning_str, title="Analysis info", warn_type="danger", quiet=quiet
                )

        # Determine any attributes (including nested attributes) of the current DataArray that do not match the first DataArray
        mismatched_attrs = compare_metadata(data_0_data, current_data)
        mismatched_attrs.pop("scan", None)  # Remove individual scan attributes

        def dict_to_html_table(d):
            html = """
                <style>
                    table { border-collapse: collapse; }
                    td, th { padding: 2px 5px; margin: 0; border: 1px solid black; }
                </style>
                <table>
                """
            for key, value in d.items():
                if isinstance(value, dict):
                    if (
                        len(value) == 2
                        and "value1" in value.keys()
                        and "value2" in value.keys()
                    ):
                        nested_items = list(value.items())
                        nested_str = f"{nested_items[0][1]}&nbsp;&nbsp; || &nbsp;&nbsp;{nested_items[1][1]}"
                        html += f"<tr><td><strong>{key}</strong></td><td>{nested_str}</td></tr>"
                    else:
                        value = dict_to_html_table(value)
                        html += (
                            f"<tr><td><strong>{key}</strong></td><td>{value}</td></tr>"
                        )
                elif isinstance(value, pint.Quantity):
                    value = str(value)
                    html += f"<tr><td><strong>{key}</strong></td><td>{value}</td></tr>"
                else:
                    html += f"<tr><td><strong>{key}</strong></td><td>{value}</td></tr>"
            html += "</table>"
            return html

        formated_mismatched_str = dict_to_html_table(mismatched_attrs)

        # If any attributes (except scan name) of the current DataArray do not match the first DataArray, display
        # a warning telling the user that the attributes of the first DataArray will be saved
        if len(mismatched_attrs) > 0:
            attrs_warn_flag = True  # Update warning flag
            warning_str = (
                f"The following attributes of scan {data_0_name} do not match those of scan {current_name}: "
                f"{formated_mismatched_str} Attributes of scan {data_0_name} kept."
            )
            analysis_warning(
                warning_str, title="Analysis info", warn_type="danger", quiet=quiet
            )

        # Add the current DataArray to the running summed total
        if _sum:
            summed_data += current_data.data
            summed_name += " + {current_name}".format(current_name=current_name)
        else:
            summed_data -= current_data.data
            summed_name += " - {current_name}".format(current_name=current_name)

    # Update summed data scan name
    summed_data.metadata.scan._set("name", summed_name, add_history=False)
    summed_data.name = summed_name

    # Update the analysis history
    if _sum:
        hist_str = "{num_data} scans summed together.".format(num_data=num_data)
    else:
        hist_str = "Scans subtracted."
    if (
        attrs_warn_flag
    ):  # If the there is an attributes mismatch, append information to analysis history
        hist_str += (
            f" CAUTION: mismatch of some attributes - those of scan {data_0_name} kept"
        )
    if (
        coords_warn_flag
    ):  # If the there is a coordinates mismatch, append information to analysis history
        hist_str += (
            f" CAUTION: mismatch of some coordinates - interpolated data onto "
            f"scan {data_0_name} coordinate grid"
        )
    total_hist = {"record": hist_str}
    for i in range(len(data_history)):
        total_hist[f"original scan {i} analysis history"] = data_history[i]
    summed_data = summed_data.history.assign(total_hist)

    return summed_data


@read_only_result
def sum_data(data, quiet=False):
    """Function to sum two or more DataArrays together, maintaining the metadata.
    If the metadata of the DataArrays differ, that of the first inputted DataArray will be used.
    If the coordinate grids of the DataArrays differ, all DataArrays will be interpolated onto the
    coordinate grid of the first inputted DataArray.

    Parameters
    ----------
    data : list or xarray.DataTree
        Any number of :class:`xarray.DataArray` items to sum together, either passed as a list or
        as a tree containing the relevant dataarrays.

    quiet : bool, optional
        Whether to suppress warnings. Defaults to False.

    Returns
    -------
    summed_data : xarray.DataArray
        The single summed :class:`xarray.DataArray`.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # From individual dataarrays
        disp1 = load('disp1.ibw')
        disp2 = load('disp2.ibw')
        disp_sum = pks.sum_data([disp1, disp2])  # Sum the dispersions

        # From a DataTree, suppressing warnings of mismatched metadata
        dt = pks.load(['disp1.ibw', 'disp2.ibw'])
        disp_sum = pks.sum_data(dt, quiet=True)  # Sum the dispersions
    """
    return _sum_or_subtract_data(data, _sum=True, quiet=quiet)


@read_only_result
def subtract_data(data, quiet=False):
    """Function to subtract two DataArrays together, maintaining the metadata.
    If the metadata of the DataArrays differ, that of the first inputted DataArray will be used.
    If the coordinate grids of the DataArrays differ, all DataArrays will be interpolated onto the
    coordinate grid of the first inputted DataArray.

    Parameters
    ----------
    data : list or xarray.DataTree
        Any number of :class:`xarray.DataArray` items to sum together, either passed as a list or
        as a tree containing the relevant dataarrays.

    quiet : bool, optional
        Whether to suppress warnings. Defaults to False.

    Returns
    -------
    summed_data : xarray.DataArray
        The single summed :class:`xarray.DataArray`.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # From individual dataarrays
        disp1 = load('disp1.ibw')
        disp2 = load('disp2.ibw')
        disp_diff = pks.subtract_data([disp1, disp2])  # Calculate the difference

        # From a DataTree, suppressing warnings of mismatched metadata
        dt = pks.load(['disp1.ibw', 'disp2.ibw'])
        disp_diff = pks.subtract_data(dt, quiet=True)  # Calculate the difference
    """
    return _sum_or_subtract_data(data, _sum=False, quiet=quiet)


@read_only_result
def merge_data(data, dim="theta_par", sel=None, offsets=None, hv_match_rounding=0):
    """Function to merge two or more DataArrays together along a given dimension.

    Parameters
    ----------
    data : list or xarray.DataTree
        Any number of N-dimensional DataArrays to merge together, or a :class:`xarray.DataTree` contining the
        data to merge.

    dim : str, optional
        The dimension to merge along. Defaults to 'theta_par'.

    sel : slice, optional
        Selection of DataArrays in the list data along the dimension defined in dim, e.g. setting dim='theta_par' and
        sel=slice(-9,8.5) would perform the selection .sel(theta_par=slice(-9,8.5)) on each DataArray in the list data.
        Defaults to slice(None,None).

    offsets : list, numpy.ndarray, float, int, optional
        The offsets along the dimension defined in dim that must be applied to the DataArrays in the list data. If
        offsets is of type list (or numpy.ndarray), len(offsets) must equal len(data), and the offsets will be applied
        to their corresponding DataArray in data. If offsets is of type float (or int), a list of offsets will be
        generated with evenly spaced offsets starting at 0, e.g. if offsets=12, a list with length equal to len(data)
        will be created of the form [0, 12, 24, ...]. Defaults to None where no offsets are applied.

    hv_match_rounding : int, optional
        The number of decimal places to round the hv coordinate of the DataArrays to
        when checking for duplicated photon energies if merging hv scans along the hv
        axis. Defaults to 0.

    Returns
    -------
    merged_data : xarray.DataArray
        The single merged :class:`xarray.DataArray`.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Load some dispersions into a list
        disps = []
        for i in range(4):
            disps.append(pks.load(f'disp{i+1}.ibw'))

        # Load some XPS scans into a list
        XPS_data = [pks.load(f'XPS_{i}.ibw') for i in range(1,3)]

        # Load some partial hv scans into a list
        hv_data = [pks.load(f'hv_{i}.ibw') for i in range(1,3)]

        # Merge the dispersions (measured at subsequent polar values with 10 degree intervals) along 'theta_par',
        # applying the offsets [0, 10, 20, 30] as a list
        merged_disp = pks.merge_data([disp1, disp2, disp3, disp4], offsets=[0, 10, 20, 30])

        # As above, but defining offsets=10 to produce the same result
        merged_disp = pks.merge_data([disp1, disp2, disp3, disp4], offsets=10)

        # As above, but cutting the detector edges of the data by slicing theta_par between -9 and 9 to obtain a better
        # merge result
        merged_disp = pks.merge_data([disp1, disp2, disp3, disp4], sel=slice(-9,9), offsets=10)

        # Merge the XPS scans (measured over different energy ranges)
        merged_XPS = pks.merge_data([XPS_1, XPS_2], dim='eV')

        # Merge the partial hv scans (measured over different photon energy ranges)
        merged_hv = pks.merge_data([hv_1, hv_2], dim='hv')

    """
    if sel is None:
        sel = slice(None, None)

    # If data is a DataTree, convert to a list
    if isinstance(data, xr.DataTree):
        data = get_list_of_DataArrays_from_DataTree(data)

    # Ensure dim is a valid dimension
    if dim not in data[0].dims:
        raise Exception(
            "{dim} is not a valid dimension of the inputted data.".format(dim=dim)
        )

    # Perform the selection along dim defined by sel (a new object, so the coords changes below do not reach data)
    data_to_merge = []
    data_history = []
    for item in data:
        if isinstance(item, xr.core.dataarray.DataArray):
            data_to_merge.append(item.sel({dim: sel}))
            if "_analysis_history" in item.attrs:
                data_history.append(item.attrs["_analysis_history"])
            else:
                data_history.append("None")
        else:
            raise Exception("Data must be a list of xarray.DataArrays.")

    if dim == "theta_par":
        # Remove any curvature of the Fermi level
        flattened_EF = False
        for i, current_data in enumerate(data_to_merge):
            if isinstance(current_data.metadata.get_EF_correction(), dict):
                data_to_merge[i] = _flatten_EF(current_data)
                flattened_EF = True
        if flattened_EF:
            analysis_warning(
                "The Fermi level curvature has been removed one or more of the supplied scans.",
                "info",
                title="$E_F$ curvature correction",
            )

    # Apply offsets to inputted data if required
    if offsets:
        # If offsets is a list (or numpy.ndarray), ensure len(offsets) == len(data)
        if isinstance(offsets, list) or isinstance(offsets, np.ndarray):
            if not len(offsets) == len(data):
                raise Exception(
                    "If offsets is provided as a list (or numpy.ndarray), the length of offsets and data must match."
                )

        # If offsets is a float or int, make offsets a list of the form [0, offsets*1, offsets*2, ...]
        elif isinstance(offsets, float) or isinstance(offsets, int):
            offsets = [i * offsets for i in range(len(data))]

        # If offset is not of type list, numpy.ndarray, float or int, raise an error
        else:
            raise Exception(
                "Invalid type for offsets. Argument must be a list, numpy.ndarray, float or int."
            )

        # Loop through data, apply offsets, and maintain coordinate units if any are present
        for i, current_data in enumerate(data_to_merge):
            data_to_merge[i].coords[dim] = current_data.coords[dim] - offsets[i]
            try:
                data_to_merge[i].coords[dim].attrs["units"] = (
                    data[i].coords[dim].attrs["units"]
                )
            except KeyError:
                pass

    # Ensure data_to_merge is arranged in order of increasing coordinates along dim
    min_values = []
    for item in data_to_merge:
        min_values.append([item.coords[dim].data.min(), item])
    min_values.sort()
    data_to_merge = [entry[1] for entry in min_values]

    # Initially define merged_data as the first entry of data_to_merge, and extract the scan name
    merged_data = data_to_merge[0]
    if len(data_to_merge) == 1:
        merged_data = merged_data.copy()  # nothing merged: do not hand back the input
    scan_name = merged_data.metadata.scan.name

    # Loop through the remaining entries of data_to_merge, merge the data with merged_data (using the function
    # _merge_two_DataArrays), and update the scan name
    for current_data in data_to_merge[1:]:
        if dim == "hv":
            merged_data = _join_two_hv_scans(
                dequantify(merged_data),
                dequantify(current_data),
                hv_match_rounding,
            ).pint.quantify()
        else:
            merged_data = _merge_two_DataArrays(
                dequantify(merged_data), dequantify(current_data), dim
            ).pint.quantify()
        scan_name += " & " + current_data.metadata.scan.name

    # Update analysis history
    history_str = f"Merged {scan_name} along {dim} "
    if offsets is not None:
        history_str += f"with offsets {offsets} "
    if sel.start is not None or sel.stop is not None:
        history_str += f"with data cropped to {dim}={sel} "
    history_str = history_str.rstrip() + "."
    history_record = {"record": history_str}
    for i in range(len(data_history)):
        history_record[f"original scan {i} analysis history"] = data_history[i]
    merged_data.attrs.pop("_analysis_history", None)
    merged_data = merged_data.history.assign(history_record)

    return merged_data


def _merge_two_DataArrays(DataArray1, DataArray2, dim):
    """Function to merge two N-dimensional DataArrays together along a given dimension.

    Parameters
    ----------
    DataArray1 : xarray.DataArray
        The first DataArray to be merged, with the lowest coordinates along dim.

    DataArray2 : xarray.DataArray
        The second DataArray to be merged, with the highest coordinates along dim

    dim : str
        The dimension to merge along.

    Returns
    -------
    merged_data : xarray.DataArray
        The single merged :class:`xarray.DataArray`.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        from peaks.core.process.tools import _merge_two_DataArrays

        disp1 = load('disp1.nc')
        disp2 = load('disp2.nc')

        # Merge the dispersions along 'theta_par'
        merged_disp = merge_data(disp1, disp2, 'theta_par')

    """
    # Ensure dims of the inputted DataArrays are the same
    if not DataArray1.dims == DataArray2.dims:
        raise ValueError("The dimensions of the inputted DataArrays do not match.")

    # Ensure dim is a valid dimension
    if dim not in DataArray1.dims:
        raise ValueError(
            "{dim} is not a valid dimension of the inputted data.".format(dim=dim)
        )

    # Determine overlap region of the two DataArrays
    overlap_limits = (
        DataArray2.coords[dim].data.min(),
        DataArray1.coords[dim].data.max(),
    )

    # Define coordinate axis along dim for merged_data
    coord_step = abs(DataArray1.coords[dim][1] - DataArray1.coords[dim][0])
    coord_limits = (
        DataArray1.coords[dim].data.min(),
        DataArray2.coords[dim].data.max(),
    )
    coord_num_points = int((coord_limits[1] - coord_limits[0]) / coord_step)
    coord_values = np.linspace(coord_limits[0], coord_limits[1], coord_num_points)

    # Interpolate DataArrays onto new coordinate grid
    DataArray1 = DataArray1.interp({dim: coord_values}).fillna(0)
    DataArray2 = DataArray2.interp({dim: coord_values}).fillna(0)

    # The overlap region will now be slightly different due to the new coordinate system. Find the indexes of the new
    # overlap region
    overlap_limits_indexes = (
        (np.abs(coord_values - overlap_limits[0])).argmin(),
        (np.abs(coord_values - overlap_limits[1])).argmin(),
    )

    # Determine the total counts within the overlap region of the two DataArrays
    DataArray1_overlap_intensity = float(
        DataArray1.isel(
            theta_par=slice(overlap_limits_indexes[0], overlap_limits_indexes[1])
        ).sum()
    )
    DataArray2_overlap_intensity = float(
        DataArray2.isel(
            theta_par=slice(overlap_limits_indexes[0], overlap_limits_indexes[1])
        ).sum()
    )

    # Scale DataArray2 such that the total counts within the overlap region of the two DataArrays is equal
    ratio = DataArray1_overlap_intensity / DataArray2_overlap_intensity
    DataArray2.data *= ratio

    # Before we sum the two DataArrays, we want to apply linear intensity reductions in the overlap region so that we
    # gradually go from the DataArray1 spectrum to the DataArray2 spectrum, obtaining equal contributions in the center
    # of the overlap region. Achieve this by defining a scaling for DataArray1 (called DataArray1_scaling) which is 1
    # over the theta_par region consisting of just DataArray1 (left_region), linearly decreases from 1 to 0 over the
    # overlap region, and is 0 over the theta_par region consisting of just DataArray2 (left_region). An equivalent
    # scaling for DataArray2 (called DataArray2_scaling) is obtained as DataArray2_scaling = 1 - DataArray1_scaling
    left_region = np.ones(overlap_limits_indexes[0])
    overlap_region = np.linspace(
        1, 0, (overlap_limits_indexes[1] - overlap_limits_indexes[0] + 1)
    )
    right_region = np.zeros(len(coord_values) - overlap_limits_indexes[1] - 1)
    DataArray1_scaling = np.concatenate((left_region, overlap_region, right_region))
    DataArray2_scaling = 1 - DataArray1_scaling

    # Represent the scaling as DataArrays so that they are associated with the correct dimension (makes function
    # applicable to any N-dimensional data)
    DataArray1_scaling = xr.DataArray(
        DataArray1_scaling, dims=[dim], coords={dim: coord_values}
    )
    DataArray2_scaling = xr.DataArray(
        DataArray2_scaling, dims=[dim], coords={dim: coord_values}
    )

    # Normalise DataArray1 and DataArray2 by their respective scaling along dim
    DataArray1 *= DataArray1_scaling
    DataArray2 *= DataArray2_scaling

    # Sum DataArray1 and DataArray2
    merged_data = _sum_or_subtract_data([DataArray1, DataArray2])

    # Remove sum_data analysis_history entry
    _replace_model(merged_data, "_analysis_history", lambda h: h.records.pop())

    return merged_data


def _join_two_hv_scans(scan1, scan2, hv_match_rounding=0):
    """Join two hv scans into a single hv scan.

    Parameters
    ----------
    scan1 : xarray.DataArray
        The first scan to join

    scan2 : xarray.DataArray
        The second scan to join

    hv_match_rounding : int, optional
        The number of decimal places to round the hv values to before checking for
        duplicates, default is 0
    """
    # Check for duplicated hv values
    duplicate_hv = set(np.round(scan1.hv.data, hv_match_rounding)).intersection(
        set(np.round(scan2.hv.data, hv_match_rounding))
    )
    if len(duplicate_hv) > 0:
        error_message = f"""Scans {scan1.name} and {scan2.name} appear to contain one \
or more duplicate photon energies: {[float(hv) for hv in duplicate_hv]}
            Pre-select before passing to join_hv_scans function or pass parameter \
`hv_match_rounding` with precision set to the desired level.
            """
        raise ValueError(error_message)

    # Check kinetic energy range of the scan is the same
    if np.abs(np.ptp(scan1.eV.data) - np.ptp(scan2.eV.data)) > 0.01:
        raise ValueError("Scans appear to have different kinetic energy ranges")

    # Calculate the KE offsets of the first scans from each set
    offset = scan2.eV[0] - scan1.eV[0]

    # Shift the KE_delta values of the second scan and remap the KE axis to the first
    shifted_scan2 = scan2.assign_coords(
        {"eV": scan1.eV, "KE_delta": scan2.KE_delta + offset}
    )

    # Concatenate the two scans
    joined_scan = xr.concat([scan1, shifted_scan2], dim="hv")
    joined_scan = joined_scan.sortby("hv")

    return joined_scan


@read_only_result
def estimate_sym_point(data, dims=None, upsample_factor=100):
    """Function to estimate the centrepoint of data that should be symmetric about an axis or axes.
    Used for e.g. estimating normal emission of an ARPES scan.

    Parameters
    ----------
    data : xarray.DataArray
        The data to estimate the centrepoint of.

    dims : string, tuple of string, list of string, optional
        The dimensions to estimate the centrepoint along.
        Defaults to None, which estimates the centrepoint along all dims of the array

    upsample_factor : int, optional
        The upsample factor used in the phase cross correlation algorithm.
        Defaults to 100.

    Returns
    -------
    centre : dict
        The estimated centrepoint of the data along the specified dims.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Find the centre of the dispersion data along the theta_par dimension
        disp = pks.load('disp.ibw')
        centre = estimate_sym_point(disp, dims='theta_par')

        # Find the centre of a Fermi surface map
        FS = pks.load('FS.ibw')
        centre = estimate_sym_point(FS, dims=['theta_par', 'polar'])

    """
    # Ensure dims is of list type
    if isinstance(dims, str):
        dims = [dims]
    elif isinstance(dims, tuple):
        dims = list(dims)
    elif dims is None:
        dims = data.dims

    # Flip the data along the specified dimensions
    dim_numbers = [data.dims.index(keyword) for keyword in dims if keyword in data.dims]
    data_array = data.data
    data_array_flipped = np.flip(data_array, axis=tuple(dim_numbers))

    # Perform phase cross correlation to estimate the offsets between the arrays
    shift, _, _ = phase_cross_correlation(
        data_array, data_array_flipped, upsample_factor=upsample_factor
    )

    # Work out the offsets in real co-ordinates
    centre = {}
    for i, dim in enumerate(dims):
        coord = data.coords[dim].values
        coord_delta = coord[1] - coord[0]
        coord_midpoint = (coord[0] + coord[-1]) / 2
        midpoint = coord_midpoint + ((shift[dim_numbers[i]] / 2) * coord_delta)
        centre[dim] = midpoint

    return centre


def drift_correction(reference_data, moving_data, orig_pos=None, **kwargs):
    """Estimate new position to correct for drift between two spatial maps.

    Parameters
    ----------
    reference_data : xarray.DataArray
        The original data, should be a 1D or 2D DataArray

    moving_data : xarray.DataArray
        The new data which should be over the same relative range and be of the same dimensions as orig_data,
        but which can be over a different absolute range

    orig_pos : dict, optional
         Dictionary specifying the original positions

    **kwargs : optional
        Additional keyword arguments to be passed to :class:`skimage.registration.phase_cross_correlation` for
        the subpixel image registration

    Returns
    -------
    shift : dict
        Dictionary of shifts required to register ``moving_data`` with ``reference_data``.
    new_pos : dict, optional
        If orig_pos supplied, dictionary of position in new_map corresponding to orig_pos in orig_map
    """
    reference_data = reference_data.squeeze()
    moving_data = moving_data.squeeze()
    if len(reference_data.shape) >= 3 or len(moving_data.shape) >= 3:
        raise ValueError("Supplied data has more than 2 dimensions. Select a 2D slice.")

    # Set default upsample factor
    kwargs.setdefault("upsample_factor", 10)

    # Calculate shifts in pixel space
    shifts, _, _ = phase_cross_correlation(
        reference_data.data, moving_data.data, **kwargs
    )

    # Convert to real axis units
    dim_shift = {}
    for i, shift in enumerate(shifts):
        dim = reference_data.dims[i]
        orig_coord = reference_data[dim].data
        new_coord = moving_data[dim].data
        dim_delta = orig_coord[1] - orig_coord[0]
        dim_shift[dim] = shift * dim_delta.data - (new_coord[0] - orig_coord[0])

    if orig_pos:
        new_pos = {dim: orig_pos[dim] - dim_shift[dim] for dim in orig_pos}
        return dim_shift, new_pos
    return dim_shift


def _make_bad_pixel_mask(data, bad_pixels):
    """
    Build a boolean bad-pixel mask from a mask, raw indices, or coordinates.

    Parameters
    ----------
    data : xarray.DataArray
        Two-dimensional reference data.

    bad_pixels : array-like or xarray.DataArray
        Bad pixels to mask. May be one of:

        - Boolean ``xarray.DataArray`` mask with the same dimensions as ``data``.
        - Sequence of raw integer index pairs in ``data.dims`` order.
        - Sequence of coordinate dictionaries.

        Coordinate values are matched using pixel boundaries, treating the
        stored coordinates as pixel centres.

    Returns
    -------
    xarray.DataArray
        Boolean mask with True values at bad pixels.
    """
    if data.ndim != 2:
        raise ValueError("data must be 2-dimensional")

    if isinstance(bad_pixels, xr.DataArray):
        if bad_pixels.ndim != 2:
            raise ValueError("bad_pixels mask must be 2-dimensional")

        if data.dims != bad_pixels.dims:
            raise ValueError("data and bad_pixels mask must have matching dimensions")

        return bad_pixels.astype(bool)

    bad = xr.zeros_like(data, dtype=bool)
    dim0, dim1 = data.dims

    for pixel in bad_pixels:
        if isinstance(pixel, dict):
            # Map each coordinate value to the pixel whose centre interval contains it.
            idx = {
                dim: _coord_to_pixel_index(data[dim].data, value)
                for dim, value in pixel.items()
            }

            i0 = idx[dim0]
            i1 = idx[dim1]

        else:
            # Raw integer indices are interpreted in data.dims order.
            i0, i1 = pixel

        bad.data[i0, i1] = True

    return bad


def _coord_to_pixel_index(coords, value):
    """
    Convert a coordinate value to a pixel index using pixel boundaries.

    The coordinates are interpreted as pixel centres to match display panel,
    so the selected pixel is the one whose half-step interval contains ``value``.
    """
    coords = np.asarray(coords)

    if coords.ndim != 1:
        raise ValueError("coords must be 1-dimensional")

    if coords.size == 1:
        return 0

    if coords[0] > coords[-1]:
        ascending_coords = coords[::-1]
        edges = np.empty(ascending_coords.size + 1, dtype=float)
        edges[1:-1] = 0.5 * (ascending_coords[:-1] + ascending_coords[1:])
        edges[0] = ascending_coords[0] - 0.5 * (
            ascending_coords[1] - ascending_coords[0]
        )
        edges[-1] = ascending_coords[-1] + 0.5 * (
            ascending_coords[-1] - ascending_coords[-2]
        )
        idx = int(
            np.clip(
                np.searchsorted(edges, value, side="right") - 1,
                0,
                ascending_coords.size - 1,
            )
        )
        return coords.size - 1 - idx

    edges = np.empty(coords.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (coords[:-1] + coords[1:])
    edges[0] = coords[0] - 0.5 * (coords[1] - coords[0])
    edges[-1] = coords[-1] + 0.5 * (coords[-1] - coords[-2])

    return int(
        np.clip(np.searchsorted(edges, value, side="right") - 1, 0, coords.size - 1)
    )


def _round_half_up(value):
    """Round half-integers up for positive pixel-index values."""
    return int(np.floor(value + 0.5 + 1e-12))


def _describe_bad_pixel_definition(bad_pixels=None, **kwargs):
    """Return a compact description of how bad pixels were defined."""
    if bad_pixels is not None:
        if isinstance(bad_pixels, xr.DataArray):
            return (
                "boolean mask DataArray "
                f"with {int(np.count_nonzero(bad_pixels.astype(bool).data))} masked pixels"
            )

        bad_pixels = list(bad_pixels)
        if not bad_pixels:
            return "empty bad-pixel definition"

        if isinstance(bad_pixels[0], dict):
            return f"{len(bad_pixels)} coordinate dictionaries"

        return f"{len(bad_pixels)} raw pixel indices"

    if kwargs:
        sweep_dim, sweep_spec = next(iter(kwargs.items()))
        if np.isscalar(sweep_spec):
            return f"single {sweep_dim} value {sweep_spec}"

        return f"two explicit (eV, left, right) anchors along {sweep_dim}: {sweep_spec}"

    return "unspecified bad-pixel definition"


def _make_swept_bad_pixel_mask(data, bad_pixels=None, **kwargs):
    """
    Build a boolean bad-pixel mask for a swept bad-pixel stripe.

    Parameters
    ----------
    data : xarray.DataArray
        Two-dimensional reference data containing an ``eV`` dimension.

    bad_pixels : xarray.DataArray or array-like, optional
        Explicit bad-pixel mask, or explicit pixel positions passed through to
        :func:`_make_bad_pixel_mask`.

    **kwargs
        Swept bad-pixel definition along the non-``eV`` dimension. Supply
        exactly one keyword matching that dimension, with either:

        - A single value, e.g. ``theta_par=5.25``, to mask one swept line.
        - Two explicit anchor triples ``[(eV0, left0, right0), (eV1, left1, right1)]``
          to define the edges of a line of band pixels from their position at two
          ``eV`` values.

    Returns
    -------
    xarray.DataArray
        Boolean mask with True values at bad pixels.
    """
    if data.ndim != 2:
        raise ValueError("data must be 2-dimensional")

    if "eV" not in data.dims:
        raise ValueError(
            "Swept bad pixels can only be defined for 2D data with an 'eV' dimension."
        )

    if bad_pixels is not None and kwargs:
        raise ValueError(
            "Provide either bad_pixels or swept bad-pixel coordinates, not both."
        )

    if bad_pixels is not None:
        return _make_bad_pixel_mask(data, bad_pixels)

    if len(kwargs) != 1:
        raise ValueError(
            "Swept bad pixels must be defined by exactly one keyword for the non-'eV' dimension."
        )

    sweep_dim, sweep_spec = next(iter(kwargs.items()))
    if sweep_dim not in data.dims:
        raise ValueError(
            f"{sweep_dim} is not a valid dimension of the inputted DataArray."
        )
    if sweep_dim == "eV":
        raise ValueError(
            "Swept bad pixels must be defined along the non-'eV' dimension."
        )

    bad = xr.zeros_like(data.transpose("eV", sweep_dim), dtype=bool)
    sweep_coords = bad[sweep_dim].data

    if np.isscalar(sweep_spec):
        sweep_idx = _coord_to_pixel_index(sweep_coords, sweep_spec)
        bad.data[:, sweep_idx] = True
        return bad.transpose(*data.dims)

    eV_coords = bad["eV"].data.astype(float)
    sweep_bounds = np.asarray(sweep_spec, dtype=float)
    if sweep_bounds.shape == (2, 3):
        (anchor_eV0, first_left, first_right), (anchor_eV1, last_left, last_right) = (
            sweep_bounds
        )
    else:
        raise ValueError(
            "Swept bad pixels must be defined by a single value or two explicit "
            "(eV, left, right) anchor triples."
        )

    if anchor_eV0 == anchor_eV1:
        raise ValueError(
            "Swept bad pixel anchors must be defined at two different eV values."
        )

    first_left_idx = _coord_to_pixel_index(sweep_coords, first_left)
    first_right_idx = _coord_to_pixel_index(sweep_coords, first_right)
    last_left_idx = _coord_to_pixel_index(sweep_coords, last_left)
    last_right_idx = _coord_to_pixel_index(sweep_coords, last_right)

    for i, eV in enumerate(eV_coords):
        frac = (eV - anchor_eV0) / (anchor_eV1 - anchor_eV0)
        left_idx = first_left_idx + frac * (last_left_idx - first_left_idx)
        right_idx = first_right_idx + frac * (last_right_idx - first_right_idx)
        start, stop = sorted(
            (
                _round_half_up(left_idx),
                _round_half_up(right_idx),
            )
        )
        start = int(np.clip(start, 0, bad.sizes[sweep_dim] - 1))
        stop = int(np.clip(stop, 0, bad.sizes[sweep_dim] - 1))
        bad.data[i, start : stop + 1] = True

    return bad.transpose(*data.dims)


def _larger_than_2x(mask) -> bool:
    """
    Check whether a 2D boolean mask contains any connected regions larger than 2 pixels.

    Tests for the presence of any contiguous ``1×3`` or ``3×1`` all-``True`` blocks.

    Parameters
    ----------
    mask : xarray.DataArray
        Two-dimensional boolean mask.

    Returns
    -------
    bool
        ``True`` if the mask contains at least one region larger
        than 2 pixels, otherwise ``False``.
    """

    m = mask.data.astype(bool, copy=False)
    if np.any(m[:, :-2] & m[:, 1:-1] & m[:, 2:]):
        return True

    if np.any(m[:-2, :] & m[1:-1, :] & m[2:, :]):
        return True

    return False


@read_only_result
def correct_isolated_bad_pixels(data, bad_pixels):
    """
    Correct isolated bad pixels by averaging their immediate neighbours, up to 2 by 2.

    Replacement values are computed from neighbouring good pixels only.
    Use this when the bad pixels are scattered single pixels or small blobs
    (up to 2x2); for stripes that extend across the energy axis in swept
    dispersions, use :func:`correct_swept_scan_bad_pixels` instead.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be corrected.

    bad_pixels : array-like or :class:`xarray.DataArray`
        Bad pixels to mask. May be one of:

        - Boolean :class:`xarray.DataArray` mask with the same dimensions
          as ``data``, ``True`` at bad pixels.
        - Sequence of raw integer index pairs in ``data.dims`` order, e.g. ``[(eV_index, theta_par_index)]``.
        - Sequence of coordinate dictionaries, e.g. ``[{'eV': value, 'theta_par': value}]``.

        Coordinate values are matched to the nearest available pixel.

    Returns
    -------
    corrected : xarray.DataArray
        Corrected data with bad pixels replaced by neighbour averages.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Load data
        disp = pks.load('disp.ibw')

        # Correct pixels using integer indices
        disp_corr = disp.correct_isolated_bad_pixels(
            [(10, 20), (10, 21)],
        )

        # Correct two pixels using approximate coordinates
        disp_corr = disp.correct_isolated_bad_pixels(
            [
                {'eV': 20.791, 'theta_par': -8.875},
                {'eV': 20.790, 'theta_par': -8.875},
            ],
        )

    """

    if data.ndim != 2:
        raise ValueError("data must be 2-dimensional")

    y_dim, x_dim = data.dims
    bad = _make_bad_pixel_mask(data, bad_pixels)

    if _larger_than_2x(bad):
        raise ValueError(
            "Mask must not have continuous True regions larger than 2 pixels"
        )

    corrected = data.copy()

    for i, j in zip(*np.where(bad.data), strict=True):
        values = []

        # Above
        if i > 0 and not bad.data[i - 1, j]:
            values.append(data[{y_dim: i - 1, x_dim: j}])

        # Below
        if i < data.sizes[y_dim] - 1 and not bad.data[i + 1, j]:
            values.append(data[{y_dim: i + 1, x_dim: j}])

        # Left
        if j > 0 and not bad.data[i, j - 1]:
            values.append(data[{y_dim: i, x_dim: j - 1}])

        # Right
        if j < data.sizes[x_dim] - 1 and not bad.data[i, j + 1]:
            values.append(data[{y_dim: i, x_dim: j + 1}])

        if values:
            corrected[{y_dim: i, x_dim: j}] = sum(values) / len(values)

    corrected.history._add(
        "Isolated bad pixels corrected from "
        f"{_describe_bad_pixel_definition(bad_pixels=bad_pixels)}"
    )

    return corrected


@read_only_result
@dequantify_quantify_wrapper
def correct_swept_scan_bad_pixels(data, bad_pixels=None, **kwargs):
    """
    Correct a swept line of bad pixels by interpolating along the non-``eV`` axis.

    Parameters
    ----------
    data : xarray.DataArray
        The 2D data to be corrected. One dimension must be ``eV``.

    bad_pixels : array-like or :class:`xarray.DataArray`, optional
        Explicit bad-pixel mask, or explicit bad-pixel positions.

    **kwargs
        Swept bad-pixel definition along the non-``eV`` dimension. Supply
        exactly one keyword matching that dimension, with either:

        - A single coordinate value to mark a single straight column, e.g. ``theta_par=5.25``.
        - Two explicit anchor triples (``(eV_value, theta_par_value1, theta_par_value2)``) to mark a slanted stripe/trapezium, e.g. ``theta_par=[(16.8, 5.2, 5.4), (16.3, 5.3, 5.5)]``.

    Returns
    -------
    corrected : xarray.DataArray
        Corrected data with the swept bad pixels replaced by interpolation
        along the non-``eV`` axis.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        disp = pks.load("disp.ibw")

        # Correct a single swept bad-pixel line
        disp_corr = disp.correct_swept_scan_bad_pixels(theta_par=-8.95)

        # Correct a slanted swept bad-pixel stripe using two eV anchors
        disp_corr = disp.correct_swept_scan_bad_pixels(
            theta_par=[
                (float(disp.eV[0]), -9.007, -8.968),
                (float(disp.eV[-1]), -9.052, -9.002),
            ],
        )
    """
    if data.ndim != 2:
        raise ValueError("data must be 2-dimensional")

    if "eV" not in data.dims:
        raise ValueError(
            "correct_swept_bad_pixels requires a 2D DataArray with an 'eV' dimension."
        )

    sweep_dim = next(dim for dim in data.dims if dim != "eV")
    working_data = data.transpose("eV", sweep_dim)
    bad = _make_swept_bad_pixel_mask(data, bad_pixels=bad_pixels, **kwargs).transpose(
        "eV", sweep_dim
    )
    corrected = working_data.copy()

    sweep_coords = working_data[sweep_dim].data

    for i in np.where(bad.data.any(axis=1))[0]:
        row_bad = bad.data[i]
        row_values = working_data.data[i]
        row_good = (~row_bad) & np.isfinite(row_values)

        if row_good.sum() < 2:
            raise ValueError(
                "Each eV slice must contain at least two good pixels along the non-'eV' dimension."
            )

        # The good pixels of a row are not evenly spaced (the bad ones are cut out), so never use the rectilinear variant
        interpolated_values = _fast_linear_interpolate(
            sweep_coords[row_bad],
            sweep_coords[row_good],
            row_values[row_good],
        )

        if np.isnan(interpolated_values).any():
            raise ValueError(
                "Swept bad pixels must be bounded by good pixels within each eV slice."
            )

        corrected.data[i, row_bad] = interpolated_values

    corrected = corrected.transpose(*data.dims)
    corrected.history._add(
        f"Swept bad pixels corrected by interpolation along {sweep_dim}, defined from "
        f"{_describe_bad_pixel_definition(bad_pixels=bad_pixels, **kwargs)}"
    )

    return corrected


@read_only_result
def flat_field_correction(data, reference, threshold=0.05, mask=None, fill=1):
    """Divide data by a normalised flat-field (detector sensitivity) reference.

    The reference is normalised to the mean over its illuminated pixels, and the data divided by it, broadcasting
    over any data dimensions not in the reference. Data cropped from the detector image (pixel coordinates a
    subset of the reference's) are matched to the reference pixel by pixel. Otherwise, if a data dimension is an
    integer fraction of the reference size (e.g. detector binning), the reference is binned to match; this
    assumes the data span the full detector, so apply the correction before cropping binned data.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be corrected.

    reference : xarray.DataArray
        The raw flat-field reference. Its dimensions must be a subset of those of ``data``.

    threshold : float, optional
        Pixels with ``reference > threshold * P`` are treated as illuminated, where ``P`` is the 99.9th
        percentile of the reference (robust to hot pixels, unlike the maximum). Ignored if ``mask`` is given.
        Defaults to 0.05.

    mask : xarray.DataArray, optional
        Boolean mask of illuminated pixels, with the same dimensions and shape as ``reference``. Defaults to None,
        where the mask is determined from ``threshold``.

    fill : float, optional
        Correction factor used outside the mask, and for pixels where the reference is <= 0. Defaults to 1 (leave
        uncorrected); use ``np.nan`` to blank these pixels.

    Returns
    -------
    corrected : xarray.DataArray
        The flat-field corrected data, in the same units as ``data``.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        data = pks.load('i09-2-7262.nxs')
        ref = pks.load('Flatfield_24062026.tif', loc='Diamond_I09_Momentum_Microscope')

        corrected = data.flat_field_correction(ref)

    """
    if not set(reference.dims) <= set(data.dims):
        raise ValueError(
            f"Reference dimensions {reference.dims} must be a subset of the data dimensions {data.dims}."
        )

    # Bare values only: reference attrs would otherwise conflict with (and drop) the data's metadata on division
    ref = dequantify(reference).drop_attrs()
    custom_mask = mask is not None
    if not custom_mask:
        # Percentile, not max: a few hot pixels would otherwise raise the threshold
        mask = ref > threshold * float(ref.quantile(0.999))
    mask = mask & (ref > 0)
    # Normalise at full resolution so binned, cropped and full data are scaled identically
    ref = ref / ref.where(mask).mean()

    # Match the reference to cropped or binned data
    crop, binning = {}, {}
    for dim in ref.dims:
        n_ref, n_data = ref.sizes[dim], data.sizes[dim]
        coords = data[dim].values
        on_pixels = np.isin(coords, ref[dim].values).all()
        # Detector-binned data are loaded on pixel indices 0..n-1; data re-binned in peaks leave the pixel grid
        if (
            n_ref != n_data
            and not n_ref % n_data
            and (not on_pixels or np.array_equal(coords, np.arange(n_data)))
        ):
            binning[dim] = n_ref // n_data
        elif on_pixels:
            crop[dim] = coords
        else:
            raise ValueError(
                f"Data along {dim} are neither on the reference pixels nor an integer binning of the reference "
                f"size ({n_data} vs {n_ref} pixels)."
            )
    ref, mask = ref.sel(crop), mask.sel(crop)
    if binning:
        # A bin is illuminated only if all its pixels are
        ref = ref.coarsen(binning).mean()
        mask = mask.coarsen(binning).all()
        analysis_warning(
            f"Flat-field reference binned by {binning} to match the data size. This assumes the data span the "
            "full detector: if they were cropped before binning, the correction will be misaligned.",
            title="Analysis warning",
            warn_type="warning",
        )

    factors = ref.where(mask, fill)

    # Divide by the bare Variable: broadcasts by dim name without aligning coords (binned data is re-indexed)
    corrected = data / factors.variable

    # assign (not add): the arithmetic result shares its history object with the input data
    corrected = corrected.history.assign(
        {
            "record": "Flat-field correction applied",
            "reference file": getattr(reference.attrs.get("_scan"), "filepath", None),
            "reference history": (
                reference.attrs["_analysis_history"].model_dump(
                    mode="json", by_alias=True
                )["records"]
                if "_analysis_history" in reference.attrs
                else None
            ),
            "threshold": None if custom_mask else threshold,
            "custom mask": custom_mask,
            "fill": fill,
            "reference binning": binning,
        }
    )

    return corrected


@read_only_result
def norm_by_I0(data, I0_offset=0):
    """Normalise data by the I0 (photon flux) monitor recorded during the scan.

    Requires an ``I0`` coordinate. Should be applied before any step that integrates over or interpolates
    along the scan dimensions, as these drop the ``I0`` coordinate. The units of the result are those of the
    data divided by those of I0 (e.g. ``count/V``), marking it as I0-normalised.

    Parameters
    ----------
    data : xarray.DataArray
        The data to be normalised, with an ``I0`` coordinate.
    I0_offset : float or pint.Quantity, optional
        Zero offset of the I0 monitor, subtracted from I0 before dividing, e.g. the mean I0 reading of a
        beam-off (dark) scan recorded at the same amplifier gain. A float is taken to be in the units of I0.
        Defaults to 0.

    Returns
    -------
    norm_data : xarray.DataArray
        The data divided by (I0 - I0_offset), broadcast over any dimensions I0 does not span.

    Raises
    ------
    ValueError
        If there is no ``I0`` coordinate, or if (I0 - I0_offset) is <= 0 anywhere, where normalising is
        meaningless (e.g. beam off, or a signal below the monitor's zero offset).

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        data = pks.load('i09-2-7200.nxs')
        data_norm = data.norm_by_I0()

        # Correct for the monitor zero offset, measured from a beam-off scan
        dark = pks.load('i09-2-7262.nxs')
        data_norm = data.norm_by_I0(I0_offset=dark.I0.mean())

    """
    if "I0" not in data.coords:
        raise ValueError(
            "No I0 coordinate found. It is attached at load by selected loaders, but is dropped "
            "by operations that integrate over or interpolate along the scan dimensions."
        )

    I0 = data.coords["I0"]
    if isinstance(I0_offset, xr.DataArray):
        I0_offset = I0_offset.data
    if isinstance(I0.data, pint.Quantity) and not isinstance(I0_offset, pint.Quantity):
        I0_offset = I0_offset * I0.data.units
    I0 = I0 - I0_offset
    if np.any(getattr(I0.data, "magnitude", I0.data) <= 0):
        raise ValueError(
            f"I0 - I0_offset is <= 0 for some points (min I0 = {data.coords['I0'].min().data}), so "
            "normalising by it is meaningless. Check the beam was on, and pass the monitor zero offset "
            "(e.g. from a beam-off scan) as `I0_offset`."
        )

    norm_data = data / I0

    # Update the history
    record = "Data normalised by I0"
    if np.any(I0_offset != 0):
        record += f" after subtracting an I0 offset of {I0_offset}"
    norm_data = norm_data.history.assign(record)

    return norm_data
