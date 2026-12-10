"""Static in-line plotting functions."""

import functools
import os
import textwrap
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pint_xarray  # noqa: F401
import xarray as xr
from cycler import cycler
from IPython.display import display
from matplotlib import cm, colors
from matplotlib.figure import Figure
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator
from numpy.fft import fft

from peaks.core.display import _projection
from peaks.core.utils.misc import (
    _in_marimo,
    analysis_warning,
    dequantify,
    read_only_result,
)


@read_only_result
def plot_grid(
    data,
    ncols=3,
    nrows=None,
    titles=None,
    sharex=False,
    sharey=False,
    figsize=None,
    vmin=None,
    vmax=None,
    cmap=None,
    **plotting_kwargs,
):
    """Plots an array of 2D DataArrays on a grid.

    Parameters
    ----------
    data : list or xarray.DataTree
         A list or :class:`xarray.DataTree` containing 2D scans (in :class:`xarray.DataArray` format) to be plotted.
         If a datatree, the tree should be hollow, and the leaves should be :class:`xarray.Dataset`'s with a single
         data variable, `data`

    ncols : int, optional
        Number of columns. Ignored if nrows is specified. Defaults to 3 (or lower if <3 plots).

    nrows : int, optional
        Number of rows. Overwrites ncols. Defaults to None (i.e. ncols is used).

    titles : list, optional
        List of subtitles to be supplied on the plots. Length must match length of the data list. Defaults to None.

    sharex : bool, optional
        Whether to have the plots share an x-axis. Defaults to False.

    sharey : bool, optional
        Whether to have the plots share a y-axis. Defaults to False.

    figsize : tuple, optional
        Size of figure to be plotted. Defaults to None.

    vmin : float or int or list, optional
        Minimum value for the colorbar. Use a list to specify separate values for each plot. If a list is passed, the
        length must match the number of plots. Defaults to None.

    vmax : float or int or list, optional
        Maximum value for the colorbar. Use a list to specify separate values for each plot. If a list is passed, the
        length must match the number of plots. Defaults to None.

    cmap : str or list, optional
        Matplotlib colormap to use for the plots. Use a list to specify separate colormaps for each plot. If a list is
        passed, the length must match the number of plots.

    **plotting_kwargs
        Additional standard matplotlib calls arguments to pass to the plot.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        disp1 = load('disp1.ibw')
        disp2 = load('disp2.ibw')
        disp3 = load('disp3.ibw')
        disp4 = load('disp4.ibw')

        disps_to_plot = [disp1, disp2, disp3, disp4]
        disp_titles = ['10 K', '20 K', '30 K', '40 K']

        # Plot dispersions on a 2D grid
        plot_grid(disps_to_plot)

        # Plot dispersions on a 2D grid, where each dispersion has a title, all dispersions share an x-axis, and
        # colour bars are not shown
        plot_grid(disps_to_plot, titles=disp_titles, sharex=True, add_colorbar=False)

    """
    # Number of plots
    nplots = len(data)

    # Check list-like inputs are the correct length
    for item in [vmin, vmax, cmap]:
        if isinstance(item, (list, np.ndarray)):
            if len(item) != nplots:
                raise ValueError(
                    f"Length of supplied {item} list does not match number of plots. Either specify a list of length "
                    f"{nplots} or pass a single value."
                )

    # Check default columns is sensible
    if nplots < ncols:
        ncols = nplots

    # Number of rows required
    if nrows:  # If nrows specified in call
        ncols = int(np.ceil(nplots / nrows))  # Overwrite default columns call
    else:
        nrows = int(np.ceil(nplots / ncols))  # Set nrows based on ncols and nplots

    # If figsize not specified, set a default based on number of rows and columns
    if not figsize:
        figsize = (5 * ncols, 5 * nrows)

    # Make the figure layout
    fig, axes = plt.subplots(
        ncols=ncols, nrows=nrows, figsize=figsize, sharex=sharex, sharey=sharey
    )

    # Clear any remaining subplot axes
    if nrows * ncols > nplots:
        for i in range(nplots, nrows * ncols):
            # Work out grid positions
            j0 = int(np.floor((i) / ncols))
            j1 = int(i - ncols * j0)
            axes[j0][j1].axis("off")

    # Check for whether plot titles are to be displayed
    plot_titles = False
    if titles:
        if len(titles) == nplots:  # Check the correct number are provided
            plot_titles = True
        else:  # If not, don't use them and give a warning
            analysis_warning(
                "Length of supplied titles list does not match number of plots. Supplied titles have not been used.",
                title="Plotting info",
                warn_type="danger",
            )

    # Make the plots
    def _plot_single(da, count, vmin, vmax, cmap):
        additional_plotting_kwargs = {
            k: v
            for k, v in {"vmin": vmin, "vmax": vmax, "cmap": cmap}.items()
            if v is not None
        }
        if nrows < 2 or ncols == 1:  # 1D grid
            ax = axes[count]
        else:  # 2D grid
            j0, j1 = divmod(count, ncols)
            ax = axes[j0][j1]
        da.plot(ax=ax, **plotting_kwargs, **additional_plotting_kwargs)  # Plot data
        if plot_titles:  # If plot titles to be displayed, update them here
            ax.set_title(titles[count])

    def _get_value_from_list(value, count):
        return value[count] if isinstance(value, list) else value

    if isinstance(data, list):
        for count, value in enumerate(data):
            _plot_single(
                value,
                count,
                _get_value_from_list(vmin, count),
                _get_value_from_list(vmax, count),
                _get_value_from_list(cmap, count),
            )
    elif isinstance(data, xr.DataTree):
        # If titles not passed as a specific list, we will populate them from node names
        if not plot_titles:
            titles = []
            plot_titles = True
        offset = 0
        for count, node in enumerate(data.subtree):
            if not node.is_empty:
                titles.append(node.name)
                _plot_single(
                    node.data,
                    count - offset,
                    _get_value_from_list(vmin, count - offset),
                    _get_value_from_list(vmax, count - offset),
                    _get_value_from_list(cmap, count - offset),
                )
            else:
                offset += 1

    # Tidy up the layout
    plt.tight_layout()

    if _in_marimo():
        fig_width_px = fig.get_figwidth() * fig.dpi
        if fig_width_px > 1100:  # roughly the max width of the marimo pane
            import io

            import marimo as mo

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=fig.dpi, bbox_inches="tight")
            buf.seek(
                0
            )  # Rewind the buffer to the beginning so it can be read from the start
            plt.close(fig)
            return mo.image(buf, width=1100)


@read_only_result
def plot_DCs(
    DCs,
    titles=None,
    cmap="coolwarm",
    color=None,
    offset=0,
    norm=False,
    stack_dim="auto",
    figsize=(6, 6),
    linewidth=1,
    ax=None,
    **plotting_kwargs,
):
    """Plot a DC stack with the colours varying according to a colormap.

    Parameters
    ----------
    DCs : xarray.DataArray, list
         DCs to plot, either as a list of single DC DataArrays, or a single DataArray with the stack of DCs included.

    titles : list, optional
        List of DC labels to be used in the legend. Length must match number of DCs to plot. Defaults to None.

    cmap : str, optional
        Matplotlib cmap to use for line colors. Defaults to coolwarm.

    color : str, optional
        Single matplotlib color to use for all lines. Takes precedence over cmap if defined. Defaults to None.

    offset : float, optional
        Vertical offsets between subsequent DCs, represented as a fraction of the maximum peak height. Defaults to 0.

    norm : bool, optional
        Whether to normalise the DCs to 1. Defaults to False.

    stack_dim : str, optional
        Which dimension to stack DCs along. Ignored if a list of DCs is passed. Defaults to 'auto' which takes the
        smallest dimension.

    figsize : tuple, optional
        Size of figure to be plotted. Defaults to (6, 6).

    linewidth : float, optional
        Width of lines to be plotted. Defaults to 1.

    ax : numpy.ndarray, optional
        Specific matplotlib axis call. Defaults to None.

    **plotting_kwargs
        Additional standard matplotlib calls arguments to pass to the plot.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        disp1 = pks.load('disp1.ibw')

        EDCs_to_plot = disp.EDC(k=[0, 0.1, 0.2, 0.3, 0.4, 0.5], dk=0.01)

        # Plot EDCs
        EDCs_to_plot.plot_DCs()

        MDC_1 = disp.MDC(E=95.61, dE=0.01)
        MDC_2 = disp.MDC(E=95.62, dE=0.01)
        MDC_3 = disp.MDC(E=95.63, dE=0.01)

        # Plot normalised MDCs with a 5% (of maximum height) offset, and add legend
        plot_DCs([MDC_1, MDC_2, MDC_3], titles = ['EF', 'EF - 0.01 eV', 'EF -0.02 eV'], norm=True, offset=0.05)

    """
    # If a list of DCs is supplied, combine them into a single DataArray
    if isinstance(DCs, list):
        DC_array = xr.concat(DCs, dim="DC_no")
        stack_dim = "DC_no"

    elif isinstance(DCs, xr.DataArray):
        # If a DataArray is instead supplied, finding the stacking dimension if not defined
        DC_array = DCs.copy(deep=True)  # Make a copy so we can safely modify
        if stack_dim == "auto":
            # Assume the stacking dimension is the smallest dimension size
            if DC_array.shape[0] < DC_array.shape[1]:
                stack_dim = DC_array.dims[0]
            else:
                stack_dim = DC_array.dims[1]

    elif isinstance(DCs, xr.DataTree):
        DC_list = [DC.data for DC in DCs.subtree if not DC.is_empty]  # concat copies
        DC_array = xr.concat(DC_list, dim="DC_no")
        stack_dim = "DC_no"
    else:
        raise ValueError(
            "DCs must be a list of xarray.DataArray's, a single xarray.DataArray containing the DCs to "
            "plot, or a xarray.DataTree of DCs to plot."
        )

    DC_array = dequantify(DC_array)  # a fresh array by now: safe to modify

    # Check correct dimension supplied
    if len(DC_array.shape) != 2:
        raise Exception(
            "Incorrect dimension of data supplied. Please supply a single 2D DataArray or list of 1D DataArrays."
        )

    # Get non-stacking dimension
    other_dim = [dim for dim in DC_array.dims if dim != stack_dim][0]

    # Normalise if required
    if norm:
        for coord in DC_array[stack_dim]:
            DC_array.loc[{stack_dim: coord}] = (
                DC_array.loc[{stack_dim: coord}] / DC_array.loc[{stack_dim: coord}].max()
            )

    # Get absolute offset from fractional offset
    absolute_offset = offset * float(DC_array.max())

    # Define linear offset wave in steps of the supplied or guessed offset
    offset_data = xr.DataArray(
        data=np.arange(len(DC_array[stack_dim])) * absolute_offset,
        dims=stack_dim,
        coords={stack_dim: DC_array[stack_dim]},
    )

    # Add offset to DC data
    DC_array += offset_data

    # If no tiles are provided, no legend will be displayed
    if not titles:
        plotting_kwargs["add_legend"] = False

    # If x and y are not defined, make a guess for which axes to plot the dimensions on.
    if "y" not in plotting_kwargs and "x" not in plotting_kwargs:
        # If it seems to be an EDC plot, set vertical by default
        if other_dim == "eV":
            plotting_kwargs["y"] = "eV"
        # For anything else, set horizontal
        else:
            plotting_kwargs["x"] = other_dim

    # Set up plot
    new_figure = ax is None
    if new_figure:
        plt.figure(figsize=figsize)
        ax = plt.gca()
    plotting_kwargs["ax"] = ax

    # If the user has requested to plot lines of a single color
    if color:
        DC_array.plot.line(
            hue=stack_dim, linewidth=linewidth, color=color, **plotting_kwargs
        )

    # Else use a colormap
    else:
        # Define the colour scheme
        cols = getattr(cm, cmap)(np.linspace(0, 1, len(DC_array[stack_dim])))
        cmap = colors.ListedColormap(cols)
        custom_cycler = cycler(color=cmap.colors)
        ax.set_prop_cycle(custom_cycler)
        DC_array.plot.line(hue=stack_dim, linewidth=linewidth, **plotting_kwargs)

    # Add axis titles
    if "y" in plotting_kwargs:
        ax.set_xlabel("Intensity [arb. units]")
    else:
        ax.set_ylabel("Intensity [arb. units]")

    # Add legend if user has inputted titles
    if titles:
        if len(titles) == len(DC_array[stack_dim]):
            for ct, i in enumerate(ax.lines):
                i.set_label(titles[ct])
            ax.legend()
        else:
            analysis_warning(
                "Length of supplied titles list does not match number of DCs. Supplied titles have not been used.",
                title="Plotting info",
                warn_type="danger",
            )

    # Tidy up the layout, only of a figure made here
    if new_figure:
        plt.tight_layout()


def _colour_limits(arrays, vmin, vmax):
    """Colour limits: values, percentiles of the data given as e.g. "99.5%", or by
    default the 0.5 and 99.5 percentiles."""
    values = np.concatenate([np.ravel(a) for a in arrays])
    return _limit(values, vmin, "0.5%"), _limit(values, vmax, "99.5%")


def _limit(values, lim, default):
    lim = default if lim is None else lim
    if not isinstance(lim, str):
        return lim
    if not lim.endswith("%"):
        raise ValueError(
            f"Colour limit {lim!r}: give a value or a percentile, e.g. '99.5%'"
        )
    return float(np.nanpercentile(values, float(lim[:-1])))


def _new_axes(ax, figsize):
    if ax is not None:
        return ax, False
    return plt.subplots(figsize=figsize)[1], True


@read_only_result
def plot_3d_stack(
    da,
    stack_dim="eV",
    vmax=None,
    cmap="Purples",
    figsize=(8, 12),
    aspect=None,
    elev=10.0,
    azim=-60.0,
    vmin=None,
    ax=None,
    height=0.75,
    outline=True,
    bz=None,
    bz_clip=False,
    bz_on="all",
    points=None,
    label_at=None,
    bar=False,
    **kwargs,
):
    """Plot the slices of a data cube stacked along a vertical axis.

    Each slice is drawn as a rasterised image in an orthographic projection on an
    ordinary 2D axes, lowest first, so the slices occlude each other correctly and
    the momentum (or angle) axes share one scale.

    Parameters
    ----------
    da : xarray.DataArray
        3D data: the stack dimension plus two other dimensions (e.g. a stack of
        constant-energy maps with dimensions ``(eV, ky, kx)``). Every value of
        ``stack_dim`` is drawn: select the slices before plotting.
    stack_dim : str, optional
        The dimension to stack the data along. Defaults to 'eV'.
    vmax, vmin : float or str, optional
        Limits of the shared colour scale, as values or percentiles of the data,
        e.g. ``vmax="99%"``. Default to the 99.5 and 0.5 percentiles.
    cmap : str, optional
        The colormap to use. Defaults to 'Purples'.
    figsize : tuple, optional
        The size of the figure, if ``ax`` is not given. Defaults to (8, 12).
    aspect : tuple, optional
        Length per unit of data along (x, y, stack_dim). Overrides ``height``.

        .. deprecated:: 0.6.1
            Will be removed in a future release; use ``height`` instead.
    elev : float, optional
        Elevation of the view above the slices, in degrees. Defaults to 10.0.
    azim : float, optional
        Azimuth of the view, in degrees, as in matplotlib's ``view_init``.
        Defaults to -60.0.
    ax : matplotlib.axes.Axes, optional
        2D axes to draw into. If not given, a new figure with a colour bar is made.
    height : float, optional
        Height of the stack, from the lowest to the highest slice, as a fraction of
        the larger of the two in-plane ranges. Defaults to 0.75.
    outline : bool, optional
        Draw each slice's frame. Defaults to True.
    bz : array (N, 2) or list of arrays, optional
        Polygon(s), e.g. a Brillouin zone from :func:`peaks.bz.utils.bz_corners`, in
        the units of x and y, drawn on the slices given by ``bz_on``.
    bz_clip : bool, optional
        Show the data only inside ``bz`` (inside any of them, if several), on every
        slice.
    bz_on : {"all", "top"}, optional
        Draw ``bz`` on every slice (``"all"``, default) or only on the top one, the
        slice in front (the lowest energy if seen from below, ``elev < 0``).
    points : dict or pandas.DataFrame, optional
        Points marked and labelled on the top slice, e.g. ``{"G": (0, 0)}``, as in
        :func:`peaks.bz.plotting.mark_sym_points`: ``{name: (x, y)}``, or the table
        of :func:`peaks.bz.utils.sym_points`. Names are formatted by
        :func:`peaks.bz.plotting.sym_point_label` (``"G"`` → Γ, ``"K'"`` → K′); a
        name containing ``$`` is used as the label as it is.
    label_at : dict, optional
        ``{name: (dx, dy)}`` offsets of point labels from their points, in mm,
        right and up, e.g. to move a label off the data; the text is aligned away
        from the point. Default (0.8, 0.8).
    bar : bool, optional
        Put a bar over the labels, as for surface Brillouin zones. Defaults to False.
    **kwargs : optional
        Passed to ``ax.set``, e.g. ``title``.

    Returns
    -------
    list of matplotlib.collections.QuadMesh
        One per slice, sharing a colour scale (e.g. for ``plt.colorbar``).

    Notes
    -----
    The x and y axes of each slice are the last and the first non-stack dimension
    of ``da``. The view is orthographic: parallel lines stay parallel and sizes do
    not depend on depth.
    """
    if "downsample" in kwargs:
        raise TypeError(
            "plot_3d_stack no longer takes downsample: slices are drawn at full "
            "resolution. Bin the data first if needed, e.g. da.bin_data(kx=2, ky=2)."
        )
    if stack_dim not in da.dims:
        raise ValueError(
            f"stack_dim '{stack_dim}' is not a dimension of the data array."
        )
    ydim, xdim = [d for d in da.dims if d != stack_dim]
    da = _projection.prepare(da, (xdim, ydim, stack_dim))
    E = da[stack_dim].values
    e_x, e_y = _projection.edges(da[xdim].values), _projection.edges(da[ydim].values)
    lims = [(e_x[0], e_x[-1]), (e_y[0], e_y[-1]), (E[0], E[-1])]
    span = max(np.ptp(e_x), np.ptp(e_y))
    if aspect is not None:
        height = aspect[2] / aspect[0] * np.ptp(E) / span
        # FutureWarning, as DeprecationWarning is hidden when called via the accessor
        warnings.warn(
            "aspect is deprecated and will be removed in a future release; use "
            f"height={height:.3g} for the same plot.",
            FutureWarning,
            stacklevel=2,
        )
    zscale = height * span / np.ptp(E) if np.ptp(E) else 1.0
    P, eye = _projection.view(azim, elev)
    Q = P * [1, 1, zscale]

    polys = _polygons(bz)
    if bz_clip and not polys:
        raise ValueError("bz_clip=True needs bz, the zone outline(s).")
    if bz_on not in ("all", "top"):
        raise ValueError(f"bz_on must be 'all' or 'top', not {bz_on!r}.")
    ax, new = _new_axes(ax, figsize)
    vmin, vmax = _colour_limits([da.values], vmin, vmax)
    lw = plt.rcParams["axes.linewidth"]
    meshes = []
    # horizontal slices seen from above: lowest first (reversed when seen from below)
    for n, i in enumerate(range(len(E)) if eye[2] >= 0 else range(len(E))[::-1]):
        z = 1 + 0.001 * n
        mesh, tr = _projection.face(
            ax, Q, 2, E[i], e_x, e_y, da.values[:, :, i], z,
            cmap=cmap, vmin=vmin, vmax=vmax,
        )  # fmt: skip
        meshes.append(mesh)
        if bz_clip:
            mesh.set_clip_path(Path.make_compound_path(*map(_ring_path, polys)), tr)
        if outline:
            ax.plot(
                e_x[[0, -1, -1, 0, 0]], e_y[[0, 0, -1, -1, 0]],
                color="k", lw=lw, transform=tr, zorder=z + 0.0005,
            )  # fmt: skip
        if bz_on == "all" or n == len(E) - 1:  # the last drawn is in front
            clip = _ring_path(_rectangle(e_x, e_y))
            _draw_zone(ax, tr, z, polys, clip, lw)

    def on_slice(x, y):
        return e_x[0] <= x <= e_x[-1] and e_y[0] <= y <= e_y[-1]

    _draw_points(ax, tr, z, points, label_at, on_slice, bar)
    _projection.finish_axes(ax, Q, lims, "box" if new else "datalim")
    labels = [_projection.axis_label(da, d) for d in (xdim, ydim)]
    _projection.momentum_axes(ax, Q, eye, lims, labels, lw, dims=(xdim, ydim))
    _projection.energy_axis(
        ax, Q, lims, E, _projection.axis_label(da, stack_dim), lw, dim=stack_dim
    )
    ax.set(**kwargs)
    if new:
        plt.colorbar(meshes[0], ax=ax, shrink=0.3, aspect=10)
    _projection.fit_inside(ax)
    return meshes


@read_only_result
def plot_cube(
    da,
    notch=None,
    height=0.75,
    elev=30.0,
    azim=-60.0,
    cmap="binary",
    vmin=None,
    vmax=None,
    bz=None,
    points=None,
    ax=None,
    figsize=(6, 6),
    label_at=None,
    bz_clip=False,
    bar=False,
):
    """Plot a 3D data cube as a box, with the data on its visible faces.

    The top face is the constant-energy map at the highest energy and the side
    faces are cuts at the box boundaries. An optional cut-out (``notch``) removes
    a block of the box, exposing the data on its floor and walls. The view is an
    orthographic projection on an ordinary 2D axes, with exact occlusion.

    Parameters
    ----------
    da : xarray.DataArray
        3D data with an ``eV`` dimension and two others (e.g. ``kx`` and ``ky``, or
        angles), drawn as x (the last) and y (the first) of the box.
    notch : dict, optional
        The block to remove, as ``{dim: (lo, hi)}`` for any of the three dimensions,
        with None for the edge of the data; omitted dimensions span the whole
        range. E.g. ``{"kx": (0, None), "ky": (None, 0), "eV": (-0.3, None)}``
        cuts out the corner kx > 0, ky < 0 down to -0.3 eV. Limits are rounded to
        the nearest pixel edge.

        Alternatively, ``{"polygon": [(x, y), ...], "eV": (lo, hi)}`` removes a
        prism over a convex polygon in the x-y plane (in data units; it may extend
        beyond the data), e.g. ``{"polygon": [(0, 0), (9, 0), (9, 9)]}`` cuts a
        wedge from (0, 0) to the corner at large x and y, exposing cuts along x and
        along the diagonal. Walls not along x or y show the data interpolated
        linearly onto the wall.

        For a wedge, ``{"wedge": (a0, a1), "apex": (x, y), "eV": (lo, hi)}`` is a
        shorthand: the wedge from ``apex`` (default (0, 0)) between the directions
        at angles ``a0`` and ``a1``, in degrees anticlockwise from +x, going
        anticlockwise from ``a0`` to ``a1`` (at most 180 degrees), out to the edge
        of the data. E.g. ``{"wedge": (0, 45)}`` is the wedge above, and
        ``{"wedge": (30, 90)}`` the one between 30 and 90 degrees. Its walls face
        into it, so both are seen when ``azim`` lies between ``a0`` and ``a1``.
    height : float, optional
        Height of the energy range as a fraction of the larger of the two other
        ranges (energy has no common length scale with momentum). Default 0.75.
    elev, azim : float, optional
        View angles in degrees, as in matplotlib's ``view_init``: elevation above
        the horizontal and azimuth from +x towards +y. Defaults 30 and -60 (the
        corner at large x and small y faces the viewer).
    cmap : str, optional
        Colour map. Defaults to 'binary'.
    vmin, vmax : float or str, optional
        Limits of the colour scale shared by all faces, as values or percentiles
        of the data on the drawn faces, e.g. ``vmax="99%"``. Default to the 0.5 and
        99.5 percentiles.
    bz : array (N, 2) or list of arrays, optional
        Polygon(s), e.g. a Brillouin zone from :func:`peaks.bz.utils.bz_corners`, in
        the units of x and y, drawn on the upward faces (the top and the notch
        floor), with a vertical line where a polygon crosses a side face or a wall
        of the notch.
    bz_clip : bool, optional
        Cut the box to the prism over ``bz`` (one convex polygon), so that its
        walls show the data on the zone boundary (interpolated linearly onto them).
        A notch is cut from the clipped solid. Defaults to False.
    points : dict or pandas.DataFrame, optional
        Points marked and labelled on the upward face below them, e.g.
        ``{"G": (0, 0)}``, as in
        :func:`peaks.bz.plotting.mark_sym_points`: ``{name: (x, y)}``, or the table
        of :func:`peaks.bz.utils.sym_points`. Names are formatted by
        :func:`peaks.bz.plotting.sym_point_label` (``"G"`` → Γ, ``"K'"`` → K′); a
        name containing ``$`` is used as the label as it is.
    ax : matplotlib.axes.Axes, optional
        2D axes to draw into. If not given, a new figure with a colour bar is made.
    figsize : tuple, optional
        The size of the figure, if ``ax`` is not given. Defaults to (6, 6).
    label_at : dict, optional
        ``{name: (dx, dy)}`` offsets of point labels from their points, in mm,
        right and up; the text is aligned away from the point. Default (0.8, 0.8).
    bar : bool, optional
        Put a bar over the labels, as for surface Brillouin zones. Defaults to False.

    Returns
    -------
    list of matplotlib.collections.QuadMesh
        The face images, sharing a colour scale (e.g. for ``plt.colorbar``).

    Notes
    -----
    The box is split into blocks at the notch limits; blocks are drawn from the
    back to the front of the view, each with its faces towards the viewer, so the
    occlusion is exact for any view direction. Faces show the data in the outer
    pixel layer of the box. A polygon notch is a convex prism inside the convex
    box: its visible walls and floor cannot hide each other, and the visible outer
    faces (with the notch cut out of them) cannot be hidden, so drawing the inner
    surfaces first is exact.
    """
    if "eV" not in da.dims or da.ndim != 3:
        raise ValueError("plot_cube needs 3D data with an 'eV' dimension.")
    ydim, xdim = [d for d in da.dims if d != "eV"]
    dims = (xdim, ydim, "eV")
    da = _projection.prepare(da, dims)
    V = da.values
    e = [_projection.edges(da[d].values) for d in dims]
    lims = [(ei[0], ei[-1]) for ei in e]
    P, eye = _projection.view(azim, elev)
    span = max(np.ptp(lims[0]), np.ptp(lims[1]))
    Q = P * [1, 1, height * span / np.ptp(lims[2])]
    notch = dict(notch or {})
    if "wedge" in notch:
        notch = _wedge_polygon(notch, lims)
    polys = _polygons(bz)
    outer = None
    if bz_clip:
        if len(polys) != 1:
            raise ValueError("bz_clip=True needs one zone outline as bz.")
        zone = _convex_ring(polys[0], "The zone given as bz")
        outer = _tidy_ring(_clip_convex(zone, _rectangle(e[0], e[1])), 1e-9 * span)
        if len(outer) < 3 or _area(outer) <= (1e-9 * span) ** 2:
            raise ValueError("The zone given as bz does not overlap the data.")
        if notch and "polygon" not in notch:
            notch = _box_as_polygon(notch, dims, lims)
        polys = []  # the zone is the outline of the solid
    if "polygon" in notch or outer is not None:
        faces = _prism_faces(da, dims, e, eye, outer, notch or None)
    else:
        faces = _box_notch_faces(V, dims, e, notch, eye)

    ax, new = _new_axes(ax, figsize)
    vmin, vmax = _colour_limits([f["A"] for f in faces], vmin, vmax)
    lw = plt.rcParams["axes.linewidth"]
    meshes = []
    for n, f in enumerate(faces):
        z = 1 + 0.001 * n
        tr = _projection.plane_transform(Q, f["o"], f["du"], f["dv"]) + ax.transData
        mesh = ax.pcolormesh(
            f["eu"], f["ev"], np.asarray(f["A"]).T, shading="flat", transform=tr,
            rasterized=True, zorder=z, cmap=cmap, vmin=vmin, vmax=vmax,
        )  # fmt: skip
        meshes.append(mesh)
        clip = f.get("clip") or _ring_path(_rectangle(f["eu"], f["ev"]))
        if f.get("clip"):
            mesh.set_clip_path(clip, tr)
        for us, vs in f["outline"]:
            ax.plot(us, vs, color="k", lw=lw, transform=tr, zorder=z + 0.0005)
        if f["kind"] == "up":  # zone outlines and points
            _draw_zone(ax, tr, z, polys, clip, lw)
            _draw_points(ax, tr, z, points, label_at, f["inside"], bar)
        elif f["kind"] == "side":  # vertical face: where the zone outlines cross it
            for p in polys:
                for t in _crossings(p, f["o"][:2], f["du"][:2]):
                    if f["eu"][0] <= t <= f["eu"][-1]:
                        (line,) = ax.plot(
                            [t, t], f["ev"][[0, -1]], color="k", lw=0.8 * lw,
                            transform=tr, zorder=z + 0.0004,
                        )  # fmt: skip
                        line.set_clip_path(clip, tr)

    _projection.finish_axes(ax, Q, lims, "box" if new else "datalim")
    labels = [_projection.axis_label(da, d) for d in dims]
    _projection.momentum_axes(ax, Q, eye, lims, labels, lw, dims=dims)
    ticks = MaxNLocator(5).tick_values(*lims[2])
    ticks = ticks[(ticks >= lims[2][0]) & (ticks <= lims[2][1])]
    _projection.energy_axis(ax, Q, lims, ticks, labels[2], lw, dim="eV")
    if new:
        plt.colorbar(meshes[0], ax=ax, shrink=0.4, aspect=12)
    _projection.fit_inside(ax)
    return meshes


def _polygons(bz):
    """A polygon (N, 2) or a list of them, as a list."""
    return [] if bz is None else (list(bz) if np.ndim(bz[0]) == 2 else [bz])


def _draw_zone(ax, tr, z, polys, clip, lw):
    """Closed polygon outlines on the plane of ``tr``, clipped to ``clip``."""
    for p in polys:
        p = np.asarray(p)
        (line,) = ax.plot(
            *_closed(p), color="k", lw=0.8 * lw, transform=tr, zorder=z + 0.0004
        )
        line.set_clip_path(clip, tr)


def _draw_points(ax, tr, z, points, label_at, inside, bar):
    """Points marked and labelled on the plane of ``tr``, where ``inside(x, y)``."""
    from peaks.bz.plotting import SYM_POINT_GID, sym_point_label

    if hasattr(points, "iterrows"):  # a table from sym_points
        points = {name: (row["k_x"], row["k_y"]) for name, row in points.iterrows()}
    if unknown := set(label_at or {}) - set(points or {}):
        raise ValueError(f"label_at has names that are not in points: {unknown}.")
    for name, (x, y) in (points or {}).items():
        if not inside(x, y):
            continue
        gid = SYM_POINT_GID + name
        ax.plot(x, y, "o", ms=2.5, color="k", transform=tr, zorder=z + 0.0006, gid=gid)
        dx, dy = (label_at or {}).get(name, (0.8, 0.8))
        ax.annotate(
            sym_point_label(name, bar), (x, y), xycoords=tr,
            xytext=(dx * 72 / 25.4, dy * 72 / 25.4), gid=gid,
            textcoords="offset points", zorder=z + 0.0006,
            ha="left" if dx > 0 else "right" if dx < 0 else "center",
            va="bottom" if dy > 0 else "top" if dy < 0 else "center",
        )  # fmt: skip


def _box_notch_faces(V, dims, e, notch, eye):
    """Visible faces of the box minus an axis-aligned block, in drawing order."""

    # block boundaries (pixel-edge indices) along each axis, and the notch blocks
    bounds, cut = [], []
    if unknown := set(notch) - set(dims):
        raise ValueError(f"notch dimensions {unknown} are not in the data {dims}.")
    for d, ei in zip(dims, e, strict=True):
        lo, hi = notch.get(d, (None, None))
        i0 = 0 if lo is None else int(np.argmin(abs(ei - lo)))
        i1 = len(ei) - 1 if hi is None else int(np.argmin(abs(ei - hi)))
        if notch and i1 <= i0:
            raise ValueError(f"The notch is empty along '{d}'.")
        bounds.append(np.unique([0, i0, i1, len(ei) - 1]))
        cut.append((i0, i1))
    shape = [len(b) - 1 for b in bounds]
    solid = np.ones(shape, bool)
    if notch:
        for idx in np.ndindex(*shape):
            solid[idx] = not all(
                c0 <= b[i] and b[i + 1] <= c1
                for b, i, (c0, c1) in zip(bounds, idx, cut, strict=True)
            )
        if not solid.any():
            raise ValueError("The notch removes the whole cube.")

    def is_solid(idx):
        return all(0 <= i < n for i, n in zip(idx, shape, strict=True)) and solid[idx]

    # Blocks of a grid never interpenetrate, and of two blocks in different slabs
    # along an axis, the far one (as seen from the viewer) cannot hide the near one.
    # So sorting by slab index, far to near, lexicographically over (x, y, E) is a
    # valid painter's order. Each block's faces towards the viewer are drawn unless
    # another block covers them.
    order = sorted(
        np.ndindex(*shape),
        key=lambda idx: [i * np.sign(eye[a]) for a, i in enumerate(idx)],
    )
    faces = []
    unit = np.eye(3, dtype=int)
    for idx in order:
        if not solid[idx]:
            continue
        for a in range(3):
            s = int(np.sign(eye[a])) if abs(eye[a]) > 1e-9 else 0
            if not s or is_solid(tuple(idx + s * unit[a])):
                continue
            k = bounds[a][idx[a] + (s > 0)]  # edge index of the face's plane
            b, c = [i for i in range(3) if i != a]
            rb = slice(bounds[b][idx[b]], bounds[b][idx[b] + 1])
            rc = slice(bounds[c][idx[c]], bounds[c][idx[c] + 1])
            sel = [rb, rc]
            sel.insert(a, k - 1 if s > 0 else k)  # outer pixel layer of the block
            # outline only where the surface bends, not across block seams
            sides = []
            for q, t in [(b, -1), (b, 1), (c, -1), (c, 1)]:
                n = idx + t * unit[q]
                if not (is_solid(tuple(n)) and not is_solid(tuple(n + s * unit[a]))):
                    sides.append((q, t))
            faces.append(
                (
                    a,
                    s,
                    e[a][k],
                    V[tuple(sel)],
                    e[b][rb.start : rb.stop + 1],
                    e[c][rc.start : rc.stop + 1],
                    sides,
                )
            )

    out, unit = [], np.eye(3)
    for a, s, w, A, e_b, e_c, sides in faces:
        b, c = [i for i in range(3) if i != a]
        outline = []
        for q, t in sides:
            end = -1 if t > 0 else 0
            if q == b:
                outline.append((e_b[[end, end]], e_c[[0, -1]]))
            else:
                outline.append((e_b[[0, -1]], e_c[[end, end]]))
        out.append(
            {
                "o": w * unit[a], "du": unit[b], "dv": unit[c], "eu": e_b, "ev": e_c,
                "A": A, "outline": outline,
                "kind": "side" if a != 2 else "up" if s > 0 else "down",
                "inside": lambda x, y, e_b=e_b, e_c=e_c: (
                    e_b[0] <= x < e_b[-1] and e_c[0] <= y < e_c[-1]
                ),
            }
        )  # fmt: skip
    return out


def _rectangle(eu, ev):
    return np.array([(eu[0], ev[0]), (eu[-1], ev[0]), (eu[-1], ev[-1]), (eu[0], ev[-1])])


def _cross2(a, b):
    """z component of the cross product of 2D vectors."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _area(ring):
    x, y = np.asarray(ring, float).T
    return 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))


def _ring_path(*rings):
    """Closed path of the first ring minus the others (holes, wound oppositely)."""
    verts, codes = [], []
    for n, r in enumerate(rings):
        r = np.asarray(r, float)
        if (_area(r) > 0) == (n > 0):
            r = r[::-1]
        verts += [*r, r[0]]
        codes += [Path.MOVETO] + [Path.LINETO] * (len(r) - 1) + [Path.CLOSEPOLY]
    return Path(verts, codes)


def _closed(ring):
    r = np.asarray(ring, float)
    return r[[*range(len(r)), 0]].T


def _minus_hole(outer, hole=None):
    """A convex ring minus a convex hole inside it, as rings.

    Returns ``[outer, hole]`` (a ring with a hole, for ``_ring_path``) if the hole
    does not run along the border, else the disjoint pieces left, each a simple
    ring. Edges of a clip path that lie inside another of its rings show a faint
    line once antialiased, so the pieces share no edges with the hole.
    """
    outer = np.asarray(outer, float)
    if _area(outer) < 0:
        outer = outer[::-1]
    if hole is None:
        return [outer]
    m = len(outer)
    tol = 1e-9 * np.ptp(outer, axis=0).max()
    h = np.asarray(hole, float)
    if _area(h) < 0:
        h = h[::-1]
    n = len(h)
    sides = [_on_sides(outer, v, tol) for v in h]

    def perimeter(i):  # anticlockwise position of h[i] on the border, 0 to m
        k = min(sides[i])
        a, b = outer[k], outer[(k + 1) % m]
        return k + np.hypot(*(h[i] - a)) / np.hypot(*(b - a))

    border = [bool(sides[i] & sides[(i + 1) % n]) for i in range(n)]
    if not any(border):
        return [outer, h]
    if all(border):
        return []
    first = next(i for i in range(n) if border[i - 1] and not border[i])
    pieces, i, done = [], first, 0
    while done < n:  # each chain of inner edges, end to end, bounds one piece
        if border[i]:
            i, done = (i + 1) % n, done + 1
            continue
        chain = [i]
        while not border[i] and done < n:
            i, done = (i + 1) % n, done + 1
            chain.append(i)
        # the chain leaves the border at its first vertex and meets it again at its
        # last: the piece runs from the first anticlockwise round the border to the
        # last, then back along the chain
        ta, tb = perimeter(chain[0]), perimeter(chain[-1])
        tb += m if tb <= ta + tol else 0
        corners = [outer[c % m] for c in range(2 * m) if ta + tol < c < tb - tol]
        ring = np.array([h[chain[0]], *corners, *h[chain[:0:-1]]])
        if abs(_area(ring)) > tol**2:
            pieces.append(ring)
    return pieces


def _crossings(poly, o, d):
    """Positions s at which the closed polygon crosses the line o + s d (in x-y)."""
    a = np.asarray(poly, float)
    b = np.roll(a, -1, axis=0)
    ga = d[0] * (a[:, 1] - o[1]) - d[1] * (a[:, 0] - o[0])
    gb = np.roll(ga, -1)
    hit = (ga <= 0) != (gb <= 0)
    pts = a[hit] + (b - a)[hit] * (ga[hit] / (ga[hit] - gb[hit]))[:, None]
    return (pts - o) @ d


def _wedge_polygon(notch, lims):
    """The polygon notch for ``{"wedge": (a0, a1), "apex": (x, y), "eV": ...}``."""
    if unknown := set(notch) - {"wedge", "apex", "eV"}:
        raise ValueError(
            f"A wedge notch takes only 'wedge', 'apex' and 'eV', not {unknown}."
        )
    a0, a1 = notch["wedge"]
    span = (a1 - a0) % 360
    if not 0 < span <= 180:
        raise ValueError(
            f"The wedge goes anticlockwise from {a0} to {a1} degrees, {span:g} degrees: "
            "it must be more than 0 and at most 180 (swap the angles?)."
        )
    apex = np.asarray(notch.get("apex", (0, 0)), float)
    corners = np.array(np.meshgrid(lims[0], lims[1])).reshape(2, -1).T
    reach = np.hypot(*(corners - apex).T).max() + 1.0
    # apex and three points round the arc: the far edges stay outside the data
    # (at reach * cos(span / 4) >= reach * cos(45 degrees) from the apex)
    angles = np.radians(a0 + span * np.array([0, 0.5, 1]))
    far = (
        apex
        + reach / np.cos(np.radians(span / 4)) * np.c_[np.cos(angles), np.sin(angles)]
    )
    out = {"polygon": np.vstack([apex, far])}
    if "eV" in notch:
        out["eV"] = notch["eV"]
    return out


def _prism_faces(da, dims, e, eye, outer=None, notch=None):
    """Visible faces of a convex prism of data minus a convex prism, in drawing order.

    The solid is the prism over the convex ring ``outer`` (default: the data
    rectangle) through the whole energy range, minus the prism over the polygon
    ``notch["polygon"]`` within ``notch["eV"]`` (no notch if ``notch`` is None).
    Inner surfaces (floor or ceiling, walls) come first, then the outer faces with
    the notch cut out of them (see the Notes of plot_cube).
    """
    from scipy.interpolate import RegularGridInterpolator

    (x0, x1), (y0, y1), eE = (e[0][0], e[0][-1]), (e[1][0], e[1][-1]), e[2]
    tol = 1e-9 * max(x1 - x0, y1 - y0)
    box = _rectangle(e[0], e[1])
    outer = box if outer is None else outer
    nE = len(eE) - 1
    ring, i0, i1 = None, 0, nE
    if notch is not None:
        if unknown := set(notch) - {"polygon", "eV"}:
            raise ValueError(
                f"A polygon notch takes only 'polygon' and 'eV', not {unknown}."
            )
        poly = _convex_ring(notch["polygon"], "The notch polygon")
        ring = _tidy_ring(_clip_convex(poly, outer), tol)
        if len(ring) < 3 or _area(ring) <= tol**2:
            raise ValueError("The notch polygon does not overlap the data.")
        lo, hi = notch.get("eV", (None, None))
        i0 = 0 if lo is None else int(np.argmin(abs(eE - lo)))
        i1 = nE if hi is None else int(np.argmin(abs(eE - hi)))
        if i1 <= i0:
            raise ValueError("The notch is empty along 'eV'.")
        if i0 == 0 and i1 == nE and _area(ring) >= _area(outer) - tol:
            raise ValueError("The notch removes the whole cube.")

    def strictly_in(r, x, y, edge=tol):  # inside the anticlockwise convex ring r
        b = np.roll(r, -1, 0)
        return bool((_cross2(b - r, np.array([x, y]) - r) > edge).all())

    V = da.values
    xc, yc = da[dims[0]].values, da[dims[1]].values
    unit = np.eye(3)
    ex, ey, ez = unit
    faces = []
    E_notch = eE[[i0, i1]]
    step = min(np.diff(xc).min(), np.diff(yc).min())

    def wall(p, q, A_of, ev):  # a vertical wall along p -> q, data sampled on it
        L = np.hypot(*(q - p))
        d = (q - p) / L
        s_edges = np.linspace(0, L, max(2, int(np.ceil(L / step - 1e-6))) + 1)
        s_mid = (s_edges[1:] + s_edges[:-1]) / 2
        xy = p + s_mid[:, None] * d
        xy = np.c_[np.clip(xy[:, 0], xc[0], xc[-1]), np.clip(xy[:, 1], yc[0], yc[-1])]
        return {"o": np.r_[p, 0.0], "du": np.r_[d, 0.0], "dv": ez, "eu": s_edges,
                "ev": ev, "A": A_of(xy)}  # fmt: skip

    if ring is not None:
        inside_notch = functools.partial(strictly_in, ring)
        # floor (seen from above) or ceiling (seen from below) of the notch
        for k, layer, kind, ok in [
            (i0, i0 - 1, "up", i0 > 0 and eye[2] > 0),
            (i1, i1, "down", i1 < nE and eye[2] < 0),
        ]:
            if ok:
                faces.append(
                    {
                        "o": eE[k] * ez, "du": ex, "dv": ey, "eu": e[0], "ev": e[1],
                        "A": V[:, :, layer], "clip": _ring_path(ring),
                        "outline": [_closed(ring)], "kind": kind,
                        "inside": inside_notch,
                    }
                )  # fmt: skip
        # walls: ring edges inside the solid, seen from inside the notch
        interp = RegularGridInterpolator((xc, yc), V[:, :, i0:i1])
        for p, q in zip(ring, np.roll(ring, -1, 0), strict=True):
            if _on_sides(outer, p, tol) & _on_sides(outer, q, tol):
                continue
            d = q - p
            if -d[1] * eye[0] + d[0] * eye[1] <= 0:  # inward normal faces away
                continue
            f = wall(p, q, interp, eE[i0 : i1 + 1])
            f.update(outline=[_closed(_rectangle(f["eu"], E_notch))], kind="side")
            faces.append(f)
    # outer faces towards the viewer, with the notch cut out of them
    if abs(eye[2]) > 1e-9:
        top = eye[2] > 0
        reaches = i1 == nE if top else i0 == 0
        hole = ring if ring is not None and reaches else None
        pieces = _minus_hole(outer, hole)
        if pieces:

            def inside(x, y, hole=hole):
                return strictly_in(outer, x, y, -tol) and not (  # on the outline counts
                    hole is not None and strictly_in(hole, x, y)
                )

            faces.append(
                {
                    "o": eE[-1 if top else 0] * ez, "du": ex, "dv": ey, "eu": e[0],
                    "ev": e[1], "A": V[:, :, -1 if top else 0],
                    "clip": _ring_path(*pieces),
                    "outline": [_closed(r) for r in pieces],
                    "kind": "up" if top else "down", "inside": inside,
                }
            )  # fmt: skip
    full = RegularGridInterpolator((xc, yc), V)
    for k, (p, q) in enumerate(zip(outer, np.roll(outer, -1, 0), strict=True)):
        d = q - p
        if d[1] * eye[0] - d[0] * eye[1] <= 1e-9 * np.hypot(*d):  # outward normal
            continue
        side = [a for a in range(2) if abs(d[a]) <= tol and
                any(abs(p[a] - w) <= tol for w in (box[0, a], box[2, a]))]  # fmt: skip
        if side:  # along a data edge: the outer pixel layer, on its own grid
            a = side[0]
            b = 1 - a
            top_a = abs(p[a] - box[2, a]) <= tol
            f = {"o": box[2 if top_a else 0, a] * unit[a], "du": unit[b], "dv": ez,
                 "eu": e[b], "ev": eE,
                 "A": V[-1 if top_a else 0] if a == 0 else V[:, -1 if top_a else 0]}  # fmt: skip
            span = np.sort([p[b], q[b]])
        else:  # a wall across the data
            f = wall(p, q, full, eE)
            span = f["eu"][[0, -1]]
        along = [
            np.hypot(*(r - p)) if not side else r[1 - side[0]]
            for r in ([] if ring is None else ring)
            if k in _on_sides(outer, r, tol)
        ]
        h = None
        if len(along) > 1 and np.ptp(along) > tol:
            h = _rectangle(np.array([min(along), max(along)]), E_notch)
        pieces = _minus_hole(_rectangle(span, eE), h)
        if not pieces:
            continue  # the notch removes the whole face
        f.update(
            clip=_ring_path(*pieces), outline=[_closed(r) for r in pieces],
            kind="side",
        )  # fmt: skip
        faces.append(f)
    return faces


def _box_as_polygon(notch, dims, lims):
    """A block notch ``{dim: (lo, hi)}`` as a polygon notch."""
    if unknown := set(notch) - set(dims):
        raise ValueError(f"The notch has unknown dimensions {unknown}.")
    (xa, xb), (ya, yb) = (
        [lim if v is None else v for v, lim in zip(notch.get(d, (None, None)), lims[i], strict=True)]
        for i, d in enumerate(dims[:2])
    )  # fmt: skip
    return {
        "polygon": [(xa, ya), (xb, ya), (xb, yb), (xa, yb)],
        "eV": notch.get("eV", (None, None)),
    }


def _convex_ring(poly, what):
    """``poly`` as an anticlockwise ring, checked to be convex and not degenerate."""
    poly = np.asarray(poly, float)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError(f"{what} needs three or more (x, y) vertices.")
    if np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    if _area(poly) < 0:
        poly = poly[::-1]
    turns = _cross2(np.roll(poly, -1, 0) - poly, np.roll(poly, -2, 0) - poly)
    if _area(poly) <= 0 or (turns < -1e-12 * abs(turns).max()).any():
        raise ValueError(f"{what} must be convex and not degenerate.")
    return poly


def _clip_convex(subject, clipper):
    """The convex ring ``subject`` clipped to the anticlockwise convex ``clipper``."""
    out = np.asarray(subject, float)
    c = np.asarray(clipper, float)
    for a, b in zip(c, np.roll(c, -1, 0), strict=True):
        if not len(out):
            break
        s = _cross2(b - a, out - a)  # >= 0: inside, left of a -> b
        pts = []
        for p, q, sp, sq in zip(
            out, np.roll(out, -1, 0), s, np.roll(s, -1), strict=True
        ):
            if sp >= 0:
                pts.append(p)
            if (sp >= 0) != (sq >= 0):
                pts.append(p + (q - p) * sp / (sp - sq))
        out = np.array(pts).reshape(-1, 2)
    return out


def _tidy_ring(ring, tol):
    """``ring`` without repeated vertices or vertices on a straight edge."""
    out = []
    for v in ring:
        if not out or np.hypot(*(v - out[-1])) > tol:
            out.append(v)
    while len(out) > 1 and np.hypot(*(out[0] - out[-1])) <= tol:
        out.pop()
    out = np.array(out).reshape(-1, 2)
    if len(out) > 3:  # no wall bend there
        turn = _cross2(np.roll(out, -1, 0) - out, out - np.roll(out, 1, 0))
        out = out[abs(turn) > tol * np.ptp(out, axis=0).max()]
    return out


def _on_sides(ring, p, tol):
    """Indices k of the edges ring[k] -> ring[k + 1] that pass through p."""
    a = np.asarray(ring, float)
    d = np.roll(a, -1, 0) - a
    L = np.hypot(*d.T)
    rel = np.asarray(p, float) - a
    t = (rel * d).sum(1) / L
    near = abs(_cross2(d, rel)) / L <= tol
    return {k for k in range(len(a)) if near[k] and -tol <= t[k] <= L[k] + tol}


@read_only_result
def plot_fit(
    fit_results_ds, show_components=True, figsize=None, pane_height=450, **kwargs
):
    """Plot fit results from a fit stored in an xarray.Dataset.

    Parameters
    ----------
    fit_results_ds : xarray.Dataset
        Fit results from :func:`fit`. Must contain a ``fit_model`` variable.
    show_components : bool, optional
        If True (default) overlay individual model components as dashed lines.
    figsize : tuple of float, optional
        Figure size ``(width, height)`` in inches, passed to the underlying
        matplotlib figure. If None, matplotlib's default is used.
    pane_height : int, optional
        Height in pixels of the matplotlib pane in the interactive dashboard
        (multi-dimensional fits only). Defaults to 450.
    **kwargs : optional
    """

    def _plot_single_fit(fit_results, show_components, figsize, **kwargs):
        fig = Figure(figsize=figsize)
        for dim in fit_results.dims:
            if dim in kwargs:
                fit_results = fit_results.isel({dim: kwargs.pop(dim)})
        # Add the independent variable to the kwargs for plotting
        kwargs.setdefault("xlabel", fit_results_ds.attrs.get("independent_var", "x"))

        fit_model = fit_results["fit_model"].compute().item()
        fit_model.plot(fig=fig, **kwargs)
        for a in fig.axes:
            title = a.get_title()
            if title:
                a.set_title(
                    "\n".join(
                        textwrap.wrap(title, width=75, max_lines=4, placeholder=" …")
                    ),
                    fontsize="small",
                )
        if show_components and len(fit_model.components) > 1:
            ax = next(
                (a for a in fig.axes if "residual" not in a.get_ylabel().lower()),
                fig.axes[-1],
            )
            components = fit_model.eval_components()
            for component_name, component_data in components.items():
                if component_name != "_gauss_conv":
                    ax.plot(
                        fit_model.userkws["x"],
                        component_data,
                        label=component_name,
                        linestyle="--",
                    )
            ax.legend()
        return fig

    # Check the data array contains fit results
    if "fit_model" not in fit_results_ds:
        raise ValueError(
            "The passed data does not appear to be a DataSet containing fit results. Generate the relevant fit results "
            "by calling the `fit` method on a suitable DataArray, e.g. "
            "`fit_results = disp1.fit(model, 'eV', params)`"
        )

    if len(fit_results_ds["fit_model"].shape) == 0:
        fig = _plot_single_fit(fit_results_ds, show_components, figsize, **kwargs)
        display(fig)
    else:
        import panel as pn  # deferred: panel adds ~0.25 s to `import peaks`

        # Initialize Panel extension
        pn.extension()

        # Create sliders for dims
        sliders = {}
        for dim in fit_results_ds.dims:
            sliders[dim] = pn.widgets.IntSlider(
                name=dim, start=0, end=len(fit_results_ds[dim]) - 1, step=1, value=0
            )

        # Bind the plot function to the sliders, updating the plot dynamically
        interactive_plot = pn.bind(
            _plot_single_fit,
            fit_results=fit_results_ds,
            show_components=show_components,
            figsize=figsize,
            **sliders,
            **kwargs,
        )

        # Display the sliders and the plot in the notebook
        dashboard = pn.Column(
            pn.Row(*sliders.values()),
            pn.pane.Matplotlib(
                interactive_plot,
                tight=True,
                height=pane_height,
                format="svg",
                sizing_mode="fixed",
                align="start",
            ),
        )

        # if on doc builds, limit the number of states and embed the dashboard with those states
        if os.getenv("FORCE_NB_EXECUTION") == "1":
            max_docs_states = 12
            n_per_slider = max(2, int(max_docs_states ** (1 / len(sliders))))
            docs_states = {
                slider: sorted(
                    {
                        int(round(v))
                        for v in np.linspace(
                            slider.start,
                            slider.end,
                            min(n_per_slider, slider.end - slider.start + 1),
                        )
                    }
                )
                for slider in sliders.values()
            }
            return dashboard.embed(states=docs_states)

        dashboard.servable()
        return dashboard


@read_only_result
def plot_fit_test(data, model, params, show_components=True, **kwargs):
    """Compare a fit model evaluated for some fit parameters to a 1D data array.

    Parameters
    ----------
    data : xarray.DataArray
        The data to compare the model to.
    model : lmfit.Model
        The model to evaluate.
    params : lmfit.Parameters
        The parameters to evaluate the model with.
    show_components : bool, optional
        Whether to show the individual components of the model. Defaults to True.
    **kwargs : optional
        Additional standard matplotlib calls arguments to pass to the plot.
    """
    data = dequantify(data)

    if len(data.dims) != 1:
        raise ValueError(
            "Data must be 1D with the dimension corresponding to the indpependent variable."
        )

    # Evaluate the model
    model_result = model.eval(params=params, x=data[data.dims[0]].data)
    if show_components:
        components = model.eval_components(params=params, x=data[data.dims[0]].data)

    # Plot the data and the model
    data.plot(label="Data", marker="o", **kwargs)
    plt.plot(data[data.dims[0]].data, model_result, label="Model", **kwargs)
    if show_components:
        for component_name, component_data in components.items():
            if component_name != "_gauss_conv":
                plt.plot(
                    data[data.dims[0]].data,
                    component_data,
                    label=component_name,
                    linestyle="--",
                    **kwargs,
                )
    plt.legend()
    plt.show()


def plot_ROI(
    ROI,
    color="black",
    x=None,
    y=None,
    label=None,
    loc="best",
    ax=None,
    **plotting_kwargs,
):
    """This function plots a region of interest (ROI).

    Parameters
    ----------
    ROI : dict
        A dictionary of two lists which contains the vertices of the polygon for the ROI definition, in the form
        {'dim1': [pt1, pt2, pt3, ...], 'dim2'=[pt1', pt2', pt3', ...]}. As many points can be specified as required,
        but this should be given with the same number of points for each dimension.

    color : str, optional
        Matplotlib color to use for ROI plot. Defaults to 'black'.

    x : str, optional
        Specifies which coordinate to plot along the x-axis. Takes precedence over y (only one of x and y need to be
        specified, the other is set automatically). Defaults to the first coordinate listed in the ROI dictionary.

    y : str, optional
        Specifies which coordinate to plot along the y-axis. Defaults to the second coordinate listed in the ROI
        dictionary.

    label : str, optional
        ROI label to pass to a legend. Defaults to None (where no legend is plotted).

    loc : str, int, optional
        Standard matplotlib call to specify legend location. Defaults to 'best'.

    ax : numpy.ndarray, optional
        Specific matplotlib axis call. Defaults to None.

    **plotting_kwargs
        Additional standard matplotlib calls arguments to pass to the plot.

    Examples
    --------
    Example usage is as follows::

    from peaks import *

        disp = load('disp1.ibw')

        ROI1 = {'theta_par': [-8, -5.5, -3.1, -5.6], 'eV': [95.45, 95.45, 95.77, 95.77]}
        ROI2 = {'theta_par': [-9, -4, -2.5, -5.9], 'eV': [95.45, 95.45, 95.77, 95.77]}

        # Plot ROI
        plot_ROI(ROI1)
        plt.show()

        # Plot ROI on top of a dispersion with eV plotted along the x-axis.
        disp1.plot()
        plot_ROI(ROI1, x='eV')
        plt.show()

        # Plot ROIs on top of dispersions on specific axes, axes[0] and axes[1], with labels
        fig, axes= plt.subplots(ncols=2)
        disp.T.plot(ax=axes[0])
        plot_ROI(ROI1, label='ROI 1', ax=axes[0])
        disp.T.plot(ax=axes[1])
        plot_ROI(ROI2, label='ROI 2', ax=axes[1])

    """
    # Determine relevant dimensions for ROI
    dims = list(ROI)

    # Determine lists of vertices of ROI
    verts0 = ROI[dims[0]]
    verts1 = ROI[dims[1]]

    # Append initial value to end to close polygon
    verts0.append(verts0[0])
    verts1.append(verts1[0])

    # By default, plot the second dimension as the y-axis
    yax = 1

    # Check if definition of x- or y-axis is given
    if x:
        yax = 1 - dims.index(x)
    elif y:
        yax = dims.index(y)

    # Plot the ROI
    if ax:  # If particular axis specified
        if yax == 0:
            ax.plot(verts1, verts0, color=color, label=label, **plotting_kwargs)
        else:
            ax.plot(verts0, verts1, color=color, label=label, **plotting_kwargs)
    else:  # Otherwise just call with plt
        if yax == 0:
            plt.plot(verts1, verts0, color=color, label=label, **plotting_kwargs)
        else:
            plt.plot(verts0, verts1, color=color, label=label, **plotting_kwargs)

    # If called with label, plot the legend
    if label:
        if ax:  # If particular axis specified
            ax.legend(loc=loc)
        else:  # Otherwise just call with plt
            plt.legend(loc=loc)

    # Tidy up the layout
    plt.tight_layout()


def plot_kpar_cut(
    hv=21.2,
    Eb=0,
    theta_par_range=(-15, 15),
    polar=0,
    tilt=0,
    defl_perp=0,
    ana_type="I",
    ax=None,
    label_cut=True,
    flip=False,
    **kwargs,
):
    """Plot the k_par cut along the analyser slit for a given set of angle parameters.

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
    ax : matplotlib.axes.Axes, optional
        Matplotlib axes object to plot on (default=None).
    label_cut : bool, optional
        Whether to label the cut with the angles used (default=True).
    flip : bool, optional
        Whether to flip the kx and ky axes (default=False).
    **kwargs
        Additional keyword arguments to pass to the plot.
    """
    from peaks.core.process.k_conversion import get_kpar_cut

    kx, ky = get_kpar_cut(
        hv=hv,
        Eb=Eb,
        theta_par_range=theta_par_range,
        polar=polar,
        tilt=tilt,
        defl_perp=defl_perp,
        ana_type=ana_type,
    )

    if not ax:
        fig, ax = plt.subplots()
    if not flip:
        ax.plot(kx, ky, **kwargs)
    else:
        ax.plot(ky, kx, **kwargs)

    if label_cut:
        # Add label to the line showing the tilt and polar angles
        angle_label = f"Pol.: {polar}°, Tilt: {tilt}°"
        label_pos = [kx[-1], ky[-1]] if not flip else [ky[-1], kx[-1]]
        if defl_perp:
            angle_label += f", Defl. perp.: {defl_perp}°"
        ax.text(
            label_pos[0],
            label_pos[1],
            angle_label,
            fontsize=8,
            ha="center",
            va="bottom",
            rotation=0,
            color="black",
        )


def plot_kz_cut(
    hv=21.2,
    Eb=0,
    polar_or_tilt=0,
    theta_par_range=(-15, 15),
    V0=None,
    ax=None,
    label_cut=True,
    **kwargs,
):
    """Plot the kz-dep of the cut along the analyser slit for given parameters.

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
    ax : matplotlib.axes.Axes, optional
        Matplotlib axes object to plot on (default=None).
    label_cut : bool, optional
        Whether to label the cut with the photon energy used (default=True).
    **kwargs
        Additional keyword arguments to pass to the plot.
    """
    from peaks.core.process.k_conversion import get_kz_cut

    kx, kz = get_kz_cut(
        hv=hv,
        Eb=Eb,
        theta_par_range=theta_par_range,
        polar_or_tilt=polar_or_tilt,
        V0=V0,
    )

    if not ax:
        fig, ax = plt.subplots()

    ax.plot(kx, kz, **kwargs)

    if label_cut:
        # Add label to the line showing the photon energy
        label = f"hv: {hv} eV  "
        ax.text(
            kx[0],
            kz[0],
            label,
            fontsize=10,
            ha="right",
            va="bottom",
            rotation=0,
            color="black",
        )


@read_only_result
def plot_nanofocus(data, focus=None):
    """Function to determine the focus of a scan obtained at the nano branch of the I05 beamline at Diamond Light
    Source, and plot the results.

    The function works by determining the focal position at which a scanned feature becomes sharpest.

    Parameters
    ----------
    data : xarray.DataArray
        The 2D (or 4D) focussing scan data with some spatial direction dimension and some focussing direction
        dimension (and additionally theta_par and eV dimensions for 4D data).

    focus : str, optional
        The dimension of the data that represents the focussing direction.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        focus_scan = load('i05-1-12345.nxs')

        # Plot the results of how the sharpness of a feature varies with defocus, determining the focal position
        focus_scan.plot_nanofocus()

    """
    # Check if the focus dimension is specified, and if not, try to guess it from the data
    if not focus:
        # If no focus dimension is specified, try to guess it from the data
        if "defocus" in data.dims:
            focus = "defocus"
        elif "zpz" in data.dims:
            focus = "zpz"
        elif "smdefocus" in data.dims:
            focus = "smdefocus"
        elif "laserz" in data.dims:
            focus = "laserz"
        else:
            raise ValueError(
                "No focus dimension specified and could not be guessed from the data. Please specify the focus "
                "dimension."
            )

    # Ensure the data is a 2D DataArray by integrating in energy and angle space if required
    if len(data.dims) == 4:
        data = data.mean(["theta_par", "eV"], keep_attrs=True)

    # Extract the spatial dimension
    data_dims = list(data.dims)
    data_dims.remove(focus)
    spatial = data_dims[0]

    # Determine the step of the focus dimension
    focus_step = data[focus].data[1] - data[focus].data[0]

    # Set up a subplot to plot the focussing analysis
    fig, axes = plt.subplots(figsize=(12, 14), ncols=2, nrows=3)

    # Plot the intensity map
    data.plot(x=focus, ax=axes[0, 0], add_colorbar=False)

    # Plot focus-dependent cuts through the spatial dimension (using the plot_DCs function)
    try:
        plot_DCs(data, color="black", offset=0.1, norm=False, ax=axes[0, 1], y=spatial)
    except ValueError:
        plot_DCs(
            data,
            color="black",
            offset=0.1,
            norm=False,
            ax=axes[0, 1],
            stack_dim=spatial,
        )
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_xticks([])
    axes[0, 1].set_title("Line cuts", fontsize=16)

    # Calculate and plot the focus-dependent means of the absolute values of the derivatives along the spatial
    # dimension
    mean_abs_deriv = abs(data.diff(spatial)).mean(spatial)
    mean_abs_deriv.plot(ax=axes[1, 0], c="black")

    # Estimate and plot the focal point from the focus-dependent means of the absolute values of the derivatives
    # along the spatial dimension
    mean_abs_deriv_smoothed = mean_abs_deriv.smooth(**{focus: 2 * focus_step})
    mean_abs_deriv_smoothed.plot(ax=axes[1, 0], c="black", alpha=0.2)
    max_mean_abs_deriv = mean_abs_deriv_smoothed.argmax(dim=focus)
    focal_point_mean_abs_deriv = mean_abs_deriv[focus].data[max_mean_abs_deriv]
    axes[1, 0].set_title(
        "Mean of the abs(deriv) estimate: {focal_point}".format(
            focal_point=focal_point_mean_abs_deriv
        ),
        fontsize=16,
    )
    axes[1, 0].axvline(focal_point_mean_abs_deriv, c="black", linestyle="--")
    axes[1, 0].set_ylabel("Intensity (arb. units)")
    axes[1, 0].set_yticks([])

    # Calculate and plot the focus-dependent maximums of the absolute values of the derivatives along the spatial
    # dimension
    max_abs_deriv = abs(data.diff(spatial)).max(spatial)
    max_abs_deriv.plot(ax=axes[1, 1], c="black")

    # Estimate and plot the focal point from the focus-dependent maximums of the absolute values of the derivatives
    # along the spatial dimension
    max_abs_deriv_smoothed = max_abs_deriv.smooth(**{focus: 2 * focus_step})
    max_abs_deriv_smoothed.plot(ax=axes[1, 1], c="black", alpha=0.2)
    max_max_abs_deriv = max_abs_deriv_smoothed.argmax(dim=focus)
    focal_point_max_abs_deriv = max_abs_deriv[focus].data[max_max_abs_deriv]
    axes[1, 1].set_title(
        "Max of the abs(deriv) estimate: {focal_point}".format(
            focal_point=focal_point_max_abs_deriv
        ),
        fontsize=16,
    )
    axes[1, 1].axvline(focal_point_max_abs_deriv, c="black", linestyle="--")
    axes[1, 1].set_ylabel("Intensity (arb. units)")
    axes[1, 1].set_yticks([])

    # Calculate and plot the focus-dependent variance along the spatial dimension
    variance = data.var(spatial)
    variance.plot(ax=axes[2, 0], c="black")

    # Estimate and plot the focal point from the focus-dependent variance along the spatial dimension
    variance_smoothed = variance.smooth(**{focus: 2 * focus_step})
    variance_smoothed.plot(ax=axes[2, 0], c="black", alpha=0.2)
    max_variance = variance_smoothed.argmax(dim=focus)
    focal_point_max_variance = variance[focus].data[max_variance]
    axes[2, 0].set_title(
        "Max of the variance estimate: {focal_point}".format(
            focal_point=focal_point_max_variance
        ),
        fontsize=16,
    )
    axes[2, 0].axvline(focal_point_max_variance, c="black", linestyle="--")
    axes[2, 0].set_ylabel("Intensity (arb. units)")
    axes[2, 0].set_yticks([])

    # Perform a fast Fourier transform (FFT) analysis of the data to look for increased higher frequencies
    # indicative of a sharper step, by transforming the spatial dimension of the data to frequency space
    FFT_data = data.copy(deep=False)
    if focus != data.dims[0]:  # Ensure data shape is as expected
        FFT_data = FFT_data.T
        FFT_data.data = abs(fft(dequantify(data).T.data))  # Perform FFT
    else:
        FFT_data.data = abs(fft(dequantify(data).data))  # Perform FFT
    FFT_data = FFT_data.pint.quantify(data.pint.units)
    FFT_data_out = FFT_data.isel({spatial: FFT_data.argmax(dim=spatial).data[0] + 1})

    # Plot the FFT analysis results
    FFT_data_out.plot(ax=axes[2, 1], c="black")

    # Estimate and plot the focal point from the FFT analysis
    FFT_data_out_smoothed = FFT_data_out.smooth(**{focus: 2 * focus_step})
    FFT_data_out_smoothed.plot(ax=axes[2, 1], c="black", alpha=0.2)
    max_FFT = FFT_data_out_smoothed.argmax(dim=focus)
    focal_point_max_FFT = FFT_data_out[focus].data[max_FFT]
    axes[2, 1].set_title(
        "Fast Fourier transform estimate: {focal_point}".format(
            focal_point=focal_point_max_FFT
        ),
        fontsize=16,
    )
    axes[2, 1].axvline(focal_point_max_FFT, c="black", linestyle="--")
    axes[2, 1].set_ylabel("Intensity (arb. units)")
    axes[2, 1].set_yticks([])

    # Determine the average focal position estimate (removing any estimate outliers that are more than 2 std away
    # from the mean of the estimates)
    estimates = np.array(
        [
            focal_point_mean_abs_deriv,
            focal_point_max_abs_deriv,
            focal_point_max_variance,
            focal_point_max_FFT,
        ]
    )
    estimates_no_outliers = []
    for i, item in enumerate(abs(abs(estimates) - abs(estimates.mean()))):
        if item <= (2 * estimates.std()):
            estimates_no_outliers.append(estimates[i])
    avg_estimate = round(np.mean(estimates_no_outliers), 2)

    # Plot the average focal position
    axes[0, 0].set_title(
        "Intensity map ({focus} estimate: {avg_estimate})".format(
            focus=focus, avg_estimate=avg_estimate
        ),
        fontsize=16,
    )
    axes[0, 0].axvline(avg_estimate, c="#ECDE00", linestyle="dotted")
    axes[1, 0].axvline(avg_estimate, c="#ECDE00", linestyle="dotted")
    axes[1, 1].axvline(avg_estimate, c="#ECDE00", linestyle="dotted")
    axes[2, 0].axvline(avg_estimate, c="#ECDE00", linestyle="dotted")
    axes[2, 1].axvline(avg_estimate, c="#ECDE00", linestyle="dotted")

    plt.tight_layout()
