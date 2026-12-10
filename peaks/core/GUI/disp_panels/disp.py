"""Master function for interactive display panels."""

import xarray as xr

from peaks.core.utils.misc import dequantify, read_only_result


@read_only_result
def disp(data, primary_dim=None, exclude_from_centering="eV", backend=None):
    """GUI data viewer for 2D, 3D, or 4D data. Click on the Help menu of the GUI to see keyboard shortcuts.
    Default display mode is based on the conventional `peaks` data structure for ARPES data, but can be modified by
    passing the relevant parameters in the function call.

    Parameters
    ----------
    data : list or xarray.DataArray
         Either a single 2D, 3D, or 4D :class:`xarray.DataArray` or a list of 2D :class:`xarray.DataArray` objects.

    primary_dim : str or tuple of str or list of str, optional
        The primary dimension for the viewer, should be a single dim for 2D and 3D plots or a tuple or list of two
        dims for a 4D plot. Primary dim will be shown:

        - on the y-axis for 2D plots
        - as the axis perpendicular to the central panel for 3D plots
        - on the y- and x-axes of the primary data explorer panel (left) for 4D plots

        Default behaviour is based on the conventional peaks data structure for ARPES data.

    exclude_from_centering : str or tuple of str or list of str or None, optional
        The dimension to exclude from centering for 2D and 3D data. Default is 'eV'.

    backend : {"qt", "notebook"}, optional
        Where to show the viewer: ``"qt"`` opens a native window, ``"notebook"`` embeds it
        in the JupyterLab or marimo cell output. Defaults to ``pks.opts.gui.backend``
        (``"qt"`` unless changed).

    Returns
    -------
    QWidgetRFB or None
        The inline viewer for the notebook backend (display it as the cell's last
        expression; it has ``.suspend()`` and ``.close()`` methods), otherwise None.

    Examples
    --------
    Example usage is as follows::

        # To display a single dispersion
        disp = pks.load('disp.ibw')  # Load the dispersion
        disp.disp()  # Display it in the UI

        # To display a set of 2D dispersions with theta_par axis on the vertical axis
        multiple_disp = pks.load(['disp1.nxs','disp2.nxs','disp3.nxs'],names=['1','2','3'])  # Load dispersions into a DataTree
        multiple_disp.disp(primary_dim='theta_par')  # Open dispersions in viewer and show theta_par on y-axis

        # To display a Fermi surface map
        FS_map = pks.load('FS_map.nxs')
        FS_map.disp()

        # To display a spatial map with x1 on the vertical axis
        SM = pks.load('spatial_map.nxs')
        SM.disp(primary_dim=('x1', 'x2'))  # Show x1 on y-axis and x2 on x-axis

    Notes
    -----
    In Jupyter or IPython, calling ``disp`` automatically enables the Qt6 GUI event loop when required.
    The display window remains interactive and the notebook or IPython prompt remains available::

        data.disp()

    To open several display windows simultaneously, set the maximum allowed viewers option::


        import peaks as pks
        pks.opts.gui.max_viewers = 2

        disp1.disp()

        # In a new cell
        disp2.disp()

    To show viewers inline in a JupyterLab or marimo notebook instead of in pop-out windows::

        pks.opts.gui.backend = "notebook"  # or data.disp(backend="notebook")
        data.disp()

    The inline viewer has Suspend and Close buttons. Re-running the cell replaces its
    viewer and restores its crosshairs, ranges and colour settings. When
    ``opts.gui.max_viewers`` is reached, the oldest inline viewer is suspended (kept as
    a static image) to make room; native windows are never closed automatically.
    ``pks.gui.suspend_all()`` and ``pks.gui.close_all()`` act on all viewers.

    In a regular Python script, ``disp`` starts the Qt event loop and blocks until the display window is closed::

        if __name__ == "__main__":
            data.disp()  # Blocks until panel is closed
            print("Viewer closed")

    To open several display windows, create them inside a viewer session::

        import peaks as pks

        from peaks.core.GUI.GUI_utils.qt_runtime import viewer_session

        pks.opts.gui.max_viewers = 2

        if __name__ == "__main__":
            with viewer_session():
                data1.disp()
                data2.disp()


    """
    # If a DataTree instance is passed, try to parse into a form `.disp` can handle
    err_str = (
        "DataTree does not meet the required format to call `.disp`. It should either be a single leaf or a tree "
        "of multiple leaves each containing a Dataset with a single data variable of `data`. If a multi-leaf "
        "tree, only the 2D DataArrays are parsed."
    )
    if isinstance(data, xr.DataTree):
        if len(data.children) == 0:
            try:
                data = data.data
            except AttributeError as e:
                raise ValueError(err_str) from e
        else:
            try:
                data = [
                    node.get_DataArray()
                    for node in data.subtree
                    if not node.is_empty and len(node.data.dims) == 2
                ]
            except AttributeError as e:
                raise ValueError(err_str) from e
            if not data:  # If a datatree with no 2D leaves is passed
                raise ValueError(err_str)

    if isinstance(data, list):
        for array in data:
            if isinstance(array, xr.DataArray):
                if len(array.dims) != 2:
                    raise ValueError(
                        "Unexpected dimensionality: only 2D xr.DataArrays are supported "
                        "for passing to `.disp` in a list."
                    )
            else:
                raise ValueError(
                    "Unexpected data type: only 2D xr.DataArrays are supported "
                    "for passing to `.disp` in a list."
                )

        from peaks.core.GUI.disp_panels.disp_2d import _disp_2d

        return _disp_2d(
            data,
            primary_dim=primary_dim,
            exclude_from_centering=exclude_from_centering,
            backend=backend,
        )

    elif isinstance(data, xr.DataArray):
        if 1 in data.shape:  # Check if there is a dummy axis that can be squeezed
            data = data.squeeze()
        ndim = len(data.dims)
        if ndim == 2:
            from peaks.core.GUI.disp_panels.disp_2d import _disp_2d

            return _disp_2d(
                [data],
                primary_dim=primary_dim,
                exclude_from_centering=exclude_from_centering,
                backend=backend,
            )
        elif ndim == 3:
            from peaks.core.GUI.disp_panels.disp_3d import _disp_3d

            return _disp_3d(
                dequantify(data),
                primary_dim=primary_dim,
                exclude_from_centering=exclude_from_centering,
                backend=backend,
            )
        elif ndim == 4:
            from peaks.core.GUI.disp_panels.disp_4d import _disp_4d

            return _disp_4d(dequantify(data), primary_dim=primary_dim, backend=backend)
        else:
            raise ValueError(
                "Number of dimensions not supported for interactive display. "
                "Only 2D, 3D, or 4D xr.DataArrays are supported."
            )
    else:
        raise ValueError(
            "Data type not currently supported for interactive display. Only single 2D, 3D, or 4D xr.DataArrays or"
            "a list of 2D xr.DataArrays are supported."
        )
