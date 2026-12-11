"""Miscellaneous helper functions."""

import contextlib
import contextvars
import functools
import html
import itertools
import os
import re
import sys
import time
import warnings
from typing import Literal

import numpy as np
import pint
import xarray as xr
from dask.callbacks import Callback
from IPython.display import Javascript, Markdown, display
from pint_xarray import conversion
from pint_xarray.accessors import units_to_str_or_none
from termcolor import colored
from tqdm.auto import tqdm

_CalloutKind = Literal["neutral", "warn", "success", "info", "danger"]

# Map peaks/bootstrap warning types to marimo callout kinds
_MARIMO_CALLOUT_KINDS: dict[str, _CalloutKind] = {
    "info": "info",
    "warning": "warn",
    "success": "success",
    "danger": "danger",
}


class _Callout(Markdown):
    """Markdown alert box that falls back to readable plain text where Markdown is not rendered
    (scripts, terminal IPython), since ``display`` prints the ``repr`` there."""

    def __init__(self, data, plain_text):
        super().__init__(data)
        self._plain_text = plain_text

    def __repr__(self):
        return self._plain_text


def _read_only(data):
    """A stand-in for ``data`` sharing its buffer: a read-only view of a numpy array, a new dask ``Array``
    object on the same graph, and always a new pint Quantity around either."""
    import dask.array

    if isinstance(data, pint.Quantity):
        # A new Quantity: pint's in-place operators rebind the magnitude on the Quantity object itself
        return type(data)(_read_only(data.magnitude), data.units)
    if isinstance(data, np.ndarray) and data.flags.writeable:
        view = data.view()
        view.flags.writeable = False
        return view
    if isinstance(data, dask.array.Array):
        # A new Array object: dask item assignment (``x[mask] = 0``) rewrites the graph of the object in place
        return dask.array.Array(data.dask, data.name, data.chunks, meta=data._meta)
    return data


_PEAKS_CALL_DEPTH = contextvars.ContextVar("peaks_call_depth", default=0)


def read_only_mode():
    """Return True if strict read-only mode is on (``pks.opts.data.read_only``)."""
    from peaks.core.options import opts

    return opts.data.read_only


def _freeze_array(data):
    """Make an in-memory numpy array (also in a Quantity), and the arrays it views, read-only in place."""
    array = getattr(data, "magnitude", data)
    while isinstance(array, np.ndarray):
        if array.flags.writeable:
            array.flags.writeable = False
        array = array.base


def freeze(obj, in_place=False):
    """Make the in-memory data and non-index coordinates of ``obj`` read-only, without copying.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset or xarray.DataTree, or a tuple, list or dict of them
        The data. Anything else is returned unchanged.
    in_place : bool, optional
        If False (default), the variables of ``obj`` are given read-only views of their arrays: for data
        peaks has just made, which nothing else holds. If True, the arrays themselves (and the arrays they
        are views of) are made read-only, for data that other objects also hold.

    Returns
    -------
    The same object, ``obj``.

    Notes
    -----
    Lazy data (dask, or file backends) are left as they are: dask data are copy-on-write already.
    """

    def fix(var):
        if in_place:
            _freeze_array(var._data)
        elif isinstance(getattr(var._data, "magnitude", var._data), np.ndarray):
            var.data = _read_only(var._data)

    if isinstance(obj, (tuple, list)):
        for item in obj:
            freeze(item, in_place)
    elif isinstance(obj, dict):
        for item in obj.values():
            freeze(item, in_place)
    elif isinstance(obj, xr.DataTree):
        for node in obj.subtree:
            for name, var in node.dataset.variables.items():
                if name not in node.dataset.xindexes:
                    fix(var)
    elif isinstance(obj, (xr.DataArray, xr.Dataset)):
        variables = dict(obj.coords.variables)
        if isinstance(obj, xr.DataArray):
            variables[None] = obj.variable
        else:
            variables.update(obj.data_vars.variables)
        for name, var in variables.items():
            if name not in obj.xindexes:
                fix(var)
    return obj


def in_peaks_tool():
    """Return True when called from inside a peaks tool called as an accessor method (or load)."""
    return _PEAKS_CALL_DEPTH.get() > 0


_PEAKS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def warn_in_place(old, new):
    """Issue a :class:`FutureWarning` for in-place API, naming its copy-returning replacement.

    The warning is attributed to the first caller outside peaks, so it points at the user's own line.

    Parameters
    ----------
    old : str
        The deprecated call, e.g. ``"dt.add(...)"``.
    new : str
        The replacement, e.g. ``"dt = dt.assign_data(...)"``.
    """
    frame, level = sys._getframe(1), 2
    while frame is not None and frame.f_code.co_filename.startswith(_PEAKS_DIR + os.sep):
        frame, level = frame.f_back, level + 1
    warnings.warn(
        f"`{old}` changes the data in place and will be removed in a future release. "
        f"Use `{new}`, which returns a new object instead.",
        FutureWarning,
        stacklevel=level,
    )


def call_with_read_only_result(func, *args, **kwargs):
    """Call ``func``; in strict read-only mode, make the result of the outermost peaks call read-only.

    Calls made inside a peaks tool (depth > 0) return their results unchanged, so tools can still work on
    their own intermediates in place.
    """
    if not read_only_mode():
        return func(*args, **kwargs)
    token = _PEAKS_CALL_DEPTH.set(_PEAKS_CALL_DEPTH.get() + 1)
    try:
        result = func(*args, **kwargs)
    finally:
        _PEAKS_CALL_DEPTH.reset(token)
    return freeze(result) if _PEAKS_CALL_DEPTH.get() == 0 else result


def read_only_result(func):
    """Decorate ``func`` so that, in strict read-only mode, its result is read-only."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return call_with_read_only_result(func, *args, **kwargs)

    wrapper._peaks_read_only_result = True
    return wrapper


def shared_copy(obj):
    """Return a copy of an xarray object that shares its data with ``obj``, with the data read-only.

    For tools that change only metadata or select part of the data: no data are copied, and in-place
    arithmetic on the result (``new /= 3``) raises instead of also changing ``obj``. Write ``new = new / 3``,
    or take a ``.copy()`` first. Non-index coordinates are made read-only in the same way. Dask data are not
    read-only but get their own Array (and Quantity) objects, so in-place changes on either side stay there.
    Lazily opened (non-dask) files are left as they are, and not loaded.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset or xarray.DataTree
        The object to copy.

    Returns
    -------
    xarray.DataArray or xarray.Dataset or xarray.DataTree
        A copy with its own attrs, sharing the (read-only) data.
    """
    if isinstance(obj, xr.DataTree):
        return obj.map_over_datasets(shared_copy)
    new = obj.copy(deep=False)
    variables = dict(new.coords.variables)
    variables[None] = new.variable if isinstance(new, xr.DataArray) else None
    if isinstance(new, xr.Dataset):
        variables.update(new.data_vars.variables)
    for name, var in variables.items():
        # ``_data``, not ``.data``: reading ``.data`` would load lazily opened files
        if var is not None and name not in new.xindexes:
            if isinstance(var._data, (np.ndarray, pint.Quantity)) or hasattr(
                var._data, "dask"
            ):
                var.data = _read_only(var._data)
    if read_only_mode():
        # Strict mode: the input is read-only too, so neither side can change the other
        freeze(obj, in_place=True)
    return new


def analysis_warning(text, warn_type="info", title="Analysis info", quiet=False):
    """Tool to display a string as a warning in a formatted box.
    In marimo notebooks, renders as a ``marimo.callout`` instead. Outside a notebook (scripts, terminal IPython),
    prints the title and text as plain text with any HTML markup stripped.

    Parameters
    ----------
    text : str
        Text string to be displayed.

    warn_type : str, optional
        Warning box type:
            info : blue box (default)
            warning : yellow box
            success : green box
            danger : red box

    title : str, optional
        Title to be displayed in box. Defaults to `Analysis info`.

    quiet : bool, optional
        Determines whether the warning is displayed. Defaults to False.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Display a blue warning box informing the user that the data is being loaded
        pks.analysis_warning('Loading file into DataArray format.', warn_type='info', title='Loading info')

        # Display a red warning box informing the user that the fitting analysis failed
        pks.analysis_warning('Fitting result could not converge.', warn_type='danger', title='Analysis info')

    """
    # Display warning
    if not quiet:
        if _in_marimo():
            import marimo as mo

            w_kind = _MARIMO_CALLOUT_KINDS.get(warn_type, "info")
            mo.output.append(mo.callout(mo.md(f"**{title}:** {text}"), kind=w_kind))
        else:
            plain_text = re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", str(text)))
            display(
                _Callout(
                    '<div class="alert alert-block alert-%s"><b>%s: </b> %s </div>'
                    % (warn_type, title, text),
                    f"{title}: {html.unescape(plain_text)}",
                )
            )


def dequantify(obj):
    """Return ``obj.pint.dequantify()`` without copying the data.

    pint-xarray's own ``dequantify`` ends with a deep ``obj.copy()``, a full copy of the data. This runs the same
    steps but writes the ``units`` attributes onto the already-new object from the earlier steps instead. The
    result shares the data with ``obj`` (do not modify it in place) and has its own ``attrs`` dicts; metadata
    models in them may be shared, which is safe as peaks only ever replaces those, never mutates them.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        The data to strip the units from.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        The data without pint units, with ``units`` attributes as from ``obj.pint.dequantify()``.
    """
    units = conversion.extract_unit_attributes(obj)
    units.update(conversion.extract_units(obj))
    units = units_to_str_or_none(units, None)
    out = conversion.strip_unit_attributes(conversion.strip_units(obj))
    if isinstance(out, xr.DataArray):
        variables = itertools.chain([(out.name, out)], out.coords.items())
    else:
        variables = out.variables.items()
    for name, var in variables:
        if units.get(name) is not None:
            var.attrs["units"] = units[name]
    return out


def dequantify_quantify_wrapper(func):
    """Decorator stripping pint units of first arg before calling ``func`` and re-appling them.

    The units are stripped without copying the data (see :func:`dequantify`), so ``func`` must not modify its
    first argument's data in place.
    """

    def wrapper(*args, **kwargs):
        # Apply dequantify to the first argument
        args = (dequantify(args[0]),) + args[1:]

        # Call the original function
        result = func(*args, **kwargs)

        # Apply quantify to the result
        if isinstance(result, (xr.DataArray, xr.Dataset)):
            result = result.pint.quantify()
            # Check if there is a single-length coord with Units that should be dequantified
            for dim, coord in result.coords.items():
                if coord.size == 1:
                    result = result.assign_coords({dim: coord.pint.dequantify()})
        return result

    return wrapper


@contextlib.contextmanager
def silence_unit_warnings():
    """Suppresses pint's :class:`UnitStrippedWarning` within its block."""
    from pint import UnitStrippedWarning

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UnitStrippedWarning)

        yield


def format_colored_dict(d, indent_level=0, col_cycle=0):
    """Recursive function to format dictionary with colored keys."""
    colours = ["green", "blue", "red", "yellow"]
    indent = "    " * indent_level
    current_color = colours[col_cycle % len(colours)]  # Cycle through colors
    formatted_str = ""
    for key, value in d.items():
        if isinstance(value, dict):  # Nested dictionary (recursive case)
            formatted_str += f"{indent}{colored(key, current_color)}:\n"
            formatted_str += format_colored_dict(value, indent_level + 1, col_cycle + 1)
        else:  # Base case (simple value)
            formatted_str += (
                f"{indent}{colored(key, current_color)}: {colored(value, 'black')}\n"
            )
    return formatted_str


def make_cell(text, below=True, execute=True):
    """Generate a new cell in the Jupyter notebook, directly below or above the currently running cell.

    Parameters
    ----------
    text : str
        Code to be generated in new cell.

    below : bool, optional
        Determines whether the new cell is generated below the currently running cell (as opposed to above).
        Defaults to True.

    execute : bool, optional
        Determines whether the newly generated cell is automatically executed. Defaults to True.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        # Generate a cell below which creates variable a that is equal to 2, and execute it
        make_cell('a=2')

        # Generate a cell above which calculates 5+7, but do not execute it
        make_cell('5+7', below=False, execute=False)

    """
    # Ensure text is in an appropriate format
    text = text.replace("\n", "\\n").replace("'", "\\'")

    if below:
        if execute:
            # Generate and execute new cell below
            display(
                Javascript(
                    """
            var cell = IPython.notebook.insert_cell_below('code')
            cell.set_text('"""
                    + text
                    + """')
            cell.execute()
            """
                )
            )
        else:
            # Generate but do not execute new cell below
            display(
                Javascript(
                    """
            var cell = IPython.notebook.insert_cell_below('code')
            cell.set_text('"""
                    + text
                    + """')
            """
                )
            )
    else:
        if execute:
            # Generate and execute new cell above
            display(
                Javascript(
                    """
            var cell = IPython.notebook.insert_cell_above('code')
            cell.set_text('"""
                    + text
                    + """')
            cell.execute()
            """
                )
            )
        else:
            # Generate but do not execute new cell above
            display(
                Javascript(
                    """
            var cell = IPython.notebook.insert_cell_above('code')
            cell.set_text('"""
                    + text
                    + """')
            """
                )
            )


class DaskTQDMProgressBar(Callback):
    """A global Dask progress bar using tqdm that mimics Dask's ProgressBar(minimum=...)."""

    def __init__(self, desc="Dask compute", minimum=1.0, mininterval=0.1):
        """
        Parameters
        ----------
        desc : str, optional
            Label for the progress bar. Defaults to "Dask compute".
        minimum : float, optional
            Delay (in seconds) before showing the bar. Defaults to 1.0.
        mininterval : float, optional
            Minimum interval between visual updates (in seconds). Defaults to 0.1.
        """
        self.desc = desc
        self.minimum = minimum
        self.mininterval = mininterval
        self._tqdm = None
        self._start_time = None
        self._pending_updates = 0
        self._showing = False

    def _start_state(self, dsk, state):
        self.total = sum(
            len(state[k]) for k in ["ready", "waiting", "running", "finished"]
        )
        self._start_time = time.time()
        self._pending_updates = 0
        self._showing = False

    def _posttask(self, key, result, dsk, state, id):
        self._pending_updates += 1
        elapsed = time.time() - self._start_time

        if not self._showing and elapsed >= self.minimum:
            self._tqdm = tqdm(
                total=self.total,
                desc=self.desc,
                leave=True,
                mininterval=self.mininterval,
            )
            self._tqdm.update(self._pending_updates)
            self._showing = True
        elif self._showing:
            self._tqdm.update(1)

    def _finish(self, dsk, state, errored):
        if self._tqdm:
            self._tqdm.close()


def _in_marimo():
    """Return True if running inside a marimo notebook."""
    mo = sys.modules.get("marimo")
    if mo is None:
        return False
    try:
        return bool(mo.running_in_notebook())
    except AttributeError:
        return False
