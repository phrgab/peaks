"""Interactive panel for building an lmfit model and starting parameters for `.fit`."""

import html
import inspect
import itertools
import operator
import os
import re
import sys
import threading
import types
from functools import reduce

import lmfit
import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6 import QtCore, QtWidgets

from peaks.core.fitting import fit as fit_module
from peaks.core.fitting import models
from peaks.core.fitting.fit import interpolate_keyframes, interpolate_keyframes_nd
from peaks.core.GUI.disp_panels.disp_4d import _PolygonROI
from peaks.core.GUI.GUI_utils import qt_runtime


def _model(cls, **options):
    """Constructor code for a model in `peaks.core.fitting.models`."""
    args = "".join(f"{k}={v!r}, " for k, v in options.items()).replace("'", '"')
    return f'{cls}({args}prefix="{{prefix}}")'


SHIRLEY = "Shirley"  # active Shirley background of the peaks (see ActiveShirleyModel)
NO_PEAKS = "Add a peak first: the Shirley background is made by the peaks."
# Menu of components: group -> {label: constructor code}, where a nested dict is a
# submenu. The panel evaluates the code (with the prefix) to make the component and
# the generated code prints it, so the two always match.
CATALOGUE = {
    "Peaks": {
        "Gaussian": _model("GaussianModel"),
        "Lorentzian": _model("LorentzianModel"),
        "Voigt": _model("VoigtModel"),
        "Pseudo-Voigt": _model("PseudoVoigtModel"),
        "Doniach-Sunjic": _model("DoniachModel"),
        "Pearson VII": _model("Pearson7Model"),
        "Moffat": _model("MoffatModel"),
        "Student's t": _model("StudentsTModel"),
        "Breit-Wigner-Fano": _model("BreitWignerModel"),
        "Log-normal": _model("LognormalModel"),
    },
    "Asymmetric peaks": {
        "Skewed Gaussian": _model("SkewedGaussianModel"),
        "Skewed Voigt": _model("SkewedVoigtModel"),
        "Split Lorentzian": _model("SplitLorentzianModel"),
        "Exponential Gaussian": _model("ExponentialGaussianModel"),
    },
    "Backgrounds": {
        "Constant": _model("ConstantModel"),
        "Linear": _model("LinearModel"),
        "Quadratic": _model("QuadraticModel"),
        "Polynomial": {
            f"Polynomial (degree {d})": _model("PolynomialModel", degree=d)
            for d in range(3, 8)
        },
        "Exponential": _model("ExponentialModel"),
        "Power law": _model("PowerLawModel"),
        SHIRLEY: None,  # built around the peaks, see _rebuild_model
    },
    "Steps and edges": {
        "Step": {
            f"Step ({form})": _model("StepModel", form=form)
            for form in ("linear", "atan", "erf", "logistic")
        },
        "Rectangle": {
            f"Rectangle ({form})": _model("RectangleModel", form=form)
            for form in ("linear", "atan", "erf", "logistic")
        },
    },
}
PEAK_GROUPS = ("Peaks", "Asymmetric peaks")
PREFIX_STEMS = {"Backgrounds": "bg", "Steps and edges": "step", "Custom": "c"}


def _flatten(menu, group=None):
    """``{label: (constructor, group)}`` for every component in a (nested) menu."""
    out = {}
    for label, item in menu.items():
        if isinstance(item, dict):
            out.update(_flatten(item, group or label))
        else:
            out[label] = (item, group)
    return out


COMPONENTS = _flatten(CATALOGUE)


def _custom_models(namespace, explicit=False):
    """Custom components from a namespace: ``{label: (constructor, extra names)}``.

    Accepts lmfit Model subclasses and instances (with independent variable ``x``) and
    functions ``f(x, ...)``. From the notebook namespace (``explicit=False``) only
    those defined there are used, not imported ones such as lmfit's own models.
    """
    found = {}
    for name, obj in namespace.items():
        if name.startswith("_") or not name.isidentifier():
            continue
        local = explicit or getattr(obj, "__module__", None) == "__main__"
        if inspect.isclass(obj) and issubclass(obj, lmfit.Model) and local:
            found[name] = (f'{name}(prefix="{{prefix}}")', {name: obj})
        elif isinstance(obj, lmfit.Model) and not isinstance(obj, lmfit.CompositeModel):
            if obj.independent_vars == ["x"]:
                code = f'Model({name}.func, prefix="{{prefix}}")'
                found[name] = (code, {name: obj})
        elif inspect.isfunction(obj) and local:
            args = list(inspect.signature(obj).parameters)
            if len(args) > 1 and args[0] == "x":
                found[name] = (f'Model({name}, prefix="{{prefix}}")', {name: obj})
    return found


COLOURS = [(238, 119, 51), (51, 187, 238), (0, 153, 136), (204, 51, 153), (238, 204, 17)]
TABLE_COLUMNS = ["Parameter", "Value", "Min", "Max", "Vary", "Expr", "± Err"]
# Modes for fitting all slices of 2D data: tab name -> explanation
MODES = {
    "Sequential": "Starts at the red line with the table's parameters; each slice "
    "then starts from its neighbour's fit, outwards in both directions.",
    "Independent": "Every slice starts from the table's parameters (set at the red "
    "line). For features that barely move; runs in parallel for lazy data.",
    "Keyframes": "Set keyframe stores this slice's values (dashed lines); slices in "
    "between start from values interpolated and extrapolated from them (dotted "
    "tracks) and are fitted independently. In the grid, Vary fits or fixes a "
    "parameter at every slice.",
}
METHODS = ["leastsq", "least_squares"]  # the first is lmfit's (and `.fit`'s) default
SLICE_ROLES = {"Sequential": "start", "Independent": "preview"}  # Keyframes: dynamic
KEYFRAME_PEN = dict(color=(230, 140, 0), width=1.5)  # visible on light and dark maps
CROP_COLOUR = (40, 120, 255)
CROP_HINTS = {
    "Box": "Drag the dashed box's corners or edges on the image, or the edges of the "
    "shaded range on the curve plot.",
    "Polygon": "Drag an edge or corner; Shift-click an edge or corner to add or "
    "remove a corner. Each slice is fitted inside the polygon.",
}


def fit_panel(
    data,
    independent_var=None,
    navigate=None,
    integrate=None,
    models=None,
    backend=None,
):
    """Interactive panel to set up a fit of an :class:`xarray.DataArray` of any dimension.

    Build a model from peak and background components, set the starting parameters by
    dragging handles on the plot or editing the parameter table, check them with a
    test fit, and copy the Python code that runs the full fit with `.fit` in the
    notebook.

    Parameters
    ----------
    data : xarray.DataArray
        1D data (e.g. an EDC or MDC), or 2D data to fit slice by slice along the
        independent variable (e.g. MDCs of a dispersion). For 2D data, pick the slice
        used to set the starting parameters by dragging the red line on the image.
        Data with more dimensions is navigated, see ``navigate``, and shown (and
        fitted) as 1D or 2D data at each position.
    independent_var : str, optional
        Dimension of the independent variable for 2D data. Defaults to the last
        dimension (fit MDCs of a conventional ``(eV, theta_par)`` dispersion); can be
        changed in the panel.
    navigate : str or tuple of str, optional
        The non-independent dimensions stepped through with the map or sliders (two
        are a clickable map of positions, e.g. ``("x1", "x2")``, others get
        sliders); one further non-independent dimension can be shown as an image
        instead, whose slices the red line steps through. Every dimension is the
        independent variable, navigated, shown as the image, or integrated. For 2D
        data, the dimension the red line steps through (the independent variable is
        the other). Defaults to the conventional peaks layout, as in `disp`: a map of
        ``x1`` and ``x2`` if there are both (e.g. a spatial map, angle-integrated or
        not), else for 3D data the second dimension and for 4D data the first two.
    integrate : str or list of str, optional
        Dimension(s) to average over before fitting (as `tot` and `DOS` do), e.g.
        ``"theta_par"`` to fit angle-integrated spectra of a spatial map.
        Both can also be changed in the panel (**Integrate** and **Navigate**),
        keeping the model.
    models : dict, optional
        Custom components, ``{name: model}``: an lmfit Model subclass or instance, or a
        function ``f(x, ...)``. Those defined in the notebook are found automatically
        (in the Custom menu); the generated code refers to them by name.
    backend : {"qt", "notebook"}, optional
        Where to show the panel; defaults to ``pks.opts.gui.backend``.

    Returns
    -------
    QWidgetRFB or None
        The inline viewer for the notebook backend, otherwise None.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Angle-integrated spectra of a spatial map (x1, x2, eV, theta_par): a map of
        # the positions, the EDC at the chosen one, and all positions fitted (outwards
        # across the map from the chosen position, each starting from a fitted
        # neighbour, or independently)
        spatial_map.fit_panel(integrate="theta_par")

        disp = pks.load("disp.ibw")
        disp.MDC(E=-0.2, dE=0.01).fit_panel()  # Set up a fit of a single MDC
        disp.fit_panel(independent_var="theta_par")  # Set up an MDC fit of the dispersion

    Notes
    -----
    Add components from the **Models ▾** menu: it holds peaks, asymmetric peaks,
    backgrounds (including an active Shirley background, which is made by the peaks
    and fitted with them; see `ActiveShirleyModel`), steps and edges, and custom
    models (lmfit Models and functions ``f(x, ...)`` defined in the notebook, or
    passed as ``models``). Alternatively, tick "− Shirley background" to subtract a
    Shirley background computed from the data (`bgs`) before fitting, which needs no
    peaks but is biased where peak tails reach the ends of the range. The **Add**
    button next to it adds the current component again, and
    double-clicking the plot adds it at the cursor. Drag a peak's round handle to set its centre and
    height and its bar handle to set its width; drag the lines of constant and Fermi
    components and the end handles of linear ones. Drag the edges of the shaded
    region to set the fit range (dragging inside it pans the plot). Set a constraint by selecting a parameter's row and typing an expression
    (e.g. ``2 * p0_sigma``) in the box under the table: it is checked as you type and
    only a valid one can be applied. Drag the dividers between the plots to change
    their heights. **Test fit** fits the current slice (**Undo** restores the previous
    values); **Copy code** copies code that rebuilds the model and parameters and runs
    the full fit.

    For 2D data, crop the data (row under the image) by dragging the corners or edges
    of the dashed box on the image, or choose *Polygon* to draw a region that
    follows a dispersing feature: each slice is then fitted over its row of the
    polygon (the code masks with `mask_data` and sets the model's
    ``nan_policy = "omit"``); the red line stays within the crop. **Average**
    averages neighbouring slices (shaded band) for the curve shown and the test fit,
    e.g. to set up keyframes on noisy data; the full fit still fits each slice.
    **Independent variable** chooses the direction of the fitted curves (with an ``eV`` axis:
    MDCs or EDCs). When fitting along ``eV``, "− Shirley background" subtracts a
    Shirley background computed between the cursors (**Av.** sets the points
    averaged at each end). In the **Fit all**
    tab (its label shows the mode), the highlighted mode sets how the slices are
    fitted: *Sequential* starts at the red line and works outwards, each slice
    starting from its neighbour's fit; *Independent* starts every slice from the
    table's parameters; *Keyframes* interpolates (and extrapolates) starting values
    between slices you set up and store with **Set keyframe** (**Revert** discards
    trial edits, **Release** removes a keyframe), fits every slice independently,
    and draws the interpolated peak centres as dotted tracks. Its grid shows each
    keyframe's stored values for editing (click a column header to go to that
    keyframe), and *Vary* fits or fixes a parameter at every slice. With navigated
    dimensions (e.g. a map), *Sequential* works outwards across the positions from
    the chosen one (**Rows along** sets the direction of a map's rows), so every
    position starts from a fitted neighbour.
    **Fit all slices** runs the
    generated code in the panel (in the background, with a progress bar; the button
    cancels it meanwhile) and marks the fitted peak centres on the image, with
    the current slice's fit in green; **Clear fit** removes them. The colour bar
    above the image sets the colour map (right-click) and range (drag), as in the
    display panels. The fitting method (``leastsq`` or ``least_squares``) is chosen
    next to **Test fit**.
    """
    if isinstance(data, xr.DataArray) and 1 in data.shape:
        data = data.squeeze()
    if not isinstance(data, xr.DataArray):
        raise ValueError("`fit_panel` needs an xarray.DataArray.")
    integrated = [integrate] if isinstance(integrate, str) else list(integrate or [])
    for name, dims in (
        ("integrate", integrated),
        ("independent_var", [independent_var] if independent_var else []),
        ("navigate", [navigate] if isinstance(navigate, str) else navigate),
    ):
        for dim in dims or []:
            if dim not in data.dims:
                raise ValueError(f"`{name}` {dim!r} is not one of {data.dims}.")
    if data.ndim - len(integrated) < 1:
        raise ValueError("Nothing left to fit after integrating.")
    if independent_var in integrated:
        raise ValueError("`independent_var` cannot be integrated over.")
    return qt_runtime.show_viewer(
        _FitPanel,
        data,
        independent_var,
        _variable_name(data),
        models,
        navigate,
        integrated,
        backend=backend,
    )


def _split_dims(original_dims, dims, navigate=None, independent_var=None):
    """``(navigation, view)`` dimensions (``navigate`` as `disp`'s ``primary_dim``).

    ``dims`` are those left after integration. Data with up to 2 dimensions is all
    view. Otherwise the navigated dimension(s) (default: the spatial ``x1`` and ``x2``
    if there are both, else the second of 3D data or the first two of 4D data and
    above) are navigated, the view is the last two other
    dimensions (including ``independent_var``), and any further ones are navigated.
    """
    dims = list(dims)
    if len(dims) <= 2:
        return [], dims
    if navigate is None and {"x1", "x2"} <= set(dims):  # a spatial map
        primary = [d for d in dims if d in ("x1", "x2")]
    elif navigate is None:
        n = len(original_dims)
        primary = [original_dims[1]] if n == 3 else list(original_dims[:2])
    else:
        primary = [navigate] if isinstance(navigate, str) else list(navigate)
    primary = [d for d in primary if d in dims and d != independent_var]
    rest = [d for d in dims if d not in primary]
    if independent_var in rest:
        others = [d for d in rest if d != independent_var]
        view = {independent_var, *others[-1:]}
    else:
        view = set(rest[-2:])
    view = [d for d in dims if d in view]
    return primary + [d for d in rest if d not in view], view


def _notebook_namespace():
    try:
        from IPython import get_ipython

        return get_ipython().user_ns
    except Exception:  # not in IPython
        return {}


def _variable_name(data):
    """Return the notebook variable name of ``data``, for the generated code."""
    try:
        from IPython import get_ipython

        namespace = get_ipython().user_ns
    except Exception:  # not in IPython
        return "data"
    for name, value in namespace.items():
        if value is data and name.isidentifier() and not name.startswith("_"):
            return name
    return "data"


def _fmt(value):
    return "" if value is None or not np.isfinite(value) else f"{value:.6g}"


def _fmt_close(value, tol):
    """Shortest text for ``value`` that is within ``tol`` of it (e.g. 1860, not 1.86e+03)."""
    if abs(value) <= tol:  # e.g. 3.55e-15 from floating-point steps
        return "0"
    for digits in range(3, 18):
        text = f"{value:.{digits}g}"
        if abs(float(text) - value) <= tol:
            if "e" in text and 1e-4 <= abs(value) < 1e15:  # no exponent needed
                text = f"{float(text):f}".rstrip("0").rstrip(".")
            return text
    return repr(float(value))


def _parse(text, default):
    text = text.strip()
    return default if text == "" else float(text)


def _copy_param(dst, src):
    """Copy value, bounds, vary and constraint between lmfit Parameters."""
    dst.set(expr=src.expr or "", min=src.min, max=src.max, vary=src.vary)
    if not src.expr:
        dst.set(value=src.value)


def _limit_to(plot, x, y=None):
    """Stop panning or zooming a plot past the data, as in the display panels.

    A small margin keeps lines and handles at the data's ends visible and grabbable.
    """
    limits = {}
    for axis, values in (("x", x), ("y", y)):
        if values is None or len(values) == 0:
            continue
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
        margin = (hi - lo) / max(len(values) - 1, 1) / 2 + 0.03 * (hi - lo)
        if hi - lo > 0:
            limits |= {f"{axis}Min": lo - margin, f"{axis}Max": hi + margin}
    plot.getViewBox().setLimits(**limits)


class _Cancelled(Exception):
    """Raised in the fitting thread to stop a Fit all run."""


class _ExprEdit(QtWidgets.QLineEdit):
    """Line edit for an Expr, completing parameter names like a shell.

    Tab completes the name before the cursor as far as the matching names agree;
    with several matches, further Tabs cycle through them (Shift+Tab backwards).
    """

    # Matching names and the index of the one filled in (-1: none yet)
    matched = QtCore.pyqtSignal(list, int)

    def __init__(self):
        super().__init__()
        self.names = []
        self._cycle = None  # (start of the name, matches, index, text after a Tab)

    def event(self, event):
        # Tab is handled here, before Qt uses it to move the focus
        if event.type() == QtCore.QEvent.Type.KeyPress and event.key() in (
            QtCore.Qt.Key.Key_Tab,
            QtCore.Qt.Key.Key_Backtab,
        ):
            self.complete(backwards=event.key() == QtCore.Qt.Key.Key_Backtab)
            return True
        return super().event(event)

    def complete(self, backwards=False):
        """Complete the name before the cursor, or fill in the next match."""
        if self._cycle is not None and self._cycle[3] == self.text():
            start, matches, index, _ = self._cycle
            index = (index + (-1 if backwards else 1)) % len(matches)
            self._replace_name(start, matches[index])
        else:
            before = self.text()[: self.cursorPosition()]
            token = re.search(r"[A-Za-z_]\w*$", before)
            token = token.group() if token else ""
            start = len(before) - len(token)
            matches = [name for name in self.names if name.startswith(token)]
            self._cycle = None
            if not matches:
                return matches
            self.insert(os.path.commonprefix(matches)[len(token) :])
            if len(matches) == 1:
                return matches
            index = -1
        self._cycle = (start, matches, index, self.text())
        self.matched.emit(matches, index)
        return matches

    def _replace_name(self, start, name):
        """Replace the name from ``start`` to the cursor with ``name``."""
        self.setSelection(start, self.cursorPosition() - start)
        self.insert(name)


class _EdgeDragRegion(pg.LinearRegionItem):
    """Fit range whose edges can be dragged but not its middle.

    Drags inside the range go to what is underneath (component handles, panning).
    """

    def mouseDragEvent(self, ev):
        ev.ignore()

    def hoverEvent(self, ev):
        self.setMouseHover(False)


class _EdgePolygonROI(_PolygonROI):
    """Polygon crop changed by its edges and corners, not moved by its inside."""

    def __init__(self, positions):
        super().__init__(positions)
        self.translatable = False

    def hoverEvent(self, ev):
        super().hoverEvent(ev)  # not translatable: claims no drags inside
        if not ev.isExit() and self._edge_at(ev.pos()) is not None:
            ev.acceptDrags(QtCore.Qt.MouseButton.LeftButton)

    def mouseDragEvent(self, ev):
        """Drag an edge: a side (mostly vertical) moves in x, a top or bottom in y."""
        if ev.isStart():
            self._edge = None
            if ev.button() == QtCore.Qt.MouseButton.LeftButton:
                self._edge = self._edge_at(ev.buttonDownPos())
            if self._edge is not None:
                self._edge_start = [h.scenePos() for h in self._edge.endpoints]
                d = self._edge_start[1] - self._edge_start[0]
                side = abs(d.y()) > abs(d.x())
                self._axis = QtCore.QPointF(1, 0) if side else QtCore.QPointF(0, 1)
        if self._edge is None:
            ev.ignore()  # inside: not moved
            return
        ev.accept()
        shift = ev.scenePos() - ev.buttonDownScenePos()
        offset = self._axis * QtCore.QPointF.dotProduct(shift, self._axis)
        for h, p in zip(self._edge.endpoints, self._edge_start, strict=True):
            self.movePoint(h, p + offset, finish=False, coords="scene")
        if ev.isFinish():
            self._edge = None
            self.update()
            self.stateChangeFinished()


class _Saved:
    """Saved parameter settings, in the form `_copy_param` reads."""

    def __init__(self, value, min, max, vary, expr):
        self.value, self.min, self.max, self.vary, self.expr = (
            value,
            min,
            max,
            vary,
            expr,
        )


class _FitPanel(QtWidgets.QMainWindow):
    def __init__(
        self,
        data,
        independent_var,
        data_name,
        custom_models=None,
        navigate=None,
        integrate=None,
    ):
        super().__init__()
        self.explicit_models = custom_models or {}
        self.custom = {}  # label -> (constructor, names it needs)
        self.kind = "Gaussian"  # what Add and a double-click add
        self.data_original = data.compute()  # as given (e.g. with units)
        self.data_name = data_name
        self.setWindowTitle("Fit Panel")
        self.setGeometry(100, 100, 1100, 860)
        # The layout asked for: a re-run cell asking for another one gets it
        self.call = repr((independent_var, navigate, list(integrate or [])))
        self.fit_run = None  # a Fit all run in progress
        self.fit_in_thread = True
        self._setup(independent_var, navigate, integrate)

    def _setup(self, independent_var, navigate, integrate):
        """Lay out the panel for the data integrated and navigated as given."""
        data = self.data_original
        self.integrate = list(integrate or [])
        self.navigate = navigate
        full = self.data_original
        if self.integrate:  # averaged, as `tot` and `DOS` do
            full = full.mean(self.integrate, keep_attrs=True)
        self.full_given = full  # all positions, integrated
        self.nav_dims, self.view_dims = _split_dims(
            data.dims, full.dims, navigate, independent_var
        )
        self.nav_index = {d: full.sizes[d] // 2 for d in self.nav_dims}
        self.shirley_bg = None  # a Shirley background subtracted from the data
        self.data_given = self._view_given()  # the data at this position
        self.data = self.data_given.pint.dequantify()  # what is shown and fitted
        if (
            independent_var is None
            and isinstance(navigate, str)
            and (self.data.ndim == 2 and navigate in self.data.dims)
        ):  # 2D: the red line steps through the navigated dimension
            independent_var = next(d for d in self.data.dims if d != navigate)
        self.indep = independent_var or self.data.dims[-1]
        self.components = []  # dicts: kind, prefix, model, items
        self.model = None
        self.params = None
        self.derived = set()  # parameters with a default constraint, e.g. fwhm
        self.undo_params = None
        self.result = None
        self.slice_index = 0
        self.updating = False  # set while plot items are moved by code
        self.fermi_line = None
        self.colorbar = None
        self.image_item = None  # the 2D image, built once
        self.fit_all = None  # result of the last Fit all
        self.overlay = []  # Fit all markers on the image
        self.keyframes = {}  # slice index -> {parameter: value}
        self.keyframe_items = []  # keyframe lines and tracks on the image

        self._init_UI()
        self._set_indep(self.indep)
        self._update_map()
        self._update_position_display()
        self._mode_changed()  # its controls and explanation

    # ##############################
    # GUI layout
    # ##############################
    def _init_UI(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        # Left: the image with its controls, then the curve and residual plots, with
        # draggable dividers between them
        self.plot_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.plot_splitter.setHandleWidth(7)
        self.plot_splitter.setStyleSheet("QSplitter::handle { background: #888; }")
        self.image_view, self.curve_view, self.resid_view = (
            pg.GraphicsLayoutWidget() for _ in range(3)
        )
        image_pane = QtWidgets.QWidget()
        image_layout = QtWidgets.QVBoxLayout(image_pane)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.setSpacing(2)
        image_layout.addWidget(self.image_view, stretch=1)
        image_layout.addWidget(self._build_slice_controls())
        nav_pane = self._build_navigator()
        for widget in (nav_pane, image_pane, self.curve_view, self.resid_view):
            self.plot_splitter.addWidget(widget)
        nav_pane.setVisible(bool(self.nav_dims))
        image_pane.setVisible(self.data.ndim == 2)
        if len(self.nav_dims) >= 2:  # a map: as much room as the curve
            sizes = [280, 300, 260, 100] if self.data.ndim == 2 else [380, 0, 360, 120]
        elif self.nav_dims:  # sliders only
            sizes = [70, 330, 360, 120] if self.data.ndim == 2 else [70, 0, 600, 180]
        else:
            sizes = [0, 330, 400, 130] if self.data.ndim == 2 else [0, 0, 600, 180]
        self.plot_splitter.setSizes(sizes)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self._build_layout_controls())
        left.addWidget(self.plot_splitter, stretch=1)
        layout.addLayout(left, stretch=3)

        controls = QtWidgets.QVBoxLayout()
        layout.addLayout(controls, stretch=2)

        # Components
        comp_box = QtWidgets.QGroupBox("Model")
        comp_layout = QtWidgets.QGridLayout(comp_box)
        # Models ▾ chooses a component (and adds it); Add adds the current one again.
        # Separate buttons: a menu arrow on the Add button was too small to hit
        self.models_button = QtWidgets.QToolButton()
        self.models_button.setText("Models ▾")
        self.models_button.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.models_button.setToolTip("Choose a component to add")
        self.add_menu = QtWidgets.QMenu(self.models_button)
        self.add_menu.aboutToShow.connect(self._fill_add_menu)
        self.models_button.setMenu(self.add_menu)
        self.add_button = QtWidgets.QPushButton()
        self.add_button.setToolTip(
            "Add the current component again (or double-click the plot to add it there)"
        )
        self._fill_add_menu()
        self._set_kind(self.kind)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.comp_list = QtWidgets.QListWidget()
        self.comp_list.setFixedHeight(70)
        self.fermi_check = QtWidgets.QCheckBox("× Fermi function")
        self.conv_check = QtWidgets.QCheckBox("⊗ Gaussian resolution")
        comp_layout.addWidget(self.models_button, 0, 0)
        comp_layout.addWidget(self.add_button, 0, 1)
        comp_layout.addWidget(self.remove_button, 0, 2)
        comp_layout.addWidget(self.comp_list, 1, 0, 1, 3)
        comp_layout.addWidget(self.fermi_check, 2, 0)
        comp_layout.addWidget(self.conv_check, 2, 1, 1, 2)
        hint = QtWidgets.QLabel(
            "Double-click the plot to add the current component there. Drag the "
            "handles to set parameters and the edges of the shaded region to set "
            "the fit range."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: grey;")
        # Shown when fitting along eV (a Shirley background is along energy)
        self.shirley_row = QtWidgets.QWidget()
        shirley_layout = QtWidgets.QHBoxLayout(self.shirley_row)
        shirley_layout.setContentsMargins(0, 0, 0, 0)
        self.shirley_check = QtWidgets.QCheckBox("− Shirley background (from the data)")
        self.shirley_check.setToolTip(
            "Subtract a Shirley background computed from the data between the "
            "cursors before fitting (`.bgs('Shirley')`; for 2D data, one background "
            "from the summed data). The alternative is the Shirley component, "
            "fitted with the peaks."
        )
        shirley_layout.addWidget(self.shirley_check)
        shirley_layout.addWidget(QtWidgets.QLabel("Av.:"))
        self.shirley_ends = QtWidgets.QSpinBox(minimum=1, maximum=100)
        self.shirley_ends.setSuffix(" points")
        self.shirley_ends.setToolTip(
            "Points averaged at each end of the range for the background's end "
            "values (`bgs`'s num_avg)"
        )
        shirley_layout.addWidget(self.shirley_ends)
        shirley_layout.addStretch()
        comp_layout.addWidget(self.shirley_row, 3, 0, 1, 3)
        comp_layout.addWidget(hint, 4, 0, 1, 3)
        model_page = QtWidgets.QWidget()
        model_layout = QtWidgets.QVBoxLayout(model_page)
        model_layout.setContentsMargins(4, 4, 4, 4)
        model_layout.addWidget(comp_box)

        # Parameters and code
        self.side_tabs = tabs = QtWidgets.QTabWidget()
        self.table = QtWidgets.QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        params_page = QtWidgets.QWidget()
        params_layout = QtWidgets.QVBoxLayout(params_page)
        params_layout.setContentsMargins(0, 0, 0, 0)
        params_layout.addWidget(self.table)
        expr_box = QtWidgets.QGridLayout()
        self.expr_name = QtWidgets.QLabel("Expr:")
        expr_box.addWidget(self.expr_name, 0, 0)
        self.expr_insert = QtWidgets.QComboBox()
        self.expr_insert.setToolTip("Insert a parameter name at the cursor")
        expr_box.addWidget(self.expr_insert, 0, 1)
        self.expr_apply = QtWidgets.QPushButton("Apply")
        self.expr_clear = QtWidgets.QPushButton("Clear")
        expr_box.addWidget(self.expr_apply, 0, 2)
        expr_box.addWidget(self.expr_clear, 0, 3)
        self.expr_edit = _ExprEdit()
        self.expr_edit.setPlaceholderText(
            "select a parameter row, then e.g. 2 * p0_sigma (Tab completes names)"
        )
        expr_box.addWidget(self.expr_edit, 1, 0, 1, 4)
        self.expr_check = QtWidgets.QLabel()
        self.expr_check.setWordWrap(True)
        expr_box.addWidget(self.expr_check, 2, 0, 1, 4)
        expr_box.setColumnStretch(0, 1)
        params_layout.addLayout(expr_box)
        self.expr_target = None  # the parameter the editor is for
        self._set_expr_target(None)
        model_layout.addWidget(params_page, stretch=1)
        tabs.addTab(model_page, "Model")
        self.fit_tab = tabs.addTab(self._build_fit_all_page(), "Fit all: Sequential")
        tabs.setTabVisible(self.fit_tab, self.data.ndim == 2 or bool(self.nav_dims))
        self.mode_hint.setText(self._mode_text())  # (signals are not connected yet)
        self.code_text = QtWidgets.QPlainTextEdit(readOnly=True)
        self.code_text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        tabs.addTab(self.code_text, "Code")
        controls.addWidget(tabs, stretch=1)

        buttons = QtWidgets.QHBoxLayout()
        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItems(METHODS)
        self.method_combo.currentTextChanged.connect(lambda _: self._refresh())
        self.method_combo.setToolTip(
            "Fitting method. least_squares avoids leastsq's problem with parameters "
            "that land on ~0 (e.g. a band centre at normal emission)."
        )
        buttons.addWidget(self.method_combo)
        self.fit_button = QtWidgets.QPushButton("Test fit")
        self.undo_button = QtWidgets.QPushButton("Undo", enabled=False)
        self.copy_button = QtWidgets.QPushButton("Copy code")
        for button in (self.fit_button, self.undo_button, self.copy_button):
            buttons.addWidget(button)
        controls.addLayout(buttons)
        self.status = QtWidgets.QLabel("Add a component to start.")
        self.status.setWordWrap(True)
        controls.addWidget(self.status)

        self.indep_combo.currentIndexChanged.connect(
            lambda i: self._set_indep(self.indep_combo.itemData(i))
        )
        self.reset_crop_button.clicked.connect(self._reset_crop)
        self.average_box.valueChanged.connect(lambda _: self._update_slice())
        self.crop_combo.currentTextChanged.connect(self._crop_mode_changed)
        self.mode_group.buttonToggled.connect(
            lambda button, checked: checked and self._mode_changed()
        )
        self.kf_table.horizontalHeader().sectionClicked.connect(self._keyframe_column)
        self.kf_table.itemChanged.connect(self._kf_table_edited)
        self.revert_keyframe_button.clicked.connect(self._revert_keyframe)
        self.set_keyframe_button.clicked.connect(self._set_keyframe)
        self.release_keyframe_button.clicked.connect(self._release_keyframe)
        self.clear_keyframes_button.clicked.connect(self._clear_keyframes)
        self.fit_all_button.clicked.connect(self._fit_all)
        self.clear_fit_button.clicked.connect(self._clear_fit_button_clicked)
        self.curve_view.scene().sigMouseClicked.connect(self._mouse_clicked)
        self.add_button.clicked.connect(lambda: self._add_component(self.kind))
        self.remove_button.clicked.connect(self._remove_component)
        self.fermi_check.toggled.connect(self._rebuild_model)
        self.conv_check.toggled.connect(self._rebuild_model)
        self.shirley_check.toggled.connect(self._subtract_shirley)
        self.shirley_ends.valueChanged.connect(self._crop_finished)
        self.table.itemChanged.connect(self._table_edited)
        self.table.currentCellChanged.connect(
            lambda row, *_: self._set_expr_target(
                self.table.item(row, 0).text()
                if row >= 0 and self.table.item(row, 0)
                else None
            )
        )
        self.expr_edit.textChanged.connect(self._check_expr)
        self.expr_edit.returnPressed.connect(self._apply_expr)
        self.expr_edit.matched.connect(self._show_matches)
        self.expr_insert.activated.connect(self._insert_expr_name)
        self.expr_apply.clicked.connect(self._apply_expr)
        self.expr_clear.clicked.connect(self._clear_expr)
        self.fit_button.clicked.connect(self._test_fit)
        self.undo_button.clicked.connect(self._undo)
        self.copy_button.clicked.connect(
            lambda: qt_runtime.copy_text(self, self.code_text.toPlainText())
        )

    def _build_layout_controls(self):
        """Integrate and Navigate: which dimensions are averaged and navigated."""
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(4, 0, 4, 0)
        self.integrate_button = self._dims_button(
            "Integrate",
            self.data_original.dims,
            self.integrate,
            self._integrate_toggled,
            self._integrate_allowed,
            "Nothing would be left to fit.",
        )
        self.integrate_button.setToolTip(
            "Average over these dimensions before fitting (as tot and DOS do)"
        )
        self.navigate_button = self._dims_button(
            "Navigate",
            self.full_given.dims,
            self.nav_dims,
            self._navigate_toggled,
            self._navigate_allowed,
            "Leave one or two dimensions to show; the others are navigated.",
        )
        self.navigate_button.setToolTip(
            "Dimensions stepped through (as disp's primary_dim): the first two as a "
            "map, the rest as sliders; at most two others are shown and fitted"
        )
        row.addWidget(self.integrate_button)
        row.addWidget(self.navigate_button)
        row.addStretch()
        box.setVisible(self.data_original.ndim >= 2)
        self.navigate_button.setVisible(self.full_given.ndim >= 3)
        return box

    def _dims_button(self, title, dims, checked, toggled, allowed, refusal):
        """A button whose menu ticks dimensions; its text lists the ticked ones.

        Ticks that would leave an invalid layout (``allowed(dim)`` false) are greyed,
        and undone with ``refusal`` shown if made anyway.
        """
        button = QtWidgets.QToolButton()
        button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setText(f"{title}: {', '.join(checked) or 'none'} ▾")
        menu = QtWidgets.QMenu(button)
        for dim in dims:
            action = menu.addAction(dim)
            action.setCheckable(True)
            action.setChecked(dim in checked)

            def tick(on, d=dim, a=action):
                if allowed(d):
                    return toggled(d, on)
                with QtCore.QSignalBlocker(a):
                    a.setChecked(not on)
                self._refuse(refusal)

            action.toggled.connect(tick)
        menu.aboutToShow.connect(
            lambda: [a.setEnabled(allowed(a.text())) for a in menu.actions()]
        )
        button.setMenu(menu)
        return button

    def _toggled_dims(self, current, dims, dim):
        """``current`` with ``dim`` ticked or unticked, in the order of ``dims``."""
        return [d for d in dims if (d in current) != (d == dim)]

    def _integrate_allowed(self, dim):
        """Something must be left to fit."""
        dims = self.data_original.dims
        return len(self._toggled_dims(self.integrate, dims, dim)) < len(dims)

    def _navigate_allowed(self, dim):
        """One or two dimensions must be left to show, all the others navigated."""
        dims = self.full_given.dims
        navigate = self._toggled_dims(self.nav_dims, dims, dim)
        nav, view = _split_dims(self.data_original.dims, dims, navigate)
        return set(nav) == set(navigate) and len(view) >= 1

    def _integrate_toggled(self, dim, on):
        integrate = self._toggled_dims(self.integrate, self.data_original.dims, dim)
        primary = [d for d in self.nav_dims if d not in integrate] or None
        self._relayout(primary, integrate)

    def _navigate_toggled(self, dim, on):
        dims = self.full_given.dims
        self._relayout(self._toggled_dims(self.nav_dims, dims, dim), self.integrate)

    def _relayout(self, navigate, integrate):
        """Lay out the panel again for new Integrate/Navigate choices, keeping the model."""
        state = self.get_state()
        indep = state["indep"]
        dims_left = [d for d in self.data_original.dims if d not in integrate]
        if indep not in dims_left or (navigate and indep in navigate):
            indep = None
        QtCore.QTimer.singleShot(
            0, lambda: self._redo_layout(state, indep, navigate, integrate)
        )

    def _redo_layout(self, state, indep, navigate, integrate):
        # Not inside the old menu's signal: the old widgets are replaced
        self._setup(indep, navigate, integrate)
        steps = [
            ("model", lambda: self._restore_model(state)),
            ("method", lambda: self.method_combo.setCurrentText(state["method"])),
            ("mode", lambda: self._set_mode(state["mode"])),
        ]
        qt_runtime.apply_state_steps(steps)
        if not self.mode_buttons[self._mode()].isEnabled():
            self._set_mode("Sequential")
        self.status.setText(
            f"Integrating {', '.join(self.integrate) or 'nothing'}; "
            f"navigating {', '.join(self.nav_dims) or 'nothing'}."
        )

    def _build_navigator(self):
        """Positions in the navigated dimensions: a map of two, sliders for the rest."""
        pane = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        self.map_dims = self.nav_dims[:2] if len(self.nav_dims) >= 2 else []
        self.map_plot = None
        if self.map_dims:
            header = QtWidgets.QHBoxLayout()
            header.addWidget(QtWidgets.QLabel("Map:"))
            self.map_combo = QtWidgets.QComboBox()
            self.map_combo.setSizeAdjustPolicy(  # show the parameter names in full
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
            )
            self.map_combo.addItem("Intensity")
            self.map_combo.setToolTip(
                "The map shows the intensity, or a fitted parameter after Fit all. "
                "Click it, or drag the crosshair (or one of its lines), to choose the position."
            )
            self.map_combo.currentIndexChanged.connect(lambda _: self._update_map())
            header.addWidget(self.map_combo)
            self.map_label = QtWidgets.QLabel()
            header.addWidget(self.map_label, stretch=1)
            layout.addLayout(header)
            self.map_view = pg.GraphicsLayoutWidget()
            self.map_plot = self.map_view.addPlot(row=1, col=0)
            y_dim, x_dim = self.map_dims  # as disp: the first on y, the second on x
            self.map_plot.setLabels(bottom=x_dim, left=y_dim)
            self.map_image = pg.ImageItem(axisOrder="row-major")
            x, y = (self.full_given[d].values for d in (x_dim, y_dim))
            dx = (x[-1] - x[0]) / max(len(x) - 1, 1) or 1
            dy = (y[-1] - y[0]) / max(len(y) - 1, 1) or 1
            self.map_image.setTransform(
                pg.QtGui.QTransform(dx, 0, 0, 0, dy, 0, x[0] - dx / 2, y[0] - dy / 2, 1)
            )
            self.map_plot.addItem(self.map_image)
            _limit_to(self.map_plot, x, y)
            self.map_bar = pg.ColorBarItem(
                colorMap=pg.colormap.get("Greys", source="matplotlib"),
                colorMapMenu=True,
                interactive=True,
                orientation="h",
            )
            self.map_bar.setImageItem(self.map_image)
            self.map_view.addItem(self.map_bar, row=0, col=0)
            # A crosshair: drag the target (both) or a line (one dimension); the
            # panel follows as it moves, snapping to the positions
            self.map_lines = {}
            for dim, values, angle in ((x_dim, x, 90), (y_dim, y, 0)):
                line = pg.InfiniteLine(
                    angle=angle,
                    movable=True,
                    pen=pg.mkPen("r", width=1.5),
                    hoverPen=pg.mkPen("r", width=3),
                    bounds=(float(np.min(values)), float(np.max(values))),
                )
                line.setZValue(10)
                self.map_plot.addItem(line, ignoreBounds=True)
                line.sigPositionChanged.connect(
                    lambda *_, d=dim: self._map_line_moved(d)
                )
                self.map_lines[dim] = line
            self.map_marker = pg.TargetItem(
                pen=pg.mkPen("r", width=2), brush=pg.mkBrush(255, 0, 0, 60)
            )
            self.map_marker.setZValue(11)
            self.map_plot.addItem(self.map_marker)
            self.map_marker.sigPositionChanged.connect(self._map_marker_moved)
            self.map_view.scene().sigMouseClicked.connect(self._map_clicked)
            layout.addWidget(self.map_view, stretch=1)
        self.sliders = {}
        for dim in self.nav_dims[len(self.map_dims) :]:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel(f"{dim}:"))
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(0, self.full_given.sizes[dim] - 1)
            slider.setValue(self.nav_index[dim])
            label = QtWidgets.QLabel()
            slider.valueChanged.connect(lambda i, d=dim: self._set_position({d: i}))
            row.addWidget(slider, stretch=1)
            row.addWidget(label)
            layout.addLayout(row)
            self.sliders[dim] = (slider, label)
        return pane

    def _view_given(self):
        """The data (as given, integrated) at the current navigated position."""
        if not self.nav_dims:
            return self.full_given
        return self.full_given.isel(self.nav_index).transpose(*self.view_dims)

    def _set_position(self, changes):
        """Move to another navigated position."""
        changes = {d: int(i) for d, i in changes.items() if self.nav_index[d] != i}
        if not changes:
            return
        self.nav_index.update(changes)
        self.data_given = self._view_given()
        self._apply_data()
        if set(changes) - set(self.map_dims):  # a slider: the map changes too
            self._update_map()
        self._update_position_display()

    def _update_position_display(self):
        for dim, (slider, label) in self.sliders.items():
            slider.blockSignals(True)
            slider.setValue(self.nav_index[dim])
            slider.blockSignals(False)
            label.setText(self._coord_text(dim))
        if self.map_plot is not None:
            y_dim, x_dim = self.map_dims
            x, y = (self.full_given[d].values[self.nav_index[d]] for d in (x_dim, y_dim))
            for item, value in (
                (self.map_marker, (x, y)),
                (self.map_lines[x_dim], x),
                (self.map_lines[y_dim], y),
            ):
                with QtCore.QSignalBlocker(item):
                    item.setPos(value)
            self.map_label.setText(
                f"{self._coord_text(y_dim)}, {self._coord_text(x_dim)}"
            )

    def _coord_text(self, dim):
        coord = self.full_given[dim].values
        step = abs(coord[1] - coord[0]) if len(coord) > 1 else 1
        return f"{dim} = {_fmt_close(coord[self.nav_index[dim]], step / 4)}"

    def _nearest(self, dim, value):
        return int(np.argmin(np.abs(self.full_given[dim].values - value)))

    def _map_marker_moved(self, *_):
        pos = self.map_marker.pos()
        y_dim, x_dim = self.map_dims
        self._set_position(
            {x_dim: self._nearest(x_dim, pos.x()), y_dim: self._nearest(y_dim, pos.y())}
        )
        self._update_position_display()  # snap the marker to the position

    def _map_line_moved(self, dim):
        """A crosshair line dragged: move along its dimension only."""
        line = self.map_lines[dim]
        self._set_position({dim: self._nearest(dim, line.value())})
        self._update_position_display()  # snap the crosshair to the position

    def _map_clicked(self, event):
        if not self.map_plot.sceneBoundingRect().contains(event.scenePos()):
            return
        pos = self.map_plot.vb.mapSceneToView(event.scenePos())
        y_dim, x_dim = self.map_dims
        self._set_position(
            {x_dim: self._nearest(x_dim, pos.x()), y_dim: self._nearest(y_dim, pos.y())}
        )

    def _update_map(self):
        """The map: the intensity, or the chosen fitted parameter."""
        if self.map_plot is None:
            return
        y_dim, x_dim = self.map_dims
        others = {d: i for d, i in self.nav_index.items() if d not in self.map_dims}
        name = self.map_combo.currentText()
        if name == "Intensity" or self.fit_all is None or name not in self.fit_all:
            values = (
                self.full_given.pint.dequantify()
                .isel(others)
                .mean(self.view_dims, skipna=True)
            )
        else:
            values = self.fit_all[name]
            here = {
                d: self.full_given[d].values[i]
                for d, i in others.items()
                if d in values.dims
            }
            values = values.sel(here, method="nearest")
            if self.data.ndim == 2 and self.other in values.dims:  # at this slice
                coord = self.data[self.other].values[self.slice_index]
                values = values.sel({self.other: coord}, method="nearest")
        values = values.transpose(y_dim, x_dim).values
        self.map_image.setImage(values, autoLevels=False)
        finite = values[np.isfinite(values)]
        if finite.size:
            lo, hi = float(finite.min()), float(finite.max())
            self.map_bar.setLevels(values=(lo, hi if hi > lo else lo + 1))

    def _build_slice_controls(self):
        """One row under the image (2D data): fit direction, slice and crop."""
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(4, 2, 4, 2)
        row.addWidget(QtWidgets.QLabel("Independent variable:"))
        self.indep_combo = QtWidgets.QComboBox()
        for dim in self.data.dims:  # with eV, fitting along it fits EDCs, else MDCs
            kind = (
                ""
                if "eV" not in self.data.dims
                else (" (EDCs)" if dim == "eV" else " (MDCs)")
            )
            self.indep_combo.addItem(dim + kind, dim)
        row.addWidget(self.indep_combo)
        self.slice_label = QtWidgets.QLabel()
        row.addWidget(self.slice_label)
        row.addWidget(QtWidgets.QLabel("Average:"))
        self.average_box = QtWidgets.QSpinBox(minimum=1, maximum=99, singleStep=2)
        self.average_box.setSuffix(" slices")
        self.average_box.setToolTip(
            "Average this many neighbouring slices (centred on the red line) for the "
            "curve shown and the test fit, e.g. to set keyframes on noisy data. The "
            "full fit still fits each slice."
        )
        row.addWidget(self.average_box)
        row.addStretch()
        row.addWidget(QtWidgets.QLabel("Crop:"))
        self.crop_combo = QtWidgets.QComboBox()
        self.crop_combo.addItems(CROP_HINTS)
        self.crop_combo.setToolTip("\n".join(f"{k}: {v}" for k, v in CROP_HINTS.items()))
        row.addWidget(self.crop_combo)
        self.reset_crop_button = QtWidgets.QPushButton("Reset crop")
        row.addWidget(self.reset_crop_button)
        return box

    def _build_fit_all_page(self):
        """The Fit all tab (2D data): mode, keyframes, Fit all and Clear fit."""
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(QtWidgets.QLabel("How each slice's fit starts:"))

        # The mode as a segmented control: the checked one is highlighted
        modes = QtWidgets.QHBoxLayout()
        modes.setSpacing(0)
        self.mode_group = QtWidgets.QButtonGroup(page)
        self.mode_buttons = {}
        for name, text in MODES.items():
            button = QtWidgets.QPushButton(name, checkable=True)
            button.setToolTip(text)
            button.setStyleSheet(
                "QPushButton:checked { background: #2a7ae2; color: white; }"
            )
            self.mode_group.addButton(button)
            self.mode_buttons[name] = button
            modes.addWidget(button)
        self.mode_buttons["Sequential"].setChecked(True)
        layout.addLayout(modes)
        # Sequential across the map: the direction of its rows (1D views)
        self.seq_row = QtWidgets.QWidget()
        seq_layout = QtWidgets.QHBoxLayout(self.seq_row)
        seq_layout.setContentsMargins(0, 0, 0, 0)
        seq_layout.addWidget(QtWidgets.QLabel("Rows along:"))
        self.seq_combo = QtWidgets.QComboBox()
        across = self.nav_dims[1:2] if len(self.nav_dims) >= 2 else self.nav_dims
        self.seq_combo.addItems(across + [d for d in self.nav_dims if d not in across])
        self.seq_combo.currentTextChanged.connect(lambda _: self._mode_changed())
        seq_layout.addWidget(self.seq_combo)
        seq_layout.addStretch()
        self.seq_row.setVisible(False)
        layout.addWidget(self.seq_row)
        self.mode_hint = QtWidgets.QLabel(MODES["Sequential"])
        self.mode_hint.setWordWrap(True)
        self.mode_hint.setStyleSheet("color: grey;")
        layout.addWidget(self.mode_hint)

        # Keyframe controls, shown in Keyframes mode only
        self.keyframe_row = QtWidgets.QGroupBox("Keyframes")
        grid = QtWidgets.QGridLayout(self.keyframe_row)
        self.set_keyframe_button = QtWidgets.QPushButton("Set keyframe")
        self.revert_keyframe_button = QtWidgets.QPushButton("Revert")
        self.revert_keyframe_button.setToolTip(
            "Back to this keyframe's stored values (or the interpolated ones)"
        )
        self.release_keyframe_button = QtWidgets.QPushButton("Release")
        self.clear_keyframes_button = QtWidgets.QPushButton("Clear all")
        for col, widget in enumerate(
            (
                self.set_keyframe_button,
                self.revert_keyframe_button,
                self.release_keyframe_button,
                self.clear_keyframes_button,
            )
        ):
            grid.addWidget(widget, 0, col)
        # Stored values: a row per parameter, a column per keyframe
        self.kf_table = QtWidgets.QTableWidget()
        self.kf_table.verticalHeader().setVisible(False)
        self.kf_table.setMinimumHeight(200)
        self.kf_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.kf_table.setToolTip(
            "Vary: fitted or fixed at every slice. Values are interpolated between "
            "keyframes and extrapolated beyond them. Click a keyframe's column "
            "header to go to it."
        )
        grid.addWidget(self.kf_table, 1, 0, 1, 4)
        self.keyframe_row.setVisible(False)
        layout.addWidget(self.keyframe_row)

        buttons = QtWidgets.QHBoxLayout()
        self.fit_all_button = QtWidgets.QPushButton("Fit all slices")
        self.clear_fit_button = QtWidgets.QPushButton("Clear fit", enabled=False)
        self.clear_fit_button.setToolTip("Remove the Fit all result from the plots")
        buttons.addWidget(self.fit_all_button, stretch=1)
        buttons.addWidget(self.clear_fit_button)
        layout.addLayout(buttons)
        self.fit_progress = QtWidgets.QProgressBar(visible=False)
        self.fit_progress.setFormat("%v / %m curves")
        layout.addWidget(self.fit_progress)
        layout.addStretch()
        return page

    def _build_image(self):
        """The image with its colour bar, crop box and polygon, in fixed axes.

        As `disp` shows it (rows along the first dimension), whichever is fitted
        along: the image keeps its orientation when the panel is laid out again.
        """
        self.img_y, self.img_x = self.data.dims
        x, y = self.data[self.img_x].values, self.data[self.img_y].values
        self.image_plot = image_plot = self.image_view.addPlot(row=1, col=0)
        image_plot.setLabels(bottom=self.img_x, left=self.img_y)
        image = pg.ImageItem(self._image_values(), axisOrder="row-major")
        dx = (x[-1] - x[0]) / max(len(x) - 1, 1) or 1
        dy = (y[-1] - y[0]) / max(len(y) - 1, 1) or 1
        image.setTransform(
            pg.QtGui.QTransform(dx, 0, 0, 0, dy, 0, x[0] - dx / 2, y[0] - dy / 2, 1)
        )
        image_plot.addItem(image)
        _limit_to(image_plot, x, y)
        self.image_item = image
        # Colour bar as in the display panels: right-click for colour maps, drag
        # the ends to set the range
        lo, hi = (float(f(self.data.values)) for f in (np.nanmin, np.nanmax))
        span = abs(hi - lo)
        self.colorbar = pg.ColorBarItem(
            colorMap=pg.colormap.get("Greys", source="matplotlib"),
            colorMapMenu=True,
            interactive=True,
            orientation="h",
            limits=(lo, hi),
            values=(lo, hi),
            rounding=min(span / 2000, 1) if span > 0 else 1e-9,
        )
        self.colorbar.setImageItem(image)
        self.image_view.addItem(self.colorbar, row=0, col=0)
        self.crop = pg.RectROI(
            (min(x), min(y)),
            (np.ptp(x), np.ptp(y)),
            pen=pg.mkPen(CROP_COLOUR, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
            maxBounds=QtCore.QRectF(min(x), min(y), np.ptp(x), np.ptp(y)),
            removable=False,
        )
        # Resized by its corners and edges, not moved by dragging inside it
        self.crop.translatable = False
        for corner in ([0, 0], [1, 0], [0, 1]):
            self.crop.addScaleHandle(corner, [1 - corner[0], 1 - corner[1]])
        for edge, centre in (
            ([0.5, 0], [0.5, 1]),
            ([0.5, 1], [0.5, 0]),
            ([0, 0.5], [1, 0.5]),
            ([1, 0.5], [0, 0.5]),
        ):
            self.crop.addScaleHandle(edge, centre)
        image_plot.addItem(self.crop)
        self.crop.sigRegionChanged.connect(self._crop_changed)
        self.crop.sigRegionChangeFinished.connect(self._crop_finished)
        self.polygon = _EdgePolygonROI(self._box_corners())
        self.polygon.setZValue(30)  # above the red line (see _set_indep)
        image_plot.addItem(self.polygon)
        self.polygon.sigRegionChangeFinished.connect(self._polygon_changed)
        self.poly_mask = None

    def _image_values(self):
        return self.data.transpose(self.img_y, self.img_x).values

    def _along_x(self):
        """Whether the fitted curves run along the image's x axis."""
        return self.indep == self.img_x

    def _on_image(self, along, across):
        """Image ``(x, y)`` of points given along and across the fitted curves."""
        return (along, across) if self._along_x() else (across, along)

    def _set_indep(self, indep):
        """(Re)build the plots for fitting along ``indep``."""
        self.indep = indep
        if self.indep_combo.currentData() != indep:
            self.indep_combo.setCurrentIndex(self.indep_combo.findData(indep))
            return  # re-entered via the signal
        self._update_shirley_option()  # before the plots are made from the data
        if self.data.ndim == 2 and self.image_item is not None:
            self._clear_fit_all()  # drawn for the old direction
            self._remove_keyframe_items()
            for item in (self.slice_line, self.average_band):
                self.image_plot.removeItem(item)
        for view in (self.curve_view, self.resid_view):
            view.clear()
        self.x = self.data[indep].values
        if self.data.ndim == 2:
            self.other = next(d for d in self.data.dims if d != indep)
            if self.image_item is None:
                self._build_image()  # once: the image keeps its axes
            # The red line starts mid-crop, easy to find and grab (at an end, it
            # hugged the axis); after a switch, the old index means nothing anyway
            y = self.data[self.other].values
            lo, hi = self._crop_bounds()[1]
            self.slice_index = int(np.argmin(np.abs(y - (lo + hi) / 2)))
            # The red line runs across the fitted curves: along the image's x or y
            along_x = self._along_x()
            self.slice_line = pg.InfiniteLine(
                y[self.slice_index],
                angle=0 if along_x else 90,
                movable=True,
                pen=pg.mkPen("r", width=2),
                label="",
                labelOpts=dict(position=0.05, color="r", anchors=[(0, 1), (0, 1)]),
            )
            self.slice_line.setBounds((min(y), max(y)))
            # pyqtgraph gives a drag to the highest z, adding parents': above the
            # crop box's handles (10 + 11), which can share its position, and below
            # the polygon (30; its edges are dragged through it), which wins where
            # an edge crosses the line
            self.slice_line.setZValue(25)
            self.image_plot.addItem(self.slice_line)
            self.slice_line.sigPositionChanged.connect(self._slice_moved)
            # The slices averaged for the curve shown (see the Average box)
            self.average_band = pg.LinearRegionItem(
                orientation="horizontal" if along_x else "vertical",
                movable=False,
                brush=(255, 0, 0, 40),
            )
            self.average_band.setZValue(5)
            self.image_plot.addItem(self.average_band, ignoreBounds=True)
            self.slice_line.label.setFormat(SLICE_ROLES[self._mode()])
        self.dc_plot = self.curve_view.addPlot()
        self.dc_plot.setLabels(bottom=indep)
        self.data_curve = self.dc_plot.plot(
            pen=None, symbol="o", symbolSize=4, symbolBrush=(150, 150, 150)
        )
        self.model_curve = self.dc_plot.plot(pen=pg.mkPen("r", width=2))
        self.range_region = _EdgeDragRegion(
            (min(self.x), max(self.x)), brush=(100, 100, 255, 25)
        )
        self.range_region.setBounds((min(self.x), max(self.x)))
        self.range_region.setZValue(-10)
        self.dc_plot.addItem(self.range_region)
        self.range_region.sigRegionChanged.connect(self._range_changed)
        self.range_region.sigRegionChangeFinished.connect(self._crop_finished)
        self.fit_all_curve = self.dc_plot.plot(pen=pg.mkPen((0, 200, 0), width=1.5))
        _limit_to(self.dc_plot, self.x)
        self.resid_plot = self.resid_view.addPlot()
        self.resid_plot.setXLink(self.dc_plot)
        self.resid_plot.setLabels(left="residual")
        self.resid_plot.getAxis("left").enableAutoSIPrefix(False)  # keep the label short
        self.resid_plot.addLine(
            y=0, pen=pg.mkPen((150, 150, 150), style=QtCore.Qt.PenStyle.DashLine)
        )
        self.resid_curve = self.resid_plot.plot(pen=pg.mkPen((150, 150, 150)))
        for plot in (self.dc_plot, self.resid_plot) + (
            (self.image_plot,) if self.data.ndim == 2 else ()
        ):
            plot.getAxis("left").setWidth(70)  # line up the x axes across the views
        for comp in self.components:
            comp["items"] = []
        self.fermi_line = None
        self.overlay = []
        self.fit_all = None
        self.keyframes = {}  # slice indices refer to the old layout
        self._remove_keyframe_items()
        self._make_component_items()
        if self.data.ndim == 2:
            self._crop_mode_changed()
        self._update_slice()

    # ##############################
    # Data selection
    # ##############################
    def _slice_moved(self):
        if self.updating:
            return
        y = self.data[self.other].values
        self.slice_index = int(np.argmin(np.abs(y - self.slice_line.value())))
        self._update_slice()
        lo, hi = self.slice_line.maxRange
        step = abs(y[1] - y[0]) if len(y) > 1 else 0
        cropped = lo > y.min() + step / 2 or hi < y.max() - step / 2
        if cropped and np.isclose(self.slice_line.value(), (lo, hi)).any():
            self.status.setText(  # else it looks stuck
                "The red line stays inside the crop (dashed): drag the crop's "
                "edges, or Reset crop, to take it further."
            )

    def _update_slice(self):
        if self.data.ndim == 2:
            coord = self.data[self.other].values
            i0, i1 = self._averaged_slices()
            self.y = (
                self.data.isel({self.other: slice(i0, i1)})
                .mean(self.other, skipna=True)
                .transpose(self.indep)
                .values
            )
            step = abs(coord[1] - coord[0]) if len(coord) > 1 else 1
            self.average_band.setVisible(i1 - i0 > 1)
            n = self.average_box.value()
            width = _fmt_close(n * step, step / 20)  # short, to a twentieth of a slice
            self.average_box.setSuffix(
                f" slices ({width} {self.other})" if n > 1 else " slice"
            )
            self.average_band.setRegion(
                (
                    min(coord[i0], coord[i1 - 1]) - step / 2,
                    max(coord[i0], coord[i1 - 1]) + step / 2,
                )
            )
            value = coord[self.slice_index]
            self.slice_label.setText(f"{self.other} = {_fmt_close(value, step / 4)}")
            self.updating = True
            self.slice_line.setValue(value)
            self.updating = False
            if (
                self._mode() == "Keyframes"
                and self.keyframes
                and self.params is not None
            ):
                for name, v in self._interpolated(self.slice_index).items():
                    self.params[name].set(value=v)
        else:
            self.y = self.data.values
            if (
                self._map_keyframes()
                and self._mode() == "Keyframes"
                and self.keyframes
                and self.params is not None
            ):
                for name, v in self._interpolated(self._kf_key()).items():
                    self.params[name].set(value=v)
        self.data_curve.setData(self.x, self.y)
        self._show_fit_all_slice()
        if self.data.ndim == 2 and self.fit_all is not None:
            self._update_map()  # a parameter map is at this slice
        self._refresh()

    def _averaged_slices(self):
        """``(first, end)`` indices of the slices averaged around the red line."""
        half = self.average_box.value() // 2
        n = self.data.sizes[self.other]
        return max(self.slice_index - half, 0), min(self.slice_index + half + 1, n)

    def _crop_bounds(self):
        """``((along0, along1), (across0, across1))``: the crop box (2D data), along
        and across the fitted curves."""
        (x0, y0), (w, h) = self.crop.pos(), self.crop.size()
        return self._on_image((x0, x0 + w), (y0, y0 + h))

    def _set_crop(self, along, across, finish=True):
        """Set the crop box from its extents along and across the fitted curves."""
        (x0, x1), (y0, y1) = self._on_image(along, across)
        self.crop.setPos((x0, y0), finish=False)
        self.crop.setSize((x1 - x0, y1 - y0), finish=finish)

    def _crop_changed(self):
        """Crop box moved: follow with the fit range and keep the slice inside it."""
        if self.updating:
            return
        (x0, x1), (y0, y1) = self._crop_bounds()
        self.updating = True
        self.range_region.setRegion((x0, x1))
        self.updating = False
        if self._crop_mode() == "Box":
            self._keep_slice_in(y0, y1)
        self._update_slice()

    def _keep_slice_in(self, y0, y1):
        """Limit the red line to [y0, y1] (the crop) and move the slice inside it."""
        self.updating = True
        self.slice_line.setBounds((min(y0, y1), max(y0, y1)))
        self.updating = False
        coord = self.data[self.other].values
        inside = np.flatnonzero((coord >= min(y0, y1)) & (coord <= max(y0, y1)))
        if len(inside) and self.slice_index not in inside:
            self.slice_index = int(inside[np.argmin(np.abs(inside - self.slice_index))])

    def _range_changed(self):
        """Fit range dragged on the curve plot: follow with the crop box."""
        if self.updating:
            return
        if self.data.ndim == 2:
            self.updating = True
            self._set_crop(
                self.range_region.getRegion(), self._crop_bounds()[1], finish=False
            )
            self.updating = False
        self._refresh()

    def _reset_crop(self):
        x, y = self.data[self.img_x].values, self.data[self.img_y].values
        self.crop.setPos((min(x), min(y)), finish=False)
        self.crop.setSize((np.ptp(x), np.ptp(y)))
        self._set_polygon(self._box_corners())
        self._polygon_changed()

    def _crop_mode(self):
        return self.crop_combo.currentText() if self.data.ndim == 2 else "Box"

    def _box_corners(self):
        (x0, y0), (w, h) = self.crop.pos(), self.crop.size()
        return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]

    def _crop_mode_changed(self):
        """Show the box or the polygon; the polygon starts from the box."""
        polygon = self._crop_mode() == "Polygon"
        if polygon:
            self.status.setText(CROP_HINTS["Polygon"])
        self.crop.setVisible(not polygon)
        self.range_region.setVisible(not polygon)
        self.polygon.setVisible(polygon)
        if polygon:
            if self.poly_mask is None:
                self._set_polygon(self._box_corners())
            self._polygon_changed()
        else:
            self._crop_changed()

    def _set_polygon(self, points):
        """Set the polygon's corners at once (setPoints signals after each corner)."""
        self.polygon.blockSignals(True)
        self.polygon.setPoints(points)
        self.polygon.blockSignals(False)

    def _roi(self):
        """The polygon's vertices as `mask_data` takes them, as text for the code.

        The panel masks with the same rounded vertices, so it matches the code.
        """
        points = [
            self.polygon.mapSceneToParent(pos)
            for _, pos in self.polygon.getSceneHandlePositions()
        ]
        roi = {}
        for dim, values in (
            (self.img_x, [p.x() for p in points]),
            (self.img_y, [p.y() for p in points]),
        ):
            step = np.min(np.abs(np.diff(self.data[dim].values)))
            roi[dim] = [_fmt_close(v, step / 100) for v in values]
        return roi

    def _polygon_changed(self):
        """Mask the data with the polygon using `mask_data`, as the generated code does."""
        try:
            roi = {d: [float(v) for v in vs] for d, vs in self._roi().items()}
            masked = self.data.mask_data(roi, return_integrated=False)
            inside = masked.notnull().reindex_like(self.data, fill_value=False)
        except Exception:  # e.g. a polygon with no data points inside
            inside = xr.zeros_like(self.data, dtype=bool)
        self.poly_mask = inside.transpose(self.other, self.indep).values
        ys = [float(v) for v in self._roi()[self.other]]
        if self._crop_mode() == "Polygon" and ys:
            # The red line spans the polygon, from its lowest corner to its highest
            self._keep_slice_in(min(ys), max(ys))
            if self.shirley_check.isChecked():  # the background of the new crop
                self._subtract_shirley()
            else:
                self._update_slice()
        else:
            self._refresh()

    def _mode(self):
        return next(n for n, b in self.mode_buttons.items() if b.isChecked())

    def _set_mode(self, name):
        self.mode_buttons[name].setChecked(True)

    def _mode_changed(self):
        """Show the mode's controls and explanation; relabel the slice line."""
        mode = self._mode()
        self.keyframe_row.setVisible(mode == "Keyframes")
        self.seq_row.setVisible(
            mode == "Sequential" and bool(self.nav_dims) and self.data.ndim == 1
        )
        self.mode_hint.setText(self._mode_text())
        self.side_tabs.setTabText(self.fit_tab, f"Fit all: {mode}")
        if self.data.ndim == 2 or self.nav_dims:
            self._refresh()

    def _mode_text(self):
        """The explanation of the mode, including how positions are fitted."""
        mode = self._mode()
        if self.nav_dims and mode == "Independent" and self.data.ndim == 1:
            return (  # no red line: the starting values are set at a position
                "Every position starts from the table's parameters (set at the chosen "
                "position). For features that barely move; runs in parallel for lazy "
                "data."
            )
        if not self.nav_dims or mode == "Independent":
            return MODES[mode]
        if mode == "Keyframes" and self.data.ndim == 1:
            return (
                "Set keyframe stores this position's values (◇ on the map); other "
                "positions start from values interpolated between them (the nearest "
                "keyframe's beyond them) and are fitted independently. In the grid, "
                "Vary fits or fixes a parameter everywhere."
            )
        if self.data.ndim == 2 and mode == "Keyframes":
            return MODES[mode] + " The same at every position, separately."
        if self.data.ndim == 2:
            return (
                "Starts at the red line at the chosen position with the table's "
                "parameters, then works outwards across the positions and, at each, "
                "the slices: every slice starts from a fitted neighbour."
            )
        *spine, rows = self._sequential_dims()
        if not spine:
            return (
                "Starts at the chosen position with the table's parameters; each next "
                f"position along {rows} starts from its neighbour's fit, outwards in "
                "both directions."
            )
        return (
            "Starts at the chosen position with the table's parameters, then works "
            f"outwards along {' and '.join(spine)} through it, and along each row in "
            f"{rows} from there: every position starts from a fitted neighbour."
        )

    def _sequential_dims(self):
        """Dimensions of a sequential fit at every position, outermost first."""
        if self.data.ndim == 2:  # across the positions, then each one's slices
            return [*self.nav_dims, self.other]
        rows = self.seq_combo.currentText()
        return [d for d in self.nav_dims if d != rows] + [rows]

    # ##############################
    # Keyframes
    # ##############################
    def _keyframe_names(self):
        """Parameters with values per keyframe: those not set by an Expr."""
        return [n for n in self._visible_params() if not self.params[n].expr]

    def _keyframed(self):
        """Whether the fit starts from keyframes (set at slices or positions)."""
        return (
            self._mode() == "Keyframes"
            and bool(self.keyframes)
            and (self.data.ndim == 2 or self._map_keyframes())
        )

    def _map_keyframes(self):
        """Whether keyframes are at navigated positions (1D view), not image slices."""
        return bool(self.nav_dims) and self.data.ndim == 1

    def _kf_key(self):
        """Where a keyframe would be stored: this slice, or this position."""
        if self._map_keyframes():
            return tuple(self.nav_index[d] for d in self.nav_dims)
        return self.slice_index

    def _kf_coords(self):
        """The co-ordinates the keyframes are at (the navigated ones, or the slices')."""
        if self._map_keyframes():
            return [self.full_given[d].values.astype(float) for d in self.nav_dims]
        return [self.data[self.other].values.astype(float)]

    def _kf_values(self, key):
        """The co-ordinate values of a keyframe's slice or position."""
        index = key if isinstance(key, tuple) else (key,)
        return [c[i] for c, i in zip(self._kf_coords(), index, strict=True)]

    def _kf_text(self, key):
        """A keyframe's slice or position, e.g. ``"-650, 1855"``."""
        texts = []
        for c, v in zip(self._kf_coords(), self._kf_values(key), strict=True):
            step = abs(c[1] - c[0]) if len(c) > 1 else 1
            texts.append(_fmt_close(v, step / 4))
        return ", ".join(texts)

    def _kf_order(self):
        """The keyframes, in order of their (first) co-ordinate."""
        return sorted(self.keyframes, key=lambda k: self._kf_values(k))

    def _interpolated(self, key):
        """Parameter values at a slice or position, from the keyframes (as `.fit` will)."""
        return {
            name: float(track[key]) for name, track in self._keyframe_tracks().items()
        }

    def _keyframe_tracks(self):
        """Each keyframed parameter's starting value at every slice (or position)."""
        coords, order = self._kf_coords(), list(self.keyframes)
        names = [
            n
            for n in self._keyframe_names()
            if all(n in self.keyframes[k] for k in order)
        ]
        bounds = {n: (self.params[n].min, self.params[n].max) for n in names}
        if not self._map_keyframes():
            coord = coords[0]
            return {
                n: interpolate_keyframes(
                    coord, coord[order], [self.keyframes[i][n] for i in order], bounds[n]
                )
                for n in names
            }
        grids = np.meshgrid(*coords, indexing="ij")
        points = np.stack([g.ravel() for g in grids], axis=-1)
        positions = [self._kf_values(k) for k in order]
        if len(coords) == 1:  # as keyframe_params with a single co-ordinate
            return {
                n: interpolate_keyframes(
                    coords[0],
                    [p[0] for p in positions],
                    [self.keyframes[k][n] for k in order],
                    bounds[n],
                )
                for n in names
            }
        return {
            n: interpolate_keyframes_nd(
                points, positions, [self.keyframes[k][n] for k in order], bounds[n]
            ).reshape(grids[0].shape)
            for n in names
        }

    def _sync_keyframes(self):
        """Keep the keyframes' parameters in step with the model."""
        if self.params is None:
            return
        names = self._keyframe_names()
        for frame in self.keyframes.values():  # new parameters start the same everywhere
            for name in names:
                frame.setdefault(name, float(self.params[name].value))
            for name in set(frame) - set(names):
                del frame[name]

    def _edited(self):
        """Whether the values differ from this slice's keyframe or interpolation."""
        if self.params is None or not self.keyframes:
            return False
        key = self._kf_key()
        target = (
            self.keyframes[key] if key in self.keyframes else self._interpolated(key)
        )
        return not all(
            np.isclose(self.params[n].value, v, rtol=1e-9, atol=1e-12)
            for n, v in target.items()
        )

    def _remove_keyframe_items(self):
        for plot, item in self.keyframe_items:
            try:
                plot.removeItem(item)
            except RuntimeError:  # the plot was replaced by a new layout
                pass
        self.keyframe_items = []

    def _update_keyframe_display(self):
        """Keyframe grid, and marks: lines and tracks on the image, or on the map."""
        self._remove_keyframe_items()
        keyframes = self._mode() == "Keyframes"
        if keyframes and not self.keyframes:
            role = "no keyframes"
        elif keyframes:
            role = "keyframe" if self._kf_key() in self.keyframes else "interpolated"
            role += " (edited)" if self._edited() else ""
        else:
            role = SLICE_ROLES[self._mode()]
        where = "position" if self._map_keyframes() else "slice"
        self.keyframe_row.setTitle(
            f"Keyframes (this {where}: {role})" if keyframes else "Keyframes"
        )
        order = self._kf_order()
        self._fill_keyframe_table(order)
        if self._map_keyframes():
            if keyframes and self.keyframes and self.map_plot is not None:
                y_dim, x_dim = self.map_dims
                spots = [
                    (
                        self.full_given[x_dim].values[k[self.nav_dims.index(x_dim)]],
                        self.full_given[y_dim].values[k[self.nav_dims.index(y_dim)]],
                    )
                    for k in order
                ]
                marks = pg.ScatterPlotItem(
                    *zip(*spots, strict=True),
                    symbol="d",
                    size=12,
                    pen=pg.mkPen(**KEYFRAME_PEN),
                    brush=None,
                )
                self.map_plot.addItem(marks, ignoreBounds=True)
                self.keyframe_items.append((self.map_plot, marks))
            return
        self.slice_line.label.setFormat(role)
        if not keyframes or not self.keyframes:
            return
        coord = self.data[self.other].values
        pen = pg.mkPen(**KEYFRAME_PEN, style=QtCore.Qt.PenStyle.DashLine)
        for i in order:
            angle = 0 if self._along_x() else 90
            line = pg.InfiniteLine(coord[i], angle=angle, movable=False, pen=pen)
            self.image_plot.addItem(line, ignoreBounds=True)
            self.keyframe_items.append((self.image_plot, line))
        tracks = self._keyframe_tracks()
        for n, comp in enumerate(self.components):
            name = f"{comp['prefix']}center"
            if name not in tracks:
                continue
            track = tracks[name]
            curve = pg.PlotCurveItem(
                *self._on_image(track, coord),
                pen=pg.mkPen(
                    COLOURS[n % len(COLOURS)], width=2, style=QtCore.Qt.PenStyle.DotLine
                ),
            )
            self.image_plot.addItem(curve, ignoreBounds=True)
            self.keyframe_items.append((self.image_plot, curve))

    def _fill_keyframe_table(self, order):
        """The keyframe grid: Vary and each keyframe's stored values."""
        table = self.kf_table
        names = self._visible_params()
        here = self._kf_key()
        heads = ["Parameter", "Vary"] + [
            self._kf_text(k) + (" ◀" if k == here else "") for k in order
        ]
        if not order:
            heads.append("(no keyframes)")
        self.kf_columns = list(order)
        flags = QtCore.Qt.ItemFlag
        table.blockSignals(True)
        try:
            table.clearSpans()
            table.setColumnCount(len(heads))
            table.setRowCount(len(names))
            table.setHorizontalHeaderLabels(heads)
            for row, name in enumerate(names):
                p = self.params[name]
                label = QtWidgets.QTableWidgetItem(name)
                label.setFlags(flags.ItemIsEnabled)
                table.setItem(row, 0, label)
                vary = QtWidgets.QTableWidgetItem()
                if p.expr:
                    vary.setFlags(flags.NoItemFlags)
                    table.setItem(row, 1, vary)
                    text = QtWidgets.QTableWidgetItem(f"Expr: {p.expr}")
                    text.setFlags(flags.ItemIsEnabled)
                    table.setItem(row, 2, text)
                    if len(heads) > 3:
                        table.setSpan(row, 2, 1, len(heads) - 2)
                    continue
                vary.setFlags(flags.ItemIsUserCheckable | flags.ItemIsEnabled)
                vary.setCheckState(
                    QtCore.Qt.CheckState.Checked
                    if p.vary
                    else QtCore.Qt.CheckState.Unchecked
                )
                table.setItem(row, 1, vary)
                if not order:
                    blank = QtWidgets.QTableWidgetItem("")
                    blank.setFlags(flags.NoItemFlags)
                    table.setItem(row, 2, blank)
                for col, k in enumerate(order, start=2):
                    table.setItem(
                        row,
                        col,
                        QtWidgets.QTableWidgetItem(_fmt(self.keyframes[k].get(name))),
                    )
        finally:
            table.blockSignals(False)

    def _kf_table_edited(self, item):
        name = self.kf_table.item(item.row(), 0).text()
        col = item.column()
        try:
            if col == 1:
                checked = item.checkState() == QtCore.Qt.CheckState.Checked
                self.params[name].set(vary=checked)
            else:
                frame = self.keyframes[self.kf_columns[col - 2]]
                frame[name] = _parse(item.text(), frame[name])
                self.status.setText(f"Changed {name} in a keyframe.")
        except ValueError as e:
            self.status.setText(f"Invalid entry for {name}: {e}")
        # Not inside the table's signal; a new value applies at this slice
        QtCore.QTimer.singleShot(0, self._refresh if col == 1 else self._update_slice)

    def _keyframe_column(self, col):
        """Clicking a keyframe's column header goes to it."""
        if col >= 2 and col - 2 < len(self.kf_columns):
            self._go_to_keyframe(self.kf_columns[col - 2])

    def _go_to_keyframe(self, key):
        if self._map_keyframes():
            self._set_position(dict(zip(self.nav_dims, key, strict=True)))
            self._update_position_display()
        else:
            self._restore_slice(key)

    def _revert_keyframe(self):
        """Discard trial edits: back to the keyframe's (or interpolated) values."""
        if self.keyframes:
            self._update_slice()  # applies the keyframes' values here
            self.status.setText("Back to the keyframes' values.")

    def _set_keyframe(self):
        """Store the current values as this slice's (or position's) keyframe."""
        if self.params is None:
            return
        key = self._kf_key()
        self.keyframes[key] = {
            n: float(self.params[n].value) for n in self._keyframe_names()
        }
        self.status.setText(f"Set a keyframe at {self._kf_text(key)}.")
        self._refresh()

    def _release_keyframe(self):
        """Remove this keyframe; its values become interpolated."""
        key = self._kf_key()
        if self.keyframes.pop(key, None) is not None:
            self.status.setText(f"Released the keyframe at {self._kf_text(key)}.")
            self._update_slice()

    def _clear_keyframes(self):
        self.keyframes = {}
        self._refresh()

    def _range_mask(self):
        if self._crop_mode() == "Polygon":
            return self.poly_mask[self.slice_index] & np.isfinite(self.y)
        lo, hi = self.range_region.getRegion()
        return (self.x >= lo) & (self.x <= hi) & np.isfinite(self.y)

    def _range_xy(self):
        mask = self._range_mask()
        return self.x[mask], self.y[mask]

    # ##############################
    # Model building
    # ##############################
    def _fill_add_menu(self):
        """(Re)build the Models menu, rescanning the notebook for custom models."""
        self.custom = _custom_models(_notebook_namespace())
        self.custom.update(_custom_models(self.explicit_models, explicit=True))
        self.add_menu.clear()

        def add(menu, items):
            for label, item in items.items():
                if isinstance(item, dict):
                    add(menu.addMenu(label), item)
                else:
                    action = menu.addAction(label)
                    action.triggered.connect(lambda _, k=label: self._choose(k))

        add(self.add_menu, CATALOGUE)
        custom = self.add_menu.addMenu("Custom")
        if self.custom:
            add(custom, dict.fromkeys(self.custom))
        else:
            note = custom.addAction(
                "Define f(x, ...) or an lmfit Model in the notebook, "
                "or pass fit_panel(models=...)"
            )
            note.setEnabled(False)

    def _choose(self, kind):
        """Make ``kind`` the current component and add it."""
        self._set_kind(kind)
        self._add_component(kind)

    def _set_kind(self, kind):
        self.kind = kind
        self.add_button.setText(f"Add {kind}")

    def _spec(self, kind):
        """``(constructor, group, names it needs)`` for a component kind."""
        if kind in COMPONENTS:
            constructor, group = COMPONENTS[kind]
            return constructor, group, {}
        if kind not in self.custom:
            self._fill_add_menu()  # e.g. defined after the menu was last shown
        constructor, names = self.custom[kind]
        return constructor, "Custom", names

    def _new_model(self, kind, prefix):
        constructor, _, names = self._spec(kind)
        return eval(  # our own constructor code, see CATALOGUE
            constructor.format(prefix=prefix), {**vars(models), **names}
        )

    def _is_peak(self, comp):
        """Peaks: placed at the residual, and integrated by a Shirley background."""
        return comp["group"] in PEAK_GROUPS or (
            comp["group"] == "Custom" and self._has_peak_params(comp)
        )

    def _has_peak_params(self, comp):
        names = comp["model"].param_names if comp["model"] is not None else []
        return comp["kind"] != SHIRLEY and all(
            f"{comp['prefix']}{n}" in names for n in ("amplitude", "center", "sigma")
        )

    def _comp_eval(self, comp, x):
        """A component's own contribution (for Shirley, just the background)."""
        if comp["kind"] == SHIRLEY:
            if comp["model"] is None:
                return np.zeros_like(x, dtype=float)
            return comp["model"].background(self.params, x=x)
        return comp["model"].eval(self.params, x=x) * np.ones_like(x, dtype=float)

    def _add_component(self, kind=None, x=None, y=None):
        """Add a component, guessing its parameters from the current residual.

        A peak goes at the largest residual, or with ``x`` and ``y`` (a double-click)
        at ``x`` with its top at ``y``; its width is that of the residual there.
        """
        kind = kind or self.kind
        if kind == SHIRLEY and any(c["kind"] == SHIRLEY for c in self.components):
            return self._refuse("The model already has a Shirley background.")
        if kind == SHIRLEY and not any(self._is_peak(c) for c in self.components):
            return self._refuse(NO_PEAKS)
        _, group, _ = self._spec(kind)
        stem = "shirley" if kind == SHIRLEY else PREFIX_STEMS.get(group, "p")
        used = {c["prefix"] for c in self.components}
        prefix = next(
            f"{stem}{i}_" for i in range(len(used) + 1) if f"{stem}{i}_" not in used
        )
        model = None if kind == SHIRLEY else self._new_model(kind, prefix)

        xs, ys = self._range_xy()
        resid = ys - self._eval(xs) if self.model is not None else ys
        guess = self._guess(kind, model, xs, resid) if model is not None else {}
        comp = dict(kind=kind, group=group, prefix=prefix, model=model, items=[])
        self.components.append(comp)
        self._rebuild_model()
        guessed = set()
        for name, param in guess.items():
            if name in self.params and name not in self.derived:
                if param.value is None or not np.isfinite(param.value):
                    continue  # keep the default starting value
                _copy_param(self.params[name], param)
                guessed.add(name)
        unset = [
            n
            for n in getattr(self, "defaulted", [])
            if n.startswith(prefix) and n not in guessed
        ]
        if unset:
            self.status.setText(f"Set starting values in the table for {unset}.")
        if kind == SHIRLEY:
            self._guess_shirley(comp, xs, ys)
        elif self._is_peak(comp) and len(xs) > 2:
            i = int(np.argmax(resid)) if x is None else int(np.argmin(np.abs(xs - x)))
            x = xs[i] if x is None else x
            height = resid[i] if y is None else y - (ys[i] - resid[i])
            self.params[f"{prefix}center"].set(value=x)
            self.params[f"{prefix}sigma"].set(value=self._residual_hwhm(xs, resid, i))
            self._set_height(self.components[-1], height)
        self._refresh()

    def _residual_hwhm(self, x, resid, i):
        """Half width at half maximum of the residual around index ``i``, as a sigma."""
        span = abs(x[-1] - x[0])
        if resid[i] <= 0:
            return span / 30
        half = resid > resid[i] / 2
        lo = hi = i
        while lo > 0 and half[lo - 1]:
            lo -= 1
        while hi < len(x) - 1 and half[hi + 1]:
            hi += 1
        hwhm = min(abs(x[hi] - x[lo]) / 2, span / 4) or span / 30
        return (
            hwhm
            * self.params[f"{self.components[-1]['prefix']}sigma"].value
            / (self._hwhm(self.components[-1]))
        )

    def _guess(self, kind, model, x, y):
        """Starting parameters for a new component fitted to the residual ``y``."""
        prefix = model.prefix
        params = model.make_params()
        if len(x) < 3:
            return params
        if kind == "Constant":
            params[f"{prefix}c"].set(value=np.min(y))
        elif kind == "Linear":  # line through the two ends of the range
            n = max(len(x) // 10, 1)
            x0, x1, y0, y1 = x[:n].mean(), x[-n:].mean(), y[:n].mean(), y[-n:].mean()
            slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0
            params[f"{prefix}slope"].set(value=slope)
            params[f"{prefix}intercept"].set(value=y0 - slope * x0)
        elif COMPONENTS.get(kind, (None, None))[1] not in PEAK_GROUPS:
            try:  # lmfit's guess where the model has one (peaks are placed later)
                with np.errstate(all="ignore"):  # invalid guesses are skipped
                    params = model.guess(xr.DataArray(y, coords={"x": x}, dims="x"))
            except Exception:
                pass
        return params

    def _refuse(self, message):
        """Say why an action was not done, in the status line and over the panel."""
        self.status.setText(message)
        qt_runtime.notify(self, message)

    def _guess_shirley(self, comp, x, y):
        """Start ``k`` so the background steps by the data's change across the range."""
        if comp["model"] is None or len(x) < 3:
            return
        order = np.argsort(x)
        n = max(len(x) // 20, 1)
        step = y[order][:n].mean() - y[order][-n:].mean()  # low-energy side higher
        peaks = comp["model"].left.eval(self.params, x=x)
        area = np.sum(peaks) * abs(x[-1] - x[0]) / (len(x) - 1)
        if area > 0 and step > 0:
            self.params[f"{comp['prefix']}k"].set(value=step / area)

    def _remove_component(self):
        row = self.comp_list.currentRow()
        if row < 0:
            return
        self._remove_items(self.components.pop(row))
        self._rebuild_model()

    def _rebuild_model(self):
        """Rebuild the composite model, keeping the values of existing parameters."""
        old = self.params
        orphans = []  # a Shirley background needs peaks: it goes with the last one
        if not any(self._is_peak(c) for c in self.components):
            orphans = [c for c in self.components if c["kind"] == SHIRLEY]
            for c in orphans:
                self._remove_items(c)
                self.components.remove(c)
        if not self.components:
            self.model = self.params = None
        else:
            peaks = [c for c in self.components if self._is_peak(c)]
            shirley = [c for c in self.components if c["kind"] == SHIRLEY]
            terms = [
                c["model"]
                for c in self.components
                if c not in peaks and c["kind"] != SHIRLEY
            ]
            for c in shirley:
                c["model"] = None
            if peaks:
                peak_sum = reduce(operator.add, [c["model"] for c in peaks])
                if shirley:
                    shirley[0]["model"] = models.ActiveShirleyModel(
                        peak_sum, prefix=shirley[0]["prefix"]
                    )
                    peak_sum = shirley[0]["model"]
                terms.insert(0, peak_sum)
            model = reduce(operator.add, terms)
            if self.fermi_check.isChecked():
                model = model * models.FermiFunctionModel(prefix="fermi_")
            if self.conv_check.isChecked():
                model = models.GaussianConvolvedFitModel(model)
            self.model = model
            self.params = model.make_params()
            self.derived = {n for n, p in self.params.items() if p.expr}
            if "fermi_EF" in self.params and not np.isfinite(
                self.params["fermi_EF"].value
            ):
                self.params["fermi_EF"].set(
                    value=0.0
                    if min(self.x) <= 0 <= max(self.x)
                    else float(np.mean(self.x))
                )
            if "sigma_conv" in self.params:
                self.params["sigma_conv"].set(value=0.01, vary=True)
            for name, param in (old or {}).items():
                if name in self.params and name not in self.derived:
                    _copy_param(self.params[name], param)
            # Parameters without a starting value (e.g. a custom function's): 1
            self.defaulted = []
            for name in self._visible_params():
                if self.params[name].expr:  # may refer to a removed parameter
                    continue
                value = self.params[name].value
                if value is None or not np.isfinite(value):
                    self.params[name].set(value=1.0)
                    self.defaulted.append(name)
        self.result = None
        self._clear_fit_all()
        self.status.setText("" if self.components else "Add a component to start.")
        if orphans:
            self._refuse(
                "Removed the Shirley background with the last peak: it is made by "
                "the peaks."
            )
        self._drop_broken_constraints(old)
        self.comp_list.clear()
        self.comp_list.addItems([f"{c['prefix']}  {c['kind']}" for c in self.components])
        self._make_component_items()
        self._refresh()

    def _drop_broken_constraints(self, old):
        """Free parameters whose Expr refers to a removed parameter, at their old value."""
        broken = []
        for name in self._visible_params():
            try:
                _ = self.params[name].value  # evaluates the Expr
            except Exception:
                broken.append(name)
                self.params[name].set(expr="", vary=True, value=old[name].value)
        if broken:
            self.status.setText(f"Removed constraints that no longer apply: {broken}")

    def _eval(self, x, exclude=None):
        """Evaluate the model (or, with ``exclude``, the sum of the other components)."""
        if exclude is None:
            return self.model.eval(self.params, x=x)
        return sum(
            self._comp_eval(c, x) for c in self.components if c["prefix"] != exclude
        )

    # ##############################
    # Plot handles
    # ##############################
    def _remove_items(self, comp):
        for item in comp["items"]:
            if item.getViewBox() is not None:
                self.dc_plot.removeItem(item)
        comp["items"] = []

    def _make_component_items(self):
        """Create the dashed curve and drag handles of each component."""
        for i, comp in enumerate(self.components):
            self._remove_items(comp)
            colour = COLOURS[i % len(COLOURS)]
            pen = pg.mkPen(colour, width=1.5, style=QtCore.Qt.PenStyle.DashLine)
            items = [self.dc_plot.plot(pen=pen)]
            kind = comp["kind"]
            target = dict(pen=pg.mkPen(colour, width=2), brush=pg.mkBrush(*colour, 80))
            if self._has_peak_params(comp):
                items.append(pg.TargetItem(symbol="o", size=12, **target))
                items.append(pg.TargetItem(symbol="|", size=14, **target))
                items[1].sigPositionChanged.connect(lambda _, c=comp: self._drag_peak(c))
                items[2].sigPositionChanged.connect(
                    lambda _, c=comp: self._drag_width(c)
                )
            elif kind == "Constant":
                items.append(pg.InfiniteLine(angle=0, movable=True, pen=target["pen"]))
                items[1].sigPositionChanged.connect(
                    lambda line, c=comp: self._set_params(
                        {f"{c['prefix']}c": line.value()}
                    )
                )
            elif kind == "Linear":
                items += [pg.TargetItem(symbol="s", size=10, **target) for _ in range(2)]
                for item in items[1:]:
                    item.sigPositionChanged.connect(
                        lambda _, c=comp: self._drag_linear(c)
                    )
            for item in items[1:]:
                self.dc_plot.addItem(item)
            comp["items"] = items
        if self.fermi_line is not None:
            self.dc_plot.removeItem(self.fermi_line)
            self.fermi_line = None
        if self.params is not None and "fermi_EF" in self.params:
            self.fermi_line = pg.InfiniteLine(
                angle=90, movable=True, pen=pg.mkPen("m", width=2), label="EF"
            )
            self.dc_plot.addItem(self.fermi_line)
            self.fermi_line.sigPositionChanged.connect(
                lambda line: self._set_params({"fermi_EF": line.value()})
            )

    def _set_params(self, values):
        """Set parameter values from a drag; constrained parameters are left alone."""
        if self.updating or self.params is None:
            return
        for name, value in values.items():
            if not self.params[name].expr and np.isfinite(value):
                self.params[name].set(value=float(value))
        self._refresh()

    def _peak_height(self, comp):
        center = self.params[f"{comp['prefix']}center"].value
        return center, comp["model"].eval(self.params, x=np.array([center]))[0]

    def _hwhm(self, comp):
        prefix = comp["prefix"]
        if f"{prefix}fwhm" in self.params:
            return self.params[f"{prefix}fwhm"].value / 2
        return self.params[f"{prefix}sigma"].value

    def _set_height(self, comp, height):
        """Scale the peak amplitude to give ``height`` at its centre."""
        amplitude = self.params[f"{comp['prefix']}amplitude"]
        current = self._peak_height(comp)[1]
        if current != 0 and not amplitude.expr:
            amplitude.set(value=amplitude.value * height / current)

    def _drag_peak(self, comp):
        if self.updating:
            return
        pos = comp["items"][1].pos()
        center = self.params[f"{comp['prefix']}center"]
        if not center.expr:
            center.set(value=pos.x())
        self._set_height(comp, pos.y())
        self._refresh()

    def _drag_width(self, comp):
        if self.updating:
            return
        sigma = self.params[f"{comp['prefix']}sigma"]
        center = self._peak_height(comp)[0]
        hwhm, new = self._hwhm(comp), abs(comp["items"][2].pos().x() - center)
        if hwhm > 0 and new > 0 and not sigma.expr:
            sigma.set(value=sigma.value * new / hwhm)
        self._refresh()

    def _drag_linear(self, comp):
        (x0, y0), (x1, y1) = [(i.pos().x(), i.pos().y()) for i in comp["items"][1:]]
        if x1 != x0:
            slope = (y1 - y0) / (x1 - x0)
            self._set_params(
                {
                    f"{comp['prefix']}slope": slope,
                    f"{comp['prefix']}intercept": y0 - slope * x0,
                }
            )

    # ##############################
    # Refresh
    # ##############################
    def _refresh(self):
        """Redraw the model, components, handles, table and code."""
        if self.updating:
            return
        self.updating = True
        try:
            self._redraw()
        except Exception as e:  # e.g. an invalid constraint expression
            self.status.setText(f"Could not evaluate the model: {e}")
        finally:
            self.updating = False
        if self.data.ndim == 2 or self._map_keyframes():
            self._sync_keyframes()
            self._update_keyframe_display()
        self._fill_table()
        self.code_text.setPlainText(self._code())

    def _redraw(self):
        xs, ys = self._range_xy()
        if self.model is None:
            for curve in (self.model_curve, self.resid_curve):
                curve.setData([], [])
            return
        self.model_curve.setData(xs, self._eval(xs))
        self.resid_curve.setData(xs, ys - self._eval(xs))
        lo, hi = (xs.min(), xs.max()) if len(xs) else (0, 1)
        for comp in self.components:
            items = comp["items"]
            items[0].setData(xs, self._comp_eval(comp, xs))
            prefix = comp["prefix"]
            if self._has_peak_params(comp):
                center, height = self._peak_height(comp)
                items[1].setPos(center, height)
                items[2].setPos(center + self._hwhm(comp), height / 2)
            elif comp["kind"] == "Constant":
                items[1].setValue(self.params[f"{prefix}c"].value)
            elif comp["kind"] == "Linear":
                for item, x in zip(items[1:], (lo, hi), strict=True):
                    item.setPos(x, comp["model"].eval(self.params, x=np.array([x]))[0])
        if self.fermi_line is not None:
            self.fermi_line.setValue(self.params["fermi_EF"].value)

    def _visible_params(self):
        return [n for n in (self.params or {}) if n not in self.derived]

    def _fill_table(self):
        """Show the parameters, updating cells in place while the names are unchanged."""
        names = self._visible_params()
        self.table.blockSignals(True)
        try:
            current = [
                self.table.item(r, 0).text() for r in range(self.table.rowCount())
            ]
            if current != names:
                self.table.setRowCount(len(names))
                for row in range(len(names)):
                    for col in range(len(TABLE_COLUMNS)):
                        item = QtWidgets.QTableWidgetItem()
                        if col in (0, 5, 6):  # Expr is edited below the table
                            item.setFlags(
                                item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable
                            )
                        if col == 4:
                            item.setFlags(
                                QtCore.Qt.ItemFlag.ItemIsUserCheckable
                                | QtCore.Qt.ItemFlag.ItemIsEnabled
                            )
                        self.table.setItem(row, col, item)
            for row, name in enumerate(names):
                p = self.params[name]
                stderr = None
                if self.result is not None and (p.vary or p.expr):
                    stderr = self.result.params[name].stderr
                texts = [
                    name,
                    _fmt(p.value),
                    _fmt(p.min),
                    _fmt(p.max),
                    None,
                    p.expr or "",
                    _fmt(stderr),
                ]
                for col, text in enumerate(texts):
                    item = self.table.item(row, col)
                    if col == 4:
                        state = (
                            QtCore.Qt.CheckState.Checked
                            if p.vary
                            else QtCore.Qt.CheckState.Unchecked
                        )
                        item.setCheckState(state)
                    elif item.text() != text:
                        item.setText(text)
                if p.expr:
                    tip = f"{name} = {p.expr} = {_fmt(p.value)}"
                else:
                    tip = "Select the row to set an Expr below the table"
                self.table.item(row, 5).setToolTip(tip)
                self.table.item(row, 1).setToolTip(tip if p.expr else "")
        finally:
            self.table.blockSignals(False)
        if self.expr_target not in names:
            self._set_expr_target(None)
        self.expr_insert.blockSignals(True)
        self.expr_insert.clear()
        self.expr_insert.addItem("Insert…")
        self.expr_insert.addItems(list(self.params or {}))
        self.expr_edit.names = list(self.params or {})
        self.expr_insert.blockSignals(False)

    def _table_edited(self, item):
        name = self.table.item(item.row(), 0).text()
        p = self.params[name]
        text = item.text()
        try:
            col = item.column()
            if col == 1 and p.expr:
                self.status.setText(f"{name} is set by its Expr; clear that to edit it.")
            elif col == 1:
                p.set(value=_parse(text, p.value))
            elif col == 2:
                p.set(min=_parse(text, -np.inf))
            elif col == 3:
                p.set(max=_parse(text, np.inf))
            elif col == 4:
                p.set(vary=item.checkState() == QtCore.Qt.CheckState.Checked)
            if col in (2, 3, 4) or (col == 1 and not p.expr):
                self.status.setText("")
        except Exception as e:
            self.status.setText(f"Invalid entry for {name}: {e}")
        QtCore.QTimer.singleShot(0, self._refresh)  # not inside the table's signal

    # ##############################
    # Expr editor
    # ##############################
    def _set_expr_target(self, name):
        """Point the Expr editor at parameter ``name`` (or nothing)."""
        self.expr_target = name
        enabled = name is not None
        for widget in (self.expr_edit, self.expr_insert, self.expr_clear):
            widget.setEnabled(enabled)
        self.expr_name.setText(f"Expr for {name}:" if enabled else "Expr:")
        self.expr_edit.blockSignals(True)
        self.expr_edit.setText((self.params[name].expr or "") if enabled else "")
        self.expr_edit.blockSignals(False)
        self._check_expr()

    def _try_expr(self, text):
        """Value of parameter ``expr_target`` under Expr ``text``, on a copy: (value, error)."""
        trial = self.params.copy()
        try:
            trial[self.expr_target].set(expr=text)
            trial.update_constraints()
            value = trial[self.expr_target].value
        except RecursionError:
            return None, "circular constraint"
        except Exception as e:
            return None, str(e).strip().splitlines()[-1] if str(e).strip() else type(
                e
            ).__name__
        if value is None or not np.isfinite(value):
            return None, f"evaluates to {value}"
        return value, None

    def _check_expr(self):
        """Validate the Expr as it is typed; only a valid one can be applied."""
        if self.expr_target is None:
            self.expr_check.setText("")
            self.expr_apply.setEnabled(False)
            return
        text = self.expr_edit.text().strip()
        current = self.params[self.expr_target].expr or ""
        if not text:
            self.expr_check.setText(
                "No constraint." if not current else "Clear to remove the constraint."
            )
            self.expr_check.setStyleSheet("color: grey;")
            self.expr_apply.setEnabled(False)
            return
        value, error = self._try_expr(text)
        if error:
            self.expr_check.setText(f"✗ {error}")
            self.expr_check.setStyleSheet("color: #c0392b;")
        else:
            self.expr_check.setText(f"✓ {self.expr_target} = {_fmt(value)}")
            self.expr_check.setStyleSheet("color: #27ae60;")
        self.expr_apply.setEnabled(error is None and text != current)

    def _apply_expr(self):
        text = self.expr_edit.text().strip()
        if self.expr_target is None or not text or self._try_expr(text)[1]:
            return
        self.params[self.expr_target].set(expr=text)
        self.params.update_constraints()
        self.status.setText("")
        self._refresh()
        self._check_expr()

    def _clear_expr(self):
        """Remove the constraint, keeping its current value; the parameter varies again."""
        if self.expr_target is None:
            return
        p = self.params[self.expr_target]
        value = p.value
        p.set(expr="")
        p.set(value=value, vary=True)
        self.expr_edit.setText("")
        self._refresh()
        self._check_expr()

    def _show_matches(self, names, index):
        """List the names a Tab can fill in (the current one in bold), then the check."""
        self._check_expr()  # of the text as it is now
        shown = [f"<b>{n}</b>" if i == index else n for i, n in enumerate(names)]
        check = html.escape(self.expr_check.text())
        self.expr_check.setText(
            '<span style="color: grey;">Tab / Shift+Tab to choose: '
            f"{', '.join(shown)}</span><br>{check}"
        )

    def _insert_expr_name(self, index):
        if index > 0:
            self.expr_edit.insert(self.expr_insert.itemText(index))
            self.expr_edit.setFocus()
        self.expr_insert.setCurrentIndex(0)

    def _mouse_clicked(self, event):
        """Double-click on the data plot adds the selected component there."""
        if not event.double() or not self.dc_plot.sceneBoundingRect().contains(
            event.scenePos()
        ):
            return
        pos = self.dc_plot.vb.mapSceneToView(event.scenePos())
        event.accept()
        self._add_component(x=pos.x(), y=pos.y())

    # ##############################
    # Fitting
    # ##############################
    def _test_fit(self):
        if self.model is None:
            return
        xs, ys = self._range_xy()
        try:
            result = self.model.fit(
                ys, self.params, x=xs, method=self.method_combo.currentText()
            )
        except Exception as e:
            self.status.setText(f"Fit failed: {e}")
            return
        self.undo_params = self.params.copy()
        self.undo_button.setEnabled(True)
        for name in self._visible_params():
            if not self.params[name].expr:  # setting a value drops the constraint
                self.params[name].set(value=result.params[name].value)
        self.result = result
        self.status.setText(
            f"{'Converged' if result.success else 'Not converged'}: "
            f"reduced χ² = {result.redchi:.4g}, {result.nfev} evaluations. "
            f"{result.message}"
        )
        self._refresh()

    def _undo(self):
        if self.undo_params is None:
            return
        for name in self._visible_params():
            if name in self.undo_params:
                _copy_param(self.params[name], self.undo_params[name])
        self.undo_params = self.result = None
        self.undo_button.setEnabled(False)
        self.status.setText("Restored the parameters from before the test fit.")
        self._refresh()

    # ##############################
    # Code generation
    # ##############################
    def _code(self):
        if self.model is None:
            return "# Add a component to the model"

        def code(c):
            return self._spec(c["kind"])[0].format(prefix=c["prefix"])

        peaks = [code(c) for c in self.components if self._is_peak(c)]
        terms = [
            code(c)
            for c in self.components
            if not self._is_peak(c) and c["kind"] != SHIRLEY
        ]
        shirley = [c for c in self.components if c["kind"] == SHIRLEY and c["model"]]
        if shirley:
            prefix = shirley[0]["prefix"]
            peaks = [f'ActiveShirleyModel({" + ".join(peaks)}, prefix="{prefix}")']
        terms = peaks + terms
        custom = sorted({n for c in self.components for n in self._spec(c["kind"])[2]})
        classes = sorted(
            {
                name
                for term in terms
                for name in re.findall(r"\b([A-Z]\w*Model)\(", term)
                if name not in custom
            }
        )
        lines = []
        if any(re.search(r"(^|\W)Model\(", term) for term in terms):
            lines.append("from lmfit import Model")
        if custom:
            lines.append(f"# Custom models from your session: {', '.join(custom)}")
        if self.fermi_check.isChecked():
            classes.append("FermiFunctionModel")
        if self.conv_check.isChecked():
            classes.append("GaussianConvolvedFitModel")
        if self._keyframed():
            lines.append("from peaks.core.fitting.fit import keyframe_params")
        if classes:
            lines.append(f"from peaks.core.fitting.models import {', '.join(classes)}")
        lines += [
            "",
            f"model = {' + '.join(terms)}",
        ]
        if self.fermi_check.isChecked():
            lines.append('model = model * FermiFunctionModel(prefix="fermi_")')
        if self.conv_check.isChecked():
            lines.append("model = GaussianConvolvedFitModel(model)")
        lines.append("params = model.make_params()")
        for name in self._visible_params():
            p = self.params[name]
            args = [f'expr="{p.expr}"'] if p.expr else [f"value={_fmt(p.value) or 0}"]
            args += [
                f"{b}={_fmt(v)}"
                for b, v in (("min", p.min), ("max", p.max))
                if np.isfinite(v)
            ]
            if not p.vary and not p.expr:
                args.append("vary=False")
            lines.append(f'params["{name}"].set({", ".join(args)})')
        lines.append("")
        return "\n".join(lines + self._fit_code())

    def _fit_code(self):
        lines = []
        coord = self.data[self.other].values if self.data.ndim == 2 else None
        if self._crop_mode() == "Polygon":
            roi = ", ".join(f'"{d}": [{", ".join(vs)}]' for d, vs in self._roi().items())
            lines += [
                f"roi = {{{roi}}}",
                'model.nan_policy = "omit"  # the ROI leaves NaNs outside the polygon',
            ]
            rows = np.flatnonzero(self.poly_mask.any(axis=1))
        elif self.data.ndim == 2:
            y0, y1 = self._crop_bounds()[1]
            rows = np.flatnonzero((coord >= y0) & (coord <= y1))
        data = (
            self.data_name
            + self._integrate_code()
            + self._crop()[0]
            + self._shirley_code()
        )
        method = self.method_combo.currentText()
        m = "" if method == METHODS[0] else f', method="{method}"'
        mode = self._mode()
        if self.nav_dims and (
            mode == "Independent" or (mode == "Keyframes" and not self.keyframes)
        ):  # every curve at every position, independently
            if mode == "Keyframes":
                lines.append("# No keyframes set: every slice starts from `params`")
            return lines + [
                f'fit_result = {data}.fit(model, params, independent_var="{self.indep}", '
                f"sequential=False{m})"
            ]
        if self.nav_dims and mode == "Sequential":  # outwards from the chosen one
            dims, starts = self._sequential_dims(), []
            for d in dims:
                if d in self.nav_index:
                    values, index = self.full_given[d].values, self.nav_index[d]
                else:  # the image's slices
                    values, index = self.data[d].values, self.slice_index
                step = abs(values[1] - values[0]) if len(values) > 1 else 1
                starts.append(f'"{d}": {_fmt_close(values[index], step / 4)}')
            quoted = [f'"{d}"' for d in dims]
            seq = quoted[0] if len(dims) == 1 else f"({', '.join(quoted)})"
            return lines + [
                f'fit_result = {data}.fit(model, params, independent_var="{self.indep}", '
                f"sequential_dim={seq}, sequential_start={{{', '.join(starts)}}}{m})"
            ]
        if self._keyframed():
            dims = self.nav_dims if self._map_keyframes() else [self.other]
            frames = [
                f"    {self._kf_text(k) if len(dims) == 1 else f'({self._kf_text(k)})'}: {{"
                + ", ".join(
                    f'"{n}": {_fmt(v) or 0}' for n, v in self.keyframes[k].items()
                )
                + "},"
                for k in self._kf_order()
            ]
            coords = [f'data_to_fit["{d}"]' for d in dims]
            coords = coords[0] if len(dims) == 1 else f"[{', '.join(coords)}]"
            per = "position" if self._map_keyframes() else "slice"
            return lines + [
                f"data_to_fit = {data}",
                "keyframes = {",
                *frames,
                "}",
                f"params_per_{per} = keyframe_params(params, keyframes, {coords})",
                f"fit_result = data_to_fit.fit(model, params_per_{per}, "
                f'independent_var="{self.indep}"{m})',
            ]
        if self.data.ndim == 1:
            return [f"fit_result = {data}.fit(model, params{m})"]
        call = f'fit_result = {data}.fit(model, params, independent_var="{self.indep}"'
        if self._mode() == "Keyframes" and not self.keyframes:
            lines.append("# No keyframes set: every slice starts from `params`")
        if self._mode() == "Independent" or (
            self._mode() == "Keyframes" and not self.keyframes
        ):
            return lines + [call + f", sequential=False{m})"]
        if self.slice_index in rows[:1]:
            return lines + [call + m + ")"]
        step = abs(coord[1] - coord[0])
        start = _fmt_close(coord[self.slice_index], step / 4)
        return lines + [call + f', sequential_start={{"{self.other}": {start}}}{m})']

    def _update_shirley_option(self):
        """Offer the Shirley subtraction only when fitting along eV."""
        along_eV = self.indep == "eV"
        self.shirley_row.setVisible(along_eV)
        if not along_eV and self.shirley_check.isChecked():
            self.shirley_check.blockSignals(True)
            self.shirley_check.setChecked(False)
            self.shirley_check.blockSignals(False)
            self.shirley_bg = None
            self.data = self.data_given.pint.dequantify()  # as given again

    def _integrate_code(self):
        if not self.integrate:
            return ""
        dims = self.integrate
        return (
            f'.mean("{dims[0]}")'
            if len(dims) == 1
            else f".mean({dims!r})".replace("'", '"')
        )

    def _shirley_code(self):
        if not self.shirley_check.isChecked():
            return ""
        ends = self.shirley_ends.value()
        return f'.bgs("Shirley", num_avg={ends})' if ends > 1 else '.bgs("Shirley")'

    def _crop(self):
        """The crop: ``(code, crop)``, its code and a function applying it to data.

        Both use the same (rounded) numbers, so the panel crops as the code does.
        """
        if self._crop_mode() == "Polygon":
            roi = {d: [float(v) for v in vs] for d, vs in self._roi().items()}
            return (
                ".mask_data(roi, return_integrated=False)",
                lambda data: data.mask_data(roi, return_integrated=False),
            )
        bounds = [(self.indep, self.range_region.getRegion())]
        if self.data.ndim == 2:
            bounds.append((self.other, self._crop_bounds()[1]))
        sels = {d: self._sel_bounds(d, *b) for d, b in bounds}
        sels = {d: b for d, b in sels.items() if b is not None}
        if not sels:
            return "", lambda data: data
        code = ", ".join(f'"{d}": slice({lo}, {hi})' for d, (lo, hi) in sels.items())

        def number(text):
            return None if text == "None" else float(text)

        selection = {d: slice(number(lo), number(hi)) for d, (lo, hi) in sels.items()}
        return f".sel({{{code}}})", lambda data: data.sel(selection)

    def _subtract_shirley(self, checked=None):
        """Show (and fit) the data less a Shirley background between the cursors.

        The background is that of the crop of all the (integrated) data, as `bgs`
        computes it in the generated code; outside the crop (not fitted) it continues
        at its end values.
        """
        self.shirley_bg = None
        if self.shirley_check.isChecked():
            try:
                cropped = self._crop()[1](self.full_given)
                subtracted = cropped.bgs("Shirley", num_avg=self.shirley_ends.value())
                background = (cropped - subtracted).pint.dequantify()
            except Exception as e:  # e.g. the background does not converge
                self.shirley_check.blockSignals(True)
                self.shirley_check.setChecked(False)
                self.shirley_check.blockSignals(False)
                self._refuse(f"Could not subtract a Shirley background: {e}")
            else:
                others = [d for d in background.dims if d != "eV"]
                background = background.mean(others) if others else background
                self.shirley_bg = background.dropna("eV").sortby("eV")
        self._apply_data(clear_fit=True)

    def _apply_data(self, clear_fit=False):
        """The data shown and fitted: at this position, less any Shirley background."""
        data = self.data_given.pint.dequantify()
        if self.shirley_bg is not None:
            data = data - self.shirley_bg.reindex(eV=data["eV"], method="nearest")
        self.data = data.transpose(*self.data_given.dims)
        if self.data.ndim == 2:
            self.image_item.setImage(self._image_values(), autoLevels=False)
            if clear_fit:
                self._clear_fit_all()
            else:
                self._draw_fit_all_overlay()
        elif clear_fit:
            self._clear_fit_all()
        self._update_slice()

    def _crop_finished(self, *_):
        """Cursors or crop released: a Shirley background follows them."""
        if self.shirley_check.isChecked():
            self._subtract_shirley()

    def _sel_bounds(self, dim, lo, hi):
        """``.sel`` slice bounds (as text) selecting exactly ``dim`` in [lo, hi]."""
        coord = self.data[dim].values
        inside = (coord >= lo) & (coord <= hi)
        if inside.all() or not inside.any():
            return None
        # Bounds half-way to the first co-ordinates outside: short but exact
        ordered = np.sort(coord)
        step = np.min(np.diff(ordered))
        a, b = coord[inside].min(), coord[inside].max()
        below, above = ordered[ordered < a], ordered[ordered > b]
        lower = _fmt_close((a + below[-1]) / 2, step / 4) if len(below) else "None"
        upper = _fmt_close((b + above[0]) / 2, step / 4) if len(above) else "None"
        if coord[0] > coord[-1]:
            lower, upper = upper, lower
        return lower, upper

    # ##############################
    # Fit all slices
    # ##############################
    def _fit_all(self):
        """Run the generated code, so the result matches what the user will paste.

        It runs in a thread (unless ``fit_in_thread`` is False), so the panel stays
        responsive and shows its progress; the button cancels it meanwhile.
        """
        if self.fit_run is not None:  # the button is Cancel while fitting
            self.fit_run.cancel = True
            self.fit_all_button.setEnabled(False)
            self.status.setText("Cancelling…")
            return
        if self.model is None:
            return
        cropped = self._crop()[1](self.full_given)
        total = cropped.size // max(cropped.sizes[self.indep], 1)
        code, namespace = self._code(), {self.data_name: self.data_original}
        run = types.SimpleNamespace(
            count=itertools.count(1), done=0, cancel=False, result=None, error=None
        )

        def slice_fitted():  # in the fitting thread(s): no Qt here
            run.done = next(run.count)
            if run.cancel:
                raise _Cancelled

        def work():
            # shortcut: the callback also sees fits run elsewhere meanwhile (e.g. a
            # notebook cell); pass one to .fit if that matters
            fit_module._slice_callbacks.append(slice_fitted)
            # Hand the GIL back to the panel sooner: redrawing it calls into Python
            # hundreds of times, each waiting up to the switch interval (5 ms) for
            # this thread, which froze the panel for seconds. The fit is no slower.
            # shortcut: process-wide while fitting; restored by the first run to end
            interval = sys.getswitchinterval()
            sys.setswitchinterval(min(interval, 2e-4))
            try:
                exec(code, namespace)  # the code does the rest
                run.result = namespace["fit_result"]
            except BaseException as e:
                run.error = e
            finally:
                sys.setswitchinterval(interval)
                fit_module._slice_callbacks.remove(slice_fitted)

        self.fit_run = run
        self._lock_for_fit(True)
        self.fit_progress.setRange(0, total)
        self.fit_progress.setValue(0)
        self.status.setText(f"Fitting {total} curves…")
        if not self.fit_in_thread:
            work()
            return self._fit_all_finished(run)
        thread = threading.Thread(target=work, daemon=True)
        timer = QtCore.QTimer(self, interval=100)
        self.destroyed.connect(lambda: setattr(run, "cancel", True))  # panel closed

        def poll():
            self.fit_progress.setValue(min(run.done, total))
            if not thread.is_alive():
                timer.stop()
                timer.deleteLater()
                self._fit_all_finished(run)

        timer.timeout.connect(poll)
        thread.start()
        timer.start()

    def busy(self):
        """Whether a Fit all run is in progress (inline viewers keep drawing)."""
        return self.fit_run is not None

    def _lock_for_fit(self, locked):
        """While fitting, keep the model and layout as fitted; positions can change."""
        widgets = [
            self.side_tabs.widget(0),  # the model
            self.method_combo,
            self.fit_button,
            self.undo_button,
            self.clear_fit_button,
            self.integrate_button,
            self.navigate_button,
            self.indep_combo,
            self.crop_combo,
            self.reset_crop_button,
            self.average_box,
            self.seq_combo,
            self.keyframe_row,
            *self.mode_buttons.values(),
        ]
        if locked:
            self.unlocked = {w: w.isEnabled() for w in widgets}
            for w in widgets:
                w.setEnabled(False)
        else:
            for w, enabled in self.unlocked.items():
                w.setEnabled(enabled)
        self.fit_all_button.setText("Cancel" if locked else "Fit all slices")
        self.fit_all_button.setEnabled(True)
        self.fit_progress.setVisible(locked)

    def _fit_all_finished(self, run):
        self.fit_run = None
        self._lock_for_fit(False)
        if isinstance(run.error, _Cancelled):
            self.status.setText("Fit all cancelled.")
            return
        if run.error is not None:
            self.status.setText(f"Fit all failed: {run.error}")
            return
        self._clear_fit_all()
        self.fit_all = run.result
        model_results = self.fit_all["fit_model"].values
        failed = sum(m is None for m in model_results.flat)
        where = []
        if self.data.ndim == 2:
            where.append("fitted centres are on the image")
        if self.map_plot is not None:
            where.append("choose a parameter to map above")
            self.map_combo.blockSignals(True)
            self.map_combo.addItems(self._visible_params())
            self.map_combo.blockSignals(False)
        self.status.setText(
            f"Fitted {model_results.size} curves ({self._mode().lower()}), {failed} "
            f"failed. {'; '.join(where + ['the green curve is this fit']).capitalize()}."
        )
        self._draw_fit_all_overlay()
        self._show_fit_all_slice()

    def _fit_all_here(self):
        """The Fit all result at the current navigated position (or None)."""
        if self.fit_all is None:
            return None
        here = {
            d: self.full_given[d].values[i]
            for d, i in self.nav_index.items()
            if d in self.fit_all.dims
        }
        try:
            return self.fit_all.sel(here)
        except KeyError:  # not fitted there (e.g. outside a polygon)
            return None

    def _draw_fit_all_overlay(self):
        """Fitted peak centres at this position, on the image (2D data)."""
        for item in self.overlay:
            self.image_plot.removeItem(item)
        self.overlay = []
        here = self._fit_all_here()
        if here is None or self.data.ndim != 2:
            return
        for i, comp in enumerate(self.components):
            name = f"{comp['prefix']}center"
            if name in here:
                x, y = here[name].values, here[self.other].values
                ok = np.isfinite(x)
                item = pg.ScatterPlotItem(
                    *self._on_image(x[ok], y[ok]),
                    size=5,
                    pen=None,
                    brush=COLOURS[i % len(COLOURS)],
                )
                self.image_plot.addItem(item, ignoreBounds=True)  # keep the zoom
                self.overlay.append(item)

    def _clear_fit_all(self):
        for item in self.overlay:
            self.image_plot.removeItem(item)
        self.overlay = []
        self.fit_all = None
        self.fit_all_curve.setData([], [])
        self.clear_fit_button.setEnabled(False)
        if self.map_plot is not None and self.map_combo.count() > 1:
            self.map_combo.blockSignals(True)
            while self.map_combo.count() > 1:
                self.map_combo.removeItem(1)
            self.map_combo.blockSignals(False)
            self._update_map()

    def _clear_fit_button_clicked(self):
        self._clear_fit_all()
        self.status.setText("Cleared the Fit all result.")

    def _show_fit_all_slice(self):
        """Show the Fit all result for the current slice, if it was fitted."""
        self.clear_fit_button.setEnabled(self.fit_all is not None)
        model_result = None
        here = self._fit_all_here()
        if here is not None and self.data.ndim == 1:
            model_result = here["fit_model"].item()
        elif here is not None:
            value = self.data[self.other].values[self.slice_index]
            match = np.flatnonzero(here[self.other].values == value)
            if len(match):
                model_result = here["fit_model"].values[match[0]]
        if model_result is None:
            self.fit_all_curve.setData([], [])
        else:
            self.fit_all_curve.setData(model_result.userkws["x"], model_result.best_fit)

    # ##############################
    # Notebook cell re-run
    # ##############################
    def get_state(self):
        params = {
            n: dict(value=p.value, min=p.min, max=p.max, vary=p.vary, expr=p.expr)
            for n, p in (self.params or {}).items()
            if n not in self.derived
        }
        return {
            "call": self.call,
            "dims": list(self.data.dims),
            "indep": self.indep,
            "slice_index": self.slice_index,
            "nav_index": dict(self.nav_index),
            "integrate": list(self.integrate),
            "navigate": list(self.nav_dims),
            "seq_dim": self.seq_combo.currentText(),
            "average": self.average_box.value(),
            "components": [[c["kind"], c["prefix"]] for c in self.components],
            "fermi": self.fermi_check.isChecked(),
            "conv": self.conv_check.isChecked(),
            "params": params,
            "range": [float(v) for v in self.range_region.getRegion()],
            "mode": self._mode(),
            "colour": (
                qt_runtime.colour_state(self.colorbar)
                if self.colorbar is not None
                else None
            ),
            "crop": (
                [[float(v) for v in b] for b in self._crop_bounds()]
                if self.data.ndim == 2
                else None
            ),
            "crop_mode": self._crop_mode(),
            "method": self.method_combo.currentText(),
            "subtract_shirley": self.shirley_check.isChecked(),
            "shirley_ends": self.shirley_ends.value(),
            "plot_sizes": self.plot_splitter.sizes(),
            "keyframes": [
                [list(k) if isinstance(k, tuple) else int(k), dict(v)]
                for k, v in self.keyframes.items()
            ],
            "polygon": (
                [[float(v) for v in vs] for vs in self._roi().values()]
                if self.data.ndim == 2
                else None
            ),
        }

    def set_state(self, state):
        if state.get("call", self.call) != self.call:
            # The call's layout changed: keep it, restoring only the model
            steps = [
                ("model", lambda: self._restore_model(state)),
                ("method", lambda: self.method_combo.setCurrentText(state["method"])),
            ]
            return qt_runtime.apply_state_steps(steps)
        integrate, primary = state.get("integrate"), state.get("navigate")
        if integrate is not None and (
            integrate != self.integrate or primary != self.nav_dims
        ):  # chosen in the panel: lay it out so first
            self._setup(state["indep"], primary or None, integrate)
        if state["dims"] != list(self.data.dims):
            return
        steps = [
            ("independent variable", lambda: self._set_indep(state["indep"])),
            ("position", lambda: self._restore_position(state.get("nav_index"))),
            (
                "sequential along",
                lambda: self.seq_combo.setCurrentText(state["seq_dim"]),
            ),
            ("average", lambda: self.average_box.setValue(state["average"])),
            ("slice", lambda: self._restore_slice(state["slice_index"])),
            ("mode", lambda: self._set_mode(state["mode"])),
            ("colour", lambda: self._restore_colour(state.get("colour"))),
            ("method", lambda: self.method_combo.setCurrentText(state["method"])),
            ("plot sizes", lambda: self.plot_splitter.setSizes(state["plot_sizes"])),
            ("crop", lambda: self._restore_crop(state["crop"])),
            ("polygon", lambda: self._restore_polygon(state)),
            ("range", lambda: self.range_region.setRegion(state["range"])),
            ("model", lambda: self._restore_model(state)),
            ("keyframes", lambda: self._restore_keyframes(state)),
            (  # last: computed over the restored range
                "Shirley subtraction",
                lambda: (
                    self.shirley_ends.setValue(state["shirley_ends"]),
                    self.shirley_check.setChecked(state["subtract_shirley"]),
                ),
            ),
        ]
        qt_runtime.apply_state_steps(steps)

    def _restore_position(self, nav_index):
        if nav_index and set(nav_index) == set(self.nav_dims):
            self._set_position(nav_index)
            self._update_position_display()

    def _restore_colour(self, colour):
        if colour is not None and self.colorbar is not None:
            qt_runtime.set_colour_state(self.colorbar, colour)

    def _restore_crop(self, crop):
        if crop is not None:
            self._set_crop(*crop)

    def _restore_polygon(self, state):
        if state["polygon"] is not None:
            self.crop_combo.setCurrentText(state["crop_mode"])  # before the points
            xs, ys = state["polygon"]
            self._set_polygon([[x, y] for x, y in zip(xs, ys, strict=True)])
            self._polygon_changed()

    def _restore_slice(self, index):
        if self.data.ndim == 2:
            self.slice_index = min(index, self.data.sizes[self.other] - 1)
            self._update_slice()

    def _restore_keyframes(self, state):
        if self.data.ndim == 2 or self._map_keyframes():
            self.keyframes = {
                tuple(k) if isinstance(k, list) else int(k): dict(v)
                for k, v in state["keyframes"]
            }
            self._update_slice()

    def _restore_model(self, state):
        missing = []
        for kind, prefix in state["components"]:
            try:
                _, group, _ = self._spec(kind)
                model = None if kind == SHIRLEY else self._new_model(kind, prefix)
            except Exception:  # e.g. a custom model no longer defined
                missing.append(kind)
                continue
            self.components.append(
                dict(kind=kind, group=group, prefix=prefix, model=model, items=[])
            )
        for check, key in ((self.fermi_check, "fermi"), (self.conv_check, "conv")):
            check.blockSignals(True)
            check.setChecked(state[key])
            check.blockSignals(False)
        self._rebuild_model()
        if missing:
            self.status.setText(f"Could not restore {missing}: define them first.")
        for name, values in state["params"].items():
            if name in self.params:
                _copy_param(self.params[name], _Saved(**values))
        self._refresh()
