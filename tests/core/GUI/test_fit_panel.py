"""Headless tests for the fit set-up panel."""

import os

import numpy as np
import pytest
import xarray as xr

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Without Qt's system libraries (e.g. libEGL in the main CI), these run in the GUI
# tests workflow instead
pytest.importorskip(
    "PyQt6.QtGui", reason="Qt cannot be loaded here", exc_type=ImportError
)

import peaks as pks  # noqa: E402, F401
from peaks.core.GUI.fit_panel import fit_panel  # noqa: E402
from peaks.core.GUI.fit_panel.fit_panel import _FitPanel  # noqa: E402
from peaks.core.GUI.GUI_utils import qt_runtime  # noqa: E402


@pytest.fixture
def make_panel():
    qt_runtime._get_runtime(headless_fallback=True)
    panels = []

    def make(data, independent_var=None, models=None, navigate=None, integrate=None):
        panels.append(
            _FitPanel(data, independent_var, "data", models, navigate, integrate)
        )
        panels[
            -1
        ].fit_in_thread = False  # results at once (see test_fit_all_in_a_thread)
        return panels[-1]

    yield make
    for panel in panels:
        qt_runtime.flush_deletes(qt_runtime.destroy_widget(panel))


def gaussian(x, amplitude, center, sigma):
    return (
        amplitude
        / (sigma * np.sqrt(2 * np.pi))
        * np.exp(-((x - center) ** 2) / (2 * sigma**2))
    )


def edc():
    x = np.linspace(-1, 1, 401)
    rng = np.random.default_rng(0)
    y = gaussian(x, 1, -0.3, 0.05) + gaussian(x, 0.5, 0.25, 0.08) + 0.5 + 0.2 * x
    return xr.DataArray(y + rng.normal(0, 0.05, x.size), coords={"eV": x}, dims="eV")


def set_expr(panel, name, text):
    """Select ``name``'s row, type ``text`` in the Expr editor and press Apply."""
    names = [panel.table.item(r, 0).text() for r in range(panel.table.rowCount())]
    panel.table.setCurrentCell(names.index(name), 0)
    panel.expr_edit.setText(text)
    applies = panel.expr_apply.isEnabled()
    panel.expr_apply.click()
    return applies


def run_code(panel, data):
    namespace = {"data": data}
    exec(panel.code_text.toPlainText(), namespace)
    return namespace["fit_result"]


def test_1d_build_drag_fit_and_code(make_panel):
    data = edc()
    panel = make_panel(data)
    panel._add_component("Linear")
    panel._add_component("Gaussian", x=-0.3, y=10)  # double-click placement
    assert panel.params["p0_center"].value == pytest.approx(-0.3)
    assert panel._peak_height(panel.components[1])[1] == pytest.approx(
        10 - panel._eval(np.array([-0.3]), exclude="p0_")[0]
    )

    # Drag the peak and width handles
    centre_handle, width_handle = panel.components[1]["items"][1:]
    centre_handle.setPos(-0.28, 6)
    assert panel.params["p0_center"].value == pytest.approx(-0.28)
    assert panel._peak_height(panel.components[1])[1] == pytest.approx(6)
    width_handle.setPos(-0.28 + 0.1, 3)
    assert panel._hwhm(panel.components[1]) == pytest.approx(0.1)

    centre_handle.setPos(-0.3, 8)  # roughly on the first peak
    width_handle.setPos(-0.3 + 0.06, 4)
    panel._add_component("Gaussian")  # placed at the largest residual
    assert panel.params["p1_center"].value == pytest.approx(0.25, abs=0.1)

    panel._test_fit()
    assert panel.result.success
    centres = sorted(panel.params[f"p{i}_center"].value for i in range(2))
    assert centres == pytest.approx([-0.3, 0.25], abs=0.01)
    panel._undo()
    assert panel.params["p0_center"].value == -0.3
    panel._test_fit()

    # Fit range and generated code
    panel.range_region.setRegion((-0.8, 0.8))
    code = panel.code_text.toPlainText()
    assert '.sel({"eV": slice(-0.802, 0.802)})' in code  # half-way to the next point
    assert data.sel(eV=slice(-0.802, 0.802)).size == panel._range_mask().sum()
    result = run_code(panel, data)
    assert float(result["p0_center"]) == pytest.approx(
        panel.params["p0_center"].value, abs=1e-3
    )

    # Edit the table: fix a parameter and constrain another
    names = [panel.table.item(r, 0).text() for r in range(panel.table.rowCount())]
    assert "p0_fwhm" not in names  # derived parameters are hidden
    assert set_expr(panel, "p1_sigma", "p0_sigma")
    assert panel.params["p1_sigma"].expr == "p0_sigma"
    assert "p0_sigma" in panel.table.item(names.index("p1_sigma"), 5).toolTip()
    assert set_expr(panel, "p1_sigma", "") is False  # Apply needs an expression
    assert panel.params["p1_sigma"].expr == "p0_sigma"


def test_expr_editor_validation(make_panel):
    # Invalid expressions used to leave the parameter's value as None
    panel = make_panel(edc())
    panel._add_component("Gaussian", x=-0.3, y=8)
    panel._add_component("Gaussian", x=0.25, y=3)
    before = panel.params["p1_sigma"].value
    for text in ["p0_sigm", "p0_sigma*", "2 *", "p1_sigma", "p0_sigma / 0"]:
        assert not set_expr(panel, "p1_sigma", text), text
        assert panel.expr_check.text().startswith("✗"), text
        assert not panel.params["p1_sigma"].expr
        assert panel.params["p1_sigma"].value == before
    assert "circular" not in panel.status.text() and panel.status.text() == ""
    assert set_expr(panel, "p1_sigma", "2 * p0_sigma")
    assert panel.expr_check.text().startswith("✓")
    assert panel.params["p1_sigma"].value == pytest.approx(
        2 * panel.params["p0_sigma"].value
    )
    assert panel.status.text() == ""  # no stale error

    # Insert a name at the cursor; Clear keeps the value and lets it vary
    panel.expr_edit.setText("3 * ")
    panel._insert_expr_name(panel.expr_insert.findText("p0_amplitude"))
    assert panel.expr_edit.text() == "3 * p0_amplitude"
    value = panel.params["p1_sigma"].value
    panel._clear_expr()
    assert not panel.params["p1_sigma"].expr and panel.params["p1_sigma"].vary
    assert panel.params["p1_sigma"].value == value


def test_fermi_and_convolution_and_state(make_panel):
    data = edc()
    panel = make_panel(data)
    panel._add_component("Constant")
    panel.fermi_check.setChecked(True)
    panel.conv_check.setChecked(True)
    assert panel.params["fermi_EF"].value == 0
    panel.fermi_line.setValue(0.1)
    assert panel.params["fermi_EF"].value == pytest.approx(0.1)
    panel.components[0]["items"][1].setValue(2.0)
    assert panel.params["bg0_c"].value == pytest.approx(2.0)
    code = panel.code_text.toPlainText()
    assert "FermiFunctionModel" in code and "GaussianConvolvedFitModel(model)" in code
    run_code(panel, data)

    state = panel.get_state()
    other = make_panel(data)
    other.set_state(state)
    assert other.code_text.toPlainText() == code


@pytest.mark.parametrize("index", [0, 10, 39])
def test_2d_sequential_code_from_chosen_slice(make_panel, index):
    theta = np.linspace(-10, 10, 201)
    eV = np.linspace(0, -0.4, 40)  # descending, as can happen after loading
    centres = 2 + 10 * eV
    y = gaussian(theta[None, :], 1, centres[:, None], 0.5) + 0.1
    data = xr.DataArray(
        y, coords={"eV": eV, "theta_par": theta}, dims=("eV", "theta_par")
    )
    panel = make_panel(data)
    assert panel.indep == "theta_par"
    panel._restore_slice(index)
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()
    result = run_code(panel, data)
    np.testing.assert_allclose(result.eV, eV)
    np.testing.assert_allclose(result["p0_center"], centres, atol=1e-3)

    panel._set_indep("eV")  # switching the fit direction rebuilds the plots
    assert panel.other == "theta_par"
    assert 'independent_var="eV"' in panel.code_text.toPlainText()


def test_accessor_rejects_invalid_dims():
    data = xr.DataArray(np.zeros((2, 3, 4)), dims=("a", "b", "c"))
    with pytest.raises(ValueError, match="`integrate` 'z'"):
        data.fit_panel(integrate="z")
    with pytest.raises(ValueError, match="Nothing left"):
        data.fit_panel(integrate=["a", "b", "c"])
    with pytest.raises(ValueError, match="cannot be integrated"):
        data.fit_panel(independent_var="c", integrate="c")
    with pytest.raises(ValueError, match="`navigate` 'z'"):
        data.fit_panel(navigate=("a", "z"))


def test_constraints(make_panel):
    data = edc()
    panel = make_panel(data)
    panel._add_component("Linear")
    panel._add_component("Gaussian", x=-0.3, y=8)
    panel._add_component("Gaussian", x=0.25, y=3)

    def cell(name, col):
        names = [panel.table.item(r, 0).text() for r in range(panel.table.rowCount())]
        return panel.table.item(names.index(name), col)

    def edit(name, col, text):
        cell(name, col).setText(text)
        qt_runtime.run_qt_events()

    set_expr(panel, "p1_sigma", "p0_sigma")
    set_expr(panel, "p1_center", "p0_center + 0.55")
    edit("p1_sigma", 1, "0.2")  # a constrained value cannot be typed over
    assert panel.params["p1_sigma"].expr == "p0_sigma"

    # The test fit and the generated code keep the constraints
    panel._test_fit()
    p = panel.params
    assert p["p1_sigma"].expr == "p0_sigma"
    assert p["p1_sigma"].value == p["p0_sigma"].value
    assert p["p1_center"].value - p["p0_center"].value == pytest.approx(0.55)
    assert (
        'params["p1_sigma"].set(expr="p0_sigma", min=0)' in panel.code_text.toPlainText()
    )
    result = run_code(panel, data)
    assert float(result.p1_sigma) == float(result.p0_sigma)
    assert float(result.p1_center - result.p0_center) == pytest.approx(0.55)

    set_expr(panel, "p1_center", "")
    panel._clear_expr()  # a cleared constraint varies again
    assert not p["p1_center"].expr and p["p1_center"].vary

    assert not set_expr(panel, "p1_center", "p1_center")
    assert not p["p1_center"].expr
    assert "circular" in panel.expr_check.text()

    set_expr(panel, "p1_sigma", "p0_sigma")
    # Removing p0 frees the parameter constrained to it, at its last value
    sigma = p["p1_sigma"].value
    panel.comp_list.setCurrentRow(1)
    panel._remove_component()
    assert not panel.params["p1_sigma"].expr and panel.params["p1_sigma"].vary
    assert panel.params["p1_sigma"].value == sigma
    assert "p0_" not in panel.code_text.toPlainText()
    run_code(panel, data)


def dispersion(n_eV=40):
    theta = np.linspace(-10, 10, 201)
    eV = np.linspace(0, -0.4, n_eV)
    centres = 2 + 10 * eV
    y = gaussian(theta[None, :], 1, centres[:, None], 0.5) + 0.1
    da = xr.DataArray(y, coords={"eV": eV, "theta_par": theta}, dims=("eV", "theta_par"))
    return da, centres


def test_2d_crop_modes_and_fit_all(make_panel):
    data, centres = dispersion()
    panel = make_panel(data)
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()

    # Crop: the box drives the fit range and keeps the slice inside it
    panel.crop.setPos((-8, -0.3), finish=False)
    panel.crop.setSize((14, 0.25))
    assert panel.range_region.getRegion() == pytest.approx((-8, 6))
    assert -0.3 <= data.eV.values[panel.slice_index] <= -0.05
    code = panel.code_text.toPlainText()
    selected = data.sel(theta_par=slice(-8, 6), eV=slice(-0.05, -0.3))
    sel_text = code.split("data.sel(")[1].split(").fit")[0]
    assert eval(f"data.sel({sel_text})").shape == selected.shape

    # Dragging the range on the curve plot moves the box
    panel.range_region.setRegion((-5, 5))
    assert panel._crop_bounds()[0] == pytest.approx((-5, 5))

    # Sequential from the slice (start omitted at the crop's first slice)
    first = int(np.flatnonzero(data.eV.values <= -0.05)[0])
    panel._restore_slice(first)
    assert "sequential_start" not in panel.code_text.toPlainText()
    panel._restore_slice(first + 10)
    assert "sequential_start" in panel.code_text.toPlainText()
    assert panel.slice_line.label.format == "start"

    panel._fit_all()
    fitted = panel.fit_all
    np.testing.assert_allclose(fitted.eV, data.eV.sel(eV=slice(-0.05, -0.3)))
    np.testing.assert_allclose(
        fitted["p0_center"], centres[(data.eV <= -0.05) & (data.eV >= -0.3)], atol=1e-3
    )
    assert len(panel.overlay) == 1 and "0 failed" in panel.status.text()
    assert len(panel.fit_all_curve.getData()[0]) > 0  # this slice's fit is shown
    assert panel.clear_fit_button.isEnabled()
    panel.clear_fit_button.click()
    assert panel.fit_all is None and panel.overlay == []
    assert (
        panel.fit_all_curve.getData()[0] is None
        or len(panel.fit_all_curve.getData()[0]) == 0
    )
    assert not panel.clear_fit_button.isEnabled()
    panel._fit_all()

    # Independent mode
    panel._set_mode("Independent")
    assert "sequential=False" in panel.code_text.toPlainText()
    assert panel.slice_line.label.format == "preview"
    panel._fit_all()
    assert "independent" in panel.status.text()

    # A change to the model clears the stale result
    panel._add_component("Gaussian")
    assert panel.fit_all is None and panel.overlay == []

    # State round trip keeps the mode and crop
    other = make_panel(data)
    other.set_state(panel.get_state())
    assert other.code_text.toPlainText() == panel.code_text.toPlainText()


def test_polygon_crop(make_panel):
    # Two bands; a polygon around the one at +theta follows it as it disperses. The
    # band avoids 0: lmfit's default leastsq freezes a parameter that lands on ~0
    theta = np.linspace(-10, 10, 201)
    eV = np.linspace(0, -0.4, 41)
    centres = 5 + 10 * eV
    y = gaussian(theta[None], 1, centres[:, None], 0.5)
    y = y + gaussian(theta[None], 1, -6 - 0 * eV[:, None], 0.5) + 0.1
    data = xr.DataArray(
        y, coords={"eV": eV, "theta_par": theta}, dims=("eV", "theta_par")
    )
    panel = make_panel(data)
    panel.crop_combo.setCurrentText("Polygon")
    assert panel.polygon.isVisible() and not panel.crop.isVisible()
    assert not panel.range_region.isVisible()
    # 1.5 deg either side of the band, from eV -0.05 to -0.35 (clockwise on purpose)
    panel.polygon.setPoints([[3, -0.05], [6, -0.05], [3, -0.35], [0, -0.35]])
    panel._polygon_changed()

    # Each slice's fit range is its row of the polygon
    panel._restore_slice(10)  # eV = -0.1: band at 4, polygon from 2.5 to 5.5
    xs, _ = panel._range_xy()
    assert xs.min() == pytest.approx(2.5) and xs.max() == pytest.approx(5.5)

    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()
    assert panel.params["p0_center"].value == pytest.approx(centres[10], abs=1e-3)

    code = panel.code_text.toPlainText()
    assert 'model.nan_policy = "omit"' in code and "mask_data(roi" in code
    assert "sequential_start" in code
    result = run_code(panel, data)
    inside = (data.eV <= -0.05 + 1e-9) & (data.eV >= -0.35 - 1e-9)
    np.testing.assert_allclose(result.eV, data.eV[inside])  # rows outside dropped
    np.testing.assert_allclose(result["p0_center"], centres[inside], atol=1e-3)

    panel._fit_all()
    assert "0 failed" in panel.status.text()
    assert len(panel.fit_all_curve.getData()[0]) == len(xs)

    # Back to the box, and a state round trip in polygon mode
    state = panel.get_state()
    panel.crop_combo.setCurrentText("Box")
    assert (
        panel.range_region.isVisible()
        and "mask_data" not in panel.code_text.toPlainText()
    )
    other = make_panel(data)
    other.set_state(state)
    assert other._crop_mode() == "Polygon"
    assert other.code_text.toPlainText() == code


def test_keyframes(make_panel):
    # A strongly dispersing band (kept away from 0, see test_polygon_crop)
    theta = np.linspace(-10, 10, 401)
    eV = np.linspace(0, -0.4, 41)
    centres = 8 - 30 * eV**2 - 5 * eV  # curved: 8 at eV=0, 5.2 at -0.4
    y = gaussian(theta[None], 1, centres[:, None], 0.2) + 0.1
    data = xr.DataArray(
        y, coords={"eV": eV, "theta_par": theta}, dims=("eV", "theta_par")
    )
    panel = make_panel(data)
    panel._restore_slice(0)  # from the first slice (the red line starts mid-crop)
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()
    panel._set_mode("Keyframes")
    assert panel.keyframes == {}
    assert panel.slice_line.label.format == "no keyframes"
    assert "No keyframes set" in panel.code_text.toPlainText()
    panel._set_keyframe()
    assert list(panel.keyframes) == [0]
    assert panel.slice_line.label.format == "keyframe"

    # Moving to another slice shows the interpolated (here: held) values
    panel._restore_slice(40)
    assert panel.slice_line.label.format == "interpolated"
    assert panel.params["p0_center"].value == pytest.approx(centres[0], abs=1e-3)

    # Edits between keyframes are only tried out until Set keyframe
    handle = panel.components[1]["items"][1]
    handle.setPos(centres[40], handle.pos().y())
    assert list(panel.keyframes) == [0]
    assert panel.slice_line.label.format == "interpolated (edited)"
    panel._restore_slice(39)
    panel._restore_slice(40)  # moving away discards the trial values
    assert panel.params["p0_center"].value == pytest.approx(centres[0], abs=1e-3)
    handle.setPos(centres[40], handle.pos().y())
    panel._set_keyframe()
    assert sorted(panel.keyframes) == [0, 40]
    assert panel.kf_table.columnCount() == 2 + 2  # name, Vary, keyframes
    assert len(panel.keyframe_items) == 3  # two lines and the dotted track

    # Editing a keyframe shows it as edited until it is set again
    handle.setPos(centres[40] + 0.05, handle.pos().y())
    assert panel.slice_line.label.format == "keyframe (edited)"
    assert panel.keyframes[40]["p0_center"] == pytest.approx(centres[40])
    handle.setPos(centres[40], handle.pos().y())

    # A slice in between starts half way; put the peak on the band and test fit
    panel._restore_slice(20)
    assert panel.params["p0_center"].value == pytest.approx(
        (centres[0] + centres[40]) / 2, abs=1e-3
    )
    handle.setPos(centres[20], handle.pos().y())
    panel._test_fit()
    assert sorted(panel.keyframes) == [0, 40]  # not stored by the test fit
    panel._set_keyframe()
    assert sorted(panel.keyframes) == [0, 20, 40]
    assert panel.keyframes[20]["p0_center"] == pytest.approx(centres[20], abs=1e-3)

    # Beyond the keyframes the dotted track continues their line
    panel._release_keyframe()  # at slice 20 (re-set below)
    panel._restore_slice(40)
    panel._release_keyframe()
    panel._restore_slice(20)
    handle.setPos(centres[20], handle.pos().y())
    panel._set_keyframe()
    track = panel._keyframe_tracks()["p0_center"]
    slope = (centres[20] - centres[0]) / (eV[20] - eV[0])
    assert track[40] == pytest.approx(centres[20] + slope * (eV[40] - eV[20]))
    panel._restore_slice(40)  # and the parameters there start from it
    assert panel.params["p0_center"].value == pytest.approx(track[40])
    handle.setPos(centres[40], handle.pos().y())
    panel._set_keyframe()
    panel._restore_slice(20)

    code = panel.code_text.toPlainText()
    assert "keyframe_params(params, keyframes" in code
    result = run_code(panel, data)
    np.testing.assert_allclose(result["p0_center"], centres, atol=1e-3)
    panel._fit_all()
    assert "0 failed" in panel.status.text()

    # Release the keyframe here: the values become interpolated again
    panel._release_keyframe()
    assert sorted(panel.keyframes) == [0, 40]
    assert panel.slice_line.label.format == "interpolated"

    # The state round trip keeps the keyframes
    other = make_panel(data)
    other.set_state(panel.get_state())
    assert sorted(other.keyframes) == [0, 40]
    assert other.code_text.toPlainText() == panel.code_text.toPlainText()

    panel._clear_keyframes()
    assert panel.keyframes == {}


def test_fitting_method(make_panel):
    data = edc()
    panel = make_panel(data)
    panel._add_component("Gaussian", x=-0.3, y=8)
    assert "method=" not in panel.code_text.toPlainText()  # leastsq is the default
    panel.method_combo.setCurrentText("least_squares")
    assert 'fit(model, params, method="least_squares")' in panel.code_text.toPlainText()
    panel._test_fit()
    assert panel.result.method == "least_squares"
    assert run_code(panel, data)["fit_model"].item().method == "least_squares"


def test_expr_tab_completion(make_panel):
    from PyQt6 import QtCore
    from PyQt6.QtTest import QTest

    panel = make_panel(edc())
    panel._add_component("Gaussian", x=-0.3, y=8)
    panel._add_component("Gaussian", x=0.25, y=3)
    names = [panel.table.item(r, 0).text() for r in range(panel.table.rowCount())]
    panel.table.setCurrentCell(names.index("p1_sigma"), 0)
    edit = panel.expr_edit

    def tab():
        QTest.keyClick(edit, QtCore.Qt.Key.Key_Tab)

    QTest.keyClicks(edit, "2 * p0_s")
    tab()  # unique: p0_sigma
    assert edit.text() == "2 * p0_sigma"
    assert panel.expr_check.text().startswith("✓")

    edit.setText("p0_")
    tab()  # several match: nothing to add, the names are listed
    assert edit.text() == "p0_"
    assert "p0_amplitude, p0_center, p0_sigma" in panel.expr_check.text()
    tab()  # further Tabs fill in each match in turn, shown in bold
    assert edit.text() == "p0_amplitude"
    assert "<b>p0_amplitude</b>" in panel.expr_check.text()
    assert "✓" in panel.expr_check.text()  # and the check of the expression
    matches = [n for n in panel.params if n.startswith("p0_")]  # incl. p0_fwhm
    for name in matches[1:] + matches[:1]:  # round to the first again
        tab()
        assert edit.text() == name
    QTest.keyClick(edit, QtCore.Qt.Key.Key_Backtab)  # Shift+Tab goes back
    assert edit.text() == matches[-1]
    QTest.keyClick(edit, QtCore.Qt.Key.Key_Backtab)
    QTest.keyClick(edit, QtCore.Qt.Key.Key_Backtab)
    assert edit.text() == "p0_sigma"
    QTest.keyClicks(edit, " * 2")  # typing keeps the choice
    assert edit.text() == "p0_sigma * 2"
    QTest.keyClick(edit, QtCore.Qt.Key.Key_Return)
    assert panel.params["p1_sigma"].expr == "p0_sigma * 2"

    # A new name starts a new completion
    edit.setText("p0_sigma * 2 + p1_a")
    tab()
    assert edit.text() == "p0_sigma * 2 + p1_amplitude"

    # Completes the name at the cursor, not at the end of the text
    edit.setText("p0_a + 1")
    edit.setCursorPosition(4)
    tab()
    assert edit.text() == "p0_amplitude + 1"


def test_2d_layout_colour_bar_and_modes(make_panel):
    import pyqtgraph as pg

    data, _ = dispersion()
    panel = make_panel(data)
    assert panel.colorbar is not None and panel.mode_buttons["Sequential"].isChecked()
    assert panel.keyframe_row.isHidden()
    panel.mode_buttons["Keyframes"].click()
    assert panel._mode() == "Keyframes" and not panel.keyframe_row.isHidden()
    assert "Set keyframe" in panel.mode_hint.text()
    assert panel.side_tabs.tabText(panel.fit_tab) == "Fit all: Keyframes"

    # Colour map and range: kept when the plots are rebuilt and when the cell re-runs
    panel.colorbar.setColorMap(pg.colormap.get("viridis"))
    panel.colorbar.setLevels(values=(0.2, 0.8))
    panel._set_indep("eV")
    assert panel.colorbar.levels() == pytest.approx((0.2, 0.8))
    other = make_panel(data)
    other.set_state(panel.get_state())
    assert other.colorbar.levels() == pytest.approx((0.2, 0.8))
    assert other._mode() == "Keyframes"


def test_1d_hides_the_image_pane(make_panel):
    panel = make_panel(edc())
    assert panel.colorbar is None
    assert panel.plot_splitter.widget(0).isHidden()
    assert not panel.side_tabs.isTabVisible(panel.fit_tab)


def test_slice_line_spans_the_polygon(make_panel):
    data, _ = dispersion()
    panel = make_panel(data)
    panel.crop.setPos((-5, -0.3), finish=False)
    panel.crop.setSize((10, 0.2))  # box: eV -0.3 to -0.1
    assert panel.slice_line.maxRange == pytest.approx((-0.3, -0.1))
    panel.crop_combo.setCurrentText("Polygon")
    # Move one corner lower than the others: the line reaches it
    panel.polygon.setPoints([[-5, -0.1], [5, -0.1], [5, -0.3], [-5, -0.38]])
    panel._polygon_changed()
    assert panel.slice_line.maxRange == pytest.approx((-0.38, -0.1))
    panel.slice_line.setValue(-0.37)
    assert data.eV.values[panel.slice_index] == pytest.approx(-0.37, abs=0.006)
    # Raising the polygon moves the slice back inside it
    panel.polygon.setPoints([[-5, -0.05], [5, -0.05], [5, -0.2], [-5, -0.2]])
    panel._polygon_changed()
    assert -0.2 - 1e-9 <= data.eV.values[panel.slice_index] <= -0.05 + 1e-9


@pytest.mark.parametrize("kind", [k for k in fit_panel.COMPONENTS if k != "Shirley"])
def test_every_catalogue_component(make_panel, kind):
    data = edc()
    panel = make_panel(data)
    panel._add_component(kind)
    assert "Could not evaluate" not in panel.status.text()
    code = panel.code_text.toPlainText()
    model_code = code.split("\nfit_result")[0]  # all but the fit, which may not suit
    namespace = {}
    exec(model_code, namespace)
    assert set(namespace["params"]) == set(panel.params)


def xps(x):
    from lmfit.lineshapes import gaussian

    peaks = gaussian(x, 1, 2.0, 0.1) + gaussian(x, 0.5, 3.0, 0.1)
    return peaks + 0.3 * np.cumsum(peaks[::-1])[::-1] * (x[1] - x[0]) + 0.05


def test_shirley_background(make_panel):
    x = np.linspace(0, 5, 501)
    data = xr.DataArray(xps(x), coords={"eV": x}, dims="eV")
    panel = make_panel(data)
    panel._add_component("Shirley")  # needs a peak first
    assert panel.components == [] and "Add a peak first" in panel.status.text()
    from PyQt6 import QtWidgets

    toast = panel.findChild(QtWidgets.QLabel, "peaks_toast")  # shown over the panel
    assert toast is not None and "Add a peak first" in toast.text()
    panel._add_component("Constant")
    panel._add_component("Gaussian", x=2.0, y=1.0)
    panel._add_component("Gaussian", x=3.0, y=0.5)
    panel._add_component("Shirley")
    assert panel.params["shirley0_k"].value > 0  # started from the data's step
    panel._add_component("Shirley")
    assert "already has a Shirley" in panel.status.text()
    assert len(panel.components) == 4
    shirley = panel.components[-1]
    assert not panel._has_peak_params(shirley) and len(shirley["items"]) == 1
    panel._test_fit()
    assert panel.params["shirley0_k"].value == pytest.approx(0.3, rel=1e-3)
    code = panel.code_text.toPlainText()
    assert "ActiveShirleyModel(GaussianModel(" in code
    result = run_code(panel, data)
    assert float(result["shirley0_k"]) == pytest.approx(0.3, rel=1e-3)
    # The copied code's components (as plot_fit shows them) are the panel's
    components = result["fit_model"].item().eval_components(params=panel.params)
    for comp in panel.components:
        np.testing.assert_allclose(
            components[comp["prefix"]] * np.ones_like(x),
            panel._comp_eval(comp, x),
            atol=1e-12,
        )

    # Removing the peaks leaves no Shirley background
    for _ in range(2):
        panel.comp_list.setCurrentRow(1)
        panel._remove_component()
    assert [c["kind"] for c in panel.components] == ["Constant"]
    assert "Removed the Shirley background" in panel.status.text()


def my_peak(x, amplitude=1.0, center=0.0, sigma=0.1):
    return amplitude * np.exp(-((x - center) ** 2) / (2 * sigma**2))


def my_line(x, a, b):
    return a * x + b


def test_custom_models(make_panel, monkeypatch):
    import lmfit

    class MyModel(lmfit.Model):
        def __init__(self, **kwargs):
            super().__init__(my_line, **kwargs)

    for obj in (my_peak, my_line, MyModel):
        monkeypatch.setattr(obj, "__module__", "__main__")
    instance = lmfit.Model(my_peak)
    notebook = {
        "my_peak": my_peak,
        "my_line": my_line,
        "MyModel": MyModel,
        "instance": instance,
        "GaussianModel": lmfit.models.GaussianModel,  # imported: not listed
        "np": np,
    }
    monkeypatch.setattr(fit_panel, "_notebook_namespace", lambda: notebook)
    data = edc()
    panel = make_panel(data, models={"explicit": my_line})
    assert set(panel.custom) == {"my_peak", "my_line", "MyModel", "instance", "explicit"}

    panel._add_component("my_peak", x=-0.3, y=8)
    assert panel.components[0]["prefix"] == "c0_"
    assert len(panel.components[0]["items"]) == 3  # peak-shaped: drag handles
    panel._add_component("my_line")  # no defaults: started at 1
    assert "Set starting values" in panel.status.text()
    panel._add_component("MyModel")
    panel._add_component("instance")
    panel._add_component("explicit")
    code = panel.code_text.toPlainText()
    assert "from lmfit import Model" in code
    assert "# Custom models from your session:" in code
    assert 'Model(my_peak, prefix="c0_")' in code
    assert 'MyModel(prefix="c2_")' in code
    assert 'Model(instance.func, prefix="c3_")' in code
    namespace = {**notebook, "explicit": my_line, "data": data}
    exec(code.split("\nfit_result")[0], namespace)
    assert set(namespace["params"]) == set(panel.params)

    # A re-run restores them while they are defined
    other = make_panel(data, models={"explicit": my_line})
    other.set_state(panel.get_state())
    assert other.code_text.toPlainText() == code


def test_add_menu(make_panel):
    from PyQt6 import QtWidgets

    panel = make_panel(edc())
    # Its own button, opened anywhere on it (not a small arrow beside Add)
    assert panel.models_button.menu() is panel.add_menu
    assert (
        panel.models_button.popupMode()
        == QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
    )
    menus = {a.text(): a.menu() for a in panel.add_menu.actions() if a.menu()}
    assert list(menus) == [*fit_panel.CATALOGUE, "Custom"]
    steps = {a.text(): a.menu() for a in menus["Steps and edges"].actions()}
    erf = next(a for a in steps["Step"].actions() if a.text() == "Step (erf)")
    erf.trigger()  # chooses and adds it
    assert panel.kind == "Step (erf)" and panel.add_button.text() == "Add Step (erf)"
    assert panel.components[0]["kind"] == "Step (erf)"
    assert len(panel.components[0]["items"]) == 3  # amplitude, center, sigma
    panel.add_button.click()  # adds the current one again
    assert len(panel.components) == 2


def inline_drags(widget):
    """Open ``widget`` in an inline viewer; return a drag function in data coords.

    Mouse events go through the viewer as the browser sends them (pyqtgraph decides
    what is dragged from these, which plain Qt test events do not reproduce).
    """
    pytest.importorskip("jupyter_rfb")
    import time

    from PyQt6 import QtCore

    from peaks.core.GUI.GUI_utils import notebook_rfb

    view = notebook_rfb.QWidgetRFB(widget)

    def ev(kind, x=0, y=0, button=0, buttons=(), **extra):
        return dict(
            event_type=kind,
            x=x,
            y=y,
            button=button,
            buttons=buttons,
            modifiers=(),
            **extra,
        )

    view.handle_event(
        ev("resize", width=widget.width(), height=widget.height(), pixel_ratio=1.0)
    )

    def css(gv, plot, x, y):
        scene = plot.vb.mapViewToScene(QtCore.QPointF(x, y))
        point = gv.mapTo(view.widget, gv.mapFromScene(scene))
        return point.x() / view._scale[0], point.y() / view._scale[1]

    def drag(gv, plot, start, end, steps=8):
        (x0, y0), (x1, y1) = css(gv, plot, *start), css(gv, plot, *end)
        # Hover there first, as a real pointer does (pyqtgraph rate-limits hovers)
        view.handle_event(ev("pointer_move", x0 - 30, y0 - 30))
        time.sleep(0.03)
        view.handle_event(ev("pointer_move", x0, y0))
        time.sleep(0.03)
        view.handle_event(ev("pointer_down", x0, y0, 1, (1,)))
        for k in range(1, steps + 1):
            time.sleep(0.02)
            f = k / steps
            view.handle_event(
                ev("pointer_move", x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, 0, (1,))
            )
        view.handle_event(ev("pointer_up", x1, y1, 1, ()))

    return view, drag


def test_fit_range_moves_only_by_its_edges(make_panel):
    panel = make_panel(edc())
    view, drag = inline_drags(panel)
    gv, plot = panel.curve_view, panel.dc_plot

    def reset():
        panel.range_region.setRegion((-0.6, 0.6))
        plot.vb.setRange(xRange=(-1, 1), yRange=(0, 10), padding=0)
        qt_runtime.run_qt_events()

    reset()
    drag(gv, plot, (0.0, 5), (0.3, 5))  # inside: pans the plot instead
    assert panel.range_region.getRegion() == pytest.approx((-0.6, 0.6))
    reset()
    drag(gv, plot, (-0.6, 5), (-0.4, 5))  # the left edge
    assert panel.range_region.getRegion() == pytest.approx((-0.4, 0.6), abs=0.01)
    view.close()


def test_crop_moves_only_by_its_corners_and_edges(make_panel):
    data, _ = dispersion()
    panel = make_panel(data)
    view, drag = inline_drags(panel)
    gv, plot = panel.image_view, panel.image_plot
    panel.crop.setPos((-5, -0.3), finish=False)
    panel.crop.setSize((10, 0.2))
    panel._restore_slice(int(np.argmin(np.abs(data.eV.values + 0.2))))
    plot.vb.setRange(xRange=(-10, 10), yRange=(-0.4, 0), padding=0)
    qt_runtime.run_qt_events()

    drag(gv, plot, (2, -0.26), (4, -0.22))  # inside the box
    assert np.ravel(panel._crop_bounds()) == pytest.approx([-5, 5, -0.3, -0.1])
    drag(gv, plot, (0, -0.1), (0, -0.05))  # the top edge's handle
    (x0, x1), (y0, y1) = panel._crop_bounds()
    assert (x0, x1, y0) == pytest.approx((-5, 5, -0.3))
    assert y1 == pytest.approx(-0.05, abs=0.01)

    panel.crop_combo.setCurrentText("Polygon")
    panel._set_polygon([[-5, -0.3], [5, -0.3], [5, -0.1], [-5, -0.1]])
    panel._polygon_changed()
    qt_runtime.run_qt_events()
    before = panel._roi()
    drag(gv, plot, (2, -0.26), (4, -0.22))  # inside the polygon
    assert panel._roi() == before
    plot.vb.setRange(xRange=(-10, 10), yRange=(-0.4, 0), padding=0)  # it panned
    qt_runtime.run_qt_events()
    drag(gv, plot, (-5, -0.2), (-6, -0.2))  # the left edge
    xs = [float(v) for v in panel._roi()["theta_par"]]
    assert sorted(xs)[:2] == pytest.approx([-6, -6], abs=0.1)
    # Edges move across only: a slanted side in x, the top in y
    panel._set_polygon([[-5, -0.3], [5, -0.3], [6, -0.1], [-4, -0.1]])
    panel._polygon_changed()
    qt_runtime.run_qt_events()
    drag(gv, plot, (-4.5, -0.2), (-6.5, -0.15))  # the slanted left side
    roi = panel._roi()
    corners = list(zip(map(float, roi["theta_par"]), map(float, roi["eV"]), strict=True))
    assert corners[0] == pytest.approx((-7, -0.3), abs=0.15)
    assert corners[3] == pytest.approx((-6, -0.1), abs=0.15)
    drag(gv, plot, (0, -0.1), (1, -0.05))  # the top
    roi = panel._roi()
    corners = list(zip(map(float, roi["theta_par"]), map(float, roi["eV"]), strict=True))
    assert corners[2] == pytest.approx((6, -0.05), abs=0.01)
    assert corners[3] == pytest.approx((-6, -0.05), abs=0.15)

    drag(gv, plot, (6, -0.05), (7, -0.02))  # a corner moves freely
    roi = panel._roi()
    corners = list(zip(map(float, roi["theta_par"]), map(float, roi["eV"]), strict=True))
    assert any(
        x == pytest.approx(7, abs=0.15) and y == pytest.approx(-0.02, abs=0.01)
        for x, y in corners
    )
    view.close()


def test_default_colour_map_as_the_display_panels(make_panel):
    import pyqtgraph as pg

    data, _ = dispersion()
    panel = make_panel(data)
    greys = pg.colormap.get("Greys", source="matplotlib")
    np.testing.assert_allclose(
        panel.colorbar.colorMap().getStops(mode=pg.ColorMap.BYTE)[1],
        greys.getStops(mode=pg.ColorMap.BYTE)[1],
    )


def test_keyframe_grid(make_panel):
    from PyQt6 import QtCore

    theta = np.linspace(-10, 10, 401)
    eV = np.linspace(0, -0.4, 41)
    centres = 6 - 5 * eV  # 6 to 8 deg: well inside the data
    y = gaussian(theta[None], 1, centres[:, None], 0.2) + 0.1
    data = xr.DataArray(
        y, coords={"eV": eV, "theta_par": theta}, dims=("eV", "theta_par")
    )
    panel = make_panel(data)
    panel._restore_slice(0)  # from the first slice (the red line starts mid-crop)
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()
    panel._set_mode("Keyframes")
    panel._set_keyframe()
    panel._restore_slice(40)
    handle = panel.components[1]["items"][1]
    handle.setPos(centres[40], handle.pos().y())
    panel._set_keyframe()
    table = panel.kf_table

    def row(name):
        names = [table.item(r, 0).text() for r in range(table.rowCount())]
        return names.index(name)

    def col(i):  # the keyframe at slice i (columns run in increasing energy)
        return 2 + panel.kf_columns.index(i)

    assert table.item(row("p0_center"), 1).checkState() == QtCore.Qt.CheckState.Checked
    assert table.item(row("p0_center"), col(0)).text() == fit_panel._fmt(centres[0])
    assert table.item(row("p0_center"), col(40)).text() == fit_panel._fmt(centres[40])

    # Edit a stored value in the grid: every parameter is interpolated
    table.item(row("p0_center"), col(0)).setText("6.1")
    qt_runtime.run_qt_events()
    assert panel.keyframes[0]["p0_center"] == 6.1
    assert panel._keyframe_tracks()["p0_center"][0] == pytest.approx(6.1)
    for i in (0, 40):
        table.item(row("p0_sigma"), col(i)).setText("0.25")
        qt_runtime.run_qt_events()

    # Vary from the grid: fixed at every slice, at its (here equal) keyframe values
    table.item(row("p0_sigma"), 1).setCheckState(QtCore.Qt.CheckState.Unchecked)
    qt_runtime.run_qt_events()
    assert not panel.params["p0_sigma"].vary
    assert 'params["p0_sigma"].set(value=0.25, min=0, vary=False)' in (
        panel.code_text.toPlainText()
    )
    table.item(row("p0_center"), col(0)).setText(fit_panel._fmt(centres[0]))
    qt_runtime.run_qt_events()

    # Revert: trial edits at a keyframe go back to its stored values
    panel._keyframe_column(col(40))  # click its column header
    assert panel.slice_index == 40
    handle.setPos(centres[40] + 0.3, handle.pos().y())
    assert panel.slice_line.label.format == "keyframe (edited)"
    panel._revert_keyframe()
    assert panel.params["p0_center"].value == pytest.approx(centres[40])
    assert panel.slice_line.label.format == "keyframe"

    result = run_code(panel, data)
    np.testing.assert_allclose(result["p0_center"], centres, atol=1e-3)
    np.testing.assert_allclose(result["p0_sigma"], 0.25)  # fixed everywhere

    other = make_panel(data)
    other.set_state(panel.get_state())
    assert other.code_text.toPlainText() == panel.code_text.toPlainText()


def test_subtract_shirley_from_the_data(make_panel):
    from PyQt6 import QtWidgets

    from peaks.core.fitting.models import _shirley_bg

    x = np.linspace(0, 5, 501)
    data = xr.DataArray(xps(x), coords={"eV": x}, dims="eV")
    panel = make_panel(data)
    assert not panel.shirley_row.isHidden()  # fitting along eV
    panel.shirley_check.setChecked(True)
    np.testing.assert_allclose(panel.y, data.values - _shirley_bg(data.values))
    panel._add_component("Gaussian", x=2.0, y=1.0)
    panel._add_component("Gaussian", x=3.0, y=0.5)
    panel._test_fit()
    code = panel.code_text.toPlainText()
    assert 'fit_result = data.bgs("Shirley").fit(model, params)' in code
    result = run_code(panel, data)  # subtracts from the original data, as the panel
    for name in ("p0_center", "p1_amplitude"):
        assert float(result[name]) == pytest.approx(panel.params[name].value, rel=1e-6)

    other = make_panel(data)
    other.set_state(panel.get_state())
    assert other.shirley_check.isChecked()
    np.testing.assert_allclose(other.y, panel.y)

    panel.shirley_check.setChecked(False)  # back to the data as given
    np.testing.assert_allclose(panel.y, data.values)
    assert ".bgs(" not in panel.code_text.toPlainText()

    # If the subtraction fails, the box unticks and says why
    panel.full_given = data.rename(eV="kinetic")  # bgs needs an eV axis
    panel.shirley_check.setChecked(True)
    assert not panel.shirley_check.isChecked()
    toast = panel.findChild(QtWidgets.QLabel, "peaks_toast")
    assert "Could not subtract a Shirley background" in toast.text()


def test_subtract_shirley_2d_and_without_eV(make_panel):
    data, _ = dispersion()
    panel = make_panel(data)  # MDC fits (along theta_par): no Shirley option
    assert panel.shirley_row.isHidden()
    labels = [panel.indep_combo.itemText(i) for i in range(2)]
    assert labels == ["eV (EDCs)", "theta_par (MDCs)"]

    panel._set_indep("eV")  # EDC fits: offered
    assert not panel.shirley_row.isHidden()
    panel.shirley_check.setChecked(True)
    subtracted = data.bgs("Shirley")
    shown = panel.image_item.image  # the image keeps its axes: rows are eV
    np.testing.assert_allclose(shown, subtracted.transpose("eV", "theta_par").values)
    panel._add_component("Gaussian")
    assert 'data.bgs("Shirley")' in panel.code_text.toPlainText()

    panel._set_indep("theta_par")  # back to MDCs: unticked, the data as given
    assert panel.shirley_row.isHidden() and not panel.shirley_check.isChecked()
    np.testing.assert_allclose(panel.data.values, data.values)
    assert ".bgs(" not in panel.code_text.toPlainText()

    other = make_panel(data.rename(eV="kz"))  # any 2D data: just the axis names
    assert other.shirley_row.isHidden()
    assert [other.indep_combo.itemText(i) for i in range(2)] == ["kz", "theta_par"]

    panel.average_box.setValue(5)  # its width in the data's units
    step = abs(float(data.eV[1] - data.eV[0]))
    width = fit_panel._fmt_close(5 * step, step / 20)
    assert panel.average_box.suffix() == f" slices ({width} eV)"


def test_shirley_end_points(make_panel):
    from peaks.core.fitting.models import _shirley_bg

    x = np.linspace(0, 5, 501)
    data = xr.DataArray(
        xps(x) + np.random.default_rng(0).normal(0, 0.01, x.size),
        coords={"eV": x},
        dims="eV",
    )
    panel = make_panel(data)
    panel.shirley_check.setChecked(True)
    panel.shirley_ends.setValue(10)
    np.testing.assert_allclose(
        panel.y, data.values - _shirley_bg(data.values, num_avg=10)
    )
    panel._add_component("Gaussian", x=2.0, y=1.0)
    assert 'data.bgs("Shirley", num_avg=10).fit(' in panel.code_text.toPlainText()
    other = make_panel(data)
    other.set_state(panel.get_state())
    assert other.shirley_ends.value() == 10
    np.testing.assert_allclose(other.y, panel.y)


def test_shirley_subtraction_between_the_cursors(make_panel):
    from peaks.core.fitting.models import _shirley_bg

    x = np.linspace(0, 5, 501)
    data = xr.DataArray(xps(x), coords={"eV": x}, dims="eV")
    panel = make_panel(data)
    panel.range_region.setRegion((1.0, 4.0))
    panel.shirley_check.setChecked(True)
    inside = (x > 0.995) & (x < 4.005)
    expected = data.values[inside] - _shirley_bg(data.values[inside])
    np.testing.assert_allclose(panel.y[inside], expected)
    # Outside the cursors it continues at the background's end values
    np.testing.assert_allclose(
        panel.y[x < 0.99], data.values[x < 0.99] - (data.values[inside][0] - expected[0])
    )

    panel._add_component("Gaussian", x=2.0, y=0.8)
    panel._add_component("Gaussian", x=3.0, y=0.4)
    panel._test_fit()
    code = panel.code_text.toPlainText()
    assert '.sel({"eV": slice(0.995, 4.005)}).bgs("Shirley").fit(' in code  # crop first
    result = run_code(panel, data)
    for name in ("p0_center", "p1_amplitude"):
        assert float(result[name]) == pytest.approx(panel.params[name].value, rel=1e-6)

    # Moving the cursors recomputes it when they are released
    panel.range_region.setRegion((1.5, 3.5))
    panel.range_region.sigRegionChangeFinished.emit(panel.range_region)
    inside = (x > 1.495) & (x < 3.505)
    np.testing.assert_allclose(
        panel.y[inside], data.values[inside] - _shirley_bg(data.values[inside])
    )
    other = make_panel(data)  # a re-run: over the restored cursors
    other.set_state(panel.get_state())
    np.testing.assert_allclose(other.y, panel.y)


def test_average_neighbouring_slices_for_the_curve(make_panel):
    data, _ = dispersion()
    rng = np.random.default_rng(0)
    data = data + rng.normal(0, 0.05, data.shape)
    panel = make_panel(data)
    panel._restore_slice(10)
    panel._add_component("Gaussian")
    code = panel.code_text.toPlainText()
    assert not panel.average_band.isVisible()

    panel.average_box.setValue(5)  # slices 8 to 12
    np.testing.assert_allclose(panel.y, data.isel(eV=slice(8, 13)).mean("eV").values)
    assert panel.average_band.isVisible()
    lo, hi = panel.average_band.getRegion()
    eV = data.eV.values
    step = abs(eV[1] - eV[0])
    assert (lo, hi) == pytest.approx((eV[12] - step / 2, eV[8] + step / 2))
    assert panel.code_text.toPlainText() == code  # the full fit is unchanged

    panel._restore_slice(0)  # cut at the edge of the data
    np.testing.assert_allclose(panel.y, data.isel(eV=slice(0, 3)).mean("eV").values)

    other = make_panel(data)
    other.set_state(panel.get_state())
    assert other.average_box.value() == 5
    np.testing.assert_allclose(other.y, panel.y)


def test_switching_fit_direction_keeps_the_image(make_panel):
    data, centres = dispersion()
    panel = make_panel(data)  # MDCs: theta_par along the image's x, line horizontal
    image = panel.image_item.image.copy()
    assert panel.slice_line.angle == 0
    panel.crop.setPos((-5, -0.3), finish=False)
    panel.crop.setSize((10, 0.2))
    panel._set_indep("eV")  # EDCs
    np.testing.assert_array_equal(panel.image_item.image, image)  # not flipped
    assert panel.slice_line.angle == 90  # the line turns: vertical, at a theta_par
    assert panel.slice_line.maxRange == pytest.approx((-5, 5))
    # The crop's extents are now along eV and across theta_par
    assert np.ravel(panel._crop_bounds()) == pytest.approx([-0.3, -0.1, -5, 5])
    assert panel.range_region.getRegion() == pytest.approx((-0.3, -0.1))
    panel.range_region.setRegion((-0.25, -0.15))  # the range moves the box's eV sides
    (x0, y0), (w, h) = panel.crop.pos(), panel.crop.size()
    assert (y0, y0 + h, x0, x0 + w) == pytest.approx((-0.25, -0.15, -5, 5))
    panel._add_component("Gaussian")
    code = panel.code_text.toPlainText()
    assert 'independent_var="eV"' in code and '"theta_par": slice(' in code
    run_code(panel, data)


def spatial_map():
    """(x1, x2, eV, theta_par): a peak whose centre moves across the map."""
    x1, x2 = np.arange(6.0), np.arange(5.0)
    eV, theta = np.linspace(0, 5, 201), np.linspace(-5, 5, 7)
    centres = 2 + 0.1 * x1[:, None] + 0.05 * x2[None, :]
    # Wide enough for one set of starting values to reach every position
    peak = gaussian(eV[None, None, :], 1, centres[..., None], 0.25) + 0.1
    values = np.broadcast_to(peak[..., None], (6, 5, 201, 7)).copy()
    data = xr.DataArray(
        values,
        coords={"x1": x1, "x2": x2, "eV": eV, "theta_par": theta},
        dims=("x1", "x2", "eV", "theta_par"),
    )
    return data, centres


def test_split_dims():
    split = fit_panel._split_dims
    assert split(("eV", "k"), ("eV", "k")) == ([], ["eV", "k"])
    assert split(("ky", "eV", "kx"), ("ky", "eV", "kx")) == (["eV"], ["ky", "kx"])
    dims4 = ("x1", "x2", "eV", "theta_par")
    assert split(dims4, dims4) == (["x1", "x2"], ["eV", "theta_par"])
    assert split(dims4, ("x1", "x2", "eV")) == (["x1", "x2"], ["eV"])
    assert split(dims4, dims4, navigate=("eV", "x1")) == (
        ["eV", "x1"],
        ["x2", "theta_par"],
    )
    # x2 leaves the map: the map is x1 x eV, the view x2 x theta_par
    assert split(dims4, dims4, independent_var="x2") == (
        ["x1", "eV"],
        ["x2", "theta_par"],
    )
    # Spatial maps: x1 and x2 are the map whatever the order and dimension
    assert split(("x2", "x1", "eV"), ("x2", "x1", "eV")) == (["x2", "x1"], ["eV"])
    assert split(("eV", "x1", "x2", "k"), ("eV", "x1", "x2", "k")) == (
        ["x1", "x2"],
        ["eV", "k"],
    )
    assert split(("x2", "x1", "eV"), ("x2", "x1", "eV"), navigate="x1") == (
        ["x1"],
        ["x2", "eV"],
    )
    dims5 = ("x1", "x2", "hv", "eV", "k")
    assert split(dims5, dims5) == (["x1", "x2", "hv"], ["eV", "k"])


def test_spatial_map_integrated(make_panel):
    data, centres = spatial_map()
    panel = _FitPanel(data, None, "data", None, None, ["theta_par"])
    panel.fit_in_thread = False
    try:
        assert panel.nav_dims == ["x1", "x2"] and panel.data.dims == ("eV",)
        assert panel.map_plot is not None and not panel.sliders
        assert panel.side_tabs.isTabVisible(panel.fit_tab)
        assert panel._mode() == "Sequential" and not panel.seq_row.isHidden()
        assert panel.mode_buttons["Keyframes"].isEnabled()  # at map positions

        # Choose a position on the map: the curve is the angle-integrated EDC there
        panel.map_marker.setPos(4.2, 1.9)  # x2 on x, x1 on y (as disp)
        panel._map_marker_moved()
        assert panel.nav_index == {"x1": 2, "x2": 4}
        expected = data.isel(x1=2, x2=4).mean("theta_par").values
        np.testing.assert_allclose(panel.y, expected)

        panel._add_component("Constant")
        panel._add_component("Gaussian")
        panel._test_fit()
        assert panel.params["p0_center"].value == pytest.approx(centres[2, 4], abs=1e-4)
        assert (  # across the map, along x2 from the chosen position
            'independent_var="eV", sequential_dim=("x1", "x2"), '
            'sequential_start={"x1": 2, "x2": 4})'
        ) in panel.code_text.toPlainText()
        panel._set_mode("Independent")
        assert panel.side_tabs.tabText(panel.fit_tab) == "Fit all: Independent"
        assert "chosen position" in panel.mode_hint.text()  # no red line in 1D
        code = panel.code_text.toPlainText()
        assert (
            'fit_result = data.mean("theta_par").fit(model, params, '
            'independent_var="eV", sequential=False)'
        ) in code

        panel._fit_all()  # every position
        assert set(panel.fit_all["p0_center"].dims) == {"x1", "x2"}
        np.testing.assert_allclose(
            panel.fit_all["p0_center"].transpose("x1", "x2"), centres, atol=1e-4
        )
        assert len(panel.fit_all_curve.getData()[0]) > 0  # the fit at this position
        panel.map_combo.setCurrentText("p0_center")  # a parameter map
        assert (
            panel.map_combo.sizeHint().width()
            > panel.map_combo.fontMetrics().horizontalAdvance("p0_center")
        )
        np.testing.assert_allclose(panel.map_image.image, centres, atol=1e-4)
        panel._clear_fit_all()
        assert panel.map_combo.count() == 1  # back to the intensity

        other = _FitPanel(data, None, "data", None, None, ["theta_par"])
        other.set_state(panel.get_state())
        assert other.nav_index == {"x1": 2, "x2": 4}
        assert other.code_text.toPlainText() == code
        qt_runtime.flush_deletes(qt_runtime.destroy_widget(other))
    finally:
        qt_runtime.flush_deletes(qt_runtime.destroy_widget(panel))


def test_3d_data_with_a_slider(make_panel):
    # (ky, eV, kx): disp's default primary dimension (eV) is stepped through
    ky, eV, kx = np.linspace(-1, 1, 5), np.linspace(0, -0.2, 4), np.linspace(-1, 1, 101)
    centres = 0.5 + ky[:, None, None] * 0.2 + eV[None, :, None]
    values = gaussian(kx[None, None, :], 1, centres, 0.3) + 0.1  # wide: see above
    data = xr.DataArray(
        values, coords={"ky": ky, "eV": eV, "kx": kx}, dims=("ky", "eV", "kx")
    )
    panel = make_panel(data)
    panel._restore_slice(0)  # from the first slice (the red line starts mid-crop)
    assert panel.nav_dims == ["eV"] and panel.data.dims == ("ky", "kx")
    slider, label = panel.sliders["eV"]
    assert panel.indep == "kx" and panel.map_plot is None
    slider.setValue(3)
    assert "eV = -0.2" in label.text()
    np.testing.assert_allclose(panel.image_item.image, data.isel(eV=3).values)
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()
    assert (  # outwards across eV from this one, and along each image's slices
        'sequential_dim=("eV", "ky"), sequential_start={"eV": -0.2, "ky": -1})'
        in panel.code_text.toPlainText()
    )
    panel._fit_all()
    np.testing.assert_allclose(
        panel.fit_all["p0_center"].transpose("ky", "eV"), centres[..., 0], atol=1e-3
    )
    panel._set_mode("Independent")
    assert 'independent_var="kx", sequential=False' in panel.code_text.toPlainText()
    panel._fit_all()
    np.testing.assert_allclose(
        panel.fit_all["p0_center"].transpose("ky", "eV"), centres[..., 0], atol=1e-3
    )
    assert len(panel.overlay) == 1  # the fitted centres at this eV, on the image


def test_sequential_across_a_map(make_panel):
    # A peak moving 8 widths along x2: too far for independent fits from one start
    x1, x2, eV = np.arange(3.0), np.arange(9.0), np.linspace(0, 5, 251)
    centres = 1.5 + 0.2 * x2[None, :] + 0.05 * x1[:, None]
    values = gaussian(eV, 1, centres[..., None], 0.1) + 0.1
    data = xr.DataArray(
        values, coords={"x1": x1, "x2": x2, "eV": eV}, dims=("x1", "x2", "eV")
    )
    panel = make_panel(data, navigate=("x1", "x2"))
    assert panel.nav_dims == ["x1", "x2"] and panel.data.dims == ("eV",)
    panel._set_position({"x1": 1, "x2": 4})
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()
    panel._set_mode("Independent")
    panel._fit_all()
    independent = panel.fit_all["p0_center"].transpose("x1", "x2").values
    assert np.abs(independent - centres).max() > 0.1  # loses the far positions

    panel._set_mode("Sequential")
    assert panel.seq_combo.currentText() == "x2"
    hint = panel.mode_hint.text()
    assert "along x1 through it" in hint and "each row in x2" in hint
    panel._fit_all()
    np.testing.assert_allclose(
        panel.fit_all["p0_center"].transpose("x1", "x2"), centres, atol=1e-4
    )
    other = make_panel(data, navigate=("x1", "x2"))
    panel.seq_combo.setCurrentText("x1")
    other.set_state(panel.get_state())
    assert other.seq_combo.currentText() == "x1"


def test_keyframes_at_every_position(make_panel):
    # (x, eV, k): at each x, a band dispersing strongly in eV (MDC fits along k)
    x, eV, k = np.arange(3.0), np.linspace(0, -0.4, 41), np.linspace(-10, 10, 401)
    centres = 8 - 30 * eV**2 - 5 * eV + 0.1 * x[:, None]
    values = gaussian(k, 1, centres[..., None], 0.2) + 0.1
    data = xr.DataArray(values, coords={"x": x, "eV": eV, "k": k}, dims=("x", "eV", "k"))
    panel = make_panel(data, navigate="x")
    panel._restore_slice(0)  # from the first slice (the red line starts mid-crop)
    assert panel.nav_dims == ["x"] and panel.data.dims == ("eV", "k")
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._test_fit()
    panel._set_mode("Keyframes")
    assert "The same at every position" in panel.mode_hint.text()
    panel._set_keyframe()
    handle = panel.components[1]["items"][1]
    for i in (20, 40):
        panel._restore_slice(i)
        handle.setPos(centres[1, i], handle.pos().y())  # x = 1, the position shown
        panel._test_fit()
        panel._set_keyframe()
    code = panel.code_text.toPlainText()
    assert "keyframe_params(params, keyframes" in code
    panel._fit_all()
    np.testing.assert_allclose(
        panel.fit_all["p0_center"].transpose("x", "eV"), centres, atol=1e-3
    )


def test_integrate_and_navigate_controls(make_panel):
    data, centres = spatial_map()
    panel = make_panel(data)  # 4D: map of x1, x2; the dispersion (eV, theta_par)
    assert panel.nav_dims == ["x1", "x2"] and panel.data.dims == ("eV", "theta_par")
    assert panel.integrate_button.text() == "Integrate: none ▾"
    panel._set_indep("eV")
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    params = {n: panel.params[n].value for n in panel._visible_params()}

    def tick(button, dim, on=True):
        action = next(a for a in button.menu().actions() if a.text() == dim)
        action.setChecked(on)
        qt_runtime.run_qt_events()  # the panel is laid out again

    def enabled(button):
        button.menu().aboutToShow.emit()
        return {a.text(): a.isEnabled() for a in button.menu().actions()}

    # Unticking x1 would leave three dims, too many to show (x1 would stay navigated)
    assert enabled(panel.navigate_button) == {
        "x1": False,
        "x2": False,
        "eV": True,
        "theta_par": True,
    }
    tick(panel.navigate_button, "x1", on=False)  # refused and undone
    assert panel.nav_dims == ["x1", "x2"] and "Leave one or two" in panel.status.text()
    assert all(
        a.isChecked() == (a.text() in ("x1", "x2"))
        for a in panel.navigate_button.menu().actions()
    )

    tick(panel.integrate_button, "theta_par")
    assert panel.integrate == ["theta_par"] and panel.data.dims == ("eV",)
    assert panel.nav_dims == ["x1", "x2"] and panel.indep == "eV"
    assert panel.integrate_button.text() == "Integrate: theta_par ▾"
    assert {n: panel.params[n].value for n in panel._visible_params()} == params
    assert 'data.mean("theta_par").fit(' in panel.code_text.toPlainText()

    assert not enabled(panel.navigate_button)["eV"]  # nothing left to show
    tick(panel.navigate_button, "x2", on=False)  # navigate x1 only
    assert panel.nav_dims == ["x1"] and panel.data.dims == ("x2", "eV")
    assert "x1" in panel.sliders and panel.map_plot is None
    assert panel.indep == "eV" and len(panel.components) == 2

    tick(panel.integrate_button, "x2")  # 2D left: (x1, eV), shown as an image
    assert panel.nav_dims == [] and panel.data.dims == ("x1", "eV")
    assert panel.navigate_button.isHidden()  # 2D: the fit direction is chosen below
    tick(panel.integrate_button, "eV")  # fine: 1D along x1 (fitted along it)
    assert panel.data.dims == ("x1",) and panel.indep == "x1"
    assert not enabled(panel.integrate_button)["x1"]
    tick(panel.integrate_button, "x1")  # nothing would be left to fit
    assert "Nothing would be left" in panel.status.text()
    assert not next(
        a for a in panel.integrate_button.menu().actions() if a.text() == "x1"
    ).isChecked()
    assert panel.integrate == ["x2", "eV", "theta_par"]
    tick(panel.integrate_button, "eV", on=False)  # back to (x1, eV)
    panel._set_indep("eV")

    other = make_panel(data)  # a re-run keeps the choices made in the panel
    other.set_state(panel.get_state())
    assert other.integrate == ["x2", "theta_par"] and other.nav_dims == []
    assert other.indep == "eV"
    assert other.code_text.toPlainText() == panel.code_text.toPlainText()

    # A re-run asking for another layout gets it, keeping the model
    changed = make_panel(data, integrate=["theta_par"])
    changed.set_state(panel.get_state())
    assert changed.integrate == ["theta_par"] and changed.nav_dims == ["x1", "x2"]
    assert [c["kind"] for c in changed.components] == ["Constant", "Gaussian"]


def test_views_cannot_pan_past_the_data(make_panel):
    data, _ = spatial_map()
    panel = make_panel(data, integrate=["theta_par"])
    panel_2d = make_panel(dispersion()[0])
    plots = [panel.map_plot, panel.dc_plot, panel_2d.image_plot, panel_2d.dc_plot]
    for plot in plots:
        box = plot.getViewBox()
        (x0, x1), (y0, y1) = box.viewRange()
        box.translateBy(x=1e6 * (x1 - x0), y=1e6 * (y1 - y0))
        limits = box.state["limits"]
        assert box.viewRange()[0][1] <= limits["xLimits"][1] + 1e-9
        if limits["yLimits"][1] is not None:
            assert box.viewRange()[1][1] <= limits["yLimits"][1] + 1e-9
    xs = data["x2"].values  # the map has x2 along x, as disp
    step = (xs.max() - xs.min()) / (len(xs) - 1)
    margin = step / 2 + 0.03 * np.ptp(xs)  # lines at the ends stay visible
    assert panel.map_plot.getViewBox().state["limits"]["xLimits"] == pytest.approx(
        [xs.min() - margin, xs.max() + margin]
    )


def test_fit_all_in_a_thread(make_panel):
    import time

    data, centres = spatial_map()
    panel = make_panel(data, integrate=["theta_par"])
    panel.fit_in_thread = True
    panel._add_component("Gaussian")
    panel._set_mode("Independent")

    def wait():
        end = time.time() + 60
        while panel.fit_run is not None and time.time() < end:
            qt_runtime.run_qt_events()
            time.sleep(0.02)

    import sys

    from peaks.core.fitting import fit as fit_module

    # While fitting, the thread hands the GIL back sooner (or every redraw of the
    # panel waits for it, freezing the panel for seconds)
    interval, during = sys.getswitchinterval(), []
    fit_module._slice_callbacks.append(lambda: during.append(sys.getswitchinterval()))
    try:
        panel._fit_all()
        assert panel.fit_all_button.text() == "Cancel"
        assert not panel.fit_progress.isHidden() and not panel.fit_button.isEnabled()
        assert panel.fit_progress.maximum() == 30
        wait()
    finally:
        fit_module._slice_callbacks.pop(0)
    assert during and max(during) <= 2e-4 and sys.getswitchinterval() == interval
    assert panel.fit_all_button.text() == "Fit all slices"
    assert panel.fit_button.isEnabled() and panel.fit_progress.isHidden()
    assert "Fitted 30 curves" in panel.status.text()
    assert panel.fit_all["p0_center"].shape == (6, 5)

    # Cancelled from its first slice: the previous result stays
    fit_module._slice_callbacks.append(lambda: time.sleep(0.05))  # slow it down
    try:
        panel._fit_all()
        panel._fit_all()  # the Cancel button
        wait()
    finally:
        fit_module._slice_callbacks.pop(0)
    assert panel.status.text() == "Fit all cancelled." and panel.fit_all is not None
    assert panel.fit_button.isEnabled() and not fit_module._slice_callbacks


def test_keyframes_across_a_map(make_panel):
    data, centres = spatial_map()  # centres = 2 + 0.1 x1 + 0.05 x2: linear
    panel = make_panel(data, integrate=["theta_par"])
    panel._add_component("Constant")
    panel._add_component("Gaussian")
    panel._set_mode("Keyframes")
    assert "this position's values" in panel.mode_hint.text()
    corners = [(0, 0), (5, 0), (0, 4), (5, 4)]
    for x1, x2 in corners:
        panel._set_position({"x1": x1, "x2": x2})
        panel.params["p0_center"].set(value=centres[x1, x2])
        panel._set_keyframe()
    assert set(panel.keyframes) == set(corners)
    assert len(panel.keyframe_items) == 1  # the markers on the map
    assert panel.keyframe_row.title() == "Keyframes (this position: keyframe)"
    # Elsewhere, the starting values are interpolated (as keyframe_params does)
    panel._set_position({"x1": 2, "x2": 3})
    assert panel.params["p0_center"].value == pytest.approx(centres[2, 3])
    assert "interpolated" in panel.keyframe_row.title()
    code = panel.code_text.toPlainText()
    assert "    (0, 0): {" in code and "(5, 4): {" in code
    assert (
        "params_per_position = keyframe_params(params, keyframes, "
        '[data_to_fit["x1"], data_to_fit["x2"]])'
    ) in code
    panel._fit_all()
    np.testing.assert_allclose(
        panel.fit_all["p0_center"].transpose("x1", "x2"), centres, atol=1e-4
    )
    # Clicking a keyframe's column goes there; the keyframes survive a re-run
    panel._keyframe_column(2 + panel.kf_columns.index((5, 0)))
    assert panel.nav_index == {"x1": 5, "x2": 0}
    other = make_panel(data, integrate=["theta_par"])
    other.set_state(panel.get_state())
    assert set(other.keyframes) == set(corners)
    assert other.code_text.toPlainText() == panel.code_text.toPlainText()
    panel._release_keyframe()
    assert (5, 0) not in panel.keyframes


def test_map_crosshair_drags(make_panel):
    data, _ = spatial_map()  # x1: 6 positions (map's y), x2: 5 (map's x)
    panel = make_panel(data, integrate=["theta_par"])
    panel._set_position({"x1": 2, "x2": 1})
    view, drag = inline_drags(panel)
    gv, plot = panel.map_view, panel.map_plot
    plot.vb.setRange(xRange=(-0.5, 4.5), yRange=(-0.5, 5.5), padding=0)
    qt_runtime.run_qt_events()
    lines = panel.map_lines
    assert (lines["x2"].value(), lines["x1"].value()) == (1, 2)  # through the position
    assert tuple(panel.map_marker.pos()) == (1, 2)

    drag(gv, plot, (1, 4.6), (3.1, 4.6))  # the vertical line, away from the target
    assert panel.nav_index == {"x1": 2, "x2": 3}  # x2 only, snapped
    assert lines["x2"].value() == 3 and tuple(panel.map_marker.pos()) == (3, 2)
    drag(gv, plot, (0.3, 2), (0.3, 4.2))  # the horizontal line
    assert panel.nav_index == {"x1": 4, "x2": 3}
    drag(gv, plot, (3, 4), (1.9, 0.8))  # the target: both
    assert panel.nav_index == {"x1": 1, "x2": 2}
    assert (lines["x2"].value(), lines["x1"].value()) == (2, 1)
    view.close()


def test_red_line_after_switching_and_at_the_crop_edge(make_panel):
    data, _ = dispersion()  # (eV: 40, theta_par: 201 over -10 to 10)
    panel = make_panel(data)
    panel._set_crop((-8.0, 6.0), (-0.4, 0.0))
    panel._set_indep("eV")  # the red line turns: to the middle of the crop
    assert panel.other == "theta_par"
    assert panel.slice_line.value() == pytest.approx(-1.0, abs=0.06)
    # Where the line and the crop box meet, a drag moves the line, not the box
    view, drag = inline_drags(panel)
    gv, plot = panel.image_view, panel.image_plot
    plot.vb.setRange(xRange=(-10, 10), yRange=(-0.4, 0), padding=0)  # theta_par on x
    qt_runtime.run_qt_events()
    left = panel._crop_bounds()[1][0]
    panel.slice_line.setValue(left)
    drag(gv, plot, (left, -0.2), (left + 3, -0.2))  # on the crop's edge (and handle)
    assert panel._crop_bounds()[1][0] == pytest.approx(left)  # the box stays
    assert panel.slice_line.value() == pytest.approx(left + 3, abs=0.1)
    # Held at the crop's edge: the status says why
    drag(gv, plot, (left + 3, -0.2), (left - 1.5, -0.2))
    assert panel.slice_line.value() == pytest.approx(left)
    assert "stays inside the crop" in panel.status.text()
    view.close()


def test_image_keeps_its_orientation(make_panel):
    data, _ = dispersion()  # (eV, theta_par): eV down, theta_par across, as disp
    panel = make_panel(data, independent_var="eV")
    assert (panel.img_y, panel.img_x) == ("eV", "theta_par")
    np.testing.assert_allclose(panel.image_item.image, data.values)
    # Integrating eV and back lays the panel out again, fitting along eV
    panel._integrate_toggled("eV", True)
    qt_runtime.run_qt_events()
    assert panel.data.dims == ("theta_par",)
    panel._integrate_toggled("eV", False)
    qt_runtime.run_qt_events()
    panel._set_indep("eV")
    assert panel.indep == "eV" and (panel.img_y, panel.img_x) == ("eV", "theta_par")
    np.testing.assert_allclose(panel.image_item.image, data.values)


def test_red_line_mid_image_after_integrating_back(make_panel):
    data, _ = dispersion()  # theta_par: -10 to 10
    panel = make_panel(data, integrate=["theta_par"])
    panel._integrate_toggled("theta_par", False)
    qt_runtime.run_qt_events()
    assert panel.other == "theta_par"
    # Not at an end, where it hugs the axis and is hard to grab
    assert panel.slice_line.value() == pytest.approx(0, abs=0.06)
