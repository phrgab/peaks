"""The fit panel's map of a 4D spatial map in real JupyterLab (``pytest -m browser``)."""

import time

import pytest

pytestmark = pytest.mark.browser

SETUP = """\
def state():
    v = viewer()
    w = v.widget
    out = dict(
        combo=widget_at(v, w.map_combo),
        current=w.map_combo.currentText(),
        status=w.status.text(),
        button=w.fit_all_button.text(),
        progress=w.fit_progress.value(),
        popup=w.map_combo.view().isVisible(),
        nav=dict(w.nav_index),
        map_plot=item_at(v, w.map_plot.getViewBox()),
    )
    if out["popup"]:  # where the menu's entries are
        lv = w.map_combo.view()
        out["items"] = {}
        for i in range(w.map_combo.count()):
            rect = lv.visualRect(lv.model().index(i, 0))
            point = lv.viewport().mapTo(lv.window(), rect.center())
            point += v._local(lv.window()).topLeft()
            out["items"][w.map_combo.itemText(i)] = css(v, point)
    return out
"""


def show(shape):
    """A cell showing the panel of a spatial map, fitting every position."""
    return f"""\
data = make_data(dims=("x1", "x2", "eV", "theta_par"), shape={shape})
v = data.fit_panel(integrate="theta_par")
w = v.widget
w._add_component("Gaussian")
w._set_mode("Independent")
w._fit_all()
v
"""


def test_map_menu_after_fit_all(notebook):
    nb = notebook("jupyter", SETUP, [show((8, 8, 60, 20))])
    nb.run(1)
    for _ in range(60):
        s = nb.probe()
        if s["button"] == "Fit all slices":
            break
        time.sleep(0.5)
    assert "Fitted 64 curves" in s["status"]
    for choice in ("p0_center", "Intensity"):
        nb.click(1, s["combo"])
        s = nb.probe()
        assert s["popup"]
        nb.click(1, s["items"][choice])
        s = nb.probe()
        assert s["current"] == choice and not s["popup"]


SM1 = """\
from peaks.core.utils.sample_data import ExampleData

SM1 = (
    ExampleData.SM()
    .isel(x2=slice(None, 15))
    .sel(theta_par=slice(0, 5), eV=slice(74, 76))
    .pint.chunk({"eV": -1, "x1": 1, "x2": 2})
)
v = SM1.fit_panel()
w = v.widget
w._set_indep("eV")
w._add_component("Lorentzian")
w._add_component("Constant")
w.params["p0_center"].set(value=75.25, min=74.5, max=75.7)
w.params["p0_sigma"].set(value=0.1)
w._set_mode("Independent")
w._fit_all()
v
"""


def test_panel_responds_while_fitting(notebook):
    # The tutorial's spatial map (an image at each position): real fits in a thread
    # for several seconds. Each redraw calls into Python many times, so it froze
    # until the fit ended unless the fitting thread hands the GIL back quickly
    nb = notebook("jupyter", SETUP, [SM1])
    nb.run(1)
    s = nb.probe()  # the kernel is free while the panel fits
    assert s["button"] == "Cancel" and s["status"] == "Fitting 5460 curves…"
    first, nav = s["progress"], s["nav"]
    t0 = time.time()
    x, y = s["map_plot"]
    nb.click(1, [x + 40, y + 15])  # another position, meanwhile
    s = nb.probe()
    assert s["nav"] != nav
    assert s["button"] == "Cancel", "the click waited for the fit to end"
    assert time.time() - t0 < 5 and s["progress"] > first
    nb.click(1, s["combo"])  # the Map menu opens meanwhile
    s = nb.probe()
    assert s["popup"] and s["button"] == "Cancel"
    nb.page.keyboard.press("Escape")
    for _ in range(120):
        s = nb.probe()
        if s["button"] == "Fit all slices":
            break
        time.sleep(0.5)
    assert "Fitted 5460 curves" in s["status"]
