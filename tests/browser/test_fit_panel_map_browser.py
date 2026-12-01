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


def show(shape, slow=False):
    """A cell showing the panel of a spatial map, fitting every position."""
    return f"""\
import time
from peaks.core.fitting import fit as fit_module

data = make_data(dims=("x1", "x2", "eV", "theta_par"), shape={shape})
v = data.fit_panel(integrate="theta_par")
w = v.widget
w._add_component("Gaussian")
w._set_mode("Independent")
if {slow}:
    fit_module._slice_callbacks.append(lambda: time.sleep(0.03))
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


def test_panel_responds_while_fitting(notebook):
    nb = notebook("jupyter", SETUP, [show((16, 16, 60, 20), slow=True)])
    nb.run(1)
    s = nb.probe()  # the kernel is free while the panel fits (about 8 s)
    assert s["button"] == "Cancel" and s["status"] == "Fitting 256 curves…"
    first = s["progress"]
    nb.click(1, s["combo"])  # the Map menu opens meanwhile
    s = nb.probe()
    assert s["popup"] and s["progress"] > first
    nb.page.keyboard.press("Escape")
    for _ in range(60):
        s = nb.probe()
        if s["button"] == "Fit all slices":
            break
        time.sleep(0.5)
    assert "Fitted 256 curves" in s["status"]
