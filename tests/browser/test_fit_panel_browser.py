"""The fit panel in a real JupyterLab session (opt-in: ``pytest -m browser``)."""

import time

import pytest

pytestmark = pytest.mark.browser

FIT_SETUP = """\
mdc = make_data(dims=("theta_par",), shape=(201,))

def state():
    v = viewer()
    w = v.widget
    return dict(edit=widget_at(v, w.expr_edit), text=w.expr_edit.text())
"""

SHOW_PANEL = """\
v = mdc.fit_panel()
w = v.widget
w._add_component("Gaussian")
w._add_component("Gaussian")
names = [w.table.item(r, 0).text() for r in range(w.table.rowCount())]
w.table.setCurrentCell(names.index("p1_sigma"), 0)
v
"""


def test_tab_completes_without_leaving_the_viewer(notebook):
    nb = notebook("jupyter", FIT_SETUP, [SHOW_PANEL])
    nb.run(1)
    s = nb.probe()
    nb.click(1, s["edit"])  # focus the Expr box
    page = nb.page
    page.keyboard.type("2 * p0_s")
    page.keyboard.press("Tab")
    time.sleep(0.5)
    # The browser would move the focus out of the viewer on Tab: typing would be lost
    page.keyboard.type(" + 1")
    time.sleep(1)
    in_viewer = page.evaluate(
        "document.activeElement.closest('#rendercanvas-focus-element-container') !== null"
    )
    assert in_viewer
    assert nb.probe()["text"] == "2 * p0_sigma + 1"

    # Several matches: further Tabs cycle through them. (The probe ran a cell, which
    # took the focus: click back into the box.)
    nb.click(1, s["edit"])
    page.keyboard.press("End")
    page.keyboard.type(" + p1_")
    page.keyboard.press("Tab")
    page.keyboard.press("Tab")
    page.keyboard.press("Tab")
    time.sleep(1)
    assert nb.probe()["text"] == "2 * p0_sigma + 1 + p1_center"

    # Shift+Tab cycles backwards (Qt's Backtab, as in a native window)
    nb.click(1, s["edit"])
    page.keyboard.press("End")
    page.keyboard.press("Shift+Tab")
    time.sleep(1)
    assert nb.probe()["text"] == "2 * p0_sigma + 1 + p1_amplitude"
