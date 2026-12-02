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


MENU_SETUP = """\
def state():
    v = viewer()
    w = v.widget
    b = w.models_button
    corner = b.mapTo(w, b.rect().bottomLeft())
    menus = [v._local(o).topLeft() for o in v._live_overlays()]
    return dict(
        button=widget_at(v, b),
        corner=[corner.x(), corner.y()],
        on_screen=b.mapToGlobal(b.rect().bottomLeft()).x(),
        menus=[[p.x(), p.y()] for p in menus],
    )
"""

WIDE_PANEL = """\
v = make_data(dims=("eV", "theta_par"), shape=(60, 200)).fit_panel()
v
"""


def test_models_menu_opens_under_its_button(notebook):
    # The button is far right on a wide panel: off Qt's default 800 px offscreen
    # screen, whose edge pushed the menu well to the left of the button
    nb = notebook("jupyter", MENU_SETUP, [WIDE_PANEL])
    nb.run(1)
    s = nb.probe()
    assert s["on_screen"] > 800
    nb.click(1, s["button"])
    s = nb.probe()
    assert len(s["menus"]) == 1
    (x, y), (cx, cy) = s["menus"][0], s["corner"]
    assert abs(x - cx) <= 2 and abs(y - cy) <= 2
