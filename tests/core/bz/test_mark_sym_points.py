import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import peaks as pks
from peaks.bz.plotting import SYM_POINT_GID, mark_sym_points, sym_point_label


@pytest.mark.parametrize(
    "name, bar, expected",
    [
        ("G", True, r"$\overline{\Gamma}$"),
        ("Γ", False, r"$\Gamma$"),
        ("K'", True, r"$\overline{\mathrm{K}}'$"),
        ("Y1", False, r"$\mathrm{Y}_{1}$"),
        (r"$\Delta$", True, r"$\Delta$"),
    ],
)
def test_labels(name, bar, expected):
    assert sym_point_label(name, bar) == expected


def test_map_points_from_sym_points_table():
    table = pd.DataFrame(
        {"k_x": [0.0, 1.11], "k_y": [0.0, 0.64], "k_z": 0.0}, index=["G", "M"]
    )
    fig, ax = plt.subplots()
    artists = mark_sym_points(table, ax=ax, mirror=True)
    dots = [a for a in artists if isinstance(a, matplotlib.lines.Line2D)]
    # Γ once, M at +k and -k
    assert len(dots) == 3
    np.testing.assert_allclose(dots[2].get_xydata(), [[-1.11, -0.64]])
    assert {a.get_gid() for a in artists} == {"peaks-sym-point:G", "peaks-sym-point:M"}
    plt.close(fig)


def test_dispersion_lines_and_style():
    fig, ax = plt.subplots()
    artists = mark_sym_points(
        {"G": 0, "K": 1.48, "K'": -1.48}, ax=ax, style={"line": {"color": "r"}}
    )
    lines = [a for a in artists if isinstance(a, matplotlib.lines.Line2D)]
    assert [line.get_xdata()[0] for line in lines] == [0, 1.48, -1.48]
    assert lines[0].get_color() == "r" and lines[0].get_linestyle() == "--"
    texts = [a.get_text() for a in artists if isinstance(a, matplotlib.text.Text)]
    assert texts[2] == r"$\mathrm{K}'$"  # no bar by default
    plt.close(fig)


def test_user_default_style_and_errors():
    with pks.opts:
        pks.opts.bz.sym_points = {"marker": {"color": "b"}}
        fig, ax = plt.subplots()
        (dot, _) = mark_sym_points({"K": (1, 0)}, ax=ax)
        assert dot.get_color() == "b"
        (dot, _) = mark_sym_points(
            {"K": (1, 0)}, ax=ax, style={"marker": {"color": "g"}}
        )
        assert dot.get_color() == "g"
        plt.close(fig)
    assert pks.opts.bz.sym_points is None
    with pytest.raises(ValueError, match="keys"):
        pks.opts.bz.sym_points = {"dots": {}}
    with pytest.raises(ValueError, match="k value"):
        mark_sym_points({"K": (1, 2, 3)})


def test_clip_to_bz():
    import xarray as xr

    from peaks.bz.plotting import clip_to_bz

    k = np.linspace(-1, 1, 50)
    fs = xr.DataArray(np.ones((50, 50)), dims=("ky", "kx"), coords={"ky": k, "kx": k})
    fig, ax = plt.subplots()
    mesh = fs.plot(ax=ax)
    hexagon = (
        0.7 * np.c_[np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)]
    )
    path = clip_to_bz(hexagon, ax=ax)
    assert mesh.get_clip_path() is not None
    assert path.contains_point((0, 0)) and not path.contains_point((0.9, 0))
    # Limits follow the zone, not the hidden rest of the map
    assert max(np.abs(ax.get_xlim())) < 0.8 and max(np.abs(ax.get_ylim())) < 0.8
    plt.close(fig)


@pytest.mark.parametrize(
    "axis, label_pos, xy, ha, va",
    [
        ("x", "above", (1.48, 1), "center", "bottom"),
        ("x", "inside", (1.48, 1), "left", "top"),
        ("x", "below", (1.48, 0), "center", "top"),
        ("y", "below", (0, 1.48), "right", "center"),
    ],
)
def test_label_positions_and_shift(axis, label_pos, xy, ha, va):
    fig, ax = plt.subplots()
    _, text = mark_sym_points(
        {"K": 1.48}, ax=ax, axis=axis, label_pos=label_pos, shift={"K": (3, -1)}
    )
    assert text.xy == xy and (text.get_ha(), text.get_va()) == (ha, va)
    default = mark_sym_points({"K": 1.48}, ax=ax, axis=axis, label_pos=label_pos)[1]
    np.testing.assert_allclose(np.subtract(text.xyann, default.xyann), (3, -1))
    plt.close(fig)


def test_shift_on_map_and_errors():
    fig, ax = plt.subplots()
    _, text = mark_sym_points({"K": (1, 0)}, ax=ax, shift={"K": (0, 5)})
    np.testing.assert_allclose(text.xyann, (4, 5))
    with pytest.raises(ValueError, match="not in points"):
        mark_sym_points({"K": (1, 0)}, ax=ax, shift={"M": (0, 5)})
    with pytest.raises(ValueError, match="label_pos"):
        mark_sym_points({"K": 1}, ax=ax, label_pos="top")
    plt.close(fig)


def test_mirrored_shift_and_latex_name():
    fig, ax = plt.subplots()
    name = r"$\overline{\mathrm{K}}_\mathrm{A}$"
    _, k, _, mk = mark_sym_points(
        {name: 1.5}, ax=ax, mirror=True, bar=True, shift={"-" + name: (-2, 0)}
    )
    assert k.get_text() == mk.get_text() == name  # used as it is, no added bar
    np.testing.assert_allclose(np.subtract(mk.xyann, k.xyann), (-2, 0))
    assert k.get_gid() == mk.get_gid() == SYM_POINT_GID + name
    with pytest.raises(ValueError, match="needs mirror=True"):
        mark_sym_points({"K": 1}, ax=ax, shift={"-K": (1, 0)})
    plt.close(fig)
