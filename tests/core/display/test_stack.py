import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh

import peaks  # noqa: F401  (registers the accessors)


def fermi_stack():
    kx, ky = np.linspace(-1, 1, 41), np.linspace(-0.8, 0.8, 33)
    E = np.array([0.0, -0.1, -0.2])  # descending, as data may be
    values = np.ones((3, 33, 41)) * np.arange(3)[:, None, None]
    return xr.DataArray(
        values, dims=("eV", "ky", "kx"), coords={"eV": E, "ky": ky, "kx": kx}
    )


def test_old_arguments_still_work():
    with pytest.warns(FutureWarning, match=r"height=0\.488 "):
        meshes = fermi_stack().plot_3d_stack(
            vmax=2, cmap="Purples", figsize=(4, 6), aspect=(1, 1, 5),
            elev=10.0, azim=-60.0, title="stack",
        )  # fmt: skip
    assert len(meshes) == 3 and all(isinstance(m, QuadMesh) for m in meshes)
    assert meshes[0].get_rasterized()
    assert meshes[0].axes.get_title() == "stack"
    with pytest.raises(TypeError, match="bin_data"):
        fermi_stack().plot_3d_stack(downsample=2)
    plt.close("all")


@pytest.mark.parametrize("plot", ["plot_3d_stack", "plot_cube"])
def test_draws_into_given_axes(plot, monkeypatch):
    fig, ax = plt.subplots()
    pos = ax.get_position().bounds
    monkeypatch.setattr(plt, "figure", lambda *a, **k: pytest.fail("new figure"))
    monkeypatch.setattr(plt, "subplots", lambda *a, **k: pytest.fail("new figure"))
    monkeypatch.setattr(plt, "tight_layout", lambda *a, **k: pytest.fail("tight_layout"))
    meshes = getattr(fermi_stack(), plot)(ax=ax)
    assert all(m.axes is ax for m in meshes)
    assert len(fig.axes) == 1  # no colour bar
    assert ax.get_position().bounds == pos
    plt.close(fig)


@pytest.mark.parametrize("plot", ["plot_3d_stack", "plot_cube"])
def test_pint_input(plot):
    da = fermi_stack().pint.quantify(
        {"kx": "1/angstrom", "ky": "1/angstrom", "eV": "eV"}
    ) * peaks.ureg("count/s")
    fig, ax = plt.subplots()
    getattr(da, plot)(ax=ax)
    texts = [t.get_text() for t in ax.texts]
    assert "kx (1/Å)" in texts and "eV (eV)" in texts
    plt.close(fig)


@pytest.mark.parametrize("elev", [30, -30])
def test_stack_upper_slice_in_front(elev):
    da = fermi_stack()
    fig, ax = plt.subplots(dpi=100)
    # slices drawn on top of each other, seen from above (below): the top (bottom)
    # slice, value 0 (2), covers the centre
    da.plot_3d_stack(ax=ax, height=0.05, elev=elev, cmap="viridis", vmin=0, vmax=2)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    px, py = ax.transData.transform(np.array([0, 0.0]))
    rgb = img[img.shape[0] - 1 - int(py), int(px)] / 255
    want = plt.get_cmap("viridis")(0.0 if elev > 0 else 1.0)[:3]
    np.testing.assert_allclose(rgb, want, atol=0.02)
    plt.close(fig)


def test_aspect_matches_height():
    def corners(**kw):
        fig, ax = plt.subplots()
        meshes = fermi_stack().plot_3d_stack(ax=ax, **kw)
        xy = [
            m.get_transform().transform(m.get_coordinates().reshape(-1, 2))
            for m in meshes
        ]
        plt.close(fig)
        return np.concatenate(xy)

    with pytest.warns(FutureWarning):
        old = corners(aspect=(1, 1, 5.125))  # 5.125 * 0.2 eV / 2.05 (edge span) = 0.5
    np.testing.assert_allclose(old, corners(height=0.5))
    assert not np.allclose(corners(), corners(height=0.5))


def test_stack_bz_clip_and_points():
    hexa = 0.7 * np.array(
        [(np.cos(a), np.sin(a)) for a in np.radians(range(0, 360, 60))]
    )
    fig, ax = plt.subplots()
    meshes = fermi_stack().plot_3d_stack(
        ax=ax, bz=hexa, bz_clip=True, outline=False,
        points={"G": (0, 0), "K": (0.7, 0)}, label_at={"G": (0, -1)}, bar=True,
    )  # fmt: skip
    assert all(m.get_clip_path() is not None for m in meshes)
    t = {t.get_text(): t for t in ax.texts}
    G, K = r"$\overline{\Gamma}$", r"$\overline{\mathrm{K}}$"  # names formatted
    assert (t[G].get_ha(), t[G].get_va()) == ("center", "top")
    assert (t[K].get_ha(), t[K].get_va()) == ("left", "bottom")
    assert t[K].get_gid() == "peaks-sym-point:K"
    with pytest.raises(ValueError, match="label_at"):
        fermi_stack().plot_3d_stack(ax=ax, points={"G": (0, 0)}, label_at={"Γ": (1, 1)})
    with pytest.raises(ValueError, match="needs bz"):
        fermi_stack().plot_3d_stack(ax=ax, bz_clip=True)
    plt.close(fig)


@pytest.mark.parametrize("plot", ["plot_3d_stack", "plot_cube"])
def test_percentile_colour_limits(plot):
    data = fermi_stack()
    data.values = data.values + np.random.default_rng(0).random(data.shape)
    meshes = getattr(data, plot)(vmin=0.1, vmax="90%")
    drawn = np.concatenate([np.ma.compressed(m.get_array()) for m in meshes])
    assert meshes[0].get_clim() == pytest.approx((0.1, np.percentile(drawn, 90)))
    with pytest.raises(ValueError, match="%"):
        getattr(data, plot)(vmax="90")
    plt.close("all")


@pytest.mark.parametrize("elev", [30, -30])
def test_bz_on_top_slice_only(elev):
    hexa = 0.7 * np.array(
        [(np.cos(a), np.sin(a)) for a in np.radians(range(0, 360, 60))]
    )

    def zone_lines(**kw):
        fig, ax = plt.subplots()
        meshes = fermi_stack().plot_3d_stack(
            ax=ax, bz=hexa, outline=False, elev=elev, **kw
        )
        lines = [line for line in ax.lines if len(line.get_xydata()) == 7]
        plt.close(fig)
        return meshes, lines

    _, every = zone_lines()
    meshes, top = zone_lines(bz_on="top")
    assert len(every) == 3 and len(top) == 1
    front = max(m.get_zorder() for m in meshes)  # the slice drawn last, in front
    assert top[0].get_zorder() == pytest.approx(front + 0.0004)
    with pytest.raises(ValueError, match="bz_on"):
        fermi_stack().plot_3d_stack(bz=hexa, bz_on="first")
    plt.close("all")
