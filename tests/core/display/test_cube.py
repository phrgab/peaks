import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import ListedColormap

import peaks  # noqa: F401  (registers the accessors)
from peaks.core.display._projection import view

NX, NY, NE = 7, 5, 4
X = np.linspace(-1, 1, NX)
Y = np.linspace(-0.6, 0.6, NY)[::-1]  # descending, as data may be
E = np.linspace(-0.6, 0, NE)


def voxel_cube():
    """Cube whose voxels hold distinct values 0, 1, 2, ... in (x, y, E) order."""
    values = np.arange(NX * NY * NE, dtype=float).reshape(NX, NY, NE)
    return xr.DataArray(
        values, dims=("kx", "ky", "eV"), coords={"kx": X, "ky": Y, "eV": E}
    ).transpose("eV", "ky", "kx")


def edges(c):
    c = np.sort(c)
    return np.r_[
        1.5 * c[0] - 0.5 * c[1], (c[1:] + c[:-1]) / 2, 1.5 * c[-1] - 0.5 * c[-2]
    ]


def visible_voxel(u, v, P, eye, zscale, removed):
    """Ray-cast: index of the first solid voxel along the view ray through (u, v).

    Returns None if the ray enters the solid near a voxel edge (lines and
    the ray-cast ambiguous there) and False if it misses.
    """
    eds = edges(X), edges(Y), edges(E)
    # points from in front of the box to behind it, in fine steps
    pts = (u * P[0] + v * P[1])[:, None] + np.linspace(5, -5, 20001) * eye[:, None]
    pts[2] /= zscale
    idx = [np.searchsorted(ed, p) - 1 for ed, p in zip(eds, pts, strict=True)]
    ok = np.all(
        [(i >= 0) & (i < len(ed) - 1) for i, ed in zip(idx, eds, strict=True)], 0
    )
    for n in np.flatnonzero(ok):
        ijk = [int(c[n]) for c in idx]
        if removed(*ijk):
            continue
        frac = [
            (p[n] - ed[m]) / (ed[m + 1] - ed[m])
            for ed, p, m in zip(eds, pts, ijk, strict=True)
        ]
        # the entry point lies on one face: two fractions well inside the voxel
        if sum(0.02 < f < 0.98 for f in frac) < 2:
            return None
        return tuple(ijk)
    return False


@pytest.mark.parametrize("azim", [-60, 30, 120, -150, -100])
@pytest.mark.parametrize("elev", [20, 50])
@pytest.mark.parametrize(
    "notch, removed",
    [
        (None, lambda i, j, k: False),
        # x > 0, y < 0 (ky ascending index j < 2 after sorting), above -0.3 eV
        (
            {"kx": (0.0, None), "ky": (None, -0.1), "eV": (-0.35, None)},
            lambda i, j, k: i >= 4 and j <= 1 and k >= 2,
        ),
        # a slab through the whole y range, down to the bottom: a step
        ({"kx": (None, -0.5)}, lambda i, j, k: i <= 1),
    ],
)
def test_cube_occlusion(azim, elev, notch, removed):
    da = voxel_cube()
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    n = NX * NY * NE
    # one well-separated colour per voxel value
    colours = np.random.default_rng(0).uniform(0, 0.9, (n, 3))
    cmap = ListedColormap(colours)
    da.plot_cube(
        notch=notch, azim=azim, elev=elev, ax=ax, cmap=cmap, vmin=-0.5, vmax=n - 0.5
    )
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(float)
    colours = colours * 255
    P, eye = view(azim, elev)
    # height * larger momentum range / energy range, all between pixel edges
    zscale = 0.75 * np.ptp(edges(X)) / np.ptp(edges(E))
    checked = 0
    rng = np.random.default_rng(1)
    for _ in range(400):
        u, v = rng.uniform(-2, 2, 2)
        hit = visible_voxel(u, v, P, eye, zscale, removed)
        if hit is None:
            continue
        px, py = ax.transData.transform((u, v))
        if not (3 <= px < img.shape[1] - 4 and 3 <= py < img.shape[0] - 4):
            continue
        r, c = img.shape[0] - 1 - int(py), int(px)
        block = img[r - 3 : r + 4, c - 3 : c + 4].reshape(-1, 3)
        if np.ptp(block, axis=0).max() > 0:
            continue  # near an edge, a line or text
        rgb = block[0]
        if hit is False:
            if not np.allclose(rgb, 255, atol=3):
                continue  # axis annotations outside the box
            checked += 1
            continue
        i, j, k = hit
        # voxel value: x index, y index on the *sorted* ky axis, energy index
        jj = NY - 1 - j  # Y is stored descending
        want = i * NY * NE + jj * NE + k
        got = int(np.argmin(((colours - rgb) ** 2).sum(1)))
        assert got == want, (u, v, hit, got)
        checked += 1
    plt.close(fig)
    assert checked > 150


@pytest.mark.parametrize(
    "notch", [{"theta_par": (0, None)}, {"kx": (0.5, 0.5)}, {"kx": (None, None)}]
)
def test_bad_notch(notch):
    with pytest.raises(ValueError):
        voxel_cube().plot_cube(notch=notch)
    plt.close("all")


def test_bz_crossings_on_vertical_faces():
    # notch x > 0.5, y < -0.15, E > -0.3 (all on pixel edges); seen from large x,
    # small y, its walls are the planes x = 0.5 and y = -0.15
    notch = {"kx": (0.5, None), "ky": (None, -0.15), "eV": (-0.3, None)}
    rect = np.array([[-0.9, -0.6], [0.8, -0.6], [0.8, 0.4], [-0.9, 0.4]])
    fig, ax = plt.subplots()
    voxel_cube().plot_cube(notch=notch, bz=rect, ax=ax)
    vertical = {
        (round(x[0], 6), tuple(np.round(y, 6)))
        for line in ax.lines
        for x, y in [line.get_data()]
        if len(x) == 2 and x[0] == x[1] and x[0] in (-0.6, 0.8)
    }
    # wall x = 0.5 (y from -0.75 to -0.15) is crossed at y = -0.6, wall y = -0.15
    # (x from 0.5 to 7/6) at x = 0.8; the other crossings are not on a drawn face
    assert vertical == {(-0.6, (-0.3, 0.1)), (0.8, (-0.3, 0.1))}
    plt.close(fig)
