import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def _linear_cube():
    """Fine cube holding f = x + 2y + 6E, to read surface positions from colour."""
    x = np.linspace(-1, 1, 31)
    y = np.linspace(-1, 1, 31)
    e = np.linspace(-0.6, 0, 21)  # pixel edges at -0.615 + 0.03 n
    f = x[:, None, None] + 2 * y[None, :, None] + 6 * e[None, None, :]
    da = xr.DataArray(f, dims=("kx", "ky", "eV"), coords={"kx": x, "ky": y, "eV": e})
    return da.transpose("ky", "eV", "kx")


def _first_hit(u, v, P, eye, zscale, solid, planes):
    """Entry point (unscaled) and nearest plane of the view ray through (u, v).

    ``planes`` are (unit normal, offset) in the scaled frame (z times zscale).
    Returns None if the ray misses.
    """
    pts = (u * P[0] + v * P[1])[:, None] + np.linspace(5, -5, 40001) * eye[:, None]
    inside = solid(pts[0], pts[1], pts[2] / zscale)
    if not inside.any():
        return None
    h = pts[:, np.argmax(inside)]
    i = int(np.argmin([abs(n @ h - c) for n, c in planes]))
    return h / [1, 1, zscale], i


TRI = [(0, 0), (9, 0), (9, 9)]
PENT = [(-0.5, -0.4), (0.3, -0.6), (0.7, 0.1), (0.1, 0.6), (-0.6, 0.3)]


# a zone partly inside the data (cut by its edges at large and small x)
HEX = 1.2 * np.array([(np.cos(a), np.sin(a)) for a in np.radians(range(0, 360, 60))])


@pytest.mark.parametrize(
    "azim, elev, polygon, eV",
    [
        (-60, 30, TRI, (-0.315, None)),
        (20, 35, TRI, (-0.315, None)),
        (-150, 50, TRI, (-0.315, None)),
        (-60, 40, PENT, (None, None)),
        (100, 25, PENT, (-0.315, None)),
        (-60, -30, TRI, (None, -0.315)),
        (30, -40, PENT, (None, -0.315)),
        # removes the whole face at large y, which is in view
        (60, 30, [(-9, 0.2), (9, 0.2), (9, 9), (-9, 9)], (None, None)),
        (-60, 30, None, (None, None)),  # no notch: only with the zone
    ],
)
@pytest.mark.parametrize("zone", [None, HEX])
def test_polygon_notch_occlusion(azim, elev, polygon, eV, zone):
    if polygon is None and zone is None:
        pytest.skip("the plain box is tested in test_cube_occlusion")
    da = _linear_cube()
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    vmin, vmax = -6.6, 3.0
    da.plot_cube(
        notch=None if polygon is None else {"polygon": polygon, "eV": eV},
        azim=azim, elev=elev, ax=ax, cmap="viridis", vmin=vmin, vmax=vmax,
        bz=zone, bz_clip=zone is not None,
    )  # fmt: skip
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(float)
    lut = plt.get_cmap("viridis")(np.linspace(0, 1, 256))[:, :3] * 255

    # the solid, from the pixel edges of the data and the notch
    (x0, x1), (y0, y1), (z0, z1) = (
        (-1 - 1 / 30, 1 + 1 / 30),
        (-1 - 1 / 30, 1 + 1 / 30),
        (-0.615, 0.015),
    )
    lo = z0 if eV[0] is None else eV[0]
    hi = z1 if eV[1] is None else eV[1]
    big = [(-9, -9), (9, -9), (9, 9), (-9, 9)]
    poly = np.array([(0, 0), (0, 0), (0, 0)] if polygon is None else polygon, float)
    hexa = np.array(big if zone is None else zone, float)

    def in_poly(x, y, poly):
        nxt = np.roll(poly, -1, 0)
        c = (nxt - poly)[:, 0, None] * (y - poly[:, 1, None]) - (nxt - poly)[
            :, 1, None
        ] * (x - poly[:, 0, None])
        return (c > 0).all(0)

    def solid(x, y, z):
        box = (x0 < x) & (x < x1) & (y0 < y) & (y < y1) & (z0 < z) & (z < z1)
        box &= in_poly(x, y, hexa)
        return box & ~(in_poly(x, y, poly) & (lo < z) & (z < hi))

    P, eye = view(azim, elev)
    zscale = 0.75 * (x1 - x0) / (z1 - z0)
    ez = np.array([0, 0, 1.0])
    planes = [(np.eye(3)[0], c) for c in (x0, x1)] + [
        (np.eye(3)[1], c) for c in (y0, y1)
    ]
    planes += [(ez, c * zscale) for c in (z0, z1, lo, hi)]
    for ring in (poly, hexa):
        for p, q in zip(ring, np.roll(ring, -1, 0), strict=True):
            if np.allclose(p, q):
                continue
            n = np.array([q[1] - p[1], p[0] - q[0], 0]) / np.hypot(*(q - p))
            planes.append((n, n[:2] @ p))
    corners = np.array(np.meshgrid([x0, x1], [y0, y1], [z0 * zscale, z1 * zscale]))
    page = P @ corners.reshape(3, -1)
    step = 3 / (ax.transData.transform((1, 0)) - ax.transData.transform((0, 0)))[0]
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(400):
        u, v = rng.uniform(page.min(1), page.max(1))
        hits = [
            _first_hit(u + du, v + dv, P, eye, zscale, solid, planes)
            for du, dv in [(0, 0), (step, 0), (-step, 0), (0, step), (0, -step)]
        ]
        if any(hit is None for hit in hits) or len({hit[1] for hit in hits}) > 1:
            continue  # off the box, or near an edge or outline on the page
        h, i = hits[0]
        if abs(planes[i][0] @ eye) < 0.3:
            continue  # surface seen at a grazing angle: a pixel spans much of it
        px, py = ax.transData.transform((u, v))
        rgb = img[img.shape[0] - 1 - int(py), int(px)]
        got = vmin + (np.argmin(((lut - rgb) ** 2).sum(1)) + 0.5) / 256 * (vmax - vmin)
        want = h[0] + 2 * h[1] + 6 * h[2]
        # half a pixel along each axis, the colour step and a page pixel on an
        # oblique face add up to ~0.3; a wrong surface is off by more than 1
        assert abs(got - want) < 0.35, (u, v, h, i, got, want)
        checked += 1
    plt.close(fig)
    assert checked > 100


@pytest.mark.parametrize(
    "notch",
    [
        {"polygon": [(0, 0), (1, 0), (0.2, 0.2), (0, 1)]},  # not convex
        {"polygon": [(5, 5), (6, 5), (6, 6)]},  # outside the data
        {"polygon": [(0, 0), (1, 0)]},
        {"polygon": [(0, 0), (1, 0), (1, 1)], "kx": (0, None)},
        {"polygon": [(-9, -9), (9, -9), (9, 9), (-9, 9)]},  # the whole cube
    ],
)
def test_bad_polygon_notch(notch):
    with pytest.raises(ValueError):
        voxel_cube().plot_cube(notch=notch)
    plt.close("all")


@pytest.mark.parametrize(
    "hole, n_pieces, area",
    [
        ([(0, 0), (1, 0), (1, 1)], 1, 3.5),  # at a corner
        ([(-0.2, -0.2), (0.2, -0.2), (0, 0.3)], 2, 3.9),  # inside: ring and hole
        ([(-1, -0.2), (1, -0.2), (1, 0.2), (-1, 0.2)], 2, 3.2),  # a strip: two pieces
        ([(-1, 0.5), (1, 0.5), (1, 1), (-1, 1)], 1, 3.0),  # along one side
        ([(-1, -1), (1, -1), (1, 1), (-1, 1)], 0, 0.0),  # all of it
    ],
)
def test_minus_hole(hole, n_pieces, area):
    from peaks.core.display.plotting import _area, _minus_hole, _rectangle

    pieces = _minus_hole(_rectangle(np.array([-1.0, 1.0]), np.array([-1.0, 1.0])), hole)
    assert len(pieces) == n_pieces
    if n_pieces == 2 and len(pieces[1]) == 3:  # ring with a hole
        got = _area(pieces[0]) - abs(_area(pieces[1]))
    else:
        got = sum(_area(p) for p in pieces)
        assert all(_area(p) > 0 for p in pieces)
    assert got == pytest.approx(area)


def _render(**kw):
    fig, ax = plt.subplots(figsize=(3, 3), dpi=80)
    _linear_cube().plot_cube(ax=ax, cmap="viridis", vmin=-6.6, vmax=3, **kw)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return img


@pytest.mark.parametrize(
    "wedge, polygon",
    [
        ({"wedge": (0, 45)}, [(0, 0), (9, 0), (9, 9)]),
        ({"wedge": (0, 180), "eV": (-0.315, None)}, [(-9, 0), (9, 0), (9, 9), (-9, 9)]),
        (
            {"wedge": (-90, 0), "apex": (0.2, 0.1)},
            [(0.2, 0.1), (0.2, -9), (9, -9), (9, 0.1)],
        ),
        # wider than 135 degrees: the face at large y is cut away, and in view
        (
            {"wedge": (0, 150)},
            [(0, 0), (9, 0), (9, 9), (-9, 9), (-9, 9 * np.tan(np.pi / 6))],
        ),
    ],
)
def test_wedge_is_polygon_shorthand(wedge, polygon):
    poly = {"polygon": polygon, **{k: v for k, v in wedge.items() if k == "eV"}}
    a, b = _render(notch=wedge, azim=60), _render(notch=poly, azim=60)
    d = np.abs(a.astype(int) - b.astype(int)).max(-1)
    # the clipped corners differ only by rounding: a few antialiased edge pixels
    # (a misplaced wall or an extra line changes hundreds)
    assert (d > 0).sum() < 40


@pytest.mark.parametrize(
    "notch", [{"wedge": (90, 30)}, {"wedge": (0, 0)}, {"wedge": (0, 30), "kx": (0, 1)}]
)
def test_bad_wedge(notch):
    with pytest.raises(ValueError):
        voxel_cube().plot_cube(notch=notch)
    plt.close("all")


def test_bz_clip_block_notch_is_a_polygon_notch():
    block = {"kx": (0, None), "ky": (None, 0), "eV": (-0.315, None)}
    poly = {"polygon": [(0, -9), (9, -9), (9, 0), (0, 0)], "eV": (-0.315, None)}
    a = _render(notch=block, bz=HEX, bz_clip=True)
    b = _render(notch=poly, bz=HEX, bz_clip=True)
    assert (np.abs(a.astype(int) - b.astype(int)).max(-1) > 0).sum() < 40


@pytest.mark.parametrize(
    "bz, match",
    [
        (None, "one zone"),
        ([HEX, HEX + 2], "one zone"),
        (HEX + 9, "does not overlap"),
        ([(0, 0), (1, 0), (0.2, 0.2), (0, 1)], "convex"),
    ],
)
def test_bad_bz_clip(bz, match):
    with pytest.raises(ValueError, match=match):
        _linear_cube().plot_cube(bz=bz, bz_clip=True)
    plt.close("all")


def test_bz_clip_labels_points_on_the_zone_outline():
    fig, ax = plt.subplots()
    pts = {"G": (0, 0), "K": tuple(HEX[3]), "M": tuple((HEX[2] + HEX[3]) / 2)}
    table = pd.DataFrame(
        [0.8 * np.array(v) for v in pts.values()],
        index=list(pts),
        columns=["k_x", "k_y"],
    )  # the table of sym_points can be passed directly
    _linear_cube().plot_cube(ax=ax, bz=HEX * 0.8, bz_clip=True, points=table)
    labels = [r"$\Gamma$", r"$\mathrm{K}$", r"$\mathrm{M}$"]
    assert sorted(t.get_text() for t in ax.texts if t.get_text() in labels) == sorted(
        labels
    )
    plt.close(fig)
