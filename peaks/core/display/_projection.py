"""Orthographic projection of 3D data onto an ordinary 2D axes.

A parallel projection maps any plane in 3D to the page by an affine map, so each
axis-aligned plane of data is drawn exactly as a rasterised ``pcolormesh`` with an
:class:`~matplotlib.transforms.Affine2D` transform, and outlines go through the same
transform. Draw order is set explicitly with ``zorder``.
"""

import numpy as np
import pint_xarray  # noqa: F401
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Affine2D, ScaledTranslation

from peaks.core.utils.misc import dequantify

MM = 1 / 25.4  # inches


def view(azim, elev):
    """Orthographic projection for a view with matplotlib's ``view_init`` angles.

    Parameters
    ----------
    azim, elev : float
        Azimuth of the viewer about the vertical axis, from +x towards +y, and
        elevation above the horizontal plane, in degrees.

    Returns
    -------
    P : numpy.ndarray, shape (2, 3)
        Maps a 3D point (x, y, z) to page coordinates (right, up).
    eye : numpy.ndarray, shape (3,)
        Unit vector from the scene towards the viewer.
    """
    a, b = np.deg2rad([azim, elev])
    eye = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.array([right, np.cross(eye, right)]), eye


def plane_transform(Q, origin, du, dv):
    """Affine transform from in-plane coordinates (s, t) to the page.

    The 3D point is ``origin + s * du + t * dv``, projected by ``Q`` (2, 3).
    """
    M = np.eye(3)
    M[:2] = np.c_[Q @ du, Q @ dv, Q @ origin]
    return Affine2D(M)


def edges(c):
    """Pixel edges of sorted coordinate values ``c`` (half a step beyond the ends)."""
    c = np.asarray(c, float)
    if len(c) < 2:
        return np.r_[c - 0.5, c + 0.5]
    return np.r_[
        1.5 * c[0] - 0.5 * c[1], (c[1:] + c[:-1]) / 2, 1.5 * c[-1] - 0.5 * c[-2]
    ]


def prepare(da, order):
    """Dequantify (without copying), transpose to ``order`` and sort every coordinate ascending."""
    da = dequantify(da)
    return da.transpose(*order).sortby(list(order))


def axis_label(da, dim):
    """Plain axis label ``dim (units)``, e.g. ``kx (1/Å)``."""
    from peaks import ureg

    units = da[dim].attrs.get("units")
    if not units:
        return dim
    try:
        units = f"{ureg.Unit(units):~P}"
    except Exception:  # unparseable units are shown as stored
        pass
    return f"{dim} ({units})"


def _minus(s):
    return s.replace("-", "−")


def face(ax, Q, axis, w, e_b, e_c, A, zorder, **mesh_kwargs):
    """Draw data ``A`` (b, c) on the plane ``axis = w`` of the 3D box.

    ``e_b``, ``e_c`` are the pixel edges along the two in-plane axes, taken in
    ascending axis order. Returns the QuadMesh and its transform.
    """
    b, c = [i for i in range(3) if i != axis]
    unit = np.eye(3)
    tr = plane_transform(Q, w * unit[axis], unit[b], unit[c]) + ax.transData
    mesh = ax.pcolormesh(
        e_b,
        e_c,
        np.asarray(A).T,
        shading="flat",
        transform=tr,
        rasterized=True,
        zorder=zorder,
        **mesh_kwargs,
    )
    return mesh, tr


def finish_axes(ax, Q, lims, adjustable="datalim"):
    """Set limits to the projected box, equal aspect, axis off.

    ``adjustable="box"`` shrinks the axes to the drawing (for a figure of its own,
    where a tight bounding box then has no blank margins).
    """
    corners = np.array(np.meshgrid(*lims)).reshape(3, -1)
    ax.update_datalim((Q @ corners).T)
    ax.margins(0)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable=adjustable)
    ax.set_axis_off()


LABEL_GID = "peaks-axis-label:"  # + dimension: tags each axis label, to find it later


def momentum_axes(ax, Q, eye, lims, labels, lw, tick_mm=1.0, dims=None):
    """Momentum axes with ticks along the two front edges of the box's bottom face.

    ``lims`` are the (min, max) of x, y and energy; the bottom is the horizontal
    face away from the viewer. ``dims`` (x and y dimension names) tag the labels.
    """
    inch = ax.figure.dpi_scale_trans
    (x0, x1), (y0, y1), (z0, z1) = lims
    zb = z0 if eye[2] >= 0 else z1
    yf, xf = (y0 if eye[1] < 0 else y1), (x0 if eye[0] < 0 else x1)
    centre = Q @ [(x0 + x1) / 2, (y0 + y1) / 2, zb]
    sides = [
        (0, lambda t: np.array([t, np.full_like(t, yf), np.full_like(t, zb)])),
        (1, lambda t: np.array([np.full_like(t, xf), t, np.full_like(t, zb)])),
    ]
    for axis, edge in sides:
        lo, hi = lims[axis]
        u, v = Q @ edge(np.array([lo, hi]))
        length = np.hypot(u[1] - u[0], v[1] - v[0])
        if length < 0.05 * (hi - lo):
            continue  # edge seen (nearly) end-on
        # ticks perpendicular to the edge on the page, pointing away from the box
        d = np.array([v[0] - v[1], u[1] - u[0]]) / length
        if d @ ([u.mean(), v.mean()] - centre) < 0:
            d = -d
        ax.plot(u, v, color="k", lw=lw, zorder=0.99)
        ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
        ticks = ticks[
            (ticks >= lo - 1e-9 * (hi - lo)) & (ticks <= hi + 1e-9 * (hi - lo))
        ]
        reach = tick_mm * MM  # furthest extent of the tick labels along d, inches
        renderer = ax.figure.canvas.get_renderer()
        for t, ut, vt in zip(ticks, *(Q @ edge(ticks)), strict=True):
            at = inch + ScaledTranslation(ut, vt, ax.transData)
            ax.plot(*np.outer([0, tick_mm * MM], d).T, color="k", lw=lw, transform=at)
            r = (tick_mm + 0.4) * MM
            text = ax.text(
                *(d * r),
                _minus(f"{t:g}"),
                ha="right" if d[0] < -0.3 else "left" if d[0] > 0.3 else "center",
                va="top" if d[1] < 0 else "bottom",
                transform=at,
            )
            bb = text.get_window_extent(renderer)
            origin = at.transform((0, 0))
            corners = np.array(
                [[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x0, bb.y1], [bb.x1, bb.y1]]
            )
            reach = max(reach, ((corners - origin) @ d).max() / ax.figure.dpi)
        angle = np.degrees(np.arctan2(v[1] - v[0], u[1] - u[0]))
        angle = (angle + 90) % 180 - 90  # keep text upright
        up = [-np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))]
        ax.text(
            *(d * (reach + 1.0 * MM)),
            labels[axis],
            rotation=angle,
            rotation_mode="anchor",
            ha="center",
            va="top" if d @ up < 0 else "bottom",
            transform=inch + ScaledTranslation(u.mean(), v.mean(), ax.transData),
            gid=None if dims is None else LABEL_GID + dims[axis],
        )


def energy_axis(
    ax, Q, lims, ticks, label, lw, fmt=None, gap_mm=3.0, tick_mm=1.0, dim=None
):
    """Energy axis with ``ticks`` beside the left-most vertical edge of the box.

    ``dim`` (the energy dimension name) tags the label.
    """
    inch = ax.figure.dpi_scale_trans
    (x0, x1), (y0, y1), (z0, z1) = lims
    xs, ys = np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1])
    i = int(np.argmin((Q @ [xs, ys, np.full(4, z0)])[0]))
    (u0, u1), (v0, v1) = Q @ [[xs[i]] * 2, [ys[i]] * 2, [z0, z1]]
    ticks = np.asarray(ticks, float)
    if fmt is None:  # fewest decimals (at least one) that show every tick exactly
        nd = next((n for n in range(1, 4) if np.allclose(ticks, np.round(ticks, n))), 3)
        fmt = f"{{:.{nd}f}}"

    def at(z):  # offsets in inches from the page point at energy z on that edge
        u, v = Q @ [xs[i], ys[i], z]
        return inch + ScaledTranslation(u, v, ax.transData)

    shift = ScaledTranslation(-gap_mm * MM, 0, inch)
    ax.plot([u0, u1], [v0, v1], color="k", lw=lw, transform=ax.transData + shift)
    texts = []
    for E in ticks:
        g = -gap_mm * MM
        ax.plot([g, g - tick_mm * MM], [0, 0], color="k", lw=lw, transform=at(E))
        texts.append(
            ax.text(
                g - (tick_mm + 0.5) * MM,
                0,
                _minus(fmt.format(E)),
                ha="right",
                va="center",
                transform=at(E),
            )
        )
    r = ax.figure.canvas.get_renderer()
    widest = max((t.get_window_extent(r).width for t in texts), default=0)
    ax.text(
        -(gap_mm + tick_mm + 1.5) * MM - widest / ax.figure.dpi,
        0,
        label,
        rotation=90,
        ha="right",
        va="center",
        transform=at((z0 + z1) / 2),
        gid=None if dim is None else LABEL_GID + dim,
    )


def fit_inside(ax, tol_px=0.5):
    """Widen the data limits until every annotation lies inside the axes frame.

    The axes annotations are placed in mm from the data, outside it, so the
    limits are widened by the measured overflow (repeated, as with an equal aspect
    each widening changes the scale).
    """
    for _ in range(4):
        renderer = ax.figure.canvas.get_renderer()
        ax.apply_aspect()
        frame, ink = ax.get_window_extent(renderer), ax.get_tightbbox(renderer)
        over = np.maximum(
            0,
            [frame.x0 - ink.x0, ink.x1 - frame.x1, frame.y0 - ink.y0, ink.y1 - frame.y1],
        )
        if over.max() < tol_px:
            return
        (xa, ya), (xb, yb) = ax.transData.inverted().transform(
            [(frame.x0, frame.y0), (frame.x1, frame.y1)]
        )
        sx, sy = (xb - xa) / frame.width * 1.02, (yb - ya) / frame.height * 1.02
        ax.update_datalim(
            [
                (xa - over[0] * sx, ya - over[2] * sy),
                (xb + over[1] * sx, yb + over[3] * sy),
            ]
        )
        ax.autoscale_view()


def clip_rectangle(artist, tr, e_b, e_c):
    """Clip ``artist`` to the in-plane rectangle spanned by edges ``e_b``, ``e_c``."""
    # a Path, not a Rectangle patch: matplotlib turns a Rectangle into its
    # axis-aligned bounding box on the page
    (b0, b1), (c0, c1) = (e_b[0], e_b[-1]), (e_c[0], e_c[-1])
    artist.set_clip_path(Path([(b0, c0), (b1, c0), (b1, c1), (b0, c1), (b0, c0)]), tr)
