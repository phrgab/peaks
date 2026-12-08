import re

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from peaks.bz.utils import _get_atoms_cell_lattice, _surface_lattice

# Optional: ase is checked when a function needs it (in _get_atoms_cell_lattice)
try:
    from ase.dft.bz import bz_vertices
except ImportError:
    bz_vertices = None
try:
    import trimesh
except ImportError:
    trimesh = None


class LinearScalingTransform:
    """Linear scaling transformation for scaling coordinates along each axis."""

    def __init__(self, scaling_factors):
        """
        Initialize the linear scaling transform.

        Parameters
        ----------
        scaling_factors : tuple of float
            Scaling factors for each axis.
        """
        self.scaling_factors = scaling_factors

    def apply(self, coords):
        """
        Apply the linear scaling transformation.

        Parameters
        ----------
        coords : np.ndarray
            Input coordinates to be transformed.

        Returns
        -------
        transformed_coords : np.ndarray
            Transformed coordinates.
        """
        return coords * self.scaling_factors


def plot_bz(
    structure_or_lattice,
    surface=None,
    path="",
    special_points=None,
    vectors=False,
    azim=36,
    elev=30,
    scale=1,
    rotate=0,
    repeat=(1, 1, 1),
    ax=None,
    show=False,
    show_axes=None,
    **kwargs,
):
    """Plot the brillouin zone. Wrapper around ase.cell.BravaisLattice.plot_bz.

    Parameters
    ----------
    structure_or_lattice : ase.Atoms | ase.lattice.BravaisLattice
        The crystal structure or Bravais lattice representation of the material.
    surface : Tuple[int, int, int] | None, optional
        Surface orientation. Default is None, in which case the bulk BZ is plotted.
        To plot BZ corresponding to a specific surface, provide the miller indices as a
        tuple, e.g. `surface=(1, 1, 0)`.
    path : str | None, optional
        Path to show on the plot. Default is an empty string, in which case no path is
        shown. To show a default path for a DFT calculation, set `path=None`. To show a
        custom path, provide a string with the k-points, where different paths can be
        separated by a comma, e.g. `path=GZR,MX`. If no special_points are provided, the
        path must use only standard high-symmetry points in the BZ. If special_points
        are provided, the path can only use the special points specified.
    special_points : dict | None, optional
        Dictionary of special points to label on the BZ. Default is None, in which case
        standard special points are plotted. To plot specific points, pass a dictionary
        of the form `{"point_label": [kx, ky, kz]}`. To plot no special points, pass an
        empty dictionary `{}`.
    vectors : bool, optional
        if True, show the vector.
    azim : float | None, optional
        Azimuthal angle in degrees for viewing 3D BZ.
    elev : float | None, optional
        Elevation angle in degrees for viewing 3D BZ.
    scale : float | int, optional
        Scale the BZ. Defaults to 1, which gives the size in inv. Angstrom.
    rotate : float | int | list[float, float, float], optional
        Rotate the BZ by angle (in degrees). Defaults to 0. If a float or int is passed,
        the BZ is rotated around the z-axis by the specified angle. If a list of three
        floats is passed, the BZ is rotated by that rotation vector.
        For the vector rotation, see also :class:`scipy.spatial.transform.Rotation`.
    repeat: Tuple[int, int] | Tuple[int, int, int], optional
        Set the repeating draw of BZ. default is (1, 1, 1), no repeat.
    ax : Axes | Axes3D, optional
        matplolib Axes (Axes3D in 3D) object
    show : bool, optional
        If true, show the figure.
    show_axes : bool, optional
        If True, show the axes, if False, hide the axes, if None default to behaviour of
        existing plot, or hide the axes if no plot exists.
    **kwargs
        Additional keyword arguments to pass to ax.plot




    """
    atoms, cell, lattice = _get_atoms_cell_lattice(structure_or_lattice)

    if surface is not None:
        lattice = _surface_lattice(atoms, surface)

    # Determine the rotation and scaling transformations
    # Rotation
    if isinstance(rotate, (float, int)):
        rotate = [0, 0, rotate]
    elif not isinstance(rotate, (list, np.ndarray)):
        raise ValueError("Invalid input for rotate. Must be a float, int, or list.")
    r = Rotation.from_rotvec(rotate, degrees=True)

    # Scaling
    if not isinstance(scale, (float, int)):
        raise ValueError("Invalid input for scale. Must be a float or int.")
    # Default from ase is BZ in units of 2pi, so we need to scale it by 2pi
    scale *= 2 * np.pi
    scaling_transform = LinearScalingTransform([scale, scale, scale])

    transforms = [r, scaling_transform]
    lattice.plot_bz(
        path=path,
        special_points=special_points,
        vectors=vectors,
        azim=np.radians(azim),
        elev=np.radians(elev),
        transforms=transforms,
        repeat=repeat,
        ax=ax,
        show=show,
        **kwargs,
    )
    if ax:
        show_axes = show_axes if show_axes is not None else True
    ax = ax or plt.gca()
    if show_axes is not None:
        ax.axis("on" if show_axes else "off")


def plot_bz_section(
    structure_or_lattice,
    plane_origin=None,
    plane_normal=None,
    repeat=1,
    ax=None,
    show=False,
    show_axes=None,
    **kwargs,
):
    """Plot a cross section through the bulk Brillouin zone.

    Parameters
    ----------
    structure_or_lattice : ase.Atoms | ase.lattice.BravaisLattice
        The crystal structure or Bravais lattice representation of the material.
    plane_origin : list | np.ndarray, optional
        Origin of the plane. Default is [0, 0, 0].
    plane_normal : list | np.ndarray, optional
        Normal vector to the plane. Default is [0, 0, 1].
    repeat : int, optional
        Number of times to repeat the Brillouin zone in each direction.
    ax : Axes, optional
        Matplotlib Axes object.
    show : bool, optional
        If True, show the figure.
    show_axes : bool, optional
        If True, show the axes, if False, hide the axes, if None default to behaviour of
        existing plot, or hide the axes if no plot exists.
    **kwargs
        Additional keyword arguments to pass to ax.plot
    """
    if plane_origin is None:
        plane_origin = [0, 0, 0]
    if plane_normal is None:
        plane_normal = [0, 0, 1]

    if trimesh is None:
        raise ImportError(
            "The 'trimesh' package is required for this function. Please install peaks "
            "with the optional structure flag as `pip install 'peaks-arpes[structure]'`, "
            "or install trimesh directly with `pip install trimesh`."
        )
    atoms, cell, lattice = _get_atoms_cell_lattice(structure_or_lattice)
    reciprocal_cell = atoms.cell.reciprocal() * 2 * np.pi  # in inv. Angstrom

    # Define the offsets
    offsets = np.array(
        [
            [i, j, k]
            for i in range(-repeat, repeat + 1)
            for j in range(-repeat, repeat + 1)
            for k in range(-repeat, repeat + 1)
        ]
    )
    offset_vectors = np.dot(offsets, reciprocal_cell)

    # Get the original BZ vertices
    bz_faces = bz_vertices(reciprocal_cell)
    vertices_original = np.vstack([face[0] for face in bz_faces])

    # Set up plot
    if not ax:
        fig, ax = plt.subplots()

    for offset in offset_vectors:
        vertices = vertices_original + offset

        # Compute convex hull for the 3D Brillouin zone
        hull = ConvexHull(vertices)
        mesh = trimesh.Trimesh(vertices=vertices, faces=hull.simplices)

        # Compute intersection
        slice_ = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)

        if slice_ is not None:
            # Extract absolute intersection vertices
            slice_vertices = slice_.vertices

            # Find two orthonormal basis vectors orthogonal to the plane normal
            plane_normal = np.array(plane_normal)
            u, _, vh = np.linalg.svd(plane_normal.reshape(1, 3))
            basis = vh[1:3]  # Two orthonormal vectors perpendicular to plane_normal

            # Project slice vertices onto the 2D basis
            xy = slice_vertices @ basis.T

            # Robust 2D Convex Hull calculation
            hull_2D = ConvexHull(xy)
            hull_xy = xy[np.append(hull_2D.vertices, hull_2D.vertices[0])]

            # Plot the hull
            ax.plot(hull_xy[:, 0], hull_xy[:, 1], color="k", **kwargs)

    if show_axes is not None:
        ax.axis("on" if show_axes else "off")

    if show:
        plt.show()


_SYM_POINT_STYLE = {
    "marker": {"marker": "o", "markersize": 3, "linestyle": "none", "color": "k"},
    "line": {"linestyle": "--", "linewidth": 0.6, "color": "k"},
    "text": {"color": "k"},
}
SYM_POINT_GID = "peaks-sym-point:"  # + label name: tags each mark, to find it later


def sym_point_label(name, bar=False):
    """Label of a high-symmetry point in mathtext, e.g. ``"K'"`` → K'.

    ``"G"`` (as ase calls Γ), ``"Gamma"`` or ``"Γ"`` give Γ; other letters are set
    upright, trailing digits as a subscript (``"Y1"``) and primes after the bar.
    Labels already containing ``$`` are returned unchanged.

    Parameters
    ----------
    name : str
        Name of the point.
    bar : bool, optional
        Put a bar over the label, as for surface Brillouin zones. Defaults to False.

    Returns
    -------
    str
    """
    m = re.fullmatch(r"(Gamma|Γ|[A-Za-z]+?)(\d*)('*)", name)
    if "$" in name or not m:
        return name
    letters, sub, primes = m.groups()
    core = r"\Gamma" if letters in ("G", "Gamma", "Γ") else rf"\mathrm{{{letters}}}"
    if bar:
        core = rf"\overline{{{core}}}"
    return f"${core}{f'_{{{sub}}}' if sub else ''}{primes}$"


def mark_sym_points(
    points,
    ax=None,
    bar=False,
    mirror=False,
    axis="x",
    label_pos="above",
    shift=None,
    style=None,
):
    """Mark high-symmetry points: dots on a map, or lines on a dispersion.

    Points given as ``(kx, ky)`` are marked with a dot and a label beside it (e.g. on
    a Fermi surface map); points given as a single k are marked with a line across the
    plot and a label outside the axes (e.g. on a dispersion). The positions are yours
    to give, for example from :func:`peaks.bz.utils.sym_points`, whose table can also
    be passed directly. Each mark is tagged (``gid``) as
    ``"peaks-sym-point:<name>"``.

    Parameters
    ----------
    points : dict or pandas.DataFrame
        ``{name: (kx, ky)}`` or ``{name: k}`` in the units of the plot, e.g.
        ``{"G": 0, "K": 1.48, "K'": -1.48}``, or the table of
        :func:`~peaks.bz.utils.sym_points` (its ``k_x`` and ``k_y``). Names are
        formatted by :func:`sym_point_label`; a name containing ``$`` is used as
        the label as it is, for your own formatting, e.g.
        ``{r"$\\overline{\\mathrm{K}}_\\mathrm{A}$": (1.2, 0)}`` (``bar`` does not apply
        to it).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Defaults to the current axes.
    bar : bool, optional
        Put a bar over the labels, as for surface Brillouin zones. Defaults to False.
    mirror : bool, optional
        Also mark each point (other than Γ) at -k, with the same label. Defaults to
        False. The marks of a mirrored point are tagged as the point itself.
    axis : {"x", "y"}, optional
        For single k values: the axis along which k runs. Defaults to "x".
    label_pos : {"above", "inside", "below"}, optional
        For single k values: where the labels go. ``"above"`` (default) is just
        outside the top of the axes, ``"inside"`` just inside the top, beside the
        line, and ``"below"`` just outside the bottom (where the tick labels usually
        are: hide those with e.g. ``ax.tick_params(labelbottom=False)``). With
        ``axis="y"``, "above" and "below" are right and left of the axes.
    shift : dict, optional
        Fine-tune label positions: ``{name: (dx, dy)}`` in points (1/72 inch), added
        to the default position, e.g. ``{"K'": (-3, 0)}``. With ``mirror=True``,
        ``"-<name>"`` shifts the label of the mirrored point, and ``"<name>"`` only
        that of the point as given, e.g. ``{"K": (2, 0), "-K": (-2, 0)}``.
    style : dict, optional
        Style updates: any of ``"marker"`` (dots), ``"line"`` (lines) and ``"text"``
        (labels), each a dict of matplotlib keyword arguments. They update the
        built-in style and your default in ``pks.opts.bz.sym_points``.

    Returns
    -------
    list
        The matplotlib artists drawn.

    Examples
    --------
    Example usage is as follows::

        from peaks.bz.plotting import mark_sym_points
        from peaks.bz.utils import sym_points

        pts = sym_points(atoms, surface=(0, 0, 1))
        kK = pts.loc["K", "|k|"]

        # On a Fermi surface map
        FS.plot()
        mark_sym_points(pts)

        # On a dispersion along Γ-K
        disp.plot()
        mark_sym_points({"G": 0, "K": kK, "K'": -kK})
    """
    from peaks.core.options import opts

    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', not {axis!r}.")
    if label_pos not in ("above", "inside", "below"):
        raise ValueError(
            f"label_pos must be 'above', 'inside' or 'below', not {label_pos!r}."
        )
    ax = ax or plt.gca()
    if hasattr(points, "iterrows"):  # a table from sym_points
        points = {name: (row["k_x"], row["k_y"]) for name, row in points.iterrows()}
    shift = shift or {}
    names = set(points) | ({f"-{name}" for name in points} if mirror else set())
    if set(shift) - names:
        raise ValueError(
            f"shift has names that are not in points: {set(shift) - names}"
            + ("." if mirror else ' ("-<name>" needs mirror=True).')
        )
    st = {part: dict(kwargs) for part, kwargs in _SYM_POINT_STYLE.items()}
    for updates in (opts.bz.sym_points, style):
        for part, kwargs in (updates or {}).items():
            if part not in st:
                raise ValueError(f"Unknown style part {part!r}: use {tuple(st)}.")
            st[part].update(kwargs)

    artists = []
    for name, k in points.items():
        k = np.asarray(k, dtype=float)
        if k.shape not in ((), (2,)):
            raise ValueError(f"Point {name!r}: give a k value or (kx, ky), not {k}.")
        label, gid = sym_point_label(name, bar), SYM_POINT_GID + name
        copies = [(k, name)] + ([(-k, f"-{name}")] if mirror and np.any(k) else [])
        for kk, key in copies:
            d = np.asarray(shift.get(key, (0, 0)), dtype=float)
            if kk.ndim == 0:
                artists += _mark_line(ax, float(kk), label, gid, axis, label_pos, d, st)
            else:
                artists += _mark_dot(ax, kk, label, gid, d, st)
    return artists


# Label placement for lines, by axis k runs along and label_pos: position across the
# axes (0 or 1), offset in points, and alignment
_LABEL_POS = {
    ("x", "above"): (1, (0, 2), "center", "bottom"),
    ("x", "inside"): (1, (2, -2), "left", "top"),
    ("x", "below"): (0, (0, -2), "center", "top"),
    ("y", "above"): (1, (2, 0), "left", "center"),
    ("y", "inside"): (1, (-2, 2), "right", "bottom"),
    ("y", "below"): (0, (-2, 0), "right", "center"),
}


def _mark_line(ax, k, label, gid, axis, label_pos, shift, st):
    """A line across the axes at k, labelled at one end."""
    at, offset, ha, va = _LABEL_POS[axis, label_pos]
    if axis == "x":
        line = ax.axvline(k, gid=gid, **st["line"])
        xy, xycoords = (k, at), ax.get_xaxis_transform()
    else:
        line = ax.axhline(k, gid=gid, **st["line"])
        xy, xycoords = (at, k), ax.get_yaxis_transform()
    text = ax.annotate(
        label, xy, xycoords=xycoords, xytext=np.add(offset, shift),
        textcoords="offset points", ha=ha, va=va, annotation_clip=False,
        gid=gid, **st["text"],
    )  # fmt: skip
    return [line, text]


def _mark_dot(ax, k, label, gid, shift, st):
    """A dot at (kx, ky), labelled on the side away from the origin."""
    (dot,) = ax.plot(*k, gid=gid, **st["marker"])
    norm = np.hypot(*k)
    dx, dy = k / norm if norm else (0.7, 0.7)  # Γ: above right
    text = ax.annotate(
        label, k, xytext=np.add((4 * dx, 4 * dy), shift), textcoords="offset points",
        ha="left" if dx > 0.3 else "right" if dx < -0.3 else "center",
        va="bottom" if dy > 0.3 else "top" if dy < -0.3 else "center",
        gid=gid, **st["text"],
    )  # fmt: skip
    return [dot, text]


def clip_to_bz(bz, artists=None, ax=None):
    """Show images only inside a Brillouin zone (or any polygon), with limits fitted to it.

    Parameters
    ----------
    bz : array (N, 2) or list of them
        Corners in the units of the plot, e.g. from :func:`peaks.bz.utils.bz_corners`.
    artists : list, optional
        What to clip. Defaults to every image (``pcolormesh``, ``imshow``) in ``ax``.
    ax : matplotlib.axes.Axes, optional
        Axes to clip. Defaults to the current axes.

    Returns
    -------
    matplotlib.path.Path
        The clip path, in data coordinates.

    Examples
    --------
    Example usage is as follows::

        from peaks.bz.plotting import clip_to_bz
        from peaks.bz.utils import bz_corners

        FS.plot()
        clip_to_bz(bz_corners(atoms))
    """
    from matplotlib.collections import QuadMesh
    from matplotlib.image import AxesImage
    from matplotlib.path import Path

    ax = ax or plt.gca()
    polys = bz if np.ndim(bz[0]) == 2 else [bz]
    path = Path.make_compound_path(
        *[Path(np.r_[np.asarray(p), np.asarray(p)[:1]], closed=True) for p in polys]
    )
    if artists is None:
        artists = [a for a in ax.get_children() if isinstance(a, (QuadMesh, AxesImage))]
    for artist in artists:
        artist.set_clip_path(path, ax.transData)
    # Limits from the zone (and any lines, e.g. marks), not the hidden rest of the data
    ax.set_autoscale_on(True)  # xarray's .plot() fixes the limits to the data
    ax.ignore_existing_data_limits = True
    for line in ax.lines:
        ax.update_datalim(line.get_xydata())
    ax.update_datalim(path.vertices)
    ax.autoscale_view()
    return path
