import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

# ase is optional: the functions that need it raise _ASE_MISSING when called
try:
    import ase
    import ase.build
    import ase.dft.kpoints
    import ase.lattice
    from ase.dft.bz import bz_vertices
except ImportError:
    ase = None
_ASE_MISSING = (
    "The 'ase' package is required for this function. Please install peaks with the "
    "optional structure flag as `pip install 'peaks-arpes[structure]'`, or install ase "
    "directly with `pip install ase`."
)


def _get_atoms_cell_lattice(structure_or_lattice):
    """Get atoms, cell, and lattice from the given structure or lattice.

    Parameters
    ----------
    structure_or_lattice : ase.Atoms or ase.lattice.BravaisLattice
        Input structure or lattice object.

    Returns
    -------
    tuple(ase.Atoms, ase.cell.Cell, ase.lattice.BravaisLattice)
        Tuple containing the atoms, cell, and lattice.
    """
    if ase is None:
        raise ImportError(_ASE_MISSING)
    if isinstance(structure_or_lattice, ase.Atoms):
        atoms = structure_or_lattice
        lattice = structure_or_lattice.cell.get_bravais_lattice()
        cell = structure_or_lattice.cell
    elif isinstance(structure_or_lattice, ase.lattice.BravaisLattice):
        lattice = structure_or_lattice
        cell = lattice.tocell()
        atoms = ase.Atoms(cell=cell, pbc=True)
    else:
        raise ValueError(
            "Invalid input. Please provide an ase.Atoms or an ase.lattice.BravaisLattice\
 object."
        )

    return atoms, cell, lattice


def _get_special_points_inv_Ang(lattice):
    """
    Get the symmetry points for the Brillouin zone of the given lattice.

    Parameters
    ----------
    lattice : ase.lattice.BravaisLattice
        Input lattice object.

    Returns
    -------
    sym_points : dict
        Dictionary containing the symmetry points, with values in inverse Angstrom.
    """
    sym_points = lattice.get_special_points()
    sym_points_inv_Ang = {
        k: ase.dft.kpoints.kpoint_convert(lattice.tocell(), skpts_kc=v)
        for k, v in sym_points.items()
    }  # Convert to k in inv Angstrom

    return sym_points_inv_Ang


def _surface_lattice(atoms, surface):
    """Bravais lattice of the surface cell with Miller indices `surface` of `atoms`."""
    if not isinstance(surface, (tuple, list, np.ndarray)) or len(surface) != 3:
        raise ValueError(
            "Invalid input for surface orientation. Must be a tuple, list, or "
            "np.ndarray of length 3."
        )
    return ase.build.surface(atoms, surface, 1).cell.get_bravais_lattice()


def _rotation(rotate):
    """Rotation by `rotate` degrees about z, or by a rotation vector, as in plot_bz."""
    if isinstance(rotate, (float, int)):
        rotate = [0, 0, rotate]
    elif not isinstance(rotate, (list, tuple, np.ndarray)):
        raise ValueError("Invalid input for rotate. Must be a float, int, or list.")
    return Rotation.from_rotvec(rotate, degrees=True)


def sym_points(structure_or_lattice, surface=None, hv=None, rotate=0):
    """
    Get the symmetry points for the Brillouin zone of the given structure or lattice.

    Parameters
    ----------
    structure_or_lattice : ase.Atoms or ase.lattice.BravaisLattice
        Input structure or lattice object.
    surface : tuple | list | np.ndarray | None
        Surface orientation of the structure, optional (default=None --> bulk)
    hv : float | None
        Photon energy in eV, to be used to generate angle along slit for k-points
        Optional (default=None, no angle calculation)
    rotate : float | list
        Rotate the points by this angle in degrees about the z-axis, or by a rotation
        vector, as in :func:`peaks.bz.plotting.plot_bz`, so that they match a zone
        plotted with the same `rotate` (default=0)

    Returns
    -------
    sym_points : pandas.DataFrame
        DataFrame containing the symmetry points
    """
    atoms, cell, lattice = _get_atoms_cell_lattice(structure_or_lattice)

    if surface is not None:
        lattice = _surface_lattice(atoms, surface)

    points = _get_special_points_inv_Ang(lattice)
    k = _rotation(rotate).apply(np.array(list(points.values())))
    df = pd.DataFrame(k, index=list(points), columns=["k_x", "k_y", "k_z"])
    df["|k|"] = df.apply(np.linalg.norm, axis=1)
    if hv is not None:
        df[f"angle_along_slit @ {hv} eV"] = np.round(
            np.degrees(np.arcsin(df["|k|"] / (0.5123 * np.sqrt(hv - 4.5)))), 1
        )

    return df


def bz_corners(structure_or_lattice, surface=(0, 0, 1), rotate=0):
    """Corners of the surface Brillouin zone, in inv. Angstrom.

    The zone is calculated by ase (:func:`ase.dft.bz.bz_vertices`), in the same
    orientation as :func:`sym_points` and :func:`peaks.bz.plotting.plot_bz` with the
    same `surface` and `rotate`. Use it, for example, as the ``bz`` argument of
    ``plot_3d_stack`` or ``plot_cube``, or to draw the zone on a Fermi surface map with
    ``ax.fill(*bz_corners(...).T, fill=False)``.

    Parameters
    ----------
    structure_or_lattice : ase.Atoms or ase.lattice.BravaisLattice
        Input structure or lattice object.
    surface : tuple | list | np.ndarray
        Miller indices of the surface, with respect to the cell of
        `structure_or_lattice` (default=(0, 0, 1)).
    rotate : float
        Rotate the zone anticlockwise by this angle in degrees (default=0).

    Returns
    -------
    numpy.ndarray
        Corners (N, 2) as (k_x, k_y), going anticlockwise.
    """
    atoms, cell, lattice = _get_atoms_cell_lattice(structure_or_lattice)
    icell = _surface_lattice(atoms, surface).tocell().reciprocal()
    # ase returns the zone edges, each with its two corners
    corners = np.vstack([edge[0] for edge in bz_vertices(icell, dim=2)]) * 2 * np.pi
    corners = np.unique(np.round(_rotation(rotate).apply(corners)[:, :2], 9), axis=0)
    return corners[np.argsort(np.arctan2(corners[:, 1], corners[:, 0]))]
