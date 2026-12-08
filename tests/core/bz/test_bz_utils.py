import numpy as np
import pytest

from peaks.bz.utils import bz_corners, sym_points

try:
    from ase.build import bulk
    from ase.lattice import HEX
except ImportError:  # ase is optional (structure extra); CI installs only dev
    bulk = HEX = None
needs_ase = pytest.mark.skipif(HEX is None, reason="needs ase (structure extra)")


@needs_ase
def test_hexagonal_zone_corners_are_K():
    a = 2.83
    corners = bz_corners(HEX(a, 17.7))
    assert corners.shape == (6, 2)
    np.testing.assert_allclose(np.hypot(*corners.T), 4 * np.pi / (3 * a))
    # Corners along kx at rotate=0, and the K point of sym_points is one of them
    assert np.isclose(corners[:, 1], 0).sum() == 2
    K = sym_points(HEX(a, 17.7), surface=(0, 0, 1)).loc["K", ["k_x", "k_y"]]
    assert np.isclose(corners, K.to_numpy(float)).all(1).any()


@needs_ase
def test_square_zone_and_rotate_match_sym_points():
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    corners = bz_corners(cu, rotate=30)
    pts = sym_points(cu, surface=(0, 0, 1), rotate=30)
    assert corners.shape == (4, 2)
    M = pts.loc["M", ["k_x", "k_y"]].to_numpy(float)
    assert np.isclose(corners, M).all(1).any()
    np.testing.assert_allclose(pts["|k|"], sym_points(cu, surface=(0, 0, 1))["|k|"])


@needs_ase
def test_invalid_surface():
    with pytest.raises(ValueError, match="surface orientation"):
        bz_corners(HEX(2.83, 17.7), surface=(0, 1))


@needs_ase
@pytest.mark.parametrize("rotate", [0, 25])
def test_corners_on_the_zone_plot_bz_draws(rotate):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from peaks.bz.plotting import plot_bz

    fig, ax = plt.subplots()
    plot_bz(HEX(2.83, 17.7), surface=(0, 0, 1), rotate=rotate, ax=ax)
    drawn = np.vstack([line.get_xydata() for line in ax.lines])
    for corner in bz_corners(HEX(2.83, 17.7), rotate=rotate):
        assert np.isclose(drawn, corner).all(1).any()
    plt.close(fig)


def test_import_without_ase():
    # The modules import without ase (or trimesh); functions needing them say so
    import subprocess
    import sys

    code = (
        "import sys\n"
        "sys.modules['ase'] = sys.modules['trimesh'] = None\n"
        "import peaks.bz.plotting, peaks.bz.utils\n"
        "try:\n"
        "    peaks.bz.plotting.plot_bz(None)\n"
        "except ImportError as e:\n"
        "    assert 'ase' in str(e)\n"
        "else:\n"
        "    raise AssertionError('no ImportError')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
