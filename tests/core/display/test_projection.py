import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d import proj3d

from peaks.core.display._projection import view


@pytest.mark.parametrize(
    "azim, elev",
    [(-60, 30), (-60, 10), (30, 35), (135, 20), (-150, 60), (0, 0), (210, 45)],
)
def test_view_matches_matplotlib_ortho(azim, elev):
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, (3, 20))
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d", proj_type="ortho")
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    xs, ys, _ = proj3d.proj_transform(*pts, ax.get_proj())
    plt.close(fig)
    u, v = view(azim, elev)[0] @ pts
    # equal up to one shift per page axis and one uniform, positive scale
    A = np.zeros((40, 3))
    A[:20, 0], A[20:, 0], A[:20, 1], A[20:, 2] = u, v, 1, 1
    sol, *_ = np.linalg.lstsq(A, np.r_[xs, ys], rcond=None)
    assert sol[0] > 0
    np.testing.assert_allclose(A @ sol, np.r_[xs, ys], atol=1e-9)


def test_eye_is_towards_viewer():
    P, eye = view(-60, 30)
    np.testing.assert_allclose(P @ eye, 0, atol=1e-12)  # seen end-on
    assert eye[2] > 0
