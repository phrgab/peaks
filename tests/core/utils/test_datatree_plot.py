"""`.plot()` works on a DataTree node holding a single scan, and errors on a group of scans."""

import matplotlib
import pytest

from peaks.core.utils.datatree_utils import _dataarrays_to_datatree
from peaks.core.utils.sample_data import ExampleData

matplotlib.use("Agg")


def test_plot_single_scan_node_only():
    disp = ExampleData.dispersion().bin_data(eV=20, theta_par=20)
    dt = _dataarrays_to_datatree([disp, disp], names=["disp1", "disp2"])

    dt.disp1.plot()  # same as dt.disp1.data.plot()

    with pytest.raises(AttributeError, match="single scan"):
        dt.plot()
