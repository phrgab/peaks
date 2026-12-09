"""`dt.assign_data` returns a new DataTree and leaves the original, and what was added, unchanged."""

import numpy as np

from peaks.core.utils.datatree_utils import _dataarrays_to_datatree
from peaks.core.utils.sample_data import ExampleData


def test_assign_data_leaves_inputs_unchanged():
    disp = ExampleData.dispersion()
    dt = _dataarrays_to_datatree([disp], names=["a"])
    other = _dataarrays_to_datatree([disp], names=["c"])

    new = dt.assign_data(disp, name="b")
    assert set(new) == {"a", "b"}
    assert set(dt) == {"a"}
    assert np.shares_memory(new["b"].get_DataArray().data.magnitude, disp.data.magnitude)

    newer = new.assign_data(other, name="group")
    assert set(newer) == {"a", "b", "group"}
    assert set(new) == {"a", "b"}
    assert other.name != "group"

    assert set(dt.assign_data(other, add_at_root=True)) == {"a", "c"}
    assert set(dt) == {"a"}
