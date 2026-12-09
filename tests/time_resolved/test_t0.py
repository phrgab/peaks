import pytest
import xarray as xr

import peaks.time_resolved  # noqa: F401  (registers the .tr accessor)
from peaks.core.utils.sample_data import ExampleData


@pytest.fixture(scope="module")
def tree():
    tr = ExampleData.tr_arpes()
    return xr.DataTree.from_dict({"a": tr.to_dataset(name="data")})


@pytest.mark.parametrize("name", ["set_t0", "set_t0_like"])
def test_set_t0_on_a_tree_raises_without_changing_it(tree, name):
    before = tree["a"].data.metadata.pump.t0_position
    arg = 0.1 if name == "set_t0" else tree["a"].data
    with pytest.raises(TypeError, match="assign_t0"):
        getattr(tree.tr, name)(arg)
    assert tree["a"].data.metadata.pump.t0_position == before


def test_assign_t0_on_a_tree_returns_a_new_tree(tree):
    before = tree["a"].data.metadata.pump.t0_position
    new = tree.tr.assign_t0(0.1)
    assert new["a"].data.metadata.pump.t0_position != before
    assert tree["a"].data.metadata.pump.t0_position == before
