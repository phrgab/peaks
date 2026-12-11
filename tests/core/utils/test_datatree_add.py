import numpy as np
import pytest
import xarray as xr

import peaks  # noqa: F401  (registers the DataTree accessors)


def _tree(name):
    da = xr.DataArray(np.zeros((2, 3)), dims=("eV", "theta_par"), name="data")
    return xr.DataTree.from_dict({"scan": da.to_dataset()}, name=name)


def test_add_a_tree_as_a_group_keeps_the_source_tree_name():
    dt, source = _tree("root"), _tree("orig")
    with pytest.warns(FutureWarning, match="assign_data"):
        dt.add(source, name="group")
    assert source.name == "orig"
    assert "group" in dt.children and "scan" in dt["group"].children
