import numpy as np
import pytest
import xarray as xr

from peaks.core.utils.misc import shared_copy


def _da():
    return xr.DataArray(
        np.arange(4.0),
        dims="x",
        coords={"x": np.arange(4), "c": ("x", np.ones(4)), "s": 3.0},
    )


def test_data_and_non_index_coords_are_shared_and_read_only():
    da = _da()
    new = shared_copy(da)
    assert np.shares_memory(new.values, da.values)
    assert np.shares_memory(new.c.values, da.c.values)
    for change in (
        lambda n: n.__itruediv__(3),
        lambda n: n.coords["c"].__iadd__(1),
        lambda n: n.coords["s"].__iadd__(1),
    ):
        with pytest.raises(ValueError, match="read-only"):
            change(new)
    xr.testing.assert_identical(da, _da())
    da /= 2  # the input itself stays writable
    da.coords["c"] += 1


def test_dataset_variables_are_read_only():
    ds = xr.Dataset({"a": _da(), "b": 2 * _da()})
    new = shared_copy(ds)
    for name in ("a", "b", "c"):
        assert not new[name].values.flags.writeable
    assert ds.a.values.flags.writeable


@pytest.mark.parametrize("chunks", [None, {}])
def test_lazily_opened_data_are_not_loaded(tmp_path, chunks):
    path = tmp_path / "a.nc"
    xr.DataArray(np.arange(10.0), dims="x").to_netcdf(path)
    with xr.open_dataarray(path, chunks=chunks) as da:
        new = shared_copy(da)
        assert type(new.variable._data) is type(da.variable._data)
        np.testing.assert_array_equal(new.values, np.arange(10.0))
