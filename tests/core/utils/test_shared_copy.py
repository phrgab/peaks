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


@pytest.mark.parametrize("units", [None, "count"])
def test_dask_data_stay_independent_both_ways(units):
    da = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y")).chunk({"x": 1})
    if units:
        da = da.pint.quantify(units)
    expected = da.copy(deep=True).compute()

    def edit_result(
        new,
    ):  # in place, in the ways that reach a shared Array or Quantity object
        new /= 3
        new[dict(x=0)] = 0 if units is None else da.pint.units * 0

    new = shared_copy(da)
    edit_result(new)
    xr.testing.assert_identical(da.compute(), expected)

    new = shared_copy(da)
    edit_result(da)  # and the other way round
    xr.testing.assert_identical(new.compute(), expected)


def test_history_decorator_passes_read_only_data():
    from peaks.core.metadata.history import update_history_decorator

    @update_history_decorator("edited in place")
    def bad_tool(data):
        data += 1
        return data

    da = _da()
    with pytest.raises(ValueError, match="read-only"):
        bad_tool(da)
    xr.testing.assert_identical(da, _da())
