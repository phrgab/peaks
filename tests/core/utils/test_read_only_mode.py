"""Strict read-only mode (``pks.opts.data.read_only``)."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import peaks as pks
from peaks.core.utils.misc import freeze

SAVED = sorted(Path(__file__).parents[1].glob("fileIO/saved_files/*/disp.nc"))[-1]


@pytest.fixture
def strict():
    with pks.opts as opts:
        opts.data.read_only = True
        yield


def _da():
    da = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("eV", "theta_par"),
        coords={"eV": [-0.2, -0.1, 0.0], "theta_par": np.arange(4.0)},
    ).pint.quantify(eV="eV", theta_par="deg")
    return da


def _raises(change):
    with pytest.raises(ValueError, match="read-only"):
        change()


def test_option_is_off_by_default_and_restored():
    assert pks.opts.data.read_only is False
    with pks.opts as opts:
        opts.data.read_only = True
        assert pks.opts.data.read_only
    assert pks.opts.data.read_only is False
    with pytest.raises(TypeError):
        pks.opts.data.read_only = 1


def test_default_mode_leaves_loaded_data_and_results_writable():
    da = pks.load(SAVED)
    result = da.norm()
    da /= 2
    result /= 2


def test_loaded_data_are_read_only(strict):
    da = pks.load(SAVED)
    _raises(lambda: da.__itruediv__(2))
    copied = da.copy()
    copied /= 2  # a copy is the user's own


def test_accessor_results_are_read_only_but_new_arithmetic_is_not(strict):
    da = _da()
    result = da.norm()
    _raises(lambda: result.__itruediv__(2))
    _raises(lambda: da.EDC(0, 1).__itruediv__(2))
    scaled = result / 2  # arithmetic makes new, writable data
    scaled /= 2
    da /= 2  # data the user made themselves stay writable until shared


def test_sharing_freezes_both_sides(strict):
    da = _da()
    expected = da.copy(deep=True)
    shared = da.history.assign("x")
    _raises(lambda: da.__itruediv__(2))  # editing the input would change ``shared``
    _raises(lambda: shared.__itruediv__(2))
    np.testing.assert_array_equal(shared.values, expected.values)


def test_datatree_accessor_results_are_read_only(strict):
    tree = xr.DataTree.from_dict({"a": _da().to_dataset(name="data")})
    result = tree.norm()
    _raises(lambda: result["a"].data.__itruediv__(2))


def test_freeze_does_not_copy_and_leaves_dask_alone():
    da = _da()
    frozen_view = freeze(da.copy(deep=False))
    assert np.shares_memory(frozen_view.values, da.values)
    assert da.values.flags.writeable
    lazy = xr.DataArray(np.arange(4.0), dims="x").chunk()
    freeze(lazy)
    lazy /= 2  # dask data are copy-on-write already


def test_tool_results_are_read_only_views_of_writable_arrays(strict):
    # Libraries such as holoviews make their own views writable again, which numpy refuses
    # if the underlying array was frozen in place.
    result = _da().bin_spectra(2)
    base = getattr(result.variable._data, "magnitude", result.variable._data).base
    assert not result.values.flags.writeable
    assert base is not None and base.flags.writeable


def _registered_tools():
    import importlib

    from peaks.core.accessors import (
        dataarray_accessors,
        dataset_accessors,
        datatree_accessors,
    )

    lists = [
        dataarray_accessors.functions_to_register,
        dataset_accessors.functions_to_register,
        datatree_accessors.functions_to_register_for_direct_accessor,
        datatree_accessors.functions_to_register_for_iterable_accessor,
        {"time_resolved.data_select": ["mean", "static", "diff"]},
        {
            "time_resolved.utils": [
                "set_t0",
                "set_t0_like",
                "assign_t0",
                "assign_t0_like",
            ]
        },
    ]
    for registered in lists:
        for module, names in registered.items():
            full = module if module.startswith("peaks.") else f"peaks.core.{module}"
            if module.startswith("time_resolved"):
                full = f"peaks.{module}"
            for name in names:
                yield full, name, getattr(importlib.import_module(full), name)
    for name, module in dataarray_accessors.ml_functions.items():
        pytest.importorskip("sklearn")
        yield module, name, getattr(importlib.import_module(module), name)


def test_every_tool_returns_read_only_results_in_strict_mode():
    unwrapped = [
        f"{module}.{name}"
        for module, name, func in _registered_tools()
        if not getattr(func, "_peaks_read_only_result", False)
    ]
    assert not unwrapped, f"add @read_only_result to {unwrapped}"


def test_tools_called_as_functions_return_read_only_results(strict):
    from peaks.core.process.tools import norm

    da = _da()
    result = norm(da)
    view = result.isel(eV=0)
    _raises(lambda: result.__itruediv__(2))  # so ``view`` cannot change either
    np.testing.assert_array_equal(view.values, norm(_da()).isel(eV=0).values)


def test_containers_of_results_are_read_only():
    a, b = _da(), _da()
    freeze((a, [b]))
    assert not a.values.flags.writeable and not b.values.flags.writeable


def test_assign_methods_freeze_both_sides(strict):
    da = pks.load(SAVED).copy()  # the user's own, writable copy
    corrected = da.metadata.assign_EF_correction(16.8)
    _raises(lambda: corrected.__itruediv__(2))
    _raises(lambda: da.__itruediv__(2))  # would also change ``corrected``
