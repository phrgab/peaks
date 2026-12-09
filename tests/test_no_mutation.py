"""No tool may change the data passed to it: not its values, coordinates, attrs or metadata.

Needed for reactive notebooks (marimo), where a cell must not change objects defined in other cells.
In-place API (`set_*`, `history.add`, ...) is deliberately excluded; its replacements (`assign_*`) are included.
"""

import numpy as np
import pytest
import xarray as xr

import peaks.time_resolved  # noqa: F401  (registers the .tr accessor)
from peaks.core.utils.sample_data import ExampleData


@pytest.fixture(scope="module")
def inputs():
    disp = ExampleData.dispersion()
    disp = disp.metadata.assign_EF_correction(disp.estimate_EF())
    return {
        "disp": disp,
        "edc": disp.EDC(0, 1),
        # one energy of the Fermi map, binned: rotate and sym_nfold are slow on the full cube
        "fs": ExampleData.FS().isel(eV=-60).bin_data(theta_par=4),
        "tr": ExampleData.tr_arpes(),
    }


# (input name, tool); each tool is called on a fresh view of the input
TOOLS = {
    "bin_data": ("disp", lambda d: d.bin_data(eV=2)),
    "bin_spectra": ("disp", lambda d: d.bin_spectra()),
    "smooth": ("disp", lambda d: d.smooth(eV=0.02)),
    "norm": ("disp", lambda d: d.norm()),
    "norm_dim": ("disp", lambda d: d.norm("eV")),
    "bgs": ("disp", lambda d: d.bgs("all")),
    "bgs_shirley": ("edc", lambda d: d.bgs("Shirley")),
    "k_convert": ("disp", lambda d: d.k_convert(quiet=True)),
    "estimate_EF": ("disp", lambda d: d.estimate_EF()),
    "MDC": ("disp", lambda d: d.MDC(16.7, 0.02)),
    "EDC": ("disp", lambda d: d.EDC(0, 1)),
    "DOS": ("disp", lambda d: d.DOS()),
    "deriv": ("disp", lambda d: d.deriv("eV")),
    "d2E": ("disp", lambda d: d.d2E()),
    "d2k": ("disp", lambda d: d.d2k()),
    "curvature": ("disp", lambda d: d.curvature(eV=1, theta_par=10)),
    "min_gradient": ("disp", lambda d: d.min_gradient(eV=0.05, theta_par=0.5)),
    "sym": ("disp", lambda d: d.sym(theta_par=0)),
    "estimate_sym_point": ("disp", lambda d: d.estimate_sym_point(dims="theta_par")),
    "drop_nan_borders": ("disp", lambda d: d.drop_nan_borders()),
    "quick_fit": ("edc", lambda d: d.quick_fit.linear()),
    "rotate": ("fs", lambda d: d.rotate(10)),
    "sym_nfold": ("fs", lambda d: d.sym_nfold(nfold=4)),
    "assign_EF_correction": ("disp", lambda d: d.metadata.assign_EF_correction(16.8)),
    "assign_normal_emission": (
        "disp",
        lambda d: d.metadata.assign_normal_emission(theta_par=1),
    ),
    "metadata_group_assign": ("disp", lambda d: d.metadata.photon.assign(hv=50)),
    "metadata_assign": ("disp", lambda d: d.metadata.assign(photon={"hv": 50})),
    "history_assign": ("disp", lambda d: d.history.assign("note")),
    "tr_mean": ("tr", lambda d: d.tr.mean()),
    "tr_static": ("tr", lambda d: d.tr.static()),
    "tr_diff": ("tr", lambda d: d.tr.diff()),
    "tr_assign_t0": ("tr", lambda d: d.tr.assign_t0(0.1)),
    "tr_assign_t0_zero": ("tr", lambda d: d.tr.assign_t0(0)),
    "DC": ("disp", lambda d: d.DC("theta_par", 0, 1)),
    "drop_zero_borders": ("disp", lambda d: d.drop_zero_borders()),
    "mask_data": (
        "disp",
        lambda d: d.mask_data({"theta_par": [-5, 5, 5], "eV": [16.5, 16.5, 16.8]}),
    ),
    "degrid": ("disp", lambda d: d.degrid()),
}


def _state(da):
    return {
        "values": np.asarray(da.pint.dequantify().values).copy(),
        "coords": {
            k: (np.asarray(v.values).copy(), dict(v.attrs)) for k, v in da.coords.items()
        },
        "attr_ids": {k: id(v) for k, v in da.attrs.items()},
        "attrs": {
            k: getattr(v, "model_dump_json", lambda v=v: repr(v))()
            for k, v in da.attrs.items()
        },
    }


@pytest.mark.parametrize("name", TOOLS)
def test_tool_leaves_its_input_unchanged(inputs, name):
    key, tool = TOOLS[name]
    da = inputs[key].copy(
        deep=False
    )  # what a user holds: its own attrs dict, shared models and data
    before = _state(da)
    tool(da)
    after = _state(da)
    np.testing.assert_array_equal(after["values"], before["values"])
    assert after["coords"].keys() == before["coords"].keys()
    for k, (vals, attrs) in before["coords"].items():
        np.testing.assert_array_equal(after["coords"][k][0], vals)
        assert after["coords"][k][1] == attrs, f"attrs of coordinate {k} changed"
    assert after["attr_ids"] == before["attr_ids"], (
        "an attrs entry was replaced on the input"
    )
    assert after["attrs"] == before["attrs"], "metadata was changed in place"


@pytest.mark.parametrize("name", TOOLS)
def test_tool_works_on_read_only_data(inputs, name):
    # Results of ``assign_*`` are read-only views; every tool must accept them, and give the same result
    from peaks.core.utils.misc import shared_copy

    key, tool = TOOLS[name]
    writable = inputs[key].copy(deep=True)
    read_only = shared_copy(writable)
    assert not _array(read_only).flags.writeable
    expected, result = tool(writable), tool(read_only)
    if isinstance(result, xr.DataArray):
        xr.testing.assert_allclose(result.pint.dequantify(), expected.pint.dequantify())


def _array(da):
    return getattr(da.data, "magnitude", da.data)


@pytest.mark.parametrize("name", TOOLS)
def test_in_place_arithmetic_on_the_result(inputs, name):
    # ``e1 = da.EDC(); e1 /= 3`` must work and leave ``da`` unchanged. Results that share the input's
    # data are read-only, so it raises for them instead; new data must stay writable.
    if name == "history_assign":
        pytest.xfail(
            "history.assign shares writable data: tools call it on their own new results"
        )
    key, tool = TOOLS[name]
    da = inputs[key].copy(deep=True)  # writable, as freshly loaded data are
    before = np.asarray(da.pint.dequantify().values).copy()
    result = tool(da)
    if not isinstance(result, xr.DataArray) or result.dtype.kind not in "fiuc":
        pytest.skip("result is not a numeric DataArray")
    shares = np.shares_memory(_array(result), _array(da))
    try:
        result /= 3
    except ValueError as e:
        assert "read-only" in str(e)
        assert shares, "a result that does not share the input's data is read-only"
    np.testing.assert_array_equal(np.asarray(da.pint.dequantify().values), before)


@pytest.mark.parametrize(
    "tool",
    [
        lambda d: d.metadata.set_EF_correction(16.8),
        lambda d: d.metadata.photon.set("hv", 50),
        lambda d: d.history.add("note"),
    ],
)
def test_the_check_catches_in_place_edits(inputs, tool):
    da = inputs["disp"].copy(deep=False)
    before = _state(da)
    tool(da)
    assert _state(da)["attrs"] != before["attrs"]
