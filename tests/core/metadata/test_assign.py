"""Non-mutating metadata API: `assign` returns updated data and leaves the original unchanged."""

import numpy as np
import pytest

from peaks.core.utils.datatree_utils import _dataarrays_to_datatree
from peaks.core.utils.sample_data import ExampleData


@pytest.fixture(scope="module")
def disp():
    return ExampleData.dispersion()


def _snapshot(da):
    return {
        k: getattr(v, "model_dump_json", lambda v=v: repr(v))()
        for k, v in da.attrs.items()
    }


def test_group_assign_returns_updated_copy(disp):
    before = _snapshot(disp)
    new = disp.metadata.photon.assign(hv=50)
    assert new.metadata.photon.hv.magnitude == 50
    assert new.metadata.photon.hv.units == disp.metadata.photon.hv.units  # units kept
    assert _snapshot(disp) == before
    assert np.shares_memory(
        new.data.magnitude, disp.data.magnitude
    )  # shared, not copied
    assert "hv" in str(new.history.get(-1)["record"])
    assert (
        len(new.attrs["_analysis_history"].records)
        == len(disp.attrs["_analysis_history"].records) + 1
    )


def test_nested_group_assign(disp):
    new = disp.metadata.manipulator.assign(polar={"reference_value": 1})
    assert new.metadata.manipulator.polar.reference_value.magnitude == 1
    assert disp.metadata.manipulator.polar.reference_value is None


def test_assign_several_groups(disp):
    before = _snapshot(disp)
    new = disp.metadata.assign(
        photon={"hv": 50}, manipulator={"polar": {"reference_value": 1}}
    )
    assert new.metadata.photon.hv.magnitude == 50
    assert new.metadata.manipulator.polar.reference_value.magnitude == 1
    assert _snapshot(disp) == before


def test_assign_rejects_unknown_group_and_non_dict(disp):
    with pytest.raises(AttributeError):
        disp.metadata.assign(not_a_group={"x": 1})
    with pytest.raises(TypeError, match="must be a dict"):
        disp.metadata.assign(photon=50)
    with pytest.raises(AttributeError):
        disp.metadata.photon.assign(not_a_field=1)


@pytest.fixture
def tree(disp):
    return _dataarrays_to_datatree([disp, disp.copy()], names=["a", "b"])


def test_tree_assign_EF_correction(tree):
    new = tree.metadata.assign_EF_correction(16.8)
    for name in ("a", "b"):
        assert new[name].data.metadata.get_EF_correction() == 16.8
        assert tree[name].data.metadata.get_EF_correction() != 16.8


def test_tree_assign_EF_correction_like(tree, disp):
    ref = disp.metadata.assign_EF_correction(16.9)
    new = tree.metadata.assign_EF_correction_like(ref)
    assert new["a"].data.metadata.get_EF_correction() == 16.9
    assert tree["a"].data.metadata.get_EF_correction() != 16.9


def test_tree_assign_normal_emission_like(tree, disp):
    ref = disp.metadata.manipulator.assign(polar={"reference_value": 2})
    new = tree.metadata.assign_normal_emission_like(ref)
    assert new["b"].data.metadata.manipulator.polar.reference_value.magnitude == 2
    assert tree["b"].data.metadata.manipulator.polar.reference_value is None


def test_tree_assign_groups(tree):
    new = tree.metadata.assign(photon={"hv": 50})
    assert new["a"].data.metadata.photon.hv.magnitude == 50
    assert tree["a"].data.metadata.photon.hv.magnitude != 50


def test_shared_data_is_read_only(disp):
    original = disp.copy(deep=True)
    before = original.values.copy()
    results = [
        original.metadata.photon.assign(hv=50),
        original.metadata.assign(photon={"hv": 50}),
        original.metadata.assign_EF_correction(16.8),
        _dataarrays_to_datatree([original], names=["a"])
        .assign_data(original, name="b")["b"]
        .get_DataArray(),
    ]
    for new in results:
        with pytest.raises(ValueError, match="read-only"):
            new /= 3
        np.testing.assert_allclose(
            (new / 3).values * 3, new.values, rtol=1e-6
        )  # out of place works
    np.testing.assert_array_equal(original.values, before)
    original /= 3  # the original itself stays writable


def test_tool_results_stay_writable(disp):
    e1 = disp.EDC(0, 1)
    e1 /= 3  # new data: in-place arithmetic works
    b = disp.bin_data(eV=2)
    b *= 2
