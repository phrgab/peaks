"""In-place API: the kept forms (set_*, metadata assignment, history.add, tr.set_t0) match their assign_*
counterparts without warning; the deprecated DataTree builders (dt.add, add_scan_group) warn, naming the
replacement and pointing at the caller."""

import warnings

import pytest
import xarray as xr

import peaks.time_resolved  # noqa: F401  (registers .tr)
from peaks.core.utils.sample_data import ExampleData


@pytest.fixture(scope="module")
def _disp():
    return ExampleData.dispersion()


@pytest.fixture
def disp(_disp):
    return _disp.copy()


def _tree(da):
    return xr.DataTree.from_dict({"a": da.to_dataset(name="data")})


CASES = {
    "set_EF_correction": (
        lambda d: d.metadata.set_EF_correction(16.8),
        lambda d: d.metadata.assign_EF_correction(16.8),
    ),
    "set_EF_correction_like": (
        lambda d: d.metadata.set_EF_correction_like(
            d.metadata.assign_EF_correction(16.8)
        ),
        lambda d: d.metadata.assign_EF_correction_like(
            d.metadata.assign_EF_correction(16.8)
        ),
    ),
    "set_normal_emission": (
        lambda d: d.metadata.set_normal_emission(theta_par=3),
        lambda d: d.metadata.assign_normal_emission(theta_par=3),
    ),
    "set_normal_emission_like": (
        lambda d: d.metadata.set_normal_emission_like(
            d.metadata.assign_normal_emission(theta_par=3)
        ),
        lambda d: d.metadata.assign_normal_emission_like(
            d.metadata.assign_normal_emission(theta_par=3)
        ),
    ),
    "metadata item =": (
        lambda d: setattr(d.metadata.photon, "hv", 50),
        lambda d: d.metadata.photon.assign(hv=50),
    ),
    "metadata.photon.set": (
        lambda d: d.metadata.photon.set("hv", 50),
        lambda d: d.metadata.photon.assign(hv=50),
    ),
    "metadata.photon(...)": (
        lambda d: d.metadata.photon({"hv": 50}),
        lambda d: d.metadata.photon.assign(hv=50),
    ),
    "history.add": (
        lambda d: d.history.add("note"),
        lambda d: d.history.assign("note"),
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_in_place_call_matches_its_replacement_without_warning(disp, case):
    in_place, assign = CASES[case]
    expected = assign(disp)
    n_records = len(disp.attrs["_analysis_history"].records)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        in_place(disp)
    for key in ("_calibration", "_manipulator", "_photon"):
        assert disp.attrs.get(key) == expected.attrs.get(key)
    assert len(disp.attrs["_analysis_history"].records) == n_records + 1


def test_set_t0_matches_assign_t0():
    tr = ExampleData.tr_arpes()
    expected = tr.tr.assign_t0(0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        tr.tr.set_t0(0.1)
        other = ExampleData.tr_arpes()
        other.tr.set_t0_like(tr)
    assert tr.metadata.pump.t0_position == expected.metadata.pump.t0_position
    assert other.metadata.pump.t0_position == expected.metadata.pump.t0_position


def test_tree_metadata_in_place_calls_do_not_warn(disp):
    dt = _tree(disp)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        dt.metadata(photon={"hv": 50})
        dt.metadata.set_EF_correction(16.8)
        dt.metadata.set_EF_correction_like(disp.metadata.assign_EF_correction(16.8))
        dt.metadata.set_normal_emission_like(disp)
    assert dt["a"].data.metadata.get_EF_correction() == 16.8


def test_tree_builders_in_place_warn(disp):
    dt = _tree(disp)
    with pytest.warns(FutureWarning, match="assign_scan_group") as record:
        dt.add_scan_group("group")
    assert record[0].filename == __file__  # attributed to the caller's line
    assert "Use `" in str(record[0].message)
    with pytest.warns(FutureWarning, match="assign_data"):
        dt.add(disp, name="b")
    assert {"a", "b", "group"} <= set(dt.children)


def test_assign_scan_group_returns_a_new_tree(disp):
    dt = _tree(disp)
    new = dt.assign_scan_group("group")
    assert "group" in new.children and "group" not in dt.children
    with pytest.raises(ValueError, match="already exists"):
        new.assign_scan_group("group")
