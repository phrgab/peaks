"""Metadata and history edits on a derived array (slice, result, saved copy) must not reach its parent."""

import numpy as np
import pytest
import xarray as xr

from peaks.core.metadata.metadata_methods import compare_metadata
from peaks.core.utils.datatree_utils import _dataarrays_to_datatree
from peaks.core.utils.sample_data import ExampleData


@pytest.fixture(scope="session")
def _disp():
    return ExampleData.dispersion()


@pytest.fixture
def disp(_disp):
    return _disp.copy()


def _n_hist(da):
    return len(da.attrs["_analysis_history"].records)


def _model_ids(da):
    return {k: id(v) for k, v in da.attrs.items()}


def test_H1_metadata_setter_on_slice(disp):
    hv, n = disp.metadata.photon.hv, _n_hist(disp)
    cut = disp.isel(theta_par=slice(0, 10))
    cut.metadata.photon.hv = 50
    cut.metadata.manipulator({"polar": {"reference_value": 1}})
    assert cut.metadata.photon.hv.magnitude == 50
    assert disp.metadata.photon.hv == hv
    assert disp.metadata.manipulator.polar.reference_value is None
    assert _n_hist(disp) == n


def test_H2_set_EF_correction_on_result(disp):
    dos = disp.DOS()
    dos.metadata.set_EF_correction(12.34)
    assert dos.metadata.get_EF_correction() == 12.34
    assert disp.metadata.get_EF_correction() is None


def test_H3_history_add_on_result(disp):
    n = _n_hist(disp)
    r = disp.drop_nan_borders()
    r.history.add("child note")
    assert _n_hist(r) == n + 1
    assert _n_hist(disp) == n


def test_H4_save_leaves_caller_and_parent_unchanged(disp, tmp_path):
    n, ids = _n_hist(disp), _model_ids(disp)
    cut = disp.isel(theta_par=slice(0, 10))
    cut_ids = _model_ids(cut)
    cut.save(str(tmp_path / "cut.nc"))
    assert _n_hist(disp) == n and _n_hist(cut) == n
    assert _model_ids(disp) == ids and _model_ids(cut) == cut_ids


def test_H4_failed_save_leaves_caller_unchanged(disp, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(xr.DataArray, "to_netcdf", fail)
    attrs = dict(disp.attrs)
    with pytest.raises(OSError):
        disp.save(str(tmp_path / "disp.nc"))
    assert disp.attrs == attrs


def test_H7_rotate_leaves_input_unchanged(disp):
    n, ids = _n_hist(disp), _model_ids(disp)
    disp.rotate(5)
    assert _n_hist(disp) == n
    assert _model_ids(disp) == ids


def test_H8_datatree_save_leaves_tree_unchanged(disp, tmp_path):
    dt = _dataarrays_to_datatree([disp, disp.isel(theta_par=slice(0, 10))])
    leaves = [node["data"] for node in dt.leaves]
    before = [(_n_hist(da), _model_ids(da)) for da in leaves]
    dt.save(str(tmp_path / "dt.zarr"))
    assert [
        (_n_hist(node["data"]), _model_ids(node["data"])) for node in dt.leaves
    ] == before


def test_datatree_set_EF_correction_still_updates_tree(disp):
    dt = _dataarrays_to_datatree([disp, disp.isel(theta_par=slice(0, 10))])
    dt.metadata.set_EF_correction(16.8)
    assert all(node["data"].metadata.get_EF_correction() == 16.8 for node in dt.leaves)
    assert disp.metadata.get_EF_correction() is None


def test_assign_EF_correction(disp):
    n = _n_hist(disp)
    out = disp.metadata.assign_EF_correction({"c0": 16.8, "c1": 0.001})
    assert out.metadata.get_EF_correction() == {"c0": 16.8, "c1": 0.001}
    assert _n_hist(out) == n + 1
    assert disp.metadata.get_EF_correction() is None and _n_hist(disp) == n
    assert np.shares_memory(out.data.magnitude, disp.data.magnitude)


def test_assign_EF_correction_like(disp):
    ref = disp.metadata.assign_EF_correction(16.8)
    out = disp.metadata.assign_EF_correction_like(ref)
    assert out.metadata.get_EF_correction() == 16.8
    assert disp.metadata.get_EF_correction() is None


def test_assign_normal_emission(disp):
    n = _n_hist(disp)
    out = disp.metadata.assign_normal_emission(theta_par=3)
    expected = disp.copy()
    expected.metadata.set_normal_emission(theta_par=3)
    assert compare_metadata(out, expected) == {}
    assert compare_metadata(out, disp) != {}
    assert disp.metadata.manipulator.tilt.reference_value is None
    assert _n_hist(disp) == n


def test_assign_normal_emission_like(disp):
    ref = disp.metadata.assign_normal_emission(theta_par=3)
    ref_record = ref.history.get(-1)["record"]
    out = disp.metadata.assign_normal_emission_like(ref)
    assert compare_metadata(out, ref) == {}
    assert "set to match the reference values" in out.history.get(-1)["record"]
    assert ref.history.get(-1)["record"] == ref_record
    assert disp.metadata.manipulator.tilt.reference_value is None


@pytest.mark.parametrize(
    "op, expected",
    [
        (lambda d: d.norm(), lambda d: d / d.max()),
        (lambda d: d.norm("all"), lambda d: d / d.mean()),
        (lambda d: d.norm("eV"), lambda d: d / d.mean("eV")),
        (
            lambda d: d.norm(eV=slice(None, 16.6)),
            lambda d: d / d.sel(eV=slice(None, 16.6)).mean("eV"),
        ),
        (lambda d: d.bgs(0.5), lambda d: d - 0.5 * d.data.units),
        (lambda d: d.bgs("all"), lambda d: d - d.data.mean()),
        (lambda d: d.bgs("theta_par"), lambda d: d - d.mean("theta_par")),
        (
            lambda d: d.bgs(eV=slice(None, 16.6)),
            lambda d: d - d.sel(eV=slice(None, 16.6)).mean("eV"),
        ),
        (lambda d: d.bgs("Shirley"), None),
    ],
)
def test_norm_and_bgs_leave_input_unchanged(disp, op, expected):
    values, n = disp.values.copy(), _n_hist(disp)
    result = op(disp)
    np.testing.assert_array_equal(disp.values, values)
    assert _n_hist(disp) == n and _n_hist(result) == n + 1
    assert result.dtype == disp.dtype and result.dims == disp.dims
    if expected is not None:
        np.testing.assert_allclose(result.values, expected(disp).values, rtol=1e-6)


def test_held_metadata_items_follow_later_edits(disp):
    cal = disp.metadata.calibration
    scan = disp.metadata.analyser.scan
    disp.metadata.set_EF_correction(104.0)
    disp.metadata.analyser.scan.eV_type = "binding"
    assert cal.EF_correction == 104.0
    assert scan.eV_type == "binding"
    # an edit on a slice reaches neither the original nor items held from it
    disp.isel(eV=slice(0, 10)).metadata.set_EF_correction(50.0)
    assert cal.EF_correction == 104.0
