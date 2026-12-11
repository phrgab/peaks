import numpy as np
import pint_xarray
import pytest
import xarray as xr

from peaks.core.metadata.base_metadata_models import (
    ARPESCalibrationModel,
    PhotonMetadataModel,
)
from peaks.core.process import k_conversion as kc
from peaks.core.process.fermi_level_correction import _add_estimated_hv, _get_wf
from peaks.core.utils.sample_data import ExampleData

ureg = pint_xarray.unit_registry


@pytest.mark.parametrize(
    "EF, hv_expected",
    [(16.8, 21.2182), (1.5, 6.05), (6.5, 10.897), (30.0, 34.4)],
)
def test_get_wf_estimates_missing_hv(EF, hv_expected):
    # Fake dispersion with no photon energy in its metadata
    da = xr.DataArray(
        np.ones((5, 4)),
        dims=("eV", "theta_par"),
        coords={"eV": np.linspace(EF - 0.2, EF + 0.2, 5), "theta_par": np.arange(4.0)},
    ).pint.quantify(eV="eV", theta_par="deg")
    da.attrs["_photon"] = PhotonMetadataModel()
    da.attrs["_calibration"] = ARPESCalibrationModel(EF_correction=EF)

    out = _add_estimated_hv(da)
    wf = _get_wf(out)

    assert wf == pytest.approx(hv_expected - EF)
    assert out.metadata.photon.hv.to("eV").magnitude == pytest.approx(hv_expected)
    assert da.metadata.photon.hv is None  # the input is not changed


def test_add_estimated_hv_keeps_existing_hv():
    # The existing-value check never matched, so a recorded hv would have been overwritten by an estimate
    da = xr.DataArray(
        np.ones((5, 4)),
        dims=("eV", "theta_par"),
        coords={"eV": np.linspace(16.6, 17.0, 5), "theta_par": np.arange(4.0)},
    ).pint.quantify(eV="eV", theta_par="deg")
    da.attrs["_photon"] = PhotonMetadataModel(hv=21.2 * ureg.eV)
    da.attrs["_calibration"] = ARPESCalibrationModel(EF_correction=16.8)

    assert _add_estimated_hv(da) is da
    assert da.metadata.photon.hv.to("eV").magnitude == pytest.approx(21.2)
    assert _get_wf(da) == pytest.approx(21.2 - 16.8)


def _history(da):
    return [str(record.record) for record in da.attrs["_analysis_history"].records]


@pytest.mark.parametrize("blank_hv", [True, False])
def test_k_convert_estimates_stay_off_the_original_data(blank_hv):
    data = ExampleData.dispersion()
    if blank_hv:
        data.attrs["_photon"].hv = None
    hv_before = data.metadata.photon.hv
    assert data.metadata.calibration.EF_correction is None
    n_records = len(_history(data))

    out = data.k_convert(quiet=True)

    # The estimates are stored on the output only
    assert data.metadata.photon.hv == hv_before
    assert data.metadata.calibration.EF_correction is None
    assert len(_history(data)) == n_records
    assert out.metadata.photon.hv is not None
    assert out.metadata.calibration.EF_correction is not None


@pytest.mark.parametrize("EF_set", [True, False])
def test_k_convert_shares_no_metadata_with_the_input(monkeypatch, EF_set):
    # k_convert writes estimates to the metadata of its working copy of the data, so in-place
    # edits there or on the output must not reach the input
    data = ExampleData.dispersion()
    if EF_set:
        data = data.metadata.assign_EF_correction(data.estimate_EF())
    values = data.pint.magnitude.copy()
    working = []
    get_wf = kc._get_wf
    monkeypatch.setattr(kc, "_get_wf", lambda da: working.append(da) or get_wf(da))

    out = kc.k_convert(data, quiet=True)

    np.testing.assert_array_equal(data.pint.magnitude, values)
    for key, value in data.attrs.items():
        assert working[0].attrs[key] is not value, key
        assert out.attrs[key] is not value, key


def test_estimated_hv_leaves_single_history_record():
    data = ExampleData.dispersion()
    data.attrs["_photon"].hv = None

    out = data.k_convert(quiet=True)

    hv_records = [
        record for record in _history(out)[len(_history(data)) :] if "hv" in record
    ]
    assert len(hv_records) == 1
    assert hv_records[0].startswith("hv set from automatic estimation")
    assert ".." not in hv_records[0]


def test_estimated_EF_leaves_single_history_record():
    data = ExampleData.dispersion()
    assert data.metadata.calibration.EF_correction is None

    out = data.k_convert(quiet=True)

    EF_records = [
        record
        for record in _history(out)[len(_history(data)) :]
        if "EF_correction" in record
    ]
    assert len(EF_records) == 1
    assert EF_records[0].startswith("EF_correction set from automatic estimation")


def test_estimated_EF_cached_for_lazy_data_only():
    import dask

    from peaks.core.process import fermi_level_correction as flc

    flc._estimated_EF_cache.clear()
    computes = []

    def counting_scheduler(*args, **kwargs):
        computes.append(1)
        return dask.get(*args, **kwargs)

    disp = ExampleData.dispersion()
    disp.attrs["_calibration"] = ARPESCalibrationModel()  # no EF correction set
    lazy = disp.chunk()
    with dask.config.set(scheduler=counting_scheduler):
        first = flc._add_estimated_EF(lazy)
        n_first = len(computes)
        second = flc._add_estimated_EF(lazy)
    assert n_first > 0 and len(computes) == n_first  # the file is only read once
    assert first.metadata.calibration.EF_correction == pytest.approx(
        flc._add_estimated_EF(disp).metadata.calibration.EF_correction
    )
    assert (
        second.metadata.calibration.EF_correction
        == first.metadata.calibration.EF_correction
    )
    assert lazy.metadata.calibration.EF_correction is None  # cached, not written back
    assert len(flc._estimated_EF_cache) == 1  # in-memory data are not cached
