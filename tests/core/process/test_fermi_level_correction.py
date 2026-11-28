import numpy as np
import pint_xarray
import pytest
import xarray as xr

from peaks.core.metadata.base_metadata_models import (
    ARPESCalibrationModel,
    PhotonMetadataModel,
)
from peaks.core.process.fermi_level_correction import _get_wf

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

    wf = _get_wf(da)  # used to crash: _add_estimated_hv returned None

    assert wf == pytest.approx(hv_expected - EF)
    assert da.metadata.photon.hv.to("eV").magnitude == pytest.approx(hv_expected)
