from unittest.mock import patch

import matplotlib
import numpy as np
import pint_xarray
import pytest
import xarray as xr
from scipy.ndimage import gaussian_filter1d

import peaks  # noqa: F401  (registers the accessors)
from peaks.core.fitting.fit_functions import _linear_dos_fermi
from peaks.core.metadata.base_metadata_models import TemperatureMetadataModel

matplotlib.use("Agg")  # suppress plots
ureg = pint_xarray.unit_registry

TRUE_SIGMA = 0.003  # eV
TRUE_T = 60  # K


def _gold_edge(temperature=None, n_angles=None):
    """Synthetic Fermi edge at TRUE_T, Gaussian broadened by TRUE_SIGMA."""
    eV = np.linspace(-0.1, 0.1, 401)  # 0.5 meV step
    edge = _linear_dos_fermi(eV, 0.0, TRUE_T, -1.0, 100.0, 0.0, 5.0)
    edge = gaussian_filter1d(edge, TRUE_SIGMA / (eV[1] - eV[0]))
    if n_angles is None:
        da = xr.DataArray(edge, dims=["eV"], coords={"eV": eV})
    else:
        da = xr.DataArray(
            np.tile(edge, (n_angles, 1)).T,
            dims=["eV", "theta_par"],
            coords={"eV": eV, "theta_par": np.linspace(-5, 5, n_angles)},
        )
    if temperature is not None:
        da.attrs["_temperature"] = TemperatureMetadataModel(sample=temperature)
    return da


def test_fit_gold_uses_metadata_temperature():
    with patch("peaks.core.fitting.models.analysis_warning") as warn:
        result = _gold_edge(temperature=TRUE_T * ureg.K).fit_gold()
    warn.assert_not_called()
    assert float(result["T"]) == pytest.approx(TRUE_T)
    assert float(result["sigma_conv"]) == pytest.approx(TRUE_SIGMA, rel=0.05)


def test_fit_gold_warns_and_defaults_without_temperature():
    with patch("peaks.core.fitting.models.analysis_warning") as warn:
        result = _gold_edge().fit_gold()
    warn.assert_called_once()
    assert float(result["T"]) == pytest.approx(10)


def test_fit_gold_explicit_T_overrides_without_warning():
    with patch("peaks.core.fitting.models.analysis_warning") as warn:
        result = _gold_edge().fit_gold(T=TRUE_T)
    warn.assert_not_called()
    assert float(result["T"]) == pytest.approx(TRUE_T)


def test_fit_gold_unknown_EF_correction_type():
    with pytest.raises(ValueError, match="EF_correction_type"):
        _gold_edge(n_angles=3).fit_gold(EF_correction_type="poly7")
