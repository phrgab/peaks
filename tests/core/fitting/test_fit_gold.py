from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pint_xarray
import pytest
import xarray as xr
from scipy.ndimage import gaussian_filter1d

import peaks  # noqa: F401  (registers the accessors)
from peaks.core.fitting.fit_functions import _linear_dos_fermi
from peaks.core.fitting.models import (
    FermiFunctionModel,
    LinearDosFermiModel,
    _get_sample_temperature,
)
from peaks.core.metadata.base_metadata_models import TemperatureMetadataModel

matplotlib.use("Agg")  # suppress plots
ureg = pint_xarray.unit_registry

TRUE_SIGMA = 0.003  # eV
TRUE_T = 60  # K


@pytest.fixture(autouse=True)
def _no_plot_windows():
    """fit_gold calls plt.show(), which warns under the non-interactive Agg backend."""
    with patch("peaks.core.fitting.fit.plt.show"):
        yield
    plt.close("all")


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


def _with_sample_temperature(value):
    da = xr.DataArray(np.zeros(3), dims=["eV"], coords={"eV": [0.0, 0.1, 0.2]})
    # model_construct: store the raw value as a loader might, without validation
    da.attrs["_temperature"] = TemperatureMetadataModel.model_construct(sample=value)
    return da


@pytest.mark.parametrize(
    "value, expected, warns",
    [
        (None, 10, True),
        (60 * ureg.K, 60, False),
        (ureg.Quantity(np.array([77.0]), "K"), 77, False),
        (ureg.Quantity(-213.15, "degC"), 60, False),
        (np.array([50.0]), 50, True),
        (30.0, 30, True),
        (ureg.Quantity(300.0, ""), 300, True),
        ("300", 300, True),
    ],
)
def test_get_sample_temperature_values(value, expected, warns):
    with patch("peaks.core.fitting.models.analysis_warning") as warn:
        T = _get_sample_temperature(_with_sample_temperature(value))
    assert T == pytest.approx(expected)
    assert warn.called == warns


@pytest.mark.parametrize(
    "value, match",
    [
        (ureg.Quantity(np.array([10.0, 20.0]), "K"), "holds 2 sample temperature"),
        (ureg.Quantity(5.0, "eV"), "cannot be converted to K"),
        ("10:1:20", "not a single number"),
        (np.nan * ureg.K, "not a valid temperature"),
        (-5 * ureg.K, "not a valid temperature"),
    ],
)
def test_get_sample_temperature_errors(value, match):
    with pytest.raises(ValueError, match=match) as err:
        _get_sample_temperature(_with_sample_temperature(value))
    assert "T=..." in str(err.value)


@pytest.mark.parametrize("model_cls", [FermiFunctionModel, LinearDosFermiModel])
def test_explicit_T_bypasses_bad_metadata(model_cls):
    da = _gold_edge()
    da.attrs["_temperature"] = TemperatureMetadataModel.model_construct(
        sample=ureg.Quantity(5.0, "eV")
    )
    with patch("peaks.core.fitting.models.analysis_warning") as warn:
        params = model_cls().guess(da, T=TRUE_T)
    warn.assert_not_called()
    assert params["T"].value == pytest.approx(TRUE_T)


def test_fit_gold_explicit_T_bypasses_bad_metadata():
    da = _gold_edge(temperature=ureg.Quantity(np.array([10.0, 20.0]), "K"))
    result = da.fit_gold(T=TRUE_T)
    assert float(result["T"]) == pytest.approx(TRUE_T)


@pytest.mark.filterwarnings("ignore:EF_correction_type is deprecated:FutureWarning")
def test_fit_gold_unknown_EF_correction_type():
    with pytest.raises(ValueError, match="EF_correction_type"):
        _gold_edge(n_angles=3).fit_gold(EF_correction_type="poly7")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"EF_correction_order": 8},
        {"EF_correction_order": 2, "EF_correction_type": "linear"},
    ],
)
@pytest.mark.filterwarnings("ignore:EF_correction_type is deprecated:FutureWarning")
def test_fit_gold_bad_EF_correction_order(kwargs):
    with pytest.raises(ValueError, match="EF_correction_order"):
        _gold_edge(n_angles=3).fit_gold(**kwargs)


def test_fit_gold_EF_correction_order_matches_legacy_type():
    da = _gold_edge(n_angles=3)
    by_order = da.fit_gold(EF_correction_order=1).attrs["EF_correction"]
    assert set(by_order) == {"c0", "c1"}
    with pytest.warns(FutureWarning, match="EF_correction_order"):
        assert (
            da.fit_gold(EF_correction_type="linear").attrs["EF_correction"] == by_order
        )
    with pytest.warns(FutureWarning, match="EF_correction_order"):
        assert da.fit_gold("linear").attrs["EF_correction"] == by_order
    assert isinstance(da.fit_gold(EF_correction_order=0).attrs["EF_correction"], float)


def test_temperature_above_400K_is_not_clamped():
    da = _gold_edge()
    da.attrs["_temperature"] = TemperatureMetadataModel(sample=450 * ureg.K)
    assert LinearDosFermiModel().guess(da)["T"].value == pytest.approx(450)
    assert LinearDosFermiModel().guess(da, T=500)["T"].value == pytest.approx(500)


class TestFitGold:
    @pytest.mark.parametrize(
        "EF_correction_order, expected",
        [
            (
                4,
                {
                    "c0": 16.803629590704013,
                    "c1": 0.00022636528328194577,
                    "c2": -0.0002222775835049918,
                    "c3": -6.453745990279035e-07,
                    "c4": -1.380527081025937e-06,
                },
            ),
            (
                3,
                {
                    "c0": 16.804822069260307,
                    "c1": 0.00022636523093286966,
                    "c2": -0.00034106675111900375,
                    "c3": -6.453737296917145e-07,
                },
            ),
            (
                2,
                {
                    "c0": 16.804822069261,
                    "c1": 0.00018749217574237317,
                    "c2": -0.0003410667511398363,
                },
            ),
            (
                1,
                {"c0": 16.79340882215599, "c1": 0.00018749217555738323},
            ),
        ],
    )
    def test_fit_gold(self, poly_gold, EF_correction_order, expected):
        result = poly_gold.fit_gold(EF_correction_order=EF_correction_order)
        for order, value in expected.items():
            assert result.attrs["EF_correction"][order] == pytest.approx(value, rel=1e-5)

    def test_fit_gold_average(self, poly_gold):
        result = poly_gold.fit_gold(EF_correction_order=0)
        assert result.attrs["EF_correction"] == pytest.approx(
            16.79340882215599, rel=1e-5
        )
