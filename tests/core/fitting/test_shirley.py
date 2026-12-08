import numpy as np
import pint_xarray
import pytest
import xarray as xr

import peaks  # noqa: F401  registers the accessors
from peaks.core.fitting.models import _shirley_bg

ureg = pint_xarray.unit_registry


def _peak_on_shirley_step(step_to_peak, n=401, peak=10.0, y_end=2.0):
    """Gaussian peak on a step proportional to the peak area to the right of each point.

    For this spectrum the self-consistent Shirley background is known exactly:
    y_end + step * (peak area right of x) / (total peak area), with areas taken by the trapezoid rule.
    """
    x = np.linspace(0, 10, n)
    gaussian = peak * np.exp(-0.5 * ((x - 5) / 0.6) ** 2)
    seg = 0.5 * (gaussian[:-1] + gaussian[1:])
    area_right = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    step = step_to_peak * peak
    background = y_end + step * area_right / area_right[0]
    return x, gaussian + background, background, step


@pytest.mark.parametrize("step_to_peak", [0.1, 0.5, 1.0])
def test_shirley_bg_matches_analytic_background(step_to_peak):
    _, data, expected, step = _peak_on_shirley_step(step_to_peak)
    result = _shirley_bg(data)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6 * step)


@pytest.mark.parametrize("step_to_peak", [0.1, 0.5])
def test_shirley_bg_independent_of_axis_direction(step_to_peak):
    _, data, expected, step = _peak_on_shirley_step(step_to_peak)
    result = _shirley_bg(data[::-1].copy())
    np.testing.assert_allclose(result, expected[::-1], rtol=0, atol=1e-6 * step)


@pytest.mark.parametrize("step_to_peak", [0.1, 0.5])
def test_bgs_shirley_leaves_pure_peak(step_to_peak):
    x, data, expected, step = _peak_on_shirley_step(step_to_peak)
    da = xr.DataArray(
        np.tile(data, (3, 1)),
        dims=("theta_par", "eV"),
        coords={"theta_par": [-1.0, 0.0, 1.0], "eV": 100 + x},
    ).pint.quantify("count")
    result = da.bgs("Shirley")
    np.testing.assert_allclose(
        result.pint.dequantify().values,
        np.tile(data - expected, (3, 1)),
        rtol=0,
        atol=1e-6 * step,
    )
