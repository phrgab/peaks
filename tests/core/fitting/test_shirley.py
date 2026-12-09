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


def test_shirley_bg_independent_of_intensity_scale():
    # The convergence test is relative to the step, so counts in the millions take no more iterations
    _, data, expected, step = _peak_on_shirley_step(0.5)
    for scale in (1, 1e6):
        result = _shirley_bg(data * scale, max_iterations=15) / scale
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6 * step)


def test_shirley_bg_on_noise_raises_a_clear_error():
    # A step with no peak, in noise: the area above the background reaches zero and the iteration would diverge
    rng = np.random.default_rng(0)
    data = np.where(np.arange(200) < 100, 3.0, 2.0) + rng.normal(0, 0.5, 200)
    with pytest.raises(
        RuntimeError, match="little or no intensity above the background"
    ):
        _shirley_bg(data)


def test_shirley_bg_reports_max_iterations():
    _, data, _, _ = _peak_on_shirley_step(0.5)
    with pytest.raises(RuntimeError, match="did not converge in 1 iterations"):
        _shirley_bg(data, max_iterations=1)
