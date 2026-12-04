import dask.array
import numpy as np
import pint_xarray
import pytest
import xarray as xr

import peaks  # noqa: F401  (registers the accessors)

ureg = pint_xarray.unit_registry


def _delta_edc(step=0.01, n=101):
    # Delta function on a regular energy grid
    data = np.zeros(n)
    data[n // 2] = 1.0
    da = xr.DataArray(data, dims="eV", coords={"eV": step * (np.arange(n) - n // 2)})
    return da.pint.quantify("count", eV="eV")


def _fwhm(da):
    y = da.data.magnitude
    x = da.eV.data.magnitude if hasattr(da.eV.data, "magnitude") else da.eV.data
    return 2.35482005 * np.sqrt(np.sum(y * x**2) / np.sum(y))


@pytest.mark.parametrize("fwhm", [0.015, 0.025, 0.035, 0.05])
def test_smooth_applies_requested_fwhm(fwhm):
    # FWHMs of 1.5-5 px on a 10 meV grid, including non-integer pixel counts
    assert _fwhm(_delta_edc().smooth(eV=fwhm)) == pytest.approx(fwhm, rel=0.03)


def test_smooth_sub_pixel_fwhm_not_a_no_op():
    da = _delta_edc()
    assert not np.allclose(da.smooth(eV=0.004).data.magnitude, da.data.magnitude)


def test_min_gradient_uses_fractional_fwhm():
    # 1.5 px and 2 px FWHMs used to round to the same filter
    rng = np.random.default_rng(0)
    da = xr.DataArray(
        rng.random((30, 30)) + 1,
        dims=("eV", "theta_par"),
        coords={"eV": 0.01 * np.arange(30), "theta_par": 0.1 * np.arange(30)},
    ).pint.quantify("count", eV="eV", theta_par="deg")
    a = da.min_gradient(eV=0.015, theta_par=0.2).data.magnitude
    b = da.min_gradient(eV=0.02, theta_par=0.2).data.magnitude
    assert not np.allclose(a, b)


@pytest.mark.parametrize(
    "chunks",
    [
        {"x1": 3},  # chunked only along an axis that is not smoothed
        {
            "eV": 7,
            "theta_par": 11,
        },  # chunked along smoothed axes, smaller than the filter reach
        {"x1": 2, "eV": 25},
    ],
)
def test_smooth_lazy_matches_in_memory(chunks):
    rng = np.random.default_rng(0)
    da = xr.DataArray(
        rng.random((8, 60, 50), dtype=np.float32),
        dims=("x1", "eV", "theta_par"),
        coords={
            "x1": np.arange(8.0),
            "eV": 0.01 * np.arange(60),
            "theta_par": 0.2 * np.arange(50),
        },
    ).pint.quantify("count", eV="eV", theta_par="deg", x1="um")
    expected = da.smooth(eV=0.05, theta_par=1.0)
    lazy = da.pint.chunk(chunks).smooth(eV=0.05, theta_par=1.0)  # as lazily loaded data
    assert isinstance(lazy.data.magnitude, dask.array.Array)  # still lazy
    result = lazy.compute()
    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result.data.magnitude, expected.data.magnitude, rtol=1e-6, atol=1e-7
    )
