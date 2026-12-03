from unittest.mock import patch

import matplotlib
import numpy as np
import pint_xarray
import pytest
import xarray as xr

from peaks.core.fitting.fit import _estimate_EF  # type: ignore
from peaks.core.fitting.models import GaussianModel  # type: ignore
from peaks.core.utils.sample_data import ExampleData

matplotlib.use("Agg")  # suppress plots
ureg = pint_xarray.unit_registry


def _simulate_fake_scan(
    data,
    dims=("eV", "theta_par"),
    y=None,
    x=None,
    name="fake-scan",
    unit="count/s",
):
    from peaks.core.metadata.base_metadata_models import BaseScanMetadataModel

    coords = {}
    for i, dim in enumerate(dims):
        n_pts = data.shape[i]
        if dim == "eV":
            coords[dim] = y if y is not None else np.linspace(16.3, 16.8, n_pts)
        elif dim == "theta_par":
            coords[dim] = x if x is not None else np.linspace(-17, 17, n_pts)
        elif dim == "kx":
            coords[dim] = x if x is not None else np.linspace(-1.5, 1.5, n_pts)
        elif dim == "ky":
            coords[dim] = y if y is not None else np.linspace(-1.5, 1.5, n_pts)
        else:
            coords[dim] = np.arange(n_pts, dtype=float)
    da = xr.DataArray(data, dims=dims, coords=coords, name=name)
    da = da.pint.quantify(units=unit)
    if "eV" in dims:
        da["eV"].attrs["units"] = ureg.eV
    if "theta_par" in dims:
        da["theta_par"].attrs["units"] = ureg.deg
    if "kx" in dims:
        da["kx"].attrs["units"] = ureg.angstrom**-1
    if "ky" in dims:
        da["ky"].attrs["units"] = ureg.angstrom**-1
    da = da.history.assign("creating a fake scan for tests")
    da.attrs["_scan"] = BaseScanMetadataModel(
        name=name,
        filepath="/home/kinggroup/fake-scan.ext",
        loc="St Andrews",
        timestamp="2000-01-06 00:00:00",
    )
    return da


@pytest.fixture
def fake_disp():
    # A linear dispersion with Gaussian EDCs
    # The peak is centered at 16.55 eV and theta_par = 0, and has a width of 0.02 eV.
    eV = np.linspace(16.3, 16.8, 100)
    theta_par = np.linspace(-17, 17, 200)
    T, E = np.meshgrid(theta_par, eV)
    centres = 0.03 * T + 16.55
    values = 1000 * np.exp(-((E - centres) ** 2) / (2 * 0.02**2))
    rng = np.random.default_rng(seed=42)
    values += np.abs(
        rng.normal(0, 50, values.shape)
    )  # chunk in a wee bit of noise for robustness testing
    da = _simulate_fake_scan(values, y=eV, x=theta_par)
    return da


@pytest.fixture
def poly_gold():
    return ExampleData.gold_reference4().sel(
        eV=slice(16.4, 17), theta_par=slice(-10, 10)
    )


class TestFit:
    def test_fit_recovers_gaussian_centres(self, fake_disp):
        model = GaussianModel()
        params = model.make_params(center=16.55, sigma=0.02, height=1000)
        result = fake_disp.sel(theta_par=slice(-7, 7)).fit(
            model, params, independent_var="eV", sequential=True
        )
        fitted_centres = result["center"]
        expected_centres = 0.03 * fake_disp.theta_par.sel(theta_par=slice(-7, 7)) + 16.55
        np.testing.assert_allclose(
            fitted_centres.values, expected_centres.values, rtol=0.005
        )

    def test_fit_returns_stderr(self, fake_disp):
        model = GaussianModel()
        params = model.make_params(center=16.55, sigma=0.02, height=1000)
        result = fake_disp.sel(theta_par=slice(-7, 7)).fit(
            model, params, independent_var="eV", sequential=True
        )
        assert "sigma_stderr" in result.data_vars

    def test_fit_invalid_independent_var(self, fake_disp):
        model = GaussianModel()
        params = model.make_params(center=16.55, sigma=0.02, height=1000)
        with pytest.raises(
            ValueError, match="is not a valid dimension of the data array"
        ):
            fake_disp.fit(model, params, independent_var="whatever")

    def test_fit_2D_without_independent_var(self, fake_disp):
        model = GaussianModel()
        params = model.make_params(center=16.55, sigma=0.02, height=1000)
        with pytest.raises(
            ValueError,
            match="Please specify the independent variable using the",
        ):
            fake_disp.fit(model, params)


class TestFitStartAndPerSlice:
    @staticmethod
    def _band():
        # A Gaussian MDC peak dispersing strongly with energy
        eV = np.linspace(0, -0.4, 41)
        k = np.linspace(-1, 1, 201)
        # Not through 0 at a slice: leastsq can freeze a centre that lands on ~1e-13 there
        centres = 0.61 + 2 * eV
        values = np.exp(-((k[None] - centres[:, None]) ** 2) / (2 * 0.03**2))
        da = xr.DataArray(values, coords={"eV": eV, "k": k}, dims=("eV", "k"))
        return da, centres

    @staticmethod
    def _params(center):
        model = GaussianModel()
        return model, model.make_params(center=center, sigma=0.03, amplitude=0.075)

    def test_sequential_start_fits_outwards_in_data_order(self):
        da, centres = self._band()
        model, params = self._params(centres[20])
        result = da.fit(
            model, params, independent_var="k", sequential_start={"eV": da.eV[20]}
        )
        np.testing.assert_allclose(result.eV, da.eV)
        np.testing.assert_allclose(result["center"], centres, atol=1e-4)

    def test_reverse_returns_data_order(self):
        da, centres = self._band()
        model, params = self._params(centres[-1])
        result = da.fit(
            model, params, independent_var="k", reverse_sequential_fit_order=True
        )
        np.testing.assert_allclose(result.eV, da.eV)
        np.testing.assert_allclose(result["center"], centres, atol=1e-4)

    def test_sequential_start_errors(self):
        da, centres = self._band()
        model, params = self._params(centres[0])
        with pytest.raises(ValueError, match="keys among"):
            da.fit(model, params, independent_var="k", sequential_start={"k": 0})
        with pytest.raises(ValueError, match="not both"):
            da.fit(
                model,
                params,
                independent_var="k",
                sequential_start={"eV": 0},
                reverse_sequential_fit_order=True,
            )
        with pytest.raises(ValueError, match="only to a sequential fit"):
            da.fit(
                model,
                params,
                independent_var="k",
                sequential=False,
                sequential_start={"eV": 0},
            )

    def test_keyframe_params_per_slice_fit(self):
        from peaks.core.fitting.fit import keyframe_params

        da, centres = self._band()
        model, params = self._params(0)
        params["sigma"].set(min=0)
        keyframes = {
            float(da.eV[0]): {"center": centres[0]},
            float(da.eV[-1]): {"center": centres[-1]},
        }
        per_slice = keyframe_params(params, keyframes, da.eV)
        assert per_slice.dims == ("eV",)
        assert per_slice.values[20]["center"].value == pytest.approx(centres[20])
        assert per_slice.values[20]["sigma"].min == 0
        result = da.fit(model, per_slice, independent_var="k")
        np.testing.assert_allclose(result["center"], centres, atol=1e-4)

    def test_keyframes_extrapolate_within_bounds(self):
        from peaks.core.fitting.fit import keyframe_params

        da, centres = self._band()  # centres = 0.61 + 2 * eV: linear
        model, params = self._params(0)
        params["sigma"].set(min=0.01)
        keyframes = {  # inner slices only; sigma falls with eV
            -0.1: {"center": 0.41, "sigma": 0.05},
            -0.3: {"center": 0.01, "sigma": 0.03},
        }
        per_slice = keyframe_params(params, keyframes, da.eV)
        centre = [p["center"].value for p in per_slice.values]
        sigma = [p["sigma"].value for p in per_slice.values]
        np.testing.assert_allclose(centre, centres)  # extrapolated at both ends
        assert sigma[0] == pytest.approx(0.06)  # eV = 0: beyond the first keyframe
        assert sigma[-1] == pytest.approx(0.02)
        params["sigma"].set(min=0.025)
        per_slice = keyframe_params(params, keyframes, da.eV)
        assert per_slice.values[-1]["sigma"].value == 0.025  # kept within bounds

    def test_keyframes_across_a_map(self):
        from peaks.core.fitting.fit import keyframe_params

        x1, x2, k = np.arange(10.0), np.arange(0, 50.0, 5), np.linspace(0, 2, 201)
        centres = 0.5 + 0.05 * x1[:, None] + 0.01 * x2[None, :]
        values = np.exp(-((k - centres[..., None]) ** 2) / (2 * 0.05**2))
        da = xr.DataArray(
            values, coords={"x1": x1, "x2": x2, "k": k}, dims=("x1", "x2", "k")
        )
        model, params = self._params(0)
        params["sigma"].set(value=0.05)

        def centre(x1_, x2_):
            return {"center": 0.5 + 0.05 * x1_ + 0.01 * x2_}

        corners = {(a, b): centre(a, b) for a in (0, 9) for b in (0, 45)}
        per_position = keyframe_params(params, corners, [da.x1, da.x2])
        assert per_position.dims == ("x1", "x2")
        start = np.vectorize(lambda p: p["center"].value)(per_position.values)
        np.testing.assert_allclose(start, centres)  # linear: exact between keyframes
        assert per_position.values[3, 4]["sigma"].value == 0.05  # not keyframed
        result = da.fit(model, per_position, independent_var="k")
        np.testing.assert_allclose(result["center"], centres, atol=1e-4)

        # Inside three keyframes linear; outside them, the nearest keyframe's value
        three = {(0, 0): centre(0, 0), (9, 0): centre(9, 0), (0, 45): centre(0, 45)}
        start = np.vectorize(lambda p: p["center"].value)(
            keyframe_params(params, three, [da.x1, da.x2]).values
        )
        np.testing.assert_allclose(start[2, 3], centres[2, 3])
        assert start[9, 9] in [f["center"] for f in three.values()]
        # Two keyframes: along the line through them only (extrapolated), within bounds
        params["center"].set(max=1.0)
        two = {(2, 10): centre(2, 10), (6, 10): centre(6, 10)}
        start = np.vectorize(lambda p: p["center"].value)(
            keyframe_params(params, two, [da.x1, da.x2]).values
        )
        np.testing.assert_allclose(start, np.minimum(centres[:, [2]] + 0 * x2, 1.0))
        # One keyframe: the same everywhere
        one = keyframe_params(params, {(2, 10): {"center": 0.7}}, [da.x1, da.x2])
        assert {p["center"].value for p in one.values.flat} == {0.7}

    def test_failed_slices_are_nan(self):
        da, centres = self._band()
        da = da.where(da.eV > -0.355)  # last 5 slices all NaN: the fit raises for them
        model, params = self._params(centres[0])
        from peaks.core.fitting import fit as fit_module

        # Call the function directly: the accessor reloads the module, undoing the patch
        with patch.object(fit_module, "analysis_warning") as warn:
            result = fit_module.fit(da, model, params, independent_var="k")
        assert "failed for 5 of 41" in warn.call_args.args[0]
        assert np.isnan(result["center"][-5:]).all()
        np.testing.assert_allclose(result["center"][:-5], centres[:-5], atol=1e-4)
        assert result["fit_model"].values[-1] is None

    def test_method_least_squares_through_zero(self):
        # A band crossing 0 deg, masked by a polygon. leastsq can land the centre at ~1e-13
        # at the crossing, where it then freezes (its steps are relative to the value); that
        # depends on floating-point details, so only least_squares is checked here
        from peaks.core.fitting.models import ConstantModel

        theta = np.linspace(-10, 10, 201)
        eV = np.linspace(0, -0.4, 41)
        centres = 2 + 10 * eV

        def gauss(c):
            g = np.exp(-((theta[None] - c) ** 2) / (2 * 0.5**2))
            return g / (0.5 * np.sqrt(2 * np.pi))

        values = gauss(centres[:, None]) + gauss(-6 + 0 * eV[:, None]) + 0.1
        da = xr.DataArray(
            values, coords={"eV": eV, "theta_par": theta}, dims=("eV", "theta_par")
        )
        roi = {"theta_par": [0, 3, 0, -3], "eV": [-0.05, -0.05, -0.35, -0.35]}
        masked = da.mask_data(roi, return_integrated=False)
        model = ConstantModel(prefix="bg0_") + GaussianModel(prefix="p0_")
        model.nan_policy = "omit"
        params = model.make_params(
            bg0_c=0.1, p0_amplitude=1, p0_center=1.0, p0_sigma=0.5
        )
        result = masked.fit(
            model,
            params,
            independent_var="theta_par",
            sequential_start={"eV": -0.1},
            method="least_squares",
        )
        assert result["fit_model"].values[0].method == "least_squares"
        np.testing.assert_allclose(result["p0_center"], 2 + 10 * result.eV, atol=1e-3)

    def test_sequential_dim_for_more_dimensions(self):
        # (x, eV, k): a band moving 16 widths in eV, shifted at each x
        x, eV, k = np.arange(3.0), np.linspace(0, -0.4, 41), np.linspace(-1, 1, 201)
        centres = 0.6 + 2 * eV[None, :] + 0.05 * x[:, None]
        values = np.exp(-((k - centres[..., None]) ** 2) / (2 * 0.03**2))
        da = xr.DataArray(
            values, coords={"x": x, "eV": eV, "k": k}, dims=("x", "eV", "k")
        )
        model, params = self._params(centres[0, 20])
        result = da.fit(
            model,
            params,
            independent_var="k",
            sequential_dim="eV",
            sequential_start={"eV": eV[20]},
            method="least_squares",  # the band crosses k = 0 (see the test above)
        )
        np.testing.assert_allclose(
            result["center"].transpose("x", "eV"), centres, atol=1e-4
        )
        # An empty position is NaN; the others are still fitted
        from peaks.core.fitting import fit as fit_module

        da[1] = np.nan
        with patch.object(fit_module, "analysis_warning"):
            result = fit_module.fit(
                da,
                model,
                params,
                independent_var="k",
                sequential_dim="eV",
                sequential_start={"eV": eV[20]},
                method="least_squares",
            )
        assert np.isnan(result["center"].sel(x=1)).all()
        np.testing.assert_allclose(result["center"].sel(x=2), centres[2], atol=1e-4)

    def test_sequential_outwards_across_a_map(self):
        # A peak moving one width per position along both x1 and x2: nine widths across
        x1, x2, k = np.arange(10.0), np.arange(10.0), np.linspace(0, 2, 201)
        centres = 0.5 + 0.05 * x1[:, None] + 0.05 * x2[None, :]
        values = np.exp(-((k - centres[..., None]) ** 2) / (2 * 0.05**2))
        da = xr.DataArray(
            values, coords={"x1": x1, "x2": x2, "k": k}, dims=("x1", "x2", "k")
        )
        model = GaussianModel()
        params = model.make_params(center=centres[4, 5], sigma=0.05, amplitude=0.125)
        start = {"x1": 4, "x2": 5}
        result = da.fit(
            model,
            params,
            independent_var="k",
            sequential_dim=("x2", "x1"),
            sequential_start=start,
        )
        np.testing.assert_allclose(
            result["center"].transpose("x1", "x2"), centres, atol=1e-4
        )
        with pytest.raises(ValueError, match="different dimensions"):
            da.fit(model, params, independent_var="k", sequential_dim=("x1", "x1"))
        with pytest.raises(ValueError, match="keys among"):
            da.fit(
                model,
                params,
                independent_var="k",
                sequential_dim="x1",
                sequential_start={"x2": 0},
            )

    def test_sequential_dim_errors(self):
        da, centres = self._band()
        model, params = self._params(centres[0])
        with pytest.raises(ValueError, match="other than the independent variable"):
            da.fit(model, params, independent_var="k", sequential_dim="k")
        with pytest.raises(ValueError, match="only to a sequential fit"):
            da.fit(
                model,
                params,
                independent_var="k",
                sequential=False,
                sequential_start={"eV": 0},
            )

    def test_lazy_data_fits_in_parallel_with_keyframes_and_failures(self):
        from peaks.core.fitting import fit as fit_module
        from peaks.core.fitting.fit import keyframe_params

        da, centres = self._band()
        da = da.where(da.eV > -0.355)  # last 5 slices all NaN: the fit raises for them
        model, params = self._params(0)
        keyframes = {
            float(da.eV[0]): {"center": centres[0]},
            float(da.eV[-1]): {"center": centres[-1]},
        }
        per_slice = keyframe_params(params, keyframes, da.eV)
        lazy = da.chunk({"eV": 10})
        for start in (per_slice, params):  # keyframes, and the same params everywhere
            if start is params:
                params["center"].set(value=centres[20])
                params["sigma"].set(value=0.1)  # wide enough to reach every slice
            # Call the function directly: the accessor reloads the module, undoing the patch
            with patch.object(fit_module, "analysis_warning") as warn:
                result = fit_module.fit(
                    lazy, model, start, independent_var="k", sequential=False
                )
            assert isinstance(result["center"].data, np.ndarray)  # computed
            assert "failed for 5 of 41" in warn.call_args.args[0]
            np.testing.assert_allclose(result["center"][:-5], centres[:-5], atol=1e-4)
        with pytest.raises(ValueError):
            (lazy * np.nan).fit(model, per_slice, independent_var="k")

    def test_all_failed_raises(self):
        da, centres = self._band()
        model, params = self._params(centres[0])
        with pytest.raises(ValueError):
            (da * np.nan).fit(model, params, independent_var="k", sequential=False)


class TestEstimateEF:
    def test_estimate_EF(self):
        from peaks.core.fitting.fit_functions import _fermi_function

        eV = np.linspace(0, 0.2, 500)
        values = 100 * _fermi_function(eV, EF=0.05, T=50)
        rng = np.random.default_rng(seed=42)
        values += rng.normal(0, 1, values.shape)
        result = _estimate_EF(values, eV)
        assert float(result) == pytest.approx(0.05, rel=0.01)

    def test_estimate_EF_on_real_data(self, poly_gold):
        result = poly_gold.isel(theta_par=0).estimate_EF()
        assert float(result) == pytest.approx(16.767, rel=0.01)


class TestFitGold:
    @pytest.fixture(autouse=True)
    def _suppress_plt_show(self):
        with patch("peaks.core.fitting.fit.plt.show"):
            yield

    @pytest.mark.parametrize(
        "EF_correction_type, expected",
        [
            (
                "poly4",
                {
                    "c0": 16.803629590704013,
                    "c1": 0.00022636528328194577,
                    "c2": -0.0002222775835049918,
                    "c3": -6.453745990279035e-07,
                    "c4": -1.380527081025937e-06,
                },
            ),
            (
                "poly3",
                {
                    "c0": 16.804822069260307,
                    "c1": 0.00022636523093286966,
                    "c2": -0.00034106675111900375,
                    "c3": -6.453737296917145e-07,
                },
            ),
            (
                "quadratic",
                {
                    "c0": 16.804822069261,
                    "c1": 0.00018749217574237317,
                    "c2": -0.0003410667511398363,
                },
            ),
            (
                "linear",
                {"c0": 16.79340882215599, "c1": 0.00018749217555738323},
            ),
        ],
    )
    def test_fit_gold(self, poly_gold, EF_correction_type, expected):
        result = poly_gold.fit_gold(EF_correction_type=EF_correction_type)
        for order, value in expected.items():
            assert result.attrs["EF_correction"][order] == pytest.approx(value, rel=1e-5)

    def test_fit_gold_average(self, poly_gold):
        result = poly_gold.fit_gold(EF_correction_type="average")
        assert result.attrs["EF_correction"] == pytest.approx(
            16.79340882215599, rel=1e-5
        )


class TestSaveLoadFitResults:
    @pytest.fixture
    def fit_results(self, fake_disp):
        model = GaussianModel()
        params = model.make_params(center=16.55, sigma=0.02, height=1000)
        result = fake_disp.sel(theta_par=slice(-7, 7)).fit(
            model, params, independent_var="eV", sequential=True
        )
        return result

    def test_roundtrip_preserves_params(self, fit_results, tmp_path):
        import peaks as pks

        tmp_file = tmp_path / "fit_results.pkl"
        fit_results.save_fit(tmp_file)
        loaded = pks.load_fit(tmp_file)
        params_to_check = ["center", "sigma", "height"]
        for param in params_to_check:
            np.testing.assert_array_almost_equal(
                fit_results[param].values, loaded[param].values
            )
