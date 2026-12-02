import numpy as np
import pytest
import xarray as xr
from lmfit.models import GaussianModel

from peaks.core.fitting.models import _shirley_bg, create_xarray_compatible_lmfit_model


class TestShirleyBG:
    @pytest.fixture
    def fake_XPS(self):
        def _make(centre=5.0):
            x = np.linspace(0, 10, 200)
            centre, sigma, amp = centre, 0.8, 15.0
            gaussian = amp * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
            step = 2.0 + 7.0 / (1 + np.exp(3 * (x - centre)))
            return gaussian + step

        return _make

    @pytest.fixture
    def pure_gaussian(self):
        x = np.linspace(0, 10, 200)
        centre, sigma, amp = 5.0, 0.8, 15.0
        gaussian = amp * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
        return gaussian

    def test_pure_gaussian_returns_a_zero_baseline(self, pure_gaussian):
        result = _shirley_bg(pure_gaussian)
        np.testing.assert_allclose(result, np.zeros_like(pure_gaussian), atol=1e-6)

    def test_monotonic_bg(self, fake_XPS):
        result = _shirley_bg(fake_XPS())
        diffs = np.diff(result)
        assert result[0] > result[-1]
        assert np.all(diffs <= 0)

    def test_shirley_bg_subtracts_offset_start(self, fake_XPS):
        result_offset = _shirley_bg(
            fake_XPS(centre=2), offset_start=fake_XPS(centre=2)[0] - 9
        )
        result_no_offset = _shirley_bg(fake_XPS(centre=2))
        assert result_offset[0] < result_no_offset[0]

    def test_shirley_bg_subtracts_offset_end(self, fake_XPS):
        result_offset = _shirley_bg(
            fake_XPS(centre=8), offset_end=fake_XPS(centre=8)[-1] - 2
        )
        result_no_offset = _shirley_bg(fake_XPS(centre=8))
        assert result_offset[-1] < result_no_offset[-1]

    def test_shirley_bg_rejects_2D_input(self, fake_XPS):
        with pytest.raises(
            Exception,
            match="Inputted data must be a 1D numpy.ndarray, list or xarray.DataArray",
        ):
            _shirley_bg(np.array([fake_XPS(), fake_XPS()]))


class TestCreateXarrayCompatibleLmfitModel:
    def test_returns_a_lmfit_model(self):
        wrapped_gaussian = create_xarray_compatible_lmfit_model(GaussianModel)
        assert isinstance(wrapped_gaussian, type)

    def test_returned_model_is_a_subclass_of_orig_lmfit_model(self):
        wrapped_gaussian = create_xarray_compatible_lmfit_model(GaussianModel)
        assert issubclass(wrapped_gaussian, GaussianModel)

    def test_rejects_np_array(self):
        wrapped_gaussian = create_xarray_compatible_lmfit_model(GaussianModel)
        with pytest.raises(
            Exception,
            match="To pass numpy arrays, use the original lmfit model",
        ):
            wrapped_gaussian().guess(np.array([1, 2, 3]))

    def test_rejects_2D_array(self):
        wrapped_gaussian = create_xarray_compatible_lmfit_model(GaussianModel)
        da = xr.DataArray(np.array([[1, 2, 3], [4, 5, 6]]))
        with pytest.raises(
            Exception,
            match="Supplied xr.DataArray should be one dimensional",
        ):
            wrapped_gaussian().guess(da)

    def test_docstring_modified(self):
        wrapped_gaussian = create_xarray_compatible_lmfit_model(GaussianModel)
        assert wrapped_gaussian.__doc__ is not None
        assert "Modified version of" in wrapped_gaussian.__doc__

    def test_wrapped_all_standard_lmfit_models(self):
        from peaks.core.fitting.models import (
            GaussianModel,  # type: ignore
            LinearModel,  # type: ignore
            LorentzianModel,  # type: ignore
            PseudoVoigtModel,  # type: ignore
            VoigtModel,  # type: ignore
        )

        model_gaussian = GaussianModel()
        model_linear = LinearModel()
        model_lorentzian = LorentzianModel()
        model_pseudo_voigt = PseudoVoigtModel()
        model_voigt = VoigtModel()
        assert model_gaussian is not None
        assert model_linear is not None
        assert model_lorentzian is not None
        assert model_pseudo_voigt is not None
        assert model_voigt is not None

    def test_wrapped_model_works(self):
        from peaks.core.fitting.models import GaussianModel  # type: ignore

        x = np.linspace(0, 10, 200)
        centre, sigma, amp = 5.0, 0.8, 15.0
        real_gaussian = amp * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
        da = xr.DataArray(real_gaussian, dims=["x"], coords={"x": x})
        model_gaussian = GaussianModel()
        params = model_gaussian.guess(da)
        x = da.coords["x"].values
        y = da.values
        result = model_gaussian.fit(y, params, x=x)
        assert result.best_fit is not None
        assert result.params["center"].value == pytest.approx(centre, rel=0.05)
        assert result.params["sigma"].value == pytest.approx(sigma, rel=0.05)
        assert result.params["height"].value == pytest.approx(amp, rel=0.05)


class TestGaussianConvolvedFitModel:
    def test_sigma_conv_added(self):
        from peaks.core.fitting.models import GaussianConvolvedFitModel

        base_model = GaussianModel()
        model = GaussianConvolvedFitModel(base_model)
        assert "sigma_conv" in model.param_names
        assert "sigma" in model.param_names

    def test_sigma_conv_vary_False_by_default(self):
        from peaks.core.fitting.models import GaussianConvolvedFitModel

        base_model = GaussianModel()
        model = GaussianConvolvedFitModel(base_model)
        assert not model.make_params().get("sigma_conv").vary

    def test_huge_sigma_conv_uses_bounded_memory(self):
        # An optimiser can try a huge width; the filter's memory grows with it
        import tracemalloc

        from peaks.core.fitting.models import GaussianConvolvedFitModel

        model = GaussianConvolvedFitModel(GaussianModel())
        params = model.make_params(amplitude=1, center=0, sigma=0.1)
        x = np.linspace(-1, 1, 201)
        params["sigma_conv"].set(value=1e6)  # 1e8 points: gigabytes uncapped
        tracemalloc.start()
        y = model.eval(params, x=x)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 10e6
        assert np.ptp(y) < 1e-3 * y.mean()  # flattened, as any huge width would
        # Ordinary widths are unchanged
        from scipy.ndimage import gaussian_filter1d

        params["sigma_conv"].set(value=0.05)
        base = GaussianModel().eval(params, x=x)
        sigma_px = model.right.eval(params, x=x)  # the model's conversion to points
        np.testing.assert_allclose(
            model.eval(params, x=x), gaussian_filter1d(base, sigma_px)
        )


class TestActiveShirleyModel:
    @staticmethod
    def _spectrum(x):
        from lmfit.lineshapes import gaussian

        peaks = gaussian(x, 1, 2.0, 0.1) + gaussian(x, 0.5, 3.0, 0.1)
        step = 0.3 * np.cumsum(peaks[::-1])[::-1] * (x[1] - x[0])
        return peaks + step + 0.05

    def test_fits_peaks_and_background(self):
        from peaks.core.fitting.models import ActiveShirleyModel, ConstantModel

        x = np.linspace(0, 5, 501)
        y = self._spectrum(x)
        peaks = GaussianModel(prefix="p0_") + GaussianModel(prefix="p1_")
        model = ActiveShirleyModel(peaks) + ConstantModel(prefix="bg_")
        params = model.make_params(
            p0_amplitude=0.8,
            p0_center=2.1,
            p0_sigma=0.15,
            p1_amplitude=0.4,
            p1_center=2.9,
            p1_sigma=0.15,
            bg_c=0,
        )
        result = model.fit(y, params, x=x)
        assert result.params["shirley_k"].value == pytest.approx(0.3, rel=1e-3)
        assert result.params["p1_amplitude"].value == pytest.approx(0.5, rel=1e-3)
        assert result.params["bg_c"].value == pytest.approx(0.05, rel=1e-3)

    def test_background_steps_up_to_lower_energy_either_axis_order(self):
        from peaks.core.fitting.models import ActiveShirleyModel

        model = ActiveShirleyModel(GaussianModel())
        params = model.make_params(amplitude=1, center=0, sigma=0.1, shirley_k=0.5)
        for x in (np.linspace(-1, 1, 201), np.linspace(1, -1, 201)):
            background = model.background(params, x=x)
            low, high = background[np.argmin(x)], background[np.argmax(x)]
            assert low == pytest.approx(0.5, rel=0.02) and high < 1e-6

    @pytest.mark.parametrize("convolved", [False, True])
    @pytest.mark.parametrize("show_components", [False, True])
    def test_plot_fit(self, convolved, show_components):
        import matplotlib

        matplotlib.use("Agg")
        from peaks.core.fitting.models import (
            ActiveShirleyModel,
            GaussianConvolvedFitModel,
        )

        x = np.linspace(0, 5, 750)
        data = xr.DataArray(self._spectrum(x) - 0.05, coords={"eV": x}, dims="eV")
        peaks = GaussianModel(prefix="p0_") + GaussianModel(prefix="p1_")
        model = ActiveShirleyModel(peaks, prefix="shirley0_")
        if convolved:
            model = GaussianConvolvedFitModel(model)
        params = model.make_params(
            p0_amplitude=0.8,
            p0_center=2.1,
            p0_sigma=0.15,
            p1_amplitude=0.4,
            p1_center=2.9,
            p1_sigma=0.15,
            shirley0_k=0.2,
        )
        result = data.fit(model, params)
        components = result["fit_model"].item().eval_components()
        assert components["shirley0_"].shape == x.shape  # the background
        np.testing.assert_allclose(
            components["shirley0_"] + components["p0_"] + components["p1_"],
            ActiveShirleyModel(peaks, prefix="shirley0_").eval(
                result["fit_model"].item().params, x=x
            ),
        )
        import matplotlib.pyplot as plt

        figures = plt.get_fignums()
        result.plot_fit(show_components=show_components)
        assert plt.get_fignums() == figures  # not left open in pyplot


class TestFermiFunctionModel:
    def test_has_expected_param_names(self):
        from peaks.core.fitting.models import FermiFunctionModel

        model = FermiFunctionModel()
        assert "EF" in model.param_names
        assert "T" in model.param_names

    def test_T_vary_False_by_default(self):
        from peaks.core.fitting.models import FermiFunctionModel

        model = FermiFunctionModel()
        assert not model.make_params().get("T").vary

    def test_supports_prefix(self):
        from peaks.core.fitting.models import FermiFunctionModel

        model = FermiFunctionModel(prefix="fd_")
        assert "fd_EF" in model.param_names
        assert "fd_T" in model.param_names


class TestLinearDosFermiModel:
    def test_has_expected_param_names(self):
        from peaks.core.fitting.models import LinearDosFermiModel

        model = LinearDosFermiModel()
        assert "EF" in model.param_names
        assert "T" in model.param_names
        assert "bg_slope" in model.param_names
        assert "bg_intercept" in model.param_names
        assert "dos_slope" in model.param_names
        assert "sigma_conv" in model.param_names  # from convolution wrapper
