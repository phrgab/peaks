import numpy as np
import pytest
from scipy import interpolate

from peaks.core.process.k_conversion import _fIIp, _fIIp_inv, _fIp, _fIp_inv
from peaks.core.utils import interpolation as interp
from peaks.core.utils.interpolation import (
    _fast_bilinear_interpolate,
    _fast_bilinear_interpolate_rectilinear,
    _fast_linear_interpolate,
    _fast_linear_interpolate_rectilinear,
    _fast_trilinear_interpolate,
    _fast_trilinear_interpolate_rectilinear,
    _is_linearly_spaced,
)


@pytest.fixture
def sin_1D():
    x = np.linspace(0, 3 * np.pi, 50)
    x_prime = np.linspace(0, 2 * np.pi, 100)
    return x, np.sin(x), x_prime, np.sin(x_prime)


@pytest.fixture
def sincos_2D():
    x = np.linspace(0, 3 * np.pi, 200)
    y = np.linspace(-np.pi, 3 * np.pi, 250)
    X, Y = np.meshgrid(x, y, indexing="ij")
    values = np.sin(X) * np.cos(Y)

    x_prime = np.linspace(0, 2 * np.pi, 250)
    y_prime = np.linspace(-np.pi, 2 * np.pi, 250)
    XP, YP = np.meshgrid(x_prime, y_prime, indexing="ij")
    expected = np.sin(XP) * np.cos(YP)

    return x, y, values, x_prime, y_prime, XP, YP, expected


@pytest.fixture
def sincos_exp_3D():
    x = np.linspace(0, 3 * np.pi, 300)
    y = np.linspace(-np.pi, 3 * np.pi, 250)
    z = np.linspace(0, 2.0, 20)

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    values = np.sin(X) * np.cos(Y) * np.exp(-Z)

    x_prime = np.linspace(0, 2 * np.pi, 250)
    y_prime = np.linspace(-np.pi, 2 * np.pi, 250)
    z_prime = np.linspace(0, 2.5, 250)
    XP, YP, ZP = np.meshgrid(x_prime, y_prime, z_prime, indexing="ij")
    expected = np.sin(XP) * np.cos(YP) * np.exp(-ZP)

    return x, y, z, values, x_prime, y_prime, z_prime, XP, YP, ZP, expected


class TestIsLinearlySpaced:
    def test_linspace_is_linear(self):
        assert _is_linearly_spaced(np.linspace(0, 10, 50))  # should be true

    def test_logspace_is_not_linear(self):
        assert not _is_linearly_spaced(np.logspace(0, 2, 20))  # should be false

    def test_single_point(self):
        assert _is_linearly_spaced(np.array([1.0]))  # should be true

    def test_two_points(self):
        assert _is_linearly_spaced(np.array([1.0, 3.0]))  # should be true

    def test_neg_linspace(self):
        assert _is_linearly_spaced(np.linspace(-5, 5, 50))  # should be true

    def test_uneven_spacing(self):
        assert not _is_linearly_spaced(np.array([0.0, 1.0, 3.0, 7.0]))  # should be false


class TestFastTrilinearInterpolateRectilinear:
    def test_1D_data_close_to_expected(self, sin_1D):
        x, sinx, x_prime, expected = sin_1D

        dummy = np.array([0.0, 1.0])
        orig_values = np.repeat(sinx[:, None, None], 2, axis=1)
        orig_values = np.repeat(orig_values, 2, axis=2)

        result = _fast_trilinear_interpolate_rectilinear(
            x_prime,
            np.full_like(x_prime, 0.0),
            np.full_like(x_prime, 0.0),
            x,
            dummy,
            dummy,
            orig_values,
        )
        np.testing.assert_array_less(np.abs(expected - result), 1e-2)

    def test_1D_data_matches_scipy(self, sin_1D):
        x, sinx, x_prime, _ = sin_1D

        dummy = np.array([0.0, 1.0])
        orig_values = np.repeat(sinx[:, None, None], 2, axis=1)
        orig_values = np.repeat(orig_values, 2, axis=2)

        result = _fast_trilinear_interpolate_rectilinear(
            x_prime,
            np.full_like(x_prime, 0.0),
            np.full_like(x_prime, 0.0),
            x,
            dummy,
            dummy,
            orig_values,
        )
        scipy_interp_func = interpolate.interp1d(x, sinx, kind="linear")
        scipy_interp_result = scipy_interp_func(x_prime)
        np.testing.assert_array_less(np.abs(result - scipy_interp_result), 1e-14)

    def test_2D_data_close_to_expected(self, sincos_2D):
        x, y, values_2D, x_prime, y_prime, XP, YP, expected_2D = sincos_2D

        dummy = np.array([0.0, 1.0])
        orig_values = np.repeat(values_2D[:, :, None], 2, axis=2)

        result = _fast_trilinear_interpolate_rectilinear(
            XP.flatten(),
            YP.flatten(),
            np.zeros(XP.size),
            x,
            y,
            dummy,
            orig_values,
        )
        result_2D = result.reshape(expected_2D.shape)
        np.testing.assert_array_less(np.abs(expected_2D - result_2D), 1e-3)

    def test_3D_close_to_expected(self, sincos_exp_3D):
        (x, y, z, values_3D, x_prime, y_prime, z_prime, XP, YP, ZP, expected_3D) = (
            sincos_exp_3D
        )

        result = _fast_trilinear_interpolate_rectilinear(
            XP.flatten(),
            YP.flatten(),
            ZP.flatten(),
            x,
            y,
            z,
            values_3D,
        )
        result_3D = result.reshape(expected_3D.shape)
        diff = np.abs(expected_3D - result_3D)
        valid = ~np.isnan(diff)
        np.testing.assert_array_less(diff[valid], 1e-2)

    def test_interp_on_original_grid_returns_original_values(self):
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 10)
        z = np.linspace(0, 1, 10)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        values = X + Y + Z

        result = _fast_trilinear_interpolate_rectilinear(
            X.flatten(),
            Y.flatten(),
            Z.flatten(),
            x,
            y,
            z,
            values,
        )
        result = result.reshape(values.shape)
        diff = np.abs(values - result)
        valid = ~np.isnan(diff)
        np.testing.assert_array_less(diff[valid], 1e-14)

    def test_out_of_bounds_returns_nan(self):
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 10)
        z = np.linspace(0, 1, 10)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        values = X + Y + Z

        x_out = np.array([-0.5, 1.5])
        y_out = np.array([-0.5, 1.5])
        z_out = np.array([-0.5, 1.5])
        X_out, Y_out, Z_out = np.meshgrid(x_out, y_out, z_out, indexing="ij")

        result = _fast_trilinear_interpolate_rectilinear(
            X_out.flatten(),
            Y_out.flatten(),
            Z_out.flatten(),
            x,
            y,
            z,
            values,
        )
        assert np.all(np.isnan(result))


class TestFastTrilinearInterpolate:
    def test_3D_close_to_expected(self, sincos_exp_3D):
        (x, y, z, values_3D, x_prime, y_prime, z_prime, XP, YP, ZP, expected_3D) = (
            sincos_exp_3D
        )

        result = _fast_trilinear_interpolate(
            XP.flatten(),
            YP.flatten(),
            ZP.flatten(),
            x,
            y,
            z,
            values_3D,
        )
        result_3D = result.reshape(expected_3D.shape)
        diff = np.abs(expected_3D - result_3D)
        valid = ~np.isnan(diff)
        np.testing.assert_array_less(diff[valid], 1e-2)

    def test_matches_rectilinear_on_rectilinear_grid(self, sincos_exp_3D):
        (x, y, z, values_3D, x_prime, y_prime, z_prime, XP, YP, ZP, expected_3D) = (
            sincos_exp_3D
        )

        result_rect = _fast_trilinear_interpolate_rectilinear(
            XP.flatten(),
            YP.flatten(),
            ZP.flatten(),
            x,
            y,
            z,
            values_3D,
        )
        result = _fast_trilinear_interpolate(
            XP.flatten(),
            YP.flatten(),
            ZP.flatten(),
            x,
            y,
            z,
            values_3D,
        )
        # the rectilinear and general implementations handle boundary points
        # slightly differently - a wee handful of the points near the grid edge disagree
        # on nan status. Only compare where both are valid. But most points should be valid.
        valid = ~np.isnan(result_rect) & ~np.isnan(result)
        assert (
            valid.sum() > 0.75 * result.size
        )  # Note that this makes sense because z_prime goes from 0 to 2.5 but the original z only covers 0 to 2.0 so roughly 20% of the z range is out of bounds
        np.testing.assert_array_almost_equal(result_rect[valid], result[valid])


class TestFastBilinearInterpolateRectilinear:
    def test_1D_data_close_to_expected(self, sin_1D):
        x, sinx, x_prime, expected = sin_1D

        dummy = np.array([0.0, 1.0])
        orig_values = np.repeat(sinx[:, None], 2, axis=1)

        result = _fast_bilinear_interpolate_rectilinear(
            x_prime,
            np.full_like(x_prime, 0.0),
            x,
            dummy,
            orig_values,
        )
        np.testing.assert_array_less(np.abs(expected - result), 1e-2)

    def test_1D_data_matches_scipy(self, sin_1D):
        x, sinx, x_prime, _ = sin_1D

        dummy = np.array([0.0, 1.0])
        orig_values = np.repeat(sinx[:, None], 2, axis=1)

        result = _fast_bilinear_interpolate_rectilinear(
            x_prime,
            np.full_like(x_prime, 0.0),
            x,
            dummy,
            orig_values,
        )
        scipy_interp_func = interpolate.interp1d(x, sinx, kind="linear")
        scipy_interp_result = scipy_interp_func(x_prime)
        np.testing.assert_array_less(np.abs(result - scipy_interp_result), 1e-14)

    def test_2D_data_close_to_expected(self, sincos_2D):
        x, y, values_2D, x_prime, y_prime, XP, YP, expected_2D = sincos_2D

        result = _fast_bilinear_interpolate_rectilinear(
            XP.flatten(),
            YP.flatten(),
            x,
            y,
            values_2D,
        )
        result = result.reshape(expected_2D.shape)
        np.testing.assert_array_less(np.abs(expected_2D - result), 1e-3)

    def test_interp_on_original_grid_returns_original_values(self):
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 10)
        X, Y = np.meshgrid(x, y, indexing="ij")
        values = X + Y

        result = _fast_bilinear_interpolate_rectilinear(
            X.flatten(),
            Y.flatten(),
            x,
            y,
            values,
        )
        result = result.reshape(values.shape)
        diff = np.abs(values - result)
        valid = ~np.isnan(diff)
        np.testing.assert_array_less(diff[valid], 1e-14)

    def test_out_of_bounds_returns_nan(self):
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 10)
        X, Y = np.meshgrid(x, y, indexing="ij")
        values = X + Y

        x_out = np.array([-0.5, 1.5])
        y_out = np.array([-0.5, 1.5])
        X_out, Y_out = np.meshgrid(x_out, y_out, indexing="ij")

        result = _fast_bilinear_interpolate_rectilinear(
            X_out.flatten(),
            Y_out.flatten(),
            x,
            y,
            values,
        )
        assert np.all(np.isnan(result))


class TestFastBilinearInterpolate:
    def test_2D_close_to_expected(self, sincos_2D):
        x, y, values_2D, x_prime, y_prime, XP, YP, expected_2D = sincos_2D

        result = _fast_bilinear_interpolate(
            XP.flatten(),
            YP.flatten(),
            x,
            y,
            values_2D,
        )
        result = result.reshape(expected_2D.shape)
        diff = np.abs(expected_2D - result)
        valid = ~np.isnan(diff)
        np.testing.assert_array_less(diff[valid], 1e-3)

    def test_matches_rectilinear_on_rectilinear_grid(self, sincos_2D):
        x, y, values_2D, x_prime, y_prime, XP, YP, expected_2D = sincos_2D

        result_rect = _fast_bilinear_interpolate_rectilinear(
            XP.flatten(),
            YP.flatten(),
            x,
            y,
            values_2D,
        )
        result = _fast_bilinear_interpolate(
            XP.flatten(),
            YP.flatten(),
            x,
            y,
            values_2D,
        )
        # the rectilinear and general implementations handle boundary points
        # slightly differently - a wee handful of the points near the grid edge disagree
        # on nan status. Only compare where both are valid. But most points should be valid.
        valid = ~np.isnan(result_rect) & ~np.isnan(result)
        assert valid.sum() > 0.95 * result.size
        np.testing.assert_array_almost_equal(result_rect[valid], result[valid])


def _interp_along_dim0(fn, ndim, q, coords, values_1d):
    """Interpolate data that varies only along dim0, with the other dims held mid-grid."""
    mid = np.full_like(q, coords[len(coords) // 2])
    values = values_1d.reshape((-1,) + (1,) * (ndim - 1)) * np.ones(
        (len(coords),) * ndim
    )
    return fn(q, *([mid] * (ndim - 1)), *([coords] * ndim), values)


ALL_INTERPOLATORS = [
    (_fast_linear_interpolate, 1),
    (_fast_linear_interpolate_rectilinear, 1),
    (_fast_bilinear_interpolate, 2),
    (_fast_bilinear_interpolate_rectilinear, 2),
    (_fast_trilinear_interpolate, 3),
    (_fast_trilinear_interpolate_rectilinear, 3),
]


@pytest.mark.parametrize("fn, ndim", ALL_INTERPOLATORS)
@pytest.mark.parametrize("descending", [False, True])
class TestInterpolatorEdges:
    @pytest.fixture
    def grid(self, descending):
        x = np.linspace(-1.0, 3.0, 9)  # step 0.5
        values = np.zeros(9)
        values[1:] = 1.0  # non-negative, with a step at the lower edge
        if descending:
            return x[::-1].copy(), values[::-1].copy()
        return x, values

    def test_just_outside_is_nan(self, fn, ndim, grid):
        x, values = grid
        q = np.array([-1.25, -1.0 - 1e-6, 3.0 + 1e-6, 3.25])
        assert np.all(np.isnan(_interp_along_dim0(fn, ndim, q, x, values)))

    def test_points_on_edges_return_grid_values(self, fn, ndim, grid):
        x, values = grid
        q = np.array([x[0], x[-1]])
        np.testing.assert_allclose(
            _interp_along_dim0(fn, ndim, q, x, values), [values[0], values[-1]]
        )

    def test_points_within_rounding_of_last_edge_are_in_range(self, fn, ndim, grid):
        # A grid made with arange can land just off the nominal last coordinate
        x, values = grid
        q = np.arange(-1.0, 3.0 + 0.25, 0.1)
        q = q[q <= 3.0 + 1e-12]
        result = _interp_along_dim0(fn, ndim, q, x, values)
        assert not np.any(np.isnan(result[1:-1]))

    def test_non_negative_data_gives_non_negative_result(self, fn, ndim, grid):
        x, values = grid
        q = np.linspace(-2.0, 4.0, 241)
        result = _interp_along_dim0(fn, ndim, q, x, values)
        assert np.nanmin(result) >= 0
        assert np.isnan(result[q < -1.0]).all() and np.isnan(result[q > 3.0]).all()

    def test_interior_values(self, fn, ndim, grid):
        x, values = grid
        q = np.array([-0.75, 0.0, 1.3])
        np.testing.assert_allclose(
            _interp_along_dim0(fn, ndim, q, x, values), [0.5, 1.0, 1.0]
        )


@pytest.mark.parametrize(
    "general, rectilinear, ndim",
    [
        (_fast_linear_interpolate, _fast_linear_interpolate_rectilinear, 1),
        (_fast_bilinear_interpolate, _fast_bilinear_interpolate_rectilinear, 2),
        (_fast_trilinear_interpolate, _fast_trilinear_interpolate_rectilinear, 3),
    ],
)
def test_rectilinear_matches_general_including_edges(general, rectilinear, ndim):
    rng = np.random.default_rng(0)
    coords = np.linspace(-2.0, 2.0, 7)
    values = rng.normal(size=(7,) * ndim)  # signed data
    q = [rng.uniform(-2.5, 2.5, 500) for _ in range(ndim)]
    q[0][:4] = [-2.0, 2.0, -2.0 - 1e-6, 2.0 + 1e-6]  # edges and just outside
    a = general(*q, *([coords] * ndim), values)
    b = rectilinear(*q, *([coords] * ndim), values)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, equal_nan=True)
    assert np.nanmin(a) < 0  # signed data stays signed


@pytest.mark.parametrize("inv_fn", [_fIp_inv, _fIIp_inv])
def test_deflector_inverse_finite_on_analyser_axis(inv_fn):
    k = np.linspace(-0.2, 0.2, 5)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    alpha, beta = inv_fn(KX, KY, 0.0, 0.0, 0.0, 16.0)
    assert np.isfinite(alpha).all() and np.isfinite(beta).all()
    assert alpha[2, 2] == 0 and beta[2, 2] == 0
    # The limit is continuous with the neighbouring points
    alpha_off, beta_off = inv_fn(KX + 1e-7, KY + 1e-7, 0.0, 0.0, 0.0, 16.0)
    np.testing.assert_allclose(alpha, alpha_off, atol=1e-6)
    np.testing.assert_allclose(beta, beta_off, atol=1e-6)


@pytest.mark.parametrize("fwd_fn", [_fIp, _fIIp])
def test_deflector_forward_finite_on_analyser_axis(fwd_fn):
    # alpha = beta = 0 is a removable 0/0 in sinc(sqrt(alpha^2 + beta^2))
    alpha = np.array([0.0, 1e-6, 0.1])
    kx, ky = fwd_fn(alpha, np.zeros(3), 0.0, 0.0, 0.0, 50.0)
    assert np.isfinite(kx).all() and np.isfinite(ky).all()
    assert kx[0] == 0 and ky[0] == 0
    # continuous through the axis: |k| grows linearly with the small angle
    assert np.hypot(kx[1], ky[1]) == pytest.approx(
        np.hypot(kx[2], ky[2]) * 1e-6 / np.sin(0.1), rel=1e-6
    )


# float32 data must stay float32; anything else (including integers) gives float64
@pytest.mark.parametrize("rectilinear", [True, False])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    "in_dtype, out_dtype",
    [("float32", "float32"), ("float64", "float64"), ("int32", "float64")],
)
def test_output_dtype(ndim, rectilinear, in_dtype, out_dtype):
    name = f"_fast_{['', 'bi', 'tri'][ndim - 1]}linear_interpolate"
    fn = getattr(interp, name + ("_rectilinear" if rectilinear else ""))

    rng = np.random.default_rng(0)
    coords = [np.linspace(0, 1, n) for n in (7, 6, 5)[:ndim]]
    values = (rng.random([c.size for c in coords]) * 1000).astype(in_dtype)
    # In-range points plus one out-of-range point, which must be NaN whatever the input dtype
    pos = [np.append(rng.uniform(0.1, 0.9, 20), 2.0) for _ in coords]

    result = fn(*pos, *coords, values)
    expected = fn(*pos, *coords, values.astype("float64"))

    assert result.dtype == out_dtype
    assert np.isnan(result[-1])
    np.testing.assert_allclose(result[:-1], expected[:-1], rtol=1e-6)


def test_dask_safe_allows_concurrent_calls():
    # As dask does: numba's workqueue threading layer aborts the process on unguarded concurrent calls
    from concurrent.futures import ThreadPoolExecutor

    import numba

    x = np.linspace(0, 1, 50)
    values = np.random.default_rng(0).random(50)
    new_x = np.random.default_rng(1).random(10_000)
    expected = interp._fast_linear_interpolate(new_x, x, values)
    num_threads = numba.get_num_threads()

    def call(_):
        result = interp._dask_safe(interp._fast_linear_interpolate)(new_x, x, values)
        return (
            np.array_equal(result, expected) and numba.get_num_threads() == num_threads
        )

    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(call, range(200)))
