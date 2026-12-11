import numpy as np
import pytest
import xarray as xr

from peaks.core.metadata.base_metadata_models import ARPESCalibrationModel
from peaks.core.process import k_conversion as kc
from peaks.core.process.k_conversion import (
    KVAC_CONST,
    _f_inv_kz,
    _f_kz,
    get_kz_cut,
)
from peaks.core.utils.interpolation import (
    _fast_trilinear_interpolate,
    _fast_trilinear_interpolate_rectilinear,
)
from peaks.core.utils.sample_data import ExampleData

# Type I analyser at normal emission
F_INV_KWARGS = {
    "ana_type": "I",
    "beta_0": 0.0,
    "chi": None,
    "chi_0": None,
    "delta": 0.0,
    "delta_0": 0.0,
    "xi": 0.0,
    "xi_0": 0.0,
}


def _EF_shell(EF_correction=None):
    # Metadata only; a dict with c1, c2, ... gives a theta_par-dependent Fermi-level correction
    calibration = ARPESCalibrationModel(EF_correction=EF_correction)
    return xr.DataArray(0.0, attrs={"_calibration": calibration})


CURVED_EF = {"c0": 16.5, "c1": 2e-3, "c2": 4e-4}


def _interpolate_3d(
    values, mean_over_eV=False, interpolation_fn=None, EF_correction=None
):
    rng = np.random.default_rng(1)
    eV = np.linspace(16.0, 17.0, 23)
    alpha = np.radians(np.linspace(-12, 12, 31))
    beta = np.radians(np.linspace(-9, 9, 17))
    if interpolation_fn is _fast_trilinear_interpolate:
        beta = np.sort(beta + rng.uniform(-1e-3, 1e-3, beta.size))  # unevenly spaced
    return kc._interpolate_3d_in_slabs(
        np.linspace(15.9, 17.1, 19),  # runs past both ends of the data: NaN there
        np.linspace(-0.5, 0.5, 13),
        np.linspace(-0.4, 0.4, 11),
        eV,
        alpha,
        beta,
        values,
        interpolation_fn=interpolation_fn or _fast_trilinear_interpolate_rectilinear,
        f_inv_kwargs=F_INV_KWARGS,
        EF_shell=_EF_shell(EF_correction),
        mean_over_eV=mean_over_eV,
    )


@pytest.fixture
def values():
    return np.random.default_rng(0).random((23, 31, 17)).astype("float32")


@pytest.mark.parametrize(
    "interpolation_fn",
    [_fast_trilinear_interpolate_rectilinear, _fast_trilinear_interpolate],
)
@pytest.mark.parametrize("slab_points", [1, 13 * 11 * 4, 13 * 11 * 7 + 5])
@pytest.mark.parametrize("EF_correction", [None, CURVED_EF])
def test_3d_slabs_match_single_pass(
    monkeypatch, values, interpolation_fn, slab_points, EF_correction
):
    kwargs = {"interpolation_fn": interpolation_fn, "EF_correction": EF_correction}
    monkeypatch.setattr(kc, "_SLAB_POINTS", 10**9)
    expected = _interpolate_3d(values, **kwargs)
    assert expected.shape == (19, 13, 11)
    assert expected.dtype == np.float32
    assert np.isnan(expected).any() and not np.isnan(expected).all()

    # One energy per slab, an exact division, and a ragged last slab
    monkeypatch.setattr(kc, "_SLAB_POINTS", slab_points)
    np.testing.assert_array_equal(_interpolate_3d(values, **kwargs), expected)


@pytest.mark.parametrize("slab_points", [1, 13 * 11 * 4, 10**9])
def test_3d_mean_over_eV_matches_mean_of_cube(monkeypatch, values, slab_points):
    monkeypatch.setattr(kc, "_SLAB_POINTS", 10**9)
    expected = np.nanmean(_interpolate_3d(values).astype("float64"), axis=0)

    monkeypatch.setattr(kc, "_SLAB_POINTS", slab_points)
    result = _interpolate_3d(values, mean_over_eV=True)

    assert result.shape == (13, 11)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_3d_mean_over_eV_is_nan_where_nothing_in_range(values):
    # kx far outside the measured angular range: every energy is NaN there
    result = kc._interpolate_3d_in_slabs(
        np.linspace(16.2, 16.8, 5),
        np.array([0.0, 5.0]),
        np.array([0.0]),
        np.linspace(16.0, 17.0, 23),
        np.radians(np.linspace(-12, 12, 31)),
        np.radians(np.linspace(-9, 9, 17)),
        values,
        interpolation_fn=_fast_trilinear_interpolate_rectilinear,
        f_inv_kwargs=F_INV_KWARGS,
        EF_shell=_EF_shell(),
        mean_over_eV=True,
    )
    assert np.isfinite(result[0, 0])
    assert np.isnan(result[1, 0])


@pytest.mark.parametrize("slab_points", [1, 9 * 14 * 3, 9 * 14 * 5 + 1])
def test_kz_slabs_match_single_pass(monkeypatch, slab_points):
    rng = np.random.default_rng(2)
    hv = np.sort(rng.uniform(60, 100, 12))  # unevenly spaced photon energies
    eV = np.linspace(-1.0, 0.1, 9)
    k = np.linspace(-0.6, 0.6, 14)
    values = rng.random((hv.size, eV.size, k.size)).astype("float32")
    kwargs = {"k_perp_slit": 0.05, "V0": 12.0, "wf": 4.4}
    args = (np.linspace(3.9, 5.2, 21), eV, k, hv, eV, k, values)

    monkeypatch.setattr(kc, "_SLAB_POINTS", 10**9)
    expected = kc._interpolate_kz_in_slabs(*args, **kwargs)
    assert expected.shape == (21, 9, 14)
    assert np.isnan(expected).any() and not np.isnan(expected).all()

    monkeypatch.setattr(kc, "_SLAB_POINTS", slab_points)
    np.testing.assert_array_equal(kc._interpolate_kz_in_slabs(*args, **kwargs), expected)


@pytest.fixture(scope="module")
def fermi_map():
    # Small synthetic Fermi map: a real (binned) dispersion repeated along polar with varying intensity
    disp = ExampleData.dispersion().isel(
        eV=slice(None, None, 40), theta_par=slice(None, None, 40)
    )
    polar = np.linspace(-6, 6, 9)
    data = xr.concat(
        [disp * (1 + 0.1 * i) for i in range(polar.size)], dim="polar"
    ).assign_coords(polar=polar)
    data = data.astype("float32").pint.quantify(polar="deg")
    data.attrs = disp.attrs
    return data


def _values(data):
    return data.pint.dequantify().compute()


def test_k_convert_fermi_map_independent_of_slab_size(monkeypatch, fermi_map):
    monkeypatch.setattr(kc, "_SLAB_POINTS", 10**9)
    expected = _values(kc.k_convert(fermi_map, quiet=True))
    assert expected.dtype == np.float32
    assert set(expected.dims) == {"kx", "ky", "eV"}

    monkeypatch.setattr(
        kc, "_SLAB_POINTS", 3 * expected.sizes["kx"] * expected.sizes["ky"]
    )
    xr.testing.assert_equal(_values(kc.k_convert(fermi_map, quiet=True)), expected)


def test_k_convert_fermi_map_eV_slice_matches_mean_of_cube(monkeypatch, fermi_map):
    monkeypatch.setattr(kc, "_SLAB_POINTS", 2 * 25 * 8)  # several slabs
    centre, width = -0.2, 0.3
    cube = kc.k_convert(
        fermi_map, quiet=True, eV=slice(centre - width / 2, centre + width / 2)
    )
    assert cube.sizes["eV"] > 2
    expected = _values(cube.mean("eV"))

    result = kc.k_convert(fermi_map, quiet=True, eV_slice=(centre, width))

    assert result.dims == cube.mean("eV").dims
    assert "integrated in energy" in result.history.get(-1)["record"]
    assert _values(result).dtype == np.float32
    xr.testing.assert_allclose(_values(result), expected, rtol=1e-6)


@pytest.mark.parametrize("kwargs", [{}, {"eV_slice": (-0.2, 0.3)}])
def test_k_convert_fermi_map_accepts_dask_data(fermi_map, kwargs):
    expected = _values(kc.k_convert(fermi_map, quiet=True, **kwargs))
    lazy_data = fermi_map.pint.dequantify().chunk().pint.quantify()

    lazy_result = kc.k_convert(lazy_data, quiet=True, **kwargs).pint.dequantify()

    assert lazy_result.chunks is not None  # still lazy
    assert lazy_result.dtype == expected.dtype
    xr.testing.assert_equal(lazy_result.compute(), expected)


def test_kz_inner_potential_sign():
    # Free-electron final state: kz = 0.5123 * sqrt(Ek + V0) at normal emission
    assert _f_kz(16.85, 0.0, 0.0, 12.0) == pytest.approx(KVAC_CONST * np.sqrt(28.85))
    assert _f_kz(16.85, 0.0, 0.0, 12.0) == pytest.approx(2.752, abs=1e-3)
    # A larger inner potential must increase kz
    assert _f_kz(16.85, 0.3, 0.1, 15.0) > _f_kz(16.85, 0.3, 0.1, 12.0)


def test_kz_round_trip():
    hv, wf, BE, V0, kx, ky = 80.0, 4.4, -0.5, 12.0, 0.4, 0.2  # BE is E - EF
    kz = _f_kz(hv - wf + BE, kx, ky, V0)
    assert _f_inv_kz(kz, kx, ky, V0, BE, wf) == pytest.approx(hv)


def test_get_kz_cut_warns_on_default_V0(monkeypatch):
    calls = []
    monkeypatch.setattr(kc, "analysis_warning", lambda *a, **k: calls.append(a))
    _, kz_default = get_kz_cut()
    assert len(calls) == 1 and "V0=12" in calls[0][0]
    _, kz_explicit = get_kz_cut(V0=12)
    assert len(calls) == 1  # no warning when V0 is given
    np.testing.assert_allclose(kz_default, kz_explicit)


def test_k_convert_without_a_fermi_edge_asks_for_EF():
    from peaks.core.utils.sample_data import ExampleData

    disp = ExampleData.dispersion()
    deep = disp.isel(eV=slice(0, 50))  # far below EF: no edge to estimate
    assert deep.estimate_EF() is None
    with pytest.raises(ValueError, match="could not be estimated"):
        deep.k_convert(quiet=True)
    # With EF set from the full data, the same crop converts
    deep = deep.metadata.assign_EF_correction(disp.estimate_EF())
    assert "kx" in deep.k_convert(quiet=True).dims


@pytest.fixture(scope="module")
def hv_scan():
    hv = ExampleData.hv_map()
    return hv.isel(hv=slice(None, None, 4), theta_par=slice(None, None, 4)).isel(
        eV=slice(-300, None)
    )


@pytest.mark.parametrize("in_hv", [False, True])
def test_k_convert_hv_scan_keeps_the_scan_metadata(hv_scan, in_hv):
    result = hv_scan.k_convert(quiet=True, return_kz_scan_in_hv=in_hv)
    np.testing.assert_allclose(
        result.metadata.photon.hv.to("eV").magnitude,
        hv_scan.metadata.photon.hv.to("eV").magnitude,
    )
    records = [str(r.record) for r in result.attrs["_analysis_history"].records]
    assert not any("Dispersion extracted from hv scan" in r for r in records)
    assert "Converted to k-space" in records[-1]
