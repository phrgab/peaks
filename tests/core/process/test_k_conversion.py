import numpy as np
import pytest

from peaks.core.process import k_conversion
from peaks.core.process.k_conversion import (
    KVAC_CONST,
    _f_inv_kz,
    _f_kz,
    get_kz_cut,
)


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
    monkeypatch.setattr(
        k_conversion, "analysis_warning", lambda *a, **k: calls.append(a)
    )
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
    deep.metadata.set_EF_correction(disp.estimate_EF())
    assert "kx" in deep.k_convert(quiet=True).dims
