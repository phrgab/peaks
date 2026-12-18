"""Files saved by earlier peaks releases still load, with the same data and metadata.

The files in saved_files/<version>/ were written by that release with saved_files/make_saved_files.py.
"""

import json
from pathlib import Path

import pytest

from peaks.core.fileIO.data_loading import load
from peaks.core.fitting.fit import load_fit

SAVED = Path(__file__).parent / "saved_files"
VERSIONS = sorted(p.name for p in SAVED.iterdir() if (p / "expected.json").exists())


def _check_subset(old, new, path="metadata"):
    """Everything the old file stored must read back the same; newer peaks may add fields."""
    if isinstance(old, dict):
        assert isinstance(new, dict), path
        for k, v in old.items():
            assert k in new, f"{path}.{k} missing"
            _check_subset(v, new[k], f"{path}.{k}")
    elif isinstance(old, float):
        assert new == pytest.approx(old), path
    else:
        assert new == old, path


def _check_da(da, expected):
    plain = da.pint.dequantify()
    assert list(plain.dims) == expected["dims"]
    assert list(plain.shape) == expected["shape"]
    assert str(plain.attrs.get("units")) == expected["units"]
    assert float(plain.sum()) == pytest.approx(expected["sum"])
    for d, (first, last) in expected["coords"].items():
        assert [float(plain[d][0]), float(plain[d][-1])] == pytest.approx([first, last])
    metadata = {
        k: json.loads(v.model_dump_json())
        for k, v in da.attrs.items()
        if hasattr(v, "model_dump_json") and k != "_analysis_history"
    }
    _check_subset(expected["metadata"], metadata)
    assert len(da.history.get()) >= expected["n_history"]


@pytest.fixture(params=VERSIONS)
def saved(request):
    folder = SAVED / request.param
    return folder, json.loads((folder / "expected.json").read_text())


def test_netcdf(saved):
    folder, expected = saved
    _check_da(load(str(folder / "disp.nc")), expected["disp"])


def test_zarr_tree(saved):
    folder, expected = saved
    tree = load(str(folder / "tree.zarr"))
    for name, exp in expected["tree"].items():
        _check_da(tree[name].get_DataArray(), exp)


def test_save_fit(saved):
    folder, expected = saved
    fit = load_fit(folder / "fit.pkl")
    assert sorted(fit.data_vars) == expected["fit"]["data_vars"]
    assert float(fit["center"]) == pytest.approx(expected["fit"]["center"])
    assert float(fit["sigma"]) == pytest.approx(expected["fit"]["sigma"])
