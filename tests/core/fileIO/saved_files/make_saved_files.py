"""Write the files used by test_saved_file_compatibility.py, with the peaks version on the path.

Run from a checkout of a release, e.g. for 0.6.0:
    PYTHONPATH=<checkout of v0.6.0> python make_saved_files.py <this folder>/0.6.0
Keep the files of earlier releases: newer peaks must still load them.
"""

import json
import sys
from pathlib import Path

import peaks
from peaks.core.fitting.fit import save_fit
from peaks.core.utils.datatree_utils import _dataarrays_to_datatree
from peaks.core.utils.sample_data import ExampleData


def _summary(da):
    """Values to check after loading: shape, coordinates, data and the stored metadata."""
    plain = da.pint.dequantify()
    return {
        "dims": list(plain.dims),
        "shape": list(plain.shape),
        "units": str(plain.attrs.get("units")),
        "sum": float(plain.sum()),
        "coords": {d: [float(plain[d][0]), float(plain[d][-1])] for d in plain.dims},
        "metadata": {
            k: json.loads(v.model_dump_json())
            for k, v in da.attrs.items()
            if hasattr(v, "model_dump_json") and k != "_analysis_history"
        },
        "n_history": len(da.history.get()) if hasattr(da.history, "get") else None,
    }


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    disp = ExampleData.dispersion().bin_data(eV=20, theta_par=20)
    disp.metadata.set_EF_correction(95.4)
    disp.metadata.set_normal_emission(theta_par=1.5)
    disp.save(str(out / "disp.nc"))

    disp2 = disp.norm()
    tree = _dataarrays_to_datatree([disp, disp2], names=["disp", "disp_norm"])
    tree.save(str(out / "tree.zarr"))

    mdc = ExampleData.dispersion().MDC(E=95.2, dE=0.05).bin_data(theta_par=10)
    fit = mdc.quick_fit.gaussian()
    save_fit(fit, out / "fit.pkl")

    expected = {
        "peaks_version": peaks.__version__,
        "disp": _summary(disp),
        "tree": {"disp": _summary(disp), "disp_norm": _summary(disp2)},
        "fit": {
            "data_vars": sorted(fit.data_vars),
            "center": float(fit["center"]),
            "sigma": float(fit["sigma"]),
        },
    }
    (out / "expected.json").write_text(json.dumps(expected, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
