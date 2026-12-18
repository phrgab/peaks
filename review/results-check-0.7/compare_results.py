# ruff: noqa: D102, D103, E741  (a review script: short accessor methods, and I for the inputs throughout)
"""Compare analysis results between two checkouts of peaks.

Runs the same analysis cases on the peaks example data in each checkout (one process per checkout), saves
every result, and reports any difference in values, coordinates, dtype, units, metadata or history, whether a
case changed its input in place, and the time and peak memory (tracemalloc) of each case. See README.md.

Usage (run from the root of each checkout, so that it imports that checkout's peaks):

    PYTHONPATH=. python <path to>/compare_results.py run <out_dir>
    STRICT=1 PYTHONPATH=. python <path to>/compare_results.py run <out_dir>   # strict read-only mode (0.7)
    python compare_results.py compare <baseline_dir> <new_dir> --report results.md

``run --only "=<case name>" ...`` runs only the named cases (a name without ``=`` matches as a substring), and
``merge <out_dir> <part dirs>`` combines split runs, for machines with less memory than a whole run needs.
Example files come from LOCAL_MIRROR_PATH if set, otherwise from Zenodo (cached in ~/.cache/peaks-results-check).

Notes
-----
- The large datasets are cropped (see ``Inputs``) so each run stays within a few GB of memory.
- Timings are wall-clock times of one call each (after a warm-up call of the numba kernels), so treat small
  differences as noise; peak memory is the tracemalloc peak during the call (numpy and dask allocations made
  through Python's allocator, in all threads), not the process RSS.
"""

import argparse
import gc
import json
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
import warnings

import numpy as np
import xarray as xr

MIRROR = os.environ.get("LOCAL_MIRROR_PATH", "")
# Example files read directly (lazily, or cropped), rather than through ExampleData
FILES = [
    "i05-59818.nxs",
    "i05-69294.nxs",
    "i05-1-24270_sm.nc",
    *(f"210326_GM2-667_GK_{i}.xy" for i in (1, 2, 3)),
]
CACHE = os.path.expanduser("~/.cache/peaks-results-check")


def _data_dir():
    """LOCAL_MIRROR_PATH if set, else a cache folder the example files are downloaded to once."""
    if MIRROR:
        return MIRROR
    from peaks.core.utils.sample_data import ZenodoDownloader

    missing = [f for f in FILES if not os.path.exists(os.path.join(CACHE, f))]
    if missing:
        os.makedirs(CACHE, exist_ok=True)
        with ZenodoDownloader(missing) as downloader:
            downloader.download()
            for f in missing:
                shutil.copy(os.path.join(downloader.fpath, f), CACHE)
    return CACHE


# ---------------------------------------------------------------------------------------------------------
# Normalising results to plain, picklable data
# ---------------------------------------------------------------------------------------------------------

# Differ between runs or checkouts without any change in the analysis: paths and modification times of the
# temporary copies of the example files, the peaks version string, and history times and callers
META_SKIP = {"filepath", "timestamp"}
HISTORY_SKIP = {
    "time",
    "time_stamp",
    "timestamp",
    "datetime",
    "caller",
    "call",
    "peaks version",
}
TMP_PATH = re.compile(r"/tmp/tmp[\w-]+/")
TIME_TAKEN = re.compile(r"Time taken: [\d.]+ ?s")


def _strip(obj, skip):
    if isinstance(obj, dict):
        return {k: _strip(v, skip) for k, v in obj.items() if k not in skip}
    if isinstance(obj, (list, tuple)):
        return [_strip(v, skip) for v in obj]
    return obj


def _metadata(da):
    """The peaks metadata models in attrs (not the history), as JSON text."""
    out = {}
    for key, value in da.attrs.items():
        if key == "_analysis_history":
            continue
        if hasattr(value, "model_dump"):
            value = _strip(value.model_dump(), META_SKIP)
        out[key] = value
    return TMP_PATH.sub("<tmp>/", json.dumps(out, default=str, sort_keys=True))


def _history(da):
    """Analysis history records, without times and callers (the record text is kept)."""
    h = da.attrs.get("_analysis_history")
    if h is None:
        return None
    records = h.model_dump(by_alias=True)["records"]
    text = json.dumps(_strip(records, HISTORY_SKIP), default=str, sort_keys=True)
    return TIME_TAKEN.sub("Time taken: <t>", TMP_PATH.sub("<tmp>/", text))


def _values(x):
    x = getattr(x, "magnitude", x)
    return np.asarray(x.compute() if hasattr(x, "compute") else x)


def normalise(obj):
    """Plain representation of a result: arrays, coordinates, dtype, units, metadata, history."""
    if isinstance(obj, xr.DataTree):
        return {
            "kind": "tree",
            "nodes": {
                node.path: normalise(node["data"])
                for node in obj.subtree
                if "data" in node.data_vars
            },
        }
    if isinstance(obj, xr.Dataset):
        out = {}
        for name, var in obj.data_vars.items():
            if (
                var.dtype == object
            ):  # e.g. lmfit ModelResults: keep only that they are there
                out[name] = {"kind": "objects", "n": int(var.size)}
            else:
                out[name] = normalise(var)
        return {"kind": "dataset", "vars": out}
    if isinstance(obj, xr.DataArray):
        units = getattr(obj.data, "units", None)
        units = obj.attrs.get("units") if units is None else units
        return {
            "kind": "da",
            "dims": obj.dims,
            "dtype": str(_values(obj.data).dtype),
            "lazy": hasattr(obj.data, "dask")
            or type(getattr(obj.data, "magnitude", None)).__module__.startswith("dask"),
            "values": _values(obj.data),
            "units": str(units) if units is not None else None,
            "coords": {
                name: (
                    c.dims,
                    _values(c.data),
                    str(getattr(c.data, "units", c.attrs.get("units"))),
                )
                for name, c in obj.coords.items()
            },
            "metadata": _metadata(obj),
            "history": _history(obj),
        }
    if isinstance(obj, (list, tuple)):
        return {"kind": "list", "items": [normalise(x) for x in obj]}
    if isinstance(obj, dict):
        return {"kind": "dict", "items": {str(k): normalise(v) for k, v in obj.items()}}
    if hasattr(obj, "magnitude"):
        return {
            "kind": "array",
            "values": np.asarray(obj.magnitude),
            "units": str(obj.units),
        }
    if isinstance(obj, (np.ndarray, np.generic, float, int, bool)):
        return {"kind": "array", "values": np.asarray(obj), "units": None}
    if obj is None:
        return {"kind": "none"}
    if hasattr(obj, "iterrows"):  # pandas DataFrame
        return {"kind": "array", "values": obj.to_numpy(), "units": None}
    return {"kind": "other", "repr": type(obj).__name__}


def snapshot(da):
    """What a case must not change in its input."""
    return normalise(da)


# ---------------------------------------------------------------------------------------------------------
# Inputs and cases
# ---------------------------------------------------------------------------------------------------------


class Inputs:
    """Example data, loaded once per run and cropped to keep memory modest. Each case gets a fresh copy."""

    def __init__(self):
        import peaks as pks
        from peaks.core.utils.sample_data import ExampleData as E

        self.pks, self.E = pks, E
        self._cache = {}
        self._dir = _data_dir()

    def _get(self, name, make):
        if name not in self._cache:
            self._cache[name] = make()
        return self._cache[name]

    def _file(self, f):
        return os.path.join(self._dir, f)

    def disp(self):
        return self._get("disp", lambda: self.E.dispersion())

    def gold(self):
        return self._get("gold", lambda: self.E.gold_reference())

    def FS(self):  # Fermi map near EF, |polar|, |theta_par| <= 10 deg
        return self._get(
            "FS",
            lambda: (
                self.pks.load(self._file("i05-59818.nxs"), lazy=True, quiet=True)
                .sel(
                    polar=slice(-10, 10),
                    theta_par=slice(-10, 10),
                    eV=slice(104.95, 105.25),
                )
                .compute()
            ),
        )

    def FS_lazy(self):
        return self.pks.load(self._file("i05-59818.nxs"), lazy=True, quiet=True).sel(
            polar=slice(-10, 10), theta_par=slice(-10, 10), eV=slice(104.95, 105.25)
        )

    def hv(self):  # hv scan near EF, |theta_par| <= 10 deg, every other hv
        return self._get(
            "hv",
            lambda: (
                self.pks.load(self._file("i05-69294.nxs"), lazy=True, quiet=True)
                .isel(hv=slice(None, None, 2))
                .sel(theta_par=slice(-10, 10))
                .compute()
            ),
        )

    def SM(self):
        return self._get("SM", lambda: self.E.SM())

    def SM_lazy(self):
        return self.pks.load(self._file("i05-1-24270_sm.nc"), lazy=True, quiet=True)

    def tree(self):
        return self._get(
            "tree",
            lambda: self.pks.load(
                [self._file(f"210326_GM2-667_GK_{i}.xy") for i in (1, 2, 3)]
            ),
        )


def cases(I):
    """name -> (input getter or None, function of the (fresh, deep-copied) input returning the result)."""
    import lmfit

    from peaks.core.fitting.fit import fit_gold

    disp, FS, hv, SM = I.disp, I.FS, I.hv, I.SM

    def FS_slice():
        return I.FS().MDC(E=105.15, dE=0.02)

    def mdc():
        return I.disp().MDC(E=105.25, dE=0.01)

    def edcs():
        return I.disp().EDC(k=(-2, 2, 1), dk=0.5).sel(eV=slice(104.9, 105.4))

    gauss = lmfit.models.GaussianModel() + lmfit.models.ConstantModel()

    def set_on_slice(d, edit):
        s = d.isel(eV=slice(0, 500))
        edit(s)
        return s

    return {
        # Loading
        "load/dispersion": (None, lambda _: I.E.dispersion()),
        "load/SM lazy, computed": (None, lambda _: I.SM_lazy().compute()),
        "load/parallel list": (
            None,
            lambda _: I.pks.load(
                [I._file(f"210326_GM2-667_GK_{i}.xy") for i in (1, 2, 3)], parallel=True
            ),
        ),
        # Slicing and integration
        "MDC/dispersion": (disp, lambda d: d.MDC(E=105.0, dE=0.02)),
        "EDC/dispersion": (disp, lambda d: d.EDC(k=0, dk=1)),
        "DC/FS polar": (FS, lambda d: d.DC(coord="polar", val=0, dval=2)),
        "DOS/FS": (FS, lambda d: d.DOS()),
        "DOS/FS lazy": (None, lambda _: I.FS_lazy().DOS().compute()),
        "tot/SM": (SM, lambda d: d.tot()),
        "tot/SM spatial_int": (SM, lambda d: d.tot(spatial_int=True)),
        "tot/SM lazy": (None, lambda _: I.SM_lazy().tot().compute()),
        "MDC/SM lazy": (None, lambda _: I.SM_lazy().MDC(E=75.5, dE=0.05).compute()),
        "mask_data/dispersion": (
            disp,
            lambda d: d.mask_data(
                {"theta_par": [-8, -5.5, -3.1, -5.6], "eV": [104.9, 104.9, 105.1, 105.1]}
            ),
        ),
        "extract_cut/FS slice": (
            FS_slice,
            lambda d: d.extract_cut(
                {"polar": -5, "theta_par": -5}, {"polar": 5, "theta_par": 6}
            ),
        ),
        "radial_cuts/FS slice": (
            FS_slice,
            lambda d: d.radial_cuts(num_azi=73, radius=5, polar=0, theta_par=0),
        ),
        # Normalisation and background
        "norm/dispersion max": (disp, lambda d: d.norm()),
        "norm/dispersion by eV DC": (disp, lambda d: d.norm(dim="eV")),
        "norm/dispersion ROI": (disp, lambda d: d.norm(eV=slice(104.6, 104.8))),
        "bgs/dispersion all": (disp, lambda d: d.bgs("all")),
        "bgs/dispersion by theta DC": (disp, lambda d: d.bgs("theta_par")),
        "bgs/dispersion region": (disp, lambda d: d.bgs(eV=slice(105.3, 105.37))),
        # Smoothing, derivatives
        "smooth/dispersion": (disp, lambda d: d.smooth(eV=0.02, theta_par=0.3)),
        "smooth/FS eager": (FS, lambda d: d.smooth(eV=0.02, theta_par=0.3, polar=0.5)),
        "smooth/FS lazy": (
            None,
            lambda _: I.FS_lazy().smooth(eV=0.02, theta_par=0.3, polar=0.5).compute(),
        ),
        "d2E/dispersion": (disp, lambda d: d.smooth(eV=0.02, theta_par=0.3).d2E()),
        "deriv/dispersion": (disp, lambda d: d.deriv(["theta_par", "eV"])),
        "curvature/dispersion": (
            disp,
            lambda d: d.smooth(eV=0.02, theta_par=0.3).curvature(eV=1, theta_par=10),
        ),
        "min_gradient/dispersion": (
            disp,
            lambda d: d.min_gradient(eV=0.02, theta_par=0.3),
        ),
        "bin_data/dispersion": (disp, lambda d: d.bin_data(eV=3, theta_par=2)),
        # Symmetry, rotation, degrid
        "sym/dispersion": (disp, lambda d: d.sym(theta_par=0.5)),
        "sym_nfold/FS slice": (
            FS_slice,
            lambda d: d.sym_nfold(nfold=6, polar=0, theta_par=0),
        ),
        "rotate/FS slice": (
            FS_slice,
            lambda d: d.rotate(rotation=12, polar=0, theta_par=0),
        ),
        "rotate/FS lazy": (
            None,
            lambda _: I.FS_lazy().rotate(rotation=12, polar=0, theta_par=0).compute(),
        ),
        "degrid/dispersion": (disp, lambda d: d.degrid()),
        "degrid/FS with reference": (FS, lambda d: d.degrid(reference=d.mean("polar"))),
        # Fermi level and k-conversion
        "estimate_EF/dispersion": (disp, lambda d: d.estimate_EF()),
        "estimate_EF/hv scan": (hv, lambda d: d.estimate_EF()),
        # Central columns only: the full-width gold stalls at the detector edge on both branches (a separate issue)
        "fit_gold/gold, 150 central columns": (
            lambda: I.gold().isel(theta_par=slice(200, 800, 4)),
            fit_gold,
        ),
        "k_convert/dispersion": (disp, lambda d: d.k_convert(quiet=True)),
        "k_convert/FS": (FS, lambda d: d.k_convert(quiet=True)),
        "k_convert/FS lazy": (
            None,
            lambda _: I.FS_lazy().k_convert(quiet=True).compute(),
        ),
        "k_convert/FS eV_slice": (
            FS,
            lambda d: d.k_convert(eV_slice=(0.0, 0.02), quiet=True),
        ),
        "k_convert/hv scan": (hv, lambda d: d.k_convert(quiet=True)),
        # Fitting
        "fit/MDC lorentzian": (mdc, lambda d: d.quick_fit.lorentzian()),
        "fit/EDC stack gaussian": (
            edcs,
            lambda d: d.fit(
                gauss,
                gauss.make_params(
                    center=105.25, sigma=0.05, amplitude=float(d.max()) * 0.1, c=0
                ),
                independent_var="eV",
            ),
        ),
        # Trees and metadata
        "sum_data/tree": (None, lambda _: I.tree().sum_data()),
        "merge_data/dispersion halves": (
            I.disp,
            lambda d: I.pks.merge_data(
                [d.sel(theta_par=slice(None, 2)), d.sel(theta_par=slice(-2, None))]
            ),
        ),
        "metadata/set_EF_correction on a slice": (
            disp,
            lambda d: set_on_slice(d, lambda s: s.metadata.set_EF_correction(0.1)),
        ),
        "metadata/set_normal_emission on a slice": (
            disp,
            lambda d: set_on_slice(
                d, lambda s: s.metadata.set_normal_emission(theta_par=1.0)
            ),
        ),
        "history/add on a slice": (
            disp,
            lambda d: set_on_slice(d, lambda s: s.history.add("test record")),
        ),
        # The copy-returning forms (0.7) where they exist; on the baseline the in-place form on a copy, so
        # the two must give the same result
        "metadata/EF correction, assign or set on a copy": (
            disp,
            lambda d: _assign_or_set(
                d,
                "assign_EF_correction",
                lambda c: c.metadata.set_EF_correction(0.1),
                0.1,
            ),
        ),
        "metadata/normal emission, assign or set on a copy": (
            disp,
            lambda d: _assign_or_set(
                d,
                "assign_normal_emission",
                lambda c: c.metadata.set_normal_emission(theta_par=1.0),
                {"theta_par": 1.0},
            ),
        ),
        "history/assign or add on a copy": (
            disp,
            lambda d: (
                d.history.assign("test record")
                if hasattr(d.history, "assign")
                else _add_on_copy(d)
            ),
        ),
        "save and load/dispersion": (disp, lambda d: _roundtrip(I, d)),
        # ML (spatial map), with fixed seeds
        "ML/SM_PCA": (SM, lambda d: d.ML.SM_PCA(PCs=5)),
        "ML/clusters": (SM, lambda d: _clusters(d)),
    }


def _assign_or_set(d, assign_name, set_on_copy, *args, **kwargs):
    if hasattr(d.metadata, assign_name):
        try:
            return getattr(d.metadata, assign_name)(*args, **kwargs)
        except NotImplementedError:  # a placeholder on the baseline
            pass
    c = d.copy(deep=True)
    set_on_copy(c)
    return c


def _add_on_copy(d):
    c = d.copy(deep=True)
    c.history.add("test record")
    return c


def _roundtrip(I, d):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "disp.nc")
        d.save(path) if hasattr(d, "save") else I.pks.save(d, path)
        return I.pks.load(path).compute()


def _clusters(d):
    import matplotlib.pyplot as plt

    labels = d.ML.clusters(num_clusters=3, seed=0)
    plt.close("all")
    return labels


# ---------------------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------------------


def run(out_dir, only=None):
    # Loading a list of files puts them in a set first, so the tree order (and sum_data's metadata) follows the
    # hash seed: fix it so both checkouts see the same order
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(
            sys.executable,
            [sys.executable, *sys.argv],
            {**os.environ, "PYTHONHASHSEED": "0"},
        )
    import matplotlib

    matplotlib.use("Agg")
    import peaks as pks

    # STRICT=1: run with the opt-in strict read-only mode (0.7), which must not change any result
    strict = os.environ.get("STRICT") == "1"
    if strict:
        pks.opts.data.read_only = True
    os.makedirs(out_dir, exist_ok=True)
    I = Inputs()
    # Warm up the numba kernels (compiled, or read from the on-disk cache), so timings measure the work
    I.FS().MDC(E=105.15, dE=0.02).rotate(rotation=1, polar=0, theta_par=0)
    I.disp().k_convert(quiet=True)

    results, info = {}, {}
    for name, make in cases(I).items():
        # "=name" matches one case exactly, so a large case can run in its own process
        if only and not any(name == o[1:] if o[0] == "=" else o in name for o in only):
            continue
        print(f"{name} ...", flush=True)
        try:
            getter, op = make
            d = getter().copy(deep=True) if getter else None
            check = [d] if d is not None else []
            func = lambda: op(d)  # noqa: E731, B023  (called at once, in this iteration)
            before = [snapshot(x) for x in check]
            gc.collect()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tracemalloc.start()
                t0 = time.perf_counter()
                result = func()
                if isinstance(result, (xr.DataArray, xr.Dataset)):
                    result = result.compute()
                t = time.perf_counter() - t0
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            results[name] = normalise(result)
            after = [snapshot(x) for x in check]
            mutated = [diff(b, a) for b, a in zip(before, after, strict=True)]
            info[name] = {
                "time": t,
                "peak": peak,
                "error": None,
                "input_changed": [m for m in mutated if m],
            }
        except Exception as e:  # noqa: BLE001  (record and carry on)
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            info[name] = {
                "time": None,
                "peak": None,
                "error": f"{type(e).__name__}: {e}"[:300],
                "input_changed": [],
            }
            print(f"   ERROR {info[name]['error']}", flush=True)
        result = d = None
        gc.collect()

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"], capture_output=True, text=True
    ).stdout.strip()
    meta = {
        "commit": commit,
        "branch": branch,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "xarray": xr.__version__,
        "peaks": pks.__version__,
        "strict": strict,
    }
    with open(os.path.join(out_dir, "results.pkl"), "wb") as f:
        pickle.dump({"meta": meta, "results": results, "info": info}, f)
    print(
        f"Saved {len(results)} results ({sum(1 for i in info.values() if i['error'])} errors) to {out_dir}"
    )


def merge(out_dir, part_dirs):
    parts = []
    for d in part_dirs:
        with open(os.path.join(d, "results.pkl"), "rb") as f:
            parts.append(pickle.load(f))
    merged = {"meta": parts[0]["meta"], "results": {}, "info": {}}
    for p in parts:
        merged["results"].update(p["results"])
        merged["info"].update(p["info"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.pkl"), "wb") as f:
        pickle.dump(merged, f)
    print(f"Merged {len(merged['info'])} cases into {out_dir}")


# ---------------------------------------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------------------------------------


def _array_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        a64, b64 = (
            a.astype(
                np.complex128 if "c" in a.dtype.kind + b.dtype.kind else np.float64
            ),
            b.astype(
                np.complex128 if "c" in a.dtype.kind + b.dtype.kind else np.float64
            ),
        )
        same_nan = np.array_equal(np.isnan(a64), np.isnan(b64))
        if not same_nan:
            return f"NaN positions differ ({int(np.isnan(a64).sum())} vs {int(np.isnan(b64).sum())} NaN)"
        ok = ~np.isnan(a64)
        if np.array_equal(a64[ok], b64[ok]):
            return None
        d = np.abs(a64[ok] - b64[ok])
        scale = np.nanmax(np.abs(a64[ok])) if ok.any() else 1
        return {
            "max_abs": float(d.max()),
            "max_rel_to_max": float(d.max() / scale) if scale else float("inf"),
        }
    if a.dtype.kind in "OUS" or b.dtype.kind in "OUS":
        return None if np.array_equal(a.astype(str), b.astype(str)) else "values differ"
    return None if np.array_equal(a, b) else "values differ"


def diff(a, b, path=""):
    """Differences between two normalised results, as a list of (path, what, detail)."""
    out = []
    if a.get("kind") != b.get("kind"):
        return [(path, "kind", f"{a.get('kind')} vs {b.get('kind')}")]
    k = a["kind"]
    if k == "da":
        if a["dims"] != b["dims"]:
            out.append((path, "dims", f"{a['dims']} vs {b['dims']}"))
        if a["dtype"] != b["dtype"]:
            out.append((path, "dtype", f"{a['dtype']} vs {b['dtype']}"))
        if a["units"] != b["units"]:
            out.append((path, "units", f"{a['units']} vs {b['units']}"))
        d = _array_diff(a["values"], b["values"])
        if d:
            out.append((path, "values", d))
        if set(a["coords"]) != set(b["coords"]):
            out.append(
                (path, "coord names", f"{sorted(set(a['coords']) ^ set(b['coords']))}")
            )
        for name in set(a["coords"]) & set(b["coords"]):
            ca, cb = a["coords"][name], b["coords"][name]
            if ca[0] != cb[0] or ca[2] != cb[2]:
                out.append(
                    (
                        path,
                        f"coord {name}",
                        f"dims/units {ca[0]},{ca[2]} vs {cb[0]},{cb[2]}",
                    )
                )
            d = _array_diff(ca[1], cb[1])
            if d:
                out.append((path, f"coord {name}", d))
        if a["metadata"] != b["metadata"]:
            out.append((path, "metadata", _json_diff(a["metadata"], b["metadata"])))
        if a["history"] != b["history"]:
            out.append((path, "history", _json_diff(a["history"], b["history"])))
    elif k == "dataset":
        for name in sorted(set(a["vars"]) | set(b["vars"])):
            if name not in a["vars"] or name not in b["vars"]:
                out.append((f"{path}/{name}", "variable", "missing in one"))
            else:
                out += diff(a["vars"][name], b["vars"][name], f"{path}/{name}")
    elif k == "tree":
        for name in sorted(set(a["nodes"]) | set(b["nodes"])):
            if name not in a["nodes"] or name not in b["nodes"]:
                out.append((f"{path}{name}", "node", "missing in one"))
            else:
                out += diff(a["nodes"][name], b["nodes"][name], f"{path}{name}")
    elif k in ("list", "dict"):
        ia, ib = a["items"], b["items"]
        keys = range(max(len(ia), len(ib))) if k == "list" else sorted(set(ia) | set(ib))
        for key in keys:
            try:
                out += diff(ia[key], ib[key], f"{path}[{key}]")
            except (IndexError, KeyError):
                out.append((f"{path}[{key}]", "item", "missing in one"))
    elif k == "array":
        d = _array_diff(a["values"], b["values"])
        if d:
            out.append((path, "values", d))
        if np.asarray(a["values"]).dtype != np.asarray(b["values"]).dtype:
            out.append(
                (
                    path,
                    "dtype",
                    f"{np.asarray(a['values']).dtype} vs {np.asarray(b['values']).dtype}",
                )
            )
        if a["units"] != b["units"]:
            out.append((path, "units", f"{a['units']} vs {b['units']}"))
    elif k == "objects":
        if a["n"] != b["n"]:
            out.append((path, "objects", f"{a['n']} vs {b['n']}"))
    elif k == "other":
        if a["repr"] != b["repr"]:
            out.append((path, "type", f"{a['repr']} vs {b['repr']}"))
    return out


def _json_diff(a, b):
    try:
        ja, jb = json.loads(a), json.loads(b)
    except (TypeError, ValueError):
        return "differs"
    changes = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                walk(
                    x.get(key, "<missing>"),
                    y.get(key, "<missing>"),
                    f"{p}.{key}" if p else key,
                )
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y, strict=True)):
                walk(u, v, f"{p}[{i}]")
        elif isinstance(x, list) and isinstance(
            y, list
        ):  # e.g. history records added or removed
            sx, sy = (
                [json.dumps(u, sort_keys=True) for u in x],
                [json.dumps(v, sort_keys=True) for v in y],
            )
            changes.extend(f"{p} only in baseline: {u[:150]}" for u in sx if u not in sy)
            changes.extend(f"{p} only in new: {v[:150]}" for v in sy if v not in sx)
        elif x != y:
            changes.append(f"{p}: {str(x)[:60]} -> {str(y)[:60]}")

    walk(ja, jb, "")
    return "; ".join(changes[:4]) + (
        f" (+{len(changes) - 4} more)" if len(changes) > 4 else ""
    )


def classify(diffs):
    """identical, rounding (float differences <= 1e-6 of the data maximum, or dtype only), or different."""
    if not diffs:
        return "identical"
    small = True
    for _, what, detail in diffs:
        if what == "dtype":
            continue
        if isinstance(detail, dict) and detail["max_rel_to_max"] <= 1e-6:
            continue
        small = False
    return "rounding" if small else "different"


def _fmt_detail(detail):
    if isinstance(detail, dict):
        return f"max |Δ| {detail['max_abs']:.3g} ({detail['max_rel_to_max']:.2g} of max)"
    return str(detail)


def compare(base_dir, new_dir, report):
    with open(os.path.join(base_dir, "results.pkl"), "rb") as f:
        A = pickle.load(f)
    with open(os.path.join(new_dir, "results.pkl"), "rb") as f:
        B = pickle.load(f)
    names = list(dict.fromkeys(list(B["info"]) + list(A["info"])))
    rows, details, summary = [], [], {}
    for name in names:
        ia, ib = A["info"].get(name), B["info"].get(name)
        if not ia or not ib or ia["error"] or ib["error"]:
            status = "error"
            details.append(
                (
                    name,
                    [
                        (
                            "",
                            "error",
                            f"baseline: {ia and ia['error']}; new: {ib and ib['error']}",
                        )
                    ],
                )
            )
        else:
            d = diff(A["results"][name], B["results"][name])
            status = classify(d)
            if d:
                details.append((name, d))
        changed_a = bool(ia and ia["input_changed"])
        changed_b = bool(ib and ib["input_changed"])
        summary[status] = summary.get(status, 0) + 1

        def ms(i):
            return f"{i['time'] * 1e3:.0f}" if i and i["time"] is not None else "–"

        def mb(i):
            return f"{i['peak'] / 2**20:.0f}" if i and i["peak"] is not None else "–"

        ratio = ""
        if ia and ib and ia["peak"] and ib["peak"]:
            ratio = f"{ib['peak'] / ia['peak']:.2f}"
        rows.append(
            f"| {name} | {status} | {'yes' if changed_a else 'no'} / {'yes' if changed_b else 'no'} | "
            f"{ms(ia)} / {ms(ib)} | {mb(ia)} / {mb(ib)} | {ratio} |"
        )
        for which, i in (("baseline", ia), ("new", ib)):
            if i and i["input_changed"]:
                details.append(
                    (
                        f"{name} (input changed, {which})",
                        [d for m in i["input_changed"] for d in m],
                    )
                )

    lines = [
        "## Results",
        "",
        f"Baseline: `{A['meta']['branch']}` at `{A['meta']['commit']}`; new: `{B['meta']['branch']}` at "
        f"`{B['meta']['commit']}`{' (strict read-only mode)' if B['meta'].get('strict') else ''} (Python {B['meta']['python']}, numpy {B['meta']['numpy']}, xarray "
        f"{B['meta']['xarray']}).",
        "",
        "Summary: "
        + ", ".join(f"{v} {k}" for k, v in sorted(summary.items()))
        + f" ({len(names)} cases).",
        "",
        "| Case | Result | Input changed (base / new) | Time ms (base / new) | Peak MiB (base / new) | Peak ratio |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "## Differences",
        "",
    ]
    if not details:
        lines.append("None.")
    for name, ds in details:
        lines.append(f"**{name}**")
        lines.append("")
        for p, what, detail in ds[:12]:
            lines.append(f"- `{p or '.'}` {what}: {_fmt_detail(detail)}")
        if len(ds) > 12:
            lines.append(f"- … {len(ds) - 12} more")
        lines.append("")
    text = "\n".join(lines)
    with open(report, "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out_dir")
    r.add_argument(
        "--only", nargs="*", help="run only cases whose names contain one of these"
    )
    m = sub.add_parser("merge", help="merge the results of runs split with --only")
    m.add_argument("out_dir")
    m.add_argument("part_dirs", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("base_dir")
    c.add_argument("new_dir")
    c.add_argument("--report", default="results.md")
    a = p.parse_args()
    if a.cmd == "run":
        run(a.out_dir, a.only)
    elif a.cmd == "merge":
        merge(a.out_dir, a.part_dirs)
    else:
        compare(a.base_dir, a.new_dir, a.report)
