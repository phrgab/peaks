# peaks: guide for working on the package

`peaks` is a Python package for loading, processing and analysing angle-resolved
photoemission (ARPES) and related spectroscopy data, built on `xarray` with `pint` units.
This file is for agents and people working **on** the package. To analyse data **with**
it, see the tool list in `TOOLS.md`.

## Repo layout

| Path | Contents |
|---|---|
| `peaks/core/fileIO/` | `load`/`save`, loader registry (`loc_registry.py`), base loader classes, beamline loaders in `loaders/` |
| `peaks/core/process/` | processing: `tools.py` (norm, bgs, bin, smooth, sym, merge…), `data_select.py` (DC/MDC/EDC), `differentiate.py`, `k_conversion.py` |
| `peaks/core/fitting/` | `fit`, `fit_gold`, `estimate_EF`, lmfit models, `quick_fit` accessor |
| `peaks/core/metadata/` | pydantic metadata models, `.metadata` and `.history` accessors |
| `peaks/core/accessors/` | registration of tools as xarray accessors |
| `peaks/core/display/`, `peaks/core/GUI/` | static plotting; `.disp()` (PyQt or inline) and `.iplot()` (hvplot) |
| `peaks/core/utils/` | `sample_data.py` (`ExampleData`), `datatree_utils.py`, misc helpers |
| `peaks/bz`, `peaks/ML`, `peaks/time_resolved`, `peaks/xps` | Brillouin zones (`ase`), clustering and PCA (`scikit-learn`), the `.tr` accessor, XPS `CoreLevels` |
| `tests/` | pytest suite, mirroring `peaks/` |
| `tutorials/` | user-guide notebooks (stored without outputs) |
| `docs/` | Sphinx (MyST, myst-nb, autoapi, napoleon) |

## Core design rules

**Data objects.** Data are `xr.DataArray`. Collections of scans are `xr.DataTree`
whose leaves are `Dataset`s holding a single variable `data`. Tools are plain functions
taking the xarray object as their first argument, also exposed as accessor methods
(`da.smooth(...)`).

**Tools return new data and never change their input.** Notebooks (and marimo in
particular, which does not track mutation) rely on this. Return a new object; where only
attrs change, `da.copy(deep=False)` shares the data and gives a new attrs dict. Use the
copy-returning forms (`da.history.assign(...)`, `assign_*` metadata methods) in new code.
The in-place forms (`set_*`, metadata assignment, `history.add`, `tr.set_t0*`) stay for
users who want them; tutorials and docs use the copy-returning forms. `dt.add` and
`add_scan_group` are deprecated: they call `warn_in_place` (`peaks/core/utils/misc.py`),
which issues a `FutureWarning` naming the replacement, and the test suite turns that
warning into an error. Inside peaks use the private forms (`history._add`,
`metadata._set_*`, `MetadataItem._set` / `._update`, `datatree_utils._add`). Do not add new
in-place API.

**Read-only results.** Decorate every public tool with `@read_only_result`
(`peaks/core/utils/misc.py`) as its outermost decorator: in strict mode
(`pks.opts.data.read_only`) its result is then read-only. A test checks every registered tool.

**Accessor registration.** Add a new tool's name to `functions_to_register` in
`peaks/core/accessors/dataarray_accessors.py` (and `dataset_accessors.py` /
`datatree_accessors.py` as appropriate) under its module path relative to `peaks.core`.
Registration is lazy (`register_lazy_accessor` in `accessor_methods.py`): the module is
imported on first use. On `DataTree`, `functions_to_register_for_iterable_accessor` maps a
tool over every leaf; `functions_to_register_for_direct_accessor` passes the whole tree.
Namespaced accessors (`.metadata`, `.history`, `.quick_fit`, `.tr`, `.iplot`) are classes
registered with `xr.register_dataarray_accessor`. Registration warns if a name already
exists: never shadow an xarray method.

**Analysis history.** Every tool that returns data appends a record, with
`da = da.history.assign(text)` or the `@update_history_decorator(text)` wrapper
(`peaks/core/metadata/history.py`). History lives in `attrs["_analysis_history"]` and is
saved with the data.

**Metadata.** Pydantic models (`peaks/core/metadata/base_metadata_models.py`) stored in
`attrs` under `_scan`, `_calibration`, `_analyser`, `_manipulator`, `_photon`,
`_temperature` (plus `_optics`, `_pump` where relevant). Loaders fill them through the
parser methods listed in their class attribute `_metadata_parsers`. To add a field,
extend the model with a default, so old files still load, and the relevant parser.

**Units.** Coordinates carry `pint` units through `pint_xarray`; `pks.ureg` is the
registry. Width and offset arguments accept floats (axis units) or `pint.Quantity`; keep
both working. Wrap unit-unaware numerics with `dequantify_quantify_wrapper`
(`peaks/core/utils/misc.py`).

**Axis names.** `eV`, `theta_par`, `k_par`, `kx`, `ky`, `kz`, `hv`, `x1`, `x2`, `x3`, `t`,
plus manipulator and deflector axes such as `polar`, `tilt`, `ana_polar`, `defl_perp`.
Angle conventions follow Ishida and Shin, Rev. Sci. Instrum. 89, 043903 (2018); see
`docs/source/explanations/angle_conventions.md`.

**Docstrings.** NumPy style (napoleon). A new public tool also gets an entry in
`TOOLS.md`.

**Warnings to users.** Use `analysis_warning(text, warn_type, title)` from
`peaks/core/utils/misc.py`, not `warnings.warn`, for analysis-level notices (it renders
in notebooks and marimo). Deprecations use `FutureWarning`, naming the replacement.

## Writing code now: keep a later split possible

`peaks` is currently a single package, but may in the future be split into separate
packages for core, arpes, sim, other techniques, etc. New code should not make such a
split harder:

- Keep technique-specific code (ARPES geometry, k-conversion, analyser specifics) in its
  own modules, apart from the generic data-model, metadata, units and processing code.
  Do not start a new `arpes/` folder; a planned move will gather the existing ARPES code.
- Analysis code should not look up the loader class at run time. Information a tool
  needs from the loader (e.g. sign conventions) belongs in the metadata, set at load time.
- Optional features import lazily and guard their extras, with a clear error naming the
  extra to install, as `peaks/bz` and `peaks/ML` do.
- New tools say what data they apply to (dimensions, required metadata) in their
  docstring, and raise a clear error otherwise.
- Do not rename or move modules that hold metadata models or fit models: saved files
  store their module paths (`.nc`, `.zarr`, `save_fit`).

## Dev workflow

```bash
pip install -e ".[dev,structure,ML]"   # add ,docs to build docs
pre-commit install                      # ruff check, ruff format, nbstripout (tutorials)
pytest                                  # what CI runs
pytest -m browser tests/browser         # opt-in inline-viewer tests (.[browser-tests], playwright)
```

- Ruff (line length 89, version pinned in `.pre-commit-config.yaml`) for lint and
  format. CI fails on any change `ruff check` / `ruff format` / `nbstripout` would make.
- Tutorials in `tutorials/*.ipynb` are stored without outputs and must run with no local
  data (use `ExampleData`). `docs/build_docs.sh` copies them into the docs; `--exec-nb`
  executes them. The API reference is built by autoapi.
- Refer to objects with cross-reference roles and full names, so Sphinx links them
  (intersphinx for other packages): in docstrings, `` :class:`xarray.DataArray` ``,
  `` :func:`peaks.core.process.tools.norm` ``; in tutorial Markdown cells (MyST),
  `` {class}`xarray.DataArray` ``, `` {func}`peaks.core.process.tools.norm` ``. A package
  not yet in `intersphinx_mapping` in `docs/source/conf.py` should be added there.
- Add a `CHANGELOG.md` entry (Keep a Changelog format) for every PR: usually one line in
  the style of the existing entries, ending with a PR link placeholder
  `([PR#XX](https://github.com/phrgab/peaks/pull/XX))` to fill in once the number is known.
- Write in British English.

## Testing conventions

- Example data come from `peaks.core.utils.sample_data` (`ExampleData.<name>()`,
  downloaded from Zenodo and cached; `ZenodoDownloader` for raw files). Set
  `LOCAL_MIRROR_PATH` to use a local copy. Use session- or module-scoped fixtures for
  loads.
- Loader tests (`tests/core/fileIO/`) load a real file and check dims, coords, units and
  parsed metadata. Small synthetic `DataArray`s with units are preferred for processing
  tests.
- A test for a fix should fail on the old code.
- Files saved by earlier releases in `tests/core/fileIO/saved_files/` must keep loading;
  do not regenerate them.
- New loaders: subclass the relevant base class, decorate with `@register_loader`
  (`loc_registry.py`), and follow `docs/source/explanations/file_loaders.md`.

## Things to avoid

- Renaming or removing accessor names or keyword arguments without a deprecation path:
  notebooks in the wild depend on them.
- Silently changing coordinate, sign or angle conventions, or the meaning of `eV`
  (kinetic or binding is recorded in `_analyser.scan.eV_type`).
- Dropping attrs: use `keep_attrs=True` or copy attrs so metadata and history survive.
- Changing the input object, its attrs or its metadata models (see above).
- Stripping units from returned coordinates, or returning bare floats where a `Quantity`
  was passed in.
- Computing lazy (dask) data inside tools that do not need the values.
