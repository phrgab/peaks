# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0.dev] - Unreleased

### Added

- `.metadata.assign_EF_correction(_like)` and `.metadata.assign_normal_emission(_like)`: non-mutating versions of the `set_*` methods, returning a copy that shares the data ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- Non-mutating metadata edits: `.metadata.<group>.assign(...)` (e.g. `da.metadata.photon.assign(hv=21.2)`), `.metadata.assign(<group>={...})` for several groups, and `assign`, `assign_EF_correction(_like)` and `assign_normal_emission_like` on DataTrees, returning a new DataTree
- `dt.assign_data(...)`: non-mutating version of `dt.add`, returning a new DataTree that shares the data
- Opt-in strict read-only mode, `pks.opts.data.read_only = True`: loaded data, the results of every peaks tool (method or function), and both sides of shared data are read-only, without copies, so nothing can change through another object; see the explanation page on shared data ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- Data returned shared with the input (by the `assign` methods, `drop_nan_borders`, `drop_zero_borders`, `tr.assign_t0`) are read-only (data and non-index coordinates), so in-place arithmetic on the result (`x /= 3`) raises instead of also changing the input; write `x = x / 3`. `disp_from_hv` and `tr.assign_t0(0)` too. Dask data get their own arrays, so in-place changes stay on one side; functions wrapped with `update_history_decorator` receive the caller's data read-only. Lazily loaded data stay lazy. See the new explanation page on shared data ([PR#XX](https://github.com/phrgab/peaks/pull/XX))

### Fixed

- Lazy (dask) `k_convert`, `rotate` and `sym_nfold` crashing Python when numba uses its `workqueue` threading layer ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `set_normal_emission` changing the dict passed to it ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `k_convert` of an hv scan keeping the photon energy of one slice (`photon.hv`) and a stray "Dispersion extracted" history record; the result keeps the scan's metadata ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `load(..., parallel=True)` loading the files one after another (HDF5/NeXus files still gain little, as h5py reads one at a time) ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- Metadata and history changes (`.metadata` setters, `set_EF_correction`, `set_normal_emission`, `history.add`, `tr.set_t0`, `save`) made on a slice, a result or a DataTree built from an array also changing that array; such a change now stays on the object it was made on, so set metadata on the array you will go on using ([PR#XX](https://github.com/phrgab/peaks/pull/XX))

### Deprecated

- `dt.add` and `dt.add_scan_group` change the DataTree in place and now issue a `FutureWarning`; use `dt = dt.assign_data(...)` and the new `dt = dt.assign_scan_group(...)`. The other in-place methods (`set_*`, assigning metadata, `history.add`, `tr.set_t0`) stay; the tutorials, docs and the code the viewers copy now use their copy-returning `assign` forms ([PR#XX](https://github.com/phrgab/peaks/pull/XX))

### Changed

- `smooth` and `degrid` return float32 for float32 data rather than promoting to float64 ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `k_convert` of Fermi maps and hv scans works out the new grid in slabs, greatly reducing memory use ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `k_convert`, `DOS`, `tot`, `estimate_EF`, `norm`, `bgs`, `MDC`/`EDC`/`DC`, `radial_cuts`, `extract_cut`, `mask_data`, `smooth`, `sym`, `sym_nfold`, `rotate`, `degrid`, `deriv`, `curvature`, `sum_data`, `merge_data`, `fit`, `save`, `disp` and `iplot` make fewer or no full-size copies of the input data ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- Recording analysis history no longer inspects the whole call stack, making quick operations such as `MDC` ~4x faster in notebooks ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `import peaks` is ~0.25 s faster, as `panel` is only imported when `plot_fit` needs it ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `k_convert` of lazily loaded data with no Fermi level set remembers the estimated Fermi level (without writing it to the metadata), so repeat calls do not re-read the whole file ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- `smooth` keeps lazily loaded (dask) data lazy, smoothing chunk by chunk in parallel with overlaps so the result matches smoothing the whole array (~3x faster for a 1 GB Fermi map) ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- The numba interpolation kernels are cached on disk, so the first `k_convert`, `rotate` etc. in a new session no longer waits ~0.3 s per kernel to compile ([PR#XX](https://github.com/phrgab/peaks/pull/XX))
- Lazily loaded spatial maps (and those saved in a DataTree) are chunked only along the spatial dimensions (~64 MiB chunks of whole spectra), making `tot`, `DOS` and `MDC` faster and lazy `k_convert` use less memory; DataTrees saved by earlier versions keep their saved chunks until saved again ([PR#XX](https://github.com/phrgab/peaks/pull/XX))

## [0.6.1.dev] - Unreleased

### Added

- `fit_gold` takes the polynomial order of the EF correction as `EF_correction_order` (0–7); `EF_correction_type` still works but is deprecated ([PR#97](https://github.com/phrgab/peaks/pull/97))
- `reference` option for `degrid`, to extract the mesh pattern from a 2D image, e.g. the mean of a map over its scan dimension ([PR#102](https://github.com/phrgab/peaks/pull/102))
- `seed` option for `clusters` and `clusters_explore`, for reproducible clusters and cluster numbering ([PR#103](https://github.com/phrgab/peaks/pull/103))
- The ML tools work on lazily loaded spatial maps that do not fit in memory: PCA is fitted block by block, and new `pca_method` and `kmeans_method` options select exact or incremental PCA and exact or mini-batch k-means ([pr#103](https://github.com/phrgab/peaks/pull/103))
- `bz_corners` gives the corners of the surface Brillouin zone (calculated by `ase`), and `sym_points` takes `rotate`, both matching `plot_bz` with the same arguments ([PR#105](https://github.com/phrgab/peaks/pull/105))
- `clip_to_bz` shows a Fermi surface map (or any image) only inside a Brillouin zone, with the axis limits fitted to it ([PR#105](https://github.com/phrgab/peaks/pull/105))
- `mark_sym_points` marks high-symmetry points on Fermi surface maps (dots) and dispersions (lines); adds a style default in `pks.opts.bz.sym_points` ([PR#105](https://github.com/phrgab/peaks/pull/105))
- `plot_cube` to plot a 3D visualisation of a data cube, with an optional cut-out ([PR#106](https://github.com/phrgab/peaks/pull/106))
- `.plot()` on a `DataTree` node holding a single scan; on a group of scans it raises an `AttributeError` ([PR#107](https://github.com/phrgab/peaks/pull/107))

### Fixed

- Inner potential sign in kz conversion: `V0` is now the usual positive sign; if you passed a negative `V0` to compensate before, now flip its sign ([PR#96](https://github.com/phrgab/peaks/pull/96))
- `fit_gold` now takes the sample temperature from the metadata (10 K with a warning if missing) instead of always assuming 10 K ([PR#97](https://github.com/phrgab/peaks/pull/97))
- Clear error for an unknown `EF_correction_type` in `fit_gold` ([PR#97](https://github.com/phrgab/peaks/pull/97))
- Interpolation at grid edges (e.g. in `k_convert`): no extrapolation, and spurious negative values, just below the first coordinate; points exactly on the first or last coordinate are no longer NaN ([PR#98](https://github.com/phrgab/peaks/pull/98))
- NaN on the analyser axis in the angle transformations for analysers with deflectors ([PR#98](https://github.com/phrgab/peaks/pull/98))
- `k_convert` crashing on data with no photon energy in the metadata ([PR#100](https://github.com/phrgab/peaks/pull/100))
- `correct_swept_scan_bad_pixels` interpolating incorrectly across bad regions wider than one pixel ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Pixel-size error in the Gaussian convolution of fit models (e.g. `fit_gold`) and in `estimate_EF` ([PR#100](https://github.com/phrgab/peaks/pull/100))
- `k_convert`, `rotate`, `sym_nfold` and `merge_data` (EF alignment) failing on lazily loaded (dask) data ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Analysis warnings printing only an object repr outside notebooks ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Lazily loaded ARPES data being promoted to float64 rather than staying float32 as when loaded eagerly ([PR#100](https://github.com/phrgab/peaks/pull/100))
- `disp_from_hv` and `estimate_EF` overwriting the photon energies in the metadata of the hv scan they were called on ([PR#100](https://github.com/phrgab/peaks/pull/100))
- `estimate_EF` (and so `k_convert`) reading a lazily loaded hv scan from file once per photon energy ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Sign error in the Shirley background (`bgs("Shirley")`), which gave the wrong background ([PR#99](https://github.com/phrgab/peaks/pull/99))
- `plot_DCs` with `ax=` labelled and resized pyplot's current figure instead of the given axes ([PR#101](https://github.com/phrgab/peaks/pull/101))
- Fixes to ML tools (import errors and accessors registrations, vectorisation for speed-up, dimension-ordering fragility) ([PR#103](https://github.com/phrgab/peaks/pull/103))
- `sym_nfold` returned `inf` or wrongly scaled data when no part of the output grid was left uncovered (e.g. symmetrising a single quadrant) ([PR#104](https://github.com/phrgab/peaks/pull/104))
- `plot_bz` and `sym_points` with `surface=` failing unless `ase.build` had been imported elsewhere, and not rejecting surface indices of the wrong length ([PR#105](https://github.com/phrgab/peaks/pull/105))
- `drop_nan_borders` trims edges that are all NaN; previously trimmed every edge slice holding any NaN, and nothing when every slice held one. ([PR#107](https://github.com/phrgab/peaks/pull/107))
- `k_convert` of data without a Fermi edge and no EF correction set now says to set one, instead of failing inside `set_EF_correction` ([PR#107](https://github.com/phrgab/peaks/pull/107))
- Loading a list of files keeps the order given, and files matching a wildcard load in natural sort order ([PR#107](https://github.com/phrgab/peaks/pull/107))
- `save_fit` failed with a PicklingError on fit results carrying the manipulator metadata; data with peaks metadata now pickle, and NetCDF files rebuild the manipulator metadata from the file rather than the original loader ([PR#107](https://github.com/phrgab/peaks/pull/107))
- `dt.tr.set_t0` and `dt.tr.set_t0_like` on a `DataTree` raise a clear error pointing to `assign_t0` / `assign_t0_like`; before, they failed after already changing `t0_position` in the tree ([PR#107](https://github.com/phrgab/peaks/pull/107))
- `dt.add(tree, name=...)` no longer renames the `DataTree` passed in ([PR#107](https://github.com/phrgab/peaks/pull/107))

### Changed

- `peaks.bz` imports without `ase` or `trimesh`; the functions that need them raise the install hint when called ([PR#105](https://github.com/phrgab/peaks/pull/105))
- `AGENTS.md` is now an agents guide for working on the package (design rules, forward compatibility, workflow); the tool list moved to `TOOLS.md` ([PR#108](https://github.com/phrgab/peaks/pull/108))
- `fit_gold` reports the resolution as a Gaussian FWHM; the returned `sigma_conv` is unchanged ([PR#97](https://github.com/phrgab/peaks/pull/97))
- `k_convert` no longer sets negative values to zero, and leaves regions outside the measured range as NaN ([PR#98](https://github.com/phrgab/peaks/pull/98))
- `smooth` and `min_gradient` apply the requested FWHM exactly rather than rounding it to whole pixels ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Guidance on choosing the `curvature` free parameters in its docstring ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Interpolation-based tools (`k_convert`, `rotate`, `sym_nfold`, `radial_cuts`, `extract_cut`) return float32 for float32 data rather than promoting to float64, halving the output size ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Small updates to tutorials ([PR#100](https://github.com/phrgab/peaks/pull/100))
- Shirley background: `max_iterations` raised from 10 to 50 and `num_avg` from 1 to 3, convergence now judged relative to the step height, and vectorised integral for speed-up ([PR#99](https://github.com/phrgab/peaks/pull/99))
- `degrid` now filters the log of the data, finds mesh peaks relative to the local FFT background and predicts their harmonics, reducing ringing at sharp features; `cutoff` is now a multiple of that background ([PR#102](https://github.com/phrgab/peaks/pull/102))
- The ML tools are accessed via the `.ML` namespace, e.g. `data.ML.clusters(...)` rather than `data.clusters(...)`, and `clusters` no longer plots ([PR#103](https://github.com/phrgab/peaks/pull/103))
- The ML tools (`ML_pre_proc`, `PCA_explore`, `clusters_explore`, `clusters`) normalise each spectrum by default (`norm=True`), and `norm` now divides by the mean of the spectrum rather than its maximum; pass `norm=False` for the previous default ([PR#103](https://github.com/phrgab/peaks/pull/103))
- `sym_nfold` blends the rotated copies towards the edges of their measured range (new `feather` argument, default 0.1; 0 restores the hard edges), removing intensity steps where the number of overlapping copies changes ([PR#104](https://github.com/phrgab/peaks/pull/104))
- `plot_3d_stack` draws on 2D axes in an orthographic projection; `aspect` is deprecated in favour of `height`; `plot_3d_stack` and `plot_cube` accept colour limits as percentiles, e.g. `vmax="99.5%"` ([PR#106](https://github.com/phrgab/peaks/pull/106))

### Removed

- `downsample` argument of `plot_3d_stack`: slices are drawn at full resolution; bin the data first if needed ([PR#106](https://github.com/phrgab/peaks/pull/106))
- `peaks.core.fileIO.helper_functions` (`make_hv_scan`), which could no longer be imported; use `merge_data` on a DataTree of the dispersions instead ([PR#107](https://github.com/phrgab/peaks/pull/107))

## [0.6.0] - 2026-11-18

### Added

- (Alpha) Inline notebook backend for the display panels in JupyterLab and marimo: `pks.opts.gui.backend = "notebook"` or `data.disp(backend="notebook")` (optional `notebook` extra) ([PR#93](https://github.com/phrgab/peaks/pull/93))
- `pks.gui.suspend_all()`, `pks.gui.close_all()` and `pks.gui.viewers()` to manage open display panels ([PR#93](https://github.com/phrgab/peaks/pull/93))
- `flat_field_correction` for dividing data by a normalised detector flat-field reference ([PR#90](https://github.com/phrgab/peaks/pull/90))
- (Alpha) Support for loading Momentum Microscope data from Diamond beamline I09 ([PR#90](https://github.com/phrgab/peaks/pull/90))
- `norm_by_I0` for normalising data by an I0 monitor, stored by the Diamond I05 and I09 loaders as an `I0` coordinate ([PR#90](https://github.com/phrgab/peaks/pull/90))

### Fixed

- Parsing analyser slit identifiers when numeric ([PR#89](https://github.com/phrgab/peaks/pull/89))
- Closed display panels could stay in memory, and **Copy** could run several times ([PR#93](https://github.com/phrgab/peaks/pull/93))
- The 4D display panel's crosshair lagged behind its sliders ([PR#93](https://github.com/phrgab/peaks/pull/93))

### Changed

- Small updates to tutorials ([PR#90](https://github.com/phrgab/peaks/pull/90))
- Changes to the tutorial data (removed `ExampleData.nano_focus_w_I0norm`; added I09 example data and flatfield corrections) ([PR#90](https://github.com/phrgab/peaks/pull/90))
- `radial_cuts` azimuth convention is now documented and configurable via the new `azi_zero` and `azi_direction` options ([PR#91](https://github.com/phrgab/peaks/pull/91))
- The 4D display panel's ROI messages and confirmations no longer block the Python session ([PR#93](https://github.com/phrgab/peaks/pull/93))

### Removed

- `norm_by_I0` option of `load` for Diamond I05 data; use `data.norm_by_I0()` after loading instead ([PR#90](https://github.com/phrgab/peaks/pull/90))
- The `pyperclip` dependency: native display panels copy with Qt's clipboard ([PR#93](https://github.com/phrgab/peaks/pull/93))

## [0.5.4] - 2026-10-09

### Added

- (Alpha) Support for loading NeXus data from the Bloch beamline at MAX IV. Tested on data acquired in August 2026, covering fly-scan spatial maps, photon-energy scans, deflector maps and fixed/swept dispersions ([PR#85](https://github.com/phrgab/peaks/pull/85))
- Citation file ([PR#86](https://github.com/phrgab/peaks/pull/86))

### Fixed

- `ibw` co-ordinates were up to one step short at their upper end, clear in some spatial maps ([PR#84](https://github.com/phrgab/peaks/pull/84))
- Arrow-key navigation in the 4D display panel updated the dispersion one step behind the crosshair ([PR#84](https://github.com/phrgab/peaks/pull/84))

### Changed

- Minor doc fixes ([PR#80](https://github.com/phrgab/peaks/pull/80))
- Crosshair readout precision in the 4D display panel in now derived from the axis step size. This was hard-coded to two decimal places ([PR#84](https://github.com/phrgab/peaks/pull/84))

## [0.5.3] - 2026-08-11

### Added

- Progress bar support for running in marimo notebooks. `analysis_warning`s now render as native marimo callouts when running inside marimo ([PR#56](https://github.com/phrgab/peaks/pull/56))
- Support fly-scan spatial maps for Diamond I05 data (both branches) ([PR#69](https://github.com/phrgab/peaks/pull/69))
- Hardcode the CIF file (structure example data) into the git repo and use it in tutorials when available ([PR#76](https://github.com/phrgab/peaks/pull/76))

### Fixed

- `plot_grid` renders with a distorted aspect ratio in marimo notebooks when the figure is wider than the notebook column ([PR#56](https://github.com/phrgab/peaks/pull/56))
- `ZeroDivisionError` in `disp` colour bar for constant-value data slices ([PR#57](https://github.com/phrgab/peaks/pull/57))
- Metadata reports `[nan, nan]` when a scan contains a few NaN readbacks ([PR#57](https://github.com/phrgab/peaks/pull/57))
- Hard-coded `focus` dimension in `plot_nanofocus` ([PR#58](https://github.com/phrgab/peaks/pull/58))
- Non-monotonic and repeated data at end of travel in i05 nano ana_polar maps ([PR#58](https://github.com/phrgab/peaks/pull/58))
- Clicking _Copy_ in a `disp` panel raises `PyperclipException` on systems without a clipboard mechanism; text is now printed for manual copying instead ([PR#59](https://github.com/phrgab/peaks/pull/59))
- Minor doc fixes ([PR#61](https://github.com/phrgab/peaks/pull/61), [PR#76](https://github.com/phrgab/peaks/pull/76), [PR#77](https://github.com/phrgab/peaks/pull/77))
- Metadata readings of say and saz are swapped in Diamond i05 HR loader ([PR#64](https://github.com/phrgab/peaks/pull/64))
- `.disp` now raises a clear error when a multi-leaf `DataTree` contains no suitable data ([PR#65](https://github.com/phrgab/peaks/pull/65))
- Documented that `.pint.chunk()` should be used when chunking quantified in-memory data ([PR#66](https://github.com/phrgab/peaks/pull/66))
- Inverted lazy-loading threshold and missing dask chunking in `NetCDFLoader` ([PR#66](https://github.com/phrgab/peaks/pull/66))
- Intermittent bug where interactive fit plots (`plot_fit`) would fail to render in the built docs ([PR#67](https://github.com/phrgab/peaks/pull/67))
- Cap embedded slider states in docs builds ([PR#67](https://github.com/phrgab/peaks/pull/67))
- Missing units on the deflector metadata for I05 data that can break k-conversion ([PR#71](https://github.com/phrgab/peaks/pull/71))
- Fix sample-data source logging leaking into built docs - gate it behind a separate opt-in env var ([PR#73](https://github.com/phrgab/peaks/pull/73))
- Raises a clear error if `ase` or `trimesh` is missing when importing the structure module ([PR#76](https://github.com/phrgab/peaks/pull/76))
- Static inline interactive `iplot` in docs. Multi-dimensional `iplot`s now each have a few frames to animate over ([PR#76](https://github.com/phrgab/peaks/pull/76))

### Changed

- Limit font size and max lines of titles in `plot_fit` outputs ([PR#56](https://github.com/phrgab/peaks/pull/56))
- Automatically enable Qt6 event-loop integration when running from Jupyter/IPython, with simultaneous viewer management handled by a `pks.opt` ([PR#68](https://github.com/phrgab/peaks/pull/68))
- Improve local mirror (for sample data) handling and add COD fallback URLs for `ExampleData.structure()` ([PR#72](https://github.com/phrgab/peaks/pull/72))

## [0.5.2] - 2026-07-07

### Added

- Unit tests for `core/fileIO`: `data_saving` ([PR#48](https://github.com/phrgab/peaks/pull/48))
- Minimum version cap for `numba` (`>=0.61.0`) to fix a dependency resolution issue when installing with uv ([PR#52](https://github.com/phrgab/peaks/pull/52))

### Fixed

- Data loading bug for SES `zip` files where the loc identification handler reads metadata in the parsed pydantic-model format rather than the flat raw dictionary it requires ([PR#47](https://github.com/phrgab/peaks/pull/47))
- Error on Windows when clearing up lazily loaded sample data ([PR#50](https://github.com/phrgab/peaks/pull/50))
- Cross-platform filename parsing in loader ([PR#50](https://github.com/phrgab/peaks/pull/50))
- Windows `PermissionError` when loading example CIF structure ([PR#50](https://github.com/phrgab/peaks/pull/50))
- 'Pretty'-formatted normal emission values copied from the display panel that can't be parsed ([PR#53](https://github.com/phrgab/peaks/pull/53))
- `plot_fit` doesn't render multiple fits and sliders during the docs build ([PR#53](https://github.com/phrgab/peaks/pull/53))

### Changed

- Pydantic v1 methods to their v2 equivalents ([PR#48](https://github.com/phrgab/peaks/pull/48))
- Diamond I05 data loader, following the analyser upgrade in 2026 ([PR#53](https://github.com/phrgab/peaks/pull/53))

## [0.5.1] - 2026-05-29

:::{important}
This version introduced a bug affecting the loading of SES-acquired zip files. Please install a later version if you work with this type of data.
:::

### Added

- Cross-references to the API documentation throughout the user guide ([PR#26](https://github.com/phrgab/peaks/pull/26))
- List of accessors that `peaks` adds on top of `xarray` on the explanations page ([PR#26](https://github.com/phrgab/peaks/pull/26))
- conda-forge package publishing
- Demo video showing how to use the ROI panel in the 4D GUI ([PR#30](https://github.com/phrgab/peaks/pull/30))
- D101, D102, D103 and D104 to `ruff` linting rules to enforce docstrings on public classes, methods, functions and packages ([PR#30](https://github.com/phrgab/peaks/pull/30))
- NumPy convention to `ruff` linting ([PR#30](https://github.com/phrgab/peaks/pull/30))
- Support for opening multiple `disp` panels simultaneously in Jupyter environments when `%gui qt6` is enabled ([PR#34](https://github.com/phrgab/peaks/pull/34))
- Helper methods to correct dead or hot pixels in dispersions ([PR#36](https://github.com/phrgab/peaks/pull/36))
- `_repr_html_` methods in the `Metadata` and `MetadataItem` classes, providing proper colour-coded HTML display of `da.metadata` and `da.metadata.<key>` in IPython-compatible environments ([PR#35](https://github.com/phrgab/peaks/pull/35))
- More unit tests for colour-encoded metadata display `core/metadata`: `metadata_method` ([PR#35](https://github.com/phrgab/peaks/pull/35))

### Fixed

- Errors when loading NetCDF files and processing Zarr files saved by `peaks` with `metadata=False` ([PR#20](https://github.com/phrgab/peaks/pull/20))
- Error when calling `plot_tutorial_example_figure` locally ([PR#28](https://github.com/phrgab/peaks/pull/28))
- Empty inline interactive `iplot` when using the `groupby` argument in static CI docs builds ([PR#30](https://github.com/phrgab/peaks/pull/30))
- Colour-coded metadata rendering in docs ([PR#35](https://github.com/phrgab/peaks/pull/35))
- Bug where analysis history was not updated when iterating accessor methods over a `DataTree` ([PR#39](https://github.com/phrgab/peaks/pull/39))

### Changed

- Minor documentation improvements and plenty of cosmetic auto-fixes required by numpy-style docstring format ([PR#23](https://github.com/phrgab/peaks/pull/23), [PR#30](https://github.com/phrgab/peaks/pull/30), [PR#33](https://github.com/phrgab/peaks/pull/33))
- Installation instructions now cover `uv`, conda-forge and the traditional Python venv approach ([PR#28](https://github.com/phrgab/peaks/pull/28))
- `plot_tutorial_example_figure` now renders videos ([PR#30](https://github.com/phrgab/peaks/pull/30))
- Figure aspect ratios in output cells are preserved on docs build ([PR#30](https://github.com/phrgab/peaks/pull/30))
- Installation instructions and contributing guide because the `dev` branch has been deprecated ([PR#40](https://github.com/phrgab/peaks/pull/40))
- `display_metadata` now takes an optional `palette` argument and the default `mode` is now `"HTML"` (was `"ANSI"`) ([PR#35](https://github.com/phrgab/peaks/pull/35))

### Removed

- `peaks/core/GUI/disp_panels/degrid_panel.py` - redundant legacy file ([PR#30](https://github.com/phrgab/peaks/pull/30))
- The `dev` branch ([Discussion#27](https://github.com/phrgab/peaks/discussions/27), [PR#40](https://github.com/phrgab/peaks/pull/40))

:::{note}
The `dev` branch was removed as of `v0.5.1`. Development now happens on `main`.
:::

## [0.5.0] - 2026-04-23

### Added

- Initial unit test suite covering core processing pipeline ([PR#10](https://github.com/phrgab/peaks/pull/10)):
  - `core/fileIO`: `data_loading`, `loc_registry`
  - `core/fitting`: `fit`, `fit_functions`, `models`
  - `core/process`: `data_select`, `differentiate`, `tools`
  - `core/utils`: `interpolation`, `misc`
- Unit tests added to CI workflow ([PR#10](https://github.com/phrgab/peaks/pull/10))
- `BaseOpticsDataLoader` class providing metadata handling for optical components ([PR#11](https://github.com/phrgab/peaks/pull/11))
- `precooling_stage` and `heater_power` entries in `BaseTemperatureDataLoader` ([PR#11](https://github.com/phrgab/peaks/pull/11))
- `heater_power` now in the metadata for data collected at I05, Diamond ([PR#11](https://github.com/phrgab/peaks/pull/11))
- `AGENTS.md` ([PR#13](https://github.com/phrgab/peaks/pull/13))
- Loader added for data collected at SGM4, ASTRID2 in Aarhus ([PR#3](https://github.com/phrgab/peaks/pull/3), [PR#16](https://github.com/phrgab/peaks/pull/16))

### Fixed

- `.smooth` and `.curvature` now preserve pint units during analysis ([PR#10](https://github.com/phrgab/peaks/pull/10))
- Non-deterministic azimuthal origin across python sessions in `radial_cuts` ([PR#10](https://github.com/phrgab/peaks/pull/10))
- Stale docstrings ([PR#10](https://github.com/phrgab/peaks/pull/10))
- OpticsMetadataModel serialisation issue for additional optics axes when saving data ([PR#12](https://github.com/phrgab/peaks/pull/12))

### Changed

- `I05NanoARPESLoader` optics metadata now uses `BaseOpticsDataLoader` instead of the bespoke `I05NanoFocussingMetadataModel` ([PR#11](https://github.com/phrgab/peaks/pull/11))
- Optics metadata stored under `_optics` attribute (previously `_focussing`) ([PR#11](https://github.com/phrgab/peaks/pull/11))
- Zenodo URL to version 3 ([PR#12](https://github.com/phrgab/peaks/pull/12))

:::{attention}
**For Diamond I05-nano data:** As a result, any files containing `I05NanoFocussingMetadataModel` previously saved by `peaks` using `.save` will not reload properly; please re-save from the original `.nxs` files.
:::

### Removed

- `core/utils/consts.py` deprecated as replaced by `scipy.constants` ([PR#10](https://github.com/phrgab/peaks/pull/10))
- `I05NanoFocussingMetadataModel` as replaced by `OpticsMetadataModel` ([PR#11](https://github.com/phrgab/peaks/pull/11))

## [0.4.9] - 2026-03-06

### Fixed

- `numpy`-related errors when converting an `ndim > 0` array to a scalar ([PR#4](https://github.com/phrgab/peaks/pull/4))
- `xarray` warnings about `.argmax()` calls ([PR#4](https://github.com/phrgab/peaks/pull/4))
- Boundary case in `plot_nanofocus` when all focus estimates are identical and `.std()` is 0 ([PR#4](https://github.com/phrgab/peaks/pull/4))

### Added

- Local mirror path support for structure example data, falling back to remote download if unavailable ([PR#5](https://github.com/phrgab/peaks/pull/5))
- CI for lint checks and installation tests ([PR#6](https://github.com/phrgab/peaks/pull/6), [PR#7](https://github.com/phrgab/peaks/pull/7))

### Removed

- The slant correction section from the docs, along with the associated function for downloading the related example data ([PR#5](https://github.com/phrgab/peaks/pull/5))
- `numba` version constraint ([PR#5](https://github.com/phrgab/peaks/pull/5))

## [0.4.8] - 2026-02-04

### Added

- Option in Zenodo downloader to pull example data from local path
- Installation note for Intel macOS

### Changed

- Removed Python version upper bound; now supports Python 3.11-3.14

## [0.4.7] - 2026-01-28

### Fixed

- Subtle crosshair deviations from real value on motor axes in 3D and 4D GUI
- Trimming non-monotonic data at end of travel in Diamond I05-nano ana_polar maps

## [0.4.6] - 2026-01-22

### Fixed

- Zenodo download failures
- Excluded yanked `uncertainties` version 3.2.4
- `lmfit` intersphinx URL for doc building

## [0.4.5] - 2026-01-19

### Fixed

- Bug when summing two FSMs
- Pinned `numba` version to >=0.60.0 to resolve dependency conflicts
- Downloading errors due to rate limiting

## [0.4.4] - 2025-10-15

### Fixed

- Pinned python version to <3.14 due to dependency requirements

## [0.4.3] - 2025-10-14

### Fixed

- k-conversion failure for merged hv scans

## [0.4.2] - 2025-08-08

### Changed

- Reference sign conventions of spatial co-ordinates

### Added

- Spatial sign conventions in various loaders
- Explanations of the sign convention for `deflector_parallel` in doc

## [0.4.1] - 2025-08-08

### Changed

- Minor docs update

## [0.4.0] - 2025-08-06

### Added

- Handling of automatic download of example data for the tutorials
- More robust file path handling in loading, including adding glob character support
- Automated running of tutorial tests and linting in CI, and lint pre-commit hook
- Setting up for publishing on PyPI

### Fixed

- Significant bug fixes in k-conversion

### Changed

- Updated the project documentation and packaging

### Removed

- Some place-holders for modules not yet implemented

## [0.3.1]

### Added

- Utilities for getting and plotting energies of XPS core levels
- General periodic table display

## [0.3.0]

**_Includes several breaking changes:_** significant update to the package, with a number of changes to the underlying data structures and new features.

### Added

- Support for xarray.DataTree structure
- New methods for time-resolved spectra in `time_resolved` module, and new data loader for Artemis@CLF
- Implemented use of `pint` and `pint_xarray` for unit handling; some methods now require this
- Methods for plotting Brillouin zones

### Fixed

- Significant changes to extraction of angles in data processing, including to fix various sign problems in angle conventions (NB sign conventions not yet checked for all loaders)
- Made GUIs a bit more robust against missing metadata

### Changed

- Complete change of base structure for data loaders, moving to class-based structure (not all loaders yet ported)
- New metadata format, including modified methods for setting and getting metadata entries, and metadata models based on `pydantic`
- Moved to a new structure for accessors, lazy importing and other under the hood refactoring
- Changed the structure of the `peaks` options, refactored into `options.py`
- Bumped minimum required version of `xarray` to 2024.10.0 for `DataTree` support
- Updated tutorials to reflect changes in the package
- Other small bug fixes throughout (NB still some bugs remaining, in particular for k-conversion)

### Removed

- Old data loaders moved to `to_depreciate` folder and these are no longer functional. Note, not all of these loaders have been ported to the new class-based structure yet.
- General tidy up of some outdated code
- Removed some modules not yet implemented to improve focus

## [0.2.0]

### Added

- Initial version of core functionality, for alpha testing within the group.
