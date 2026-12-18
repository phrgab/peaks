## Results

Baseline: `results-baseline-061` at `9c7bbf1`; new: `memory-and-assign` at `ae0aa5f` (Python 3.13.15, numpy 2.5.5, xarray 2026.9.0).

Summary: 5 different, 42 identical, 9 rounding (56 cases).

| Case | Result | Input changed (base / new) | Time ms (base / new) | Peak MiB (base / new) | Peak ratio |
|---|---|---|---|---|---|
| load/dispersion | identical | no / no | 4 / 8 | 4 / 4 | 1.00 |
| load/SM lazy, computed | identical | no / no | 189 / 265 | 174 / 174 | 1.00 |
| load/parallel list | identical | no / no | 255 / 298 | 23 / 29 | 1.30 |
| MDC/dispersion | identical | no / no | 68 / 79 | 4 / 0 | 0.10 |
| EDC/dispersion | identical | no / no | 13 / 15 | 4 / 0 | 0.04 |
| DC/FS polar | identical | no / no | 17 / 18 | 60 / 1 | 0.02 |
| DOS/FS | identical | no / no | 31 / 36 | 89 / 0 | 0.00 |
| DOS/FS lazy | identical | no / no | 798 / 899 | 508 / 508 | 1.00 |
| tot/SM | identical | no / no | 34 / 45 | 109 / 0 | 0.00 |
| tot/SM spatial_int | identical | no / no | 15 / 10 | 109 / 0 | 0.00 |
| tot/SM lazy | identical | no / no | 88 / 146 | 185 / 185 | 1.00 |
| MDC/SM lazy | identical | no / no | 83 / 140 | 93 / 91 | 0.98 |
| mask_data/dispersion | identical | no / no | 11 / 10 | 1 / 1 | 0.89 |
| extract_cut/FS slice | identical | no / no | 1497 / 25 | 8 / 0 | 0.04 |
| radial_cuts/FS slice | identical | no / no | 786 / 21 | 7 / 1 | 0.10 |
| norm/dispersion max | identical | no / no | 20 / 6 | 4 / 4 | 0.99 |
| norm/dispersion by eV DC | identical | no / no | 11 / 6 | 10 / 6 | 0.61 |
| norm/dispersion ROI | identical | no / no | 8 / 8 | 6 / 4 | 0.74 |
| bgs/dispersion all | identical | no / no | 7 / 5 | 4 / 4 | 0.99 |
| bgs/dispersion by theta DC | identical | no / no | 9 / 8 | 10 / 6 | 0.61 |
| bgs/dispersion region | identical | no / no | 10 / 7 | 5 / 4 | 0.88 |
| smooth/dispersion | rounding | no / no | 29 / 31 | 16 / 4 | 0.26 |
| smooth/FS eager | rounding | no / no | 363 / 412 | 236 / 59 | 0.25 |
| smooth/FS lazy | rounding | no / no | 1162 / 1070 | 530 / 530 | 1.00 |
| d2E/dispersion | rounding | no / no | 42 / 37 | 40 / 28 | 0.70 |
| deriv/dispersion | identical | no / no | 12 / 10 | 24 / 24 | 1.00 |
| curvature/dispersion | rounding | no / no | 109 / 96 | 112 / 44 | 0.39 |
| min_gradient/dispersion | identical | no / no | 48 / 57 | 12 / 12 | 1.00 |
| bin_data/dispersion | identical | no / no | 22 / 22 | 8 / 8 | 1.00 |
| sym/dispersion | identical | no / no | 29 / 24 | 36 / 28 | 0.78 |
| sym_nfold/FS slice | rounding | no / no | 202 / 178 | 14 / 8 | 0.56 |
| rotate/FS slice | identical | no / no | 19 / 16 | 2 / 2 | 0.93 |
| rotate/FS lazy | identical | no / no | 868 / 994 | 541 / 541 | 1.00 |
| degrid/dispersion | rounding | no / no | 1565 / 1905 | 316 / 288 | 0.91 |
| degrid/FS with reference | rounding | no / no | 522 / 629 | 211 / 90 | 0.43 |
| estimate_EF/dispersion | identical | no / no | 11 / 11 | 6 / 0 | 0.03 |
| estimate_EF/hv scan | identical | no / no | 306 / 295 | 77 / 1 | 0.02 |
| fit_gold/gold, 150 central columns | identical | no / no | 34573 / 39248 | 25 / 25 | 0.98 |
| k_convert/dispersion | different | no / no | 46 / 48 | 40 / 28 | 0.70 |
| fit/MDC lorentzian | identical | no / no | 122 / 132 | 0 / 0 | 0.97 |
| fit/EDC stack gaussian | identical | no / no | 93 / 103 | 1 / 1 | 0.98 |
| sum_data/tree | identical | no / no | 251 / 273 | 23 / 23 | 1.00 |
| merge_data/dispersion halves | identical | no / no | 50 / 42 | 44 / 34 | 0.77 |
| metadata/set_EF_correction on a slice | identical | yes / no | 6 / 5 | 0 / 0 | 1.05 |
| metadata/set_normal_emission on a slice | identical | yes / no | 5 / 7 | 0 / 0 | 1.02 |
| history/add on a slice | identical | yes / no | 5 / 5 | 0 / 0 | 1.04 |
| metadata/EF correction, assign or set on a copy | identical | no / no | 6 / 4 | 4 / 0 | 0.01 |
| metadata/normal emission, assign or set on a copy | identical | no / no | 5 / 5 | 4 / 0 | 0.01 |
| history/assign or add on a copy | identical | no / no | 4 / 4 | 0 / 0 | 0.96 |
| save and load/dispersion | identical | no / no | 66 / 67 | 8 / 8 | 1.00 |
| ML/SM_PCA | rounding | no / no | 1197 / 1533 | 288 / 280 | 0.97 |
| ML/clusters | identical | no / no | 970 / 1091 | 268 / 182 | 0.68 |
| k_convert/FS | different | no / no | 2955 / 1190 | 2763 / 436 | 0.16 |
| k_convert/FS lazy | different | no / no | 5874 / 2712 | 4781 / 554 | 0.12 |
| k_convert/FS eV_slice | different | no / no | 2211 / 102 | 251 / 178 | 0.71 |
| k_convert/hv scan | different | no / no | 2913 / 1016 | 1367 / 310 | 0.23 |

## Differences

**smooth/dispersion**

- `.` dtype: float64 vs float32

**smooth/FS eager**

- `.` dtype: float64 vs float32

**smooth/FS lazy**

- `.` dtype: float64 vs float32

**d2E/dispersion**

- `.` dtype: float64 vs float32
- `.` values: max |Δ| 0.00232 (3.6e-07 of max)

**curvature/dispersion**

- `.` dtype: float64 vs float32
- `.` values: max |Δ| 0.00052 (1e-07 of max)

**sym_nfold/FS slice**

- `.` dtype: float64 vs float32
- `.` values: max |Δ| 3.48e-09 (8.5e-08 of max)

**degrid/dispersion**

- `.` dtype: float64 vs float32
- `.` values: max |Δ| 5.95e-08 (3e-08 of max)

**degrid/FS with reference**

- `.` dtype: float64 vs float32
- `.` values: max |Δ| 3.25e-06 (1.1e-07 of max)

**k_convert/dispersion**

- `.` history:  only in baseline: {"function name": "set_EF_correction", "record": "EF_correction set to 105.068 from a passed <class 'numpy.float64'>."}

**metadata/set_EF_correction on a slice (input changed, baseline)**

- `.` metadata: _calibration.EF_correction: None -> 0.1
- `.` history:  only in new: {"function name": "set_EF_correction", "record": "EF_correction set to 0.1 from a passed <class 'float'>."}

**metadata/set_normal_emission on a slice (input changed, baseline)**

- `.` metadata: _manipulator.tilt.reference_value: None -> 1.006 deg
- `.` history:  only in new: {"function name": ".metadata", "record": "Metadata attributes for 'manipulator' were manually updated from a dictionary: {'tilt': {'reference_value': 

**history/add on a slice (input changed, baseline)**

- `.` history:  only in new: {"function name": "<lambda>", "record": "test record"}

**ML/SM_PCA**

- `.` values: max |Δ| 7.97e-06 (2.5e-07 of max)

**k_convert/FS**

- `.` history:  only in baseline: {"function name": "set_EF_correction", "record": "EF_correction set to 105.067 from a passed <class 'numpy.float64'>."}

**k_convert/FS lazy**

- `.` history:  only in baseline: {"function name": "set_EF_correction", "record": "EF_correction set to 105.067 from a passed <class 'numpy.float64'>."}

**k_convert/FS eV_slice**

- `.` values: max |Δ| 9.54e-07 (6.7e-08 of max)
- `.` history:  only in baseline: {"function name": "set_EF_correction", "record": "EF_correction set to 105.067 from a passed <class 'numpy.float64'>."}

**k_convert/hv scan**

- `.` metadata: _photon.hv: 60.000125999999995 eV -> [60.000125999999995 119.999848] eV
- `.` history:  only in baseline: {"function name": "disp_from_hv", "record": "Dispersion extracted from hv scan at hv=60.000125999999995 eV"}

