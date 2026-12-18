## Results

Baseline: `memory-and-assign` at `ae0aa5f`; new: `memory-and-assign` at `ae0aa5f` (strict read-only mode) (Python 3.13.15, numpy 2.5.5, xarray 2026.9.0).

Summary: 55 identical, 1 rounding (56 cases).

| Case | Result | Input changed (base / new) | Time ms (base / new) | Peak MiB (base / new) | Peak ratio |
|---|---|---|---|---|---|
| load/dispersion | identical | no / no | 8 / 4 | 4 / 4 | 1.00 |
| load/SM lazy, computed | identical | no / no | 265 / 204 | 174 / 174 | 1.00 |
| load/parallel list | identical | no / no | 298 / 256 | 29 / 43 | 1.46 |
| MDC/dispersion | identical | no / no | 79 / 66 | 0 / 0 | 1.00 |
| EDC/dispersion | identical | no / no | 15 / 12 | 0 / 0 | 1.00 |
| DC/FS polar | identical | no / no | 18 / 14 | 1 / 1 | 1.00 |
| DOS/FS | identical | no / no | 36 / 34 | 0 / 0 | 1.01 |
| DOS/FS lazy | identical | no / no | 899 / 863 | 508 / 508 | 1.00 |
| tot/SM | identical | no / no | 45 / 41 | 0 / 0 | 1.01 |
| tot/SM spatial_int | identical | no / no | 10 / 9 | 0 / 0 | 1.00 |
| tot/SM lazy | identical | no / no | 146 / 124 | 185 / 185 | 1.00 |
| MDC/SM lazy | identical | no / no | 140 / 128 | 91 / 91 | 1.00 |
| mask_data/dispersion | identical | no / no | 10 / 10 | 1 / 1 | 1.00 |
| extract_cut/FS slice | identical | no / no | 25 / 31 | 0 / 0 | 1.00 |
| radial_cuts/FS slice | identical | no / no | 21 / 25 | 1 / 1 | 1.00 |
| norm/dispersion max | identical | no / no | 6 / 6 | 4 / 4 | 1.00 |
| norm/dispersion by eV DC | identical | no / no | 6 / 7 | 6 / 6 | 1.00 |
| norm/dispersion ROI | identical | no / no | 8 / 7 | 4 / 4 | 1.00 |
| bgs/dispersion all | identical | no / no | 5 / 7 | 4 / 4 | 1.00 |
| bgs/dispersion by theta DC | identical | no / no | 8 / 8 | 6 / 6 | 1.00 |
| bgs/dispersion region | identical | no / no | 7 / 7 | 4 / 4 | 1.00 |
| smooth/dispersion | identical | no / no | 31 / 31 | 4 / 4 | 1.00 |
| smooth/FS eager | identical | no / no | 412 / 401 | 59 / 59 | 1.00 |
| smooth/FS lazy | identical | no / no | 1070 / 1040 | 530 / 556 | 1.05 |
| d2E/dispersion | identical | no / no | 37 / 40 | 28 / 28 | 1.00 |
| deriv/dispersion | identical | no / no | 10 / 10 | 24 / 24 | 1.00 |
| curvature/dispersion | identical | no / no | 96 / 94 | 44 / 44 | 1.00 |
| min_gradient/dispersion | identical | no / no | 57 / 55 | 12 / 12 | 1.00 |
| bin_data/dispersion | identical | no / no | 22 / 24 | 8 / 8 | 1.00 |
| sym/dispersion | identical | no / no | 24 / 26 | 28 / 28 | 1.00 |
| sym_nfold/FS slice | identical | no / no | 178 / 165 | 8 / 8 | 1.00 |
| rotate/FS slice | identical | no / no | 16 / 18 | 2 / 2 | 1.00 |
| rotate/FS lazy | identical | no / no | 994 / 985 | 541 / 541 | 1.00 |
| degrid/dispersion | identical | no / no | 1905 / 1734 | 288 / 288 | 1.00 |
| degrid/FS with reference | identical | no / no | 629 / 606 | 90 / 90 | 1.00 |
| estimate_EF/dispersion | identical | no / no | 11 / 11 | 0 / 0 | 1.00 |
| estimate_EF/hv scan | identical | no / no | 295 / 306 | 1 / 1 | 0.99 |
| fit_gold/gold, 150 central columns | identical | no / no | 39248 / 37730 | 25 / 25 | 1.00 |
| k_convert/dispersion | identical | no / no | 48 / 42 | 28 / 28 | 1.00 |
| fit/MDC lorentzian | identical | no / no | 132 / 132 | 0 / 0 | 1.00 |
| fit/EDC stack gaussian | identical | no / no | 103 / 101 | 1 / 1 | 1.00 |
| sum_data/tree | identical | no / no | 273 / 275 | 23 / 23 | 1.00 |
| merge_data/dispersion halves | identical | no / no | 42 / 38 | 34 / 34 | 1.00 |
| metadata/set_EF_correction on a slice | identical | no / no | 5 / 5 | 0 / 0 | 1.00 |
| metadata/set_normal_emission on a slice | identical | no / no | 7 / 6 | 0 / 0 | 1.00 |
| history/add on a slice | identical | no / no | 5 / 5 | 0 / 0 | 1.00 |
| metadata/EF correction, assign or set on a copy | identical | no / no | 4 / 4 | 0 / 0 | 1.05 |
| metadata/normal emission, assign or set on a copy | identical | no / no | 5 / 5 | 0 / 0 | 1.03 |
| history/assign or add on a copy | identical | no / no | 4 / 3 | 0 / 0 | 1.15 |
| save and load/dispersion | identical | no / no | 67 / 60 | 8 / 8 | 1.00 |
| ML/SM_PCA | rounding | no / no | 1533 / 1406 | 280 / 280 | 1.00 |
| ML/clusters | identical | no / no | 1091 / 1137 | 182 / 182 | 1.00 |
| k_convert/FS | identical | no / no | 1190 / 1131 | 436 / 436 | 1.00 |
| k_convert/FS lazy | identical | no / no | 2712 / 2925 | 554 / 554 | 1.00 |
| k_convert/FS eV_slice | identical | no / no | 102 / 127 | 178 / 178 | 1.00 |
| k_convert/hv scan | identical | no / no | 1016 / 946 | 310 / 310 | 1.00 |

## Differences

**ML/SM_PCA**

- `.` values: max |Δ| 1.2e-05 (3.8e-07 of max)

