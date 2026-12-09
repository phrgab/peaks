# Shared data and in-place changes

`peaks` tools return new objects and never change the data passed to them. To save memory, tools that
change only metadata or select part of the data return an object that **shares** its data with the input,
rather than a copy. These are:

- the `assign` metadata methods, e.g. {meth}`peaks.core.metadata.metadata_methods.Metadata.assign_EF_correction`;
- {func}`peaks.core.process.data_select.drop_nan_borders` and
  {func}`peaks.core.process.data_select.drop_zero_borders`;
- `.tr.assign_t0` and `.tr.assign_t0_like`;
- `DataTree.assign_data`.

Their results are **read-only**. Arithmetic that makes a new array works as usual; in-place arithmetic,
which would also change the input, raises an error:

```python
corrected = disp.metadata.assign_EF_correction(16.8)
scaled = corrected / 3  # fine: a new array
corrected /= 3  # ValueError: output array is read-only
```

Write `corrected = corrected / 3` instead, or take a copy first (`corrected = corrected.copy()`) if you
need to change values in place. All `peaks` tools accept read-only data.

Results that hold new data, such as `EDC`, `smooth`, `k_convert` or `norm`, are writable and independent
of their input: `e1 = disp.EDC(); e1 /= 3` leaves `disp` unchanged.

## What is not protected

The input itself stays writable. Changing it in place also changes any read-only result that shares its
data:

```python
corrected = disp.metadata.assign_EF_correction(16.8)
disp /= 3  # corrected changes too
```

This is the same as for xarray's own methods that share data (`isel`, `assign_attrs`, `copy(deep=False)`).
Avoid in-place arithmetic on data you have already passed to a tool, or write `disp = disp / 3`, which
leaves `corrected` unchanged.
