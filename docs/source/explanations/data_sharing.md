# Shared data and in-place changes

`peaks` tools return new objects and never change the data passed to them. To save memory, tools that
change only metadata or select part of the data return an object that **shares** its data with the input,
rather than a copy. These are:

- the `assign` metadata methods, e.g. {meth}`peaks.core.metadata.metadata_methods.Metadata.assign_EF_correction`
  and `.metadata.assign(...)`;
- {func}`peaks.core.process.data_select.drop_nan_borders` and
  {func}`peaks.core.process.data_select.drop_zero_borders`;
- {func}`peaks.core.process.data_select.disp_from_hv`;
- `.tr.assign_t0` and `.tr.assign_t0_like`;
- `DataTree.assign_data`.

Their results are **read-only**. Arithmetic that makes a new array works as usual; in-place changes, which
would also change the input, raise an error:

```python
corrected = disp.metadata.assign_EF_correction(16.8)
scaled = corrected / 3  # fine: a new array
corrected /= 3  # ValueError: output array is read-only
corrected.data[mask] = np.nan  # ValueError: assignment destination is read-only
```

The same holds for views taken from such a result (`.sel`, `.isel`, `.T`, `.values`), so the error can
appear a few steps after the call that shared the data.

To change values, either make a new array, or take a copy first and then work in place:

```python
corrected = corrected.where(~mask)  # e.g. masking bad pixels
corrected = corrected.copy()  # an independent, writable copy
corrected /= 3
```

For large float32 data, prefer `.copy()` followed by in-place arithmetic: `corrected / 3` on data with
units gives float64, twice the size.

Results that hold new data, such as `EDC`, `smooth`, `k_convert` or `norm`, are writable and independent
of their input: `e1 = disp.EDC(); e1 /= 3` leaves `disp` unchanged. All `peaks` tools accept read-only data.

Lazily loaded (dask) data are not made read-only, but the result gets its own dask array, so an in-place
change on either side stays on that side.

## What is not protected

The input itself stays writable. Changing a numpy-backed input in place also changes any read-only result
that shares its data:

```python
corrected = disp.metadata.assign_EF_correction(16.8)
disp /= 3  # corrected changes too
```

This is the same as for xarray's own methods that share data (`isel`, `assign_attrs`, `copy(deep=False)`).
Avoid in-place arithmetic on data you have already passed to a tool, or write `disp = disp / 3`, which
leaves `corrected` unchanged.

`da.history.assign(...)` also shares the data, and the result is writable: it is meant for tools adding a
record to their own new results. A function wrapped with
{func}`peaks.core.metadata.history.update_history_decorator` receives the caller's data read-only.

## Strict read-only mode

To rule out silent changes altogether, turn on strict mode:

```python
import peaks as pks

pks.opts.data.read_only = True
```

Then:

- data from {func}`peaks.core.fileIO.data_loading.load` are read-only;
- results of peaks tools called as methods (`disp.norm()`, `tree.k_convert()`) are read-only;
- when a tool or `history.assign` shares data, the input becomes read-only too, so neither side can
  change the other.

Arithmetic (`disp * 10`) and `.copy()` give new, writable data that nothing else holds. To edit data in
place, edit a copy, or replace the variable:

```python
disp = disp * 10  # instead of disp *= 10
work = disp.copy()  # or copy once, then edit in place
work[:, :10] = 0
```

Strict mode makes no copies, so it costs no memory: peak memory was unchanged in all the tutorials.
Lazily loaded (dask) data are left as they are, as in-place changes to them already stay on one side.

Not covered: tools called as plain functions (`norm(disp)` rather than `disp.norm()`) return writable
results, though their input becomes read-only once they share it; and views made with xarray (`isel`,
`sel`) of your own writable data before a tool shares it stay writable.
