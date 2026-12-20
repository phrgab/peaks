# Results check of the 0.7 PR (`memory-and-assign`)

This check asks whether the PR leaves the results of the analysis unchanged, apart from its
intended changes. The PR adds:
- lower memory use;
- copy-on-write metadata;
- the copy-returning `assign` API;
- read-only shared data;
- the opt-in strict read-only mode.

This branch holds the check only and is not for merging. Date: 18 December 2026.

## Conclusion

Apart from the intended changes below, the PR changes no result beyond float32 rounding (at most
3.8e-7 of the data maximum). It no longer changes inputs in place. It uses about half the memory
over the whole run, and up to about 9× less in `k_convert`. Several slow tools are faster.
Strict mode changes no result.

## What was compared

- **Baseline:** `main` with the open 0.6.1 PRs #98–#108 merged, built by
  [`make_baseline.sh`](make_baseline.sh) at the PR heads of 18 December.
  - The only conflicts are in `CHANGELOG.md` (both sides' entries kept), `AGENTS.md` (#108's
    version) and the import lines of `peaks/core/process/tools.py` (both sides' imports kept).
  - The last commit of #107 (1eab02e, removing the unused `peaks.core.process.angles`) is in
    neither side.
  - The tables name the baseline commit as `results-baseline-061` at 9c7bbf1. A fresh build
    gives a different commit id with the same tree.
- **New:** `memory-and-assign` at ae0aa5f, run twice: by default, and in strict mode
  (`pks.opts.data.read_only = True`).

[`compare_results.py`](compare_results.py) runs 56 cases on the example data in each checkout,
each on a fresh deep copy of its input:
- loading (eager, lazy, parallel);
- slicing (MDC, EDC, DC, DOS, tot, mask_data, extract_cut, radial_cuts);
- norm and bgs;
- smooth (eager and lazy), the derivatives, curvature, min_gradient, bin_data;
- sym, sym_nfold, rotate (eager and lazy), degrid (with and without a reference);
- estimate_EF and fit_gold;
- k_convert of a dispersion, a Fermi map (eager, lazy, `eV_slice`) and an hv scan;
- fit and quick_fit;
- sum_data and merge_data;
- metadata and history edits on a slice;
- the copy-returning forms against the in-place forms on a copy;
- a save/load round trip;
- SM_PCA and clusters.

For each case it compares:
- values, coordinates, dtype and units;
- the metadata models;
- the analysis history;
- whether the input changed.

It ignores history times and callers, file paths and the version string. Large inputs are cropped.

## Results

Full tables: [results.md](results.md) (baseline against the PR) and
[results-strict.md](results-strict.md) (the PR, default against strict mode).

| | Cases |
|---|---|
| Identical | 42 |
| float32 rounding or dtype only | 9 |
| Intended metadata or history changes only | 5 |
| Other differences | 0 |

**Rounding and dtype:**
- `smooth`, `d2E`, `curvature`, `sym_nfold` and `degrid` keep float32 data as float32; the
  baseline returned float64. Values agree to ≤ 3.6e-7 of max.
- `k_convert(eV_slice=...)` differs by 6.7e-8 of max, the float32 resolution of the raw data.
- `SM_PCA` differs by 2.5e-7 of max. The default and strict runs of the same commit differ by a
  similar amount, so this is run-to-run noise in the PCA.

**Intended changes** (all in the changelog):
- **`k_convert` with an estimated Fermi level** keeps one history record for the estimate. The
  second record, "EF_correction set to … from a passed float", is gone.
- **`k_convert` of an hv scan:**
  - `photon.hv` holds all the photon energies of the scan, not only the first.
  - There is no "Dispersion extracted from hv scan" record.
- **Inputs are no longer changed in place.** On the baseline, `set_EF_correction`,
  `set_normal_emission` and `history.add` on a slice also changed the array it was sliced from.
  With the PR they change only the slice. No case changes its input with the PR.

**Copy-returning forms.** `assign_EF_correction`, `assign_normal_emission` and `history.assign`
give the same values, metadata and history as the in-place form applied to a copy on the
baseline.

**Strict mode.** 55 of 56 cases are identical to the default run; the other is the PCA noise
above. No case fails.

**Memory.**
- The whole run peaks at 3.6 GB RSS with the PR and about 7 GB on the baseline.
- Peak allocation per case:

  | Case | Baseline | PR |
  |---|---|---|
  | `k_convert`, Fermi map | 2.8 GB | 0.44 GB |
  | `k_convert`, lazy Fermi map | 4.8 GB | 0.55 GB |
  | `k_convert`, hv scan | 1.4 GB | 0.31 GB |
  | `smooth` (eager) | | 4× less |
  | `curvature`, `degrid` with a reference | | 2–3× less |

- DOS, tot, DC and MDC return views, so they allocate almost nothing.

**Time** (single wall-clock calls on a shared 8-core VM; treat differences under about 30% as
noise):

| Case | Baseline | PR |
|---|---|---|
| `k_convert`, Fermi map | 3.0 s | 1.2 s |
| `k_convert`, lazy Fermi map | 5.9 s | 2.7 s |
| `k_convert`, hv scan | 2.9 s | 1.0 s |
| `k_convert` with `eV_slice` | 2.2 s | 0.1 s |
| `extract_cut` | 1.5 s | 25 ms |
| `radial_cuts` | 0.8 s | 21 ms |

Other cases are within noise.

**Found during the check and fixed in the PR.** With the PR as it stood, history records from
`set_EF_correction` and `assign_EF_correction` named the internal method `_set_EF_correction`
instead of the public one. This is fixed in ae0aa5f, with a test.

## Rerun it

From a clone of `phrgab/peaks`, with the example data from Zenodo (downloaded once to
`~/.cache/peaks-results-check`; set `LOCAL_MIRROR_PATH` to use a local copy instead):

    git fetch origin
    git worktree add ../check results-check-0.7        # this branch
    review=$PWD/../check/review/results-check-0.7
    $review/make_baseline.sh ../baseline               # main + #98–#108
    git worktree add ../pr memory-and-assign           # the PR

    # In an environment with peaks' dependencies (dev, structure and ML extras)
    (cd ../baseline && PYTHONPATH=. python $review/compare_results.py run /tmp/rc/baseline)
    (cd ../pr && PYTHONPATH=. python $review/compare_results.py run /tmp/rc/pr)
    (cd ../pr && STRICT=1 PYTHONPATH=. python $review/compare_results.py run /tmp/rc/strict)
    python $review/compare_results.py compare /tmp/rc/baseline /tmp/rc/pr --report results.md
    python $review/compare_results.py compare /tmp/rc/pr /tmp/rc/strict --report results-strict.md

Each run takes 1–3 minutes. The baseline run needs about 7 GB of memory. On a smaller machine,
run the four large `k_convert` cases each in their own process, then combine the parts with
`merge`:

    --only "=k_convert/FS"
    --only "=k_convert/FS lazy"
    --only "=k_convert/FS eV_slice"
    --only "=k_convert/hv scan"

Once the 0.6.1 PRs are merged, use `main` as the baseline.

## Reading the PR's own changes

The same baseline, pushed as a branch (e.g. `base-0.6.1`), shows the PR's own changes on GitHub
as a direct (two-dot) comparison:
`https://github.com/phrgab/peaks/compare/base-0.6.1..memory-and-assign`. Locally:
`git diff <baseline> memory-and-assign`.
