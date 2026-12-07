import numpy as np
import pytest
import xarray as xr

pytest.importorskip("sklearn")

import peaks  # noqa: F401  (registers the accessors)
import peaks.ML.clustering  # noqa: F401  (registers the ML accessors)
import peaks.ML.denoise  # noqa: F401


def spatial_map():
    rng = np.random.default_rng(0)
    return xr.DataArray(
        rng.random((3, 2, 4, 5)) + 0.1,
        dims=("x2", "x1", "eV", "theta_par"),
        coords={
            "x2": [0.0, 1, 2], "x1": [0.0, 1], "eV": np.linspace(-0.3, 0, 4),
            "theta_par": np.linspace(-2, 2, 5),
        },
    )  # fmt: skip


@pytest.mark.parametrize("norm", [False, True])
def test_ml_pre_proc_one_row_per_position(norm):
    da = spatial_map()
    df = da.ML_pre_proc(norm=norm)
    assert df.shape == (6, 20)
    # rows run over x1, then x2 fastest; columns over the spectrum in its dim order
    for row, (i, j) in enumerate((i, j) for i in range(2) for j in range(3)):
        want = da.isel(x1=i, x2=j).values.ravel()
        if norm:
            want = want / want.max()
        np.testing.assert_allclose(df.iloc[row].values, want)


def test_ml_pre_proc_edc_and_bad_extract():
    da = spatial_map()
    df = da.ML_pre_proc(extract="EDC", k=0)
    np.testing.assert_allclose(df.iloc[1].values, da.isel(x1=0, x2=1).sel(theta_par=0))
    with pytest.raises(ValueError, match="extract must be"):
        da.ML_pre_proc(extract="FS")


def test_clusters_average_each_cluster(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    da = spatial_map()
    labels, averages = da.clusters(num_clusters=2, use_PCA=False, n_init=1)
    for cluster, average in enumerate(averages):
        members = [
            da.sel(x1=x1, x2=x2)
            for x1 in da.x1.values
            for x2 in da.x2.values
            if labels.sel(x1=x1, x2=x2) == cluster
        ]
        np.testing.assert_allclose(average, sum(members) / len(members))
    plt.close("all")


@pytest.mark.parametrize("order", [None, ("eV", "theta_par", "x2", "x1")])
def test_sm_pca_keeps_dims_and_reconstructs_exactly(order):
    da = spatial_map() if order is None else spatial_map().transpose(*order)
    result = da.SM_PCA(PCs=6)  # as many components as positions: exact
    assert result.dims == da.dims
    np.testing.assert_allclose(result, da)


def test_clusters_reproducible_with_random_state(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    da = spatial_map()
    first, _ = da.clusters(num_clusters=3, PCs=2, random_state=1)
    second, _ = da.clusters(num_clusters=3, PCs=2, random_state=1)
    xr.testing.assert_equal(first, second)
    plt.close("all")
