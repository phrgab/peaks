import numpy as np
import pytest
import xarray as xr

pytest.importorskip("sklearn")

import peaks as pks  # registers the accessors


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
    df = da.ML.ML_pre_proc(norm=norm)
    assert df.shape == (6, 20)
    # rows run over x1, then x2 fastest; columns over the spectrum in its dim order
    for row, (i, j) in enumerate((i, j) for i in range(2) for j in range(3)):
        want = da.isel(x1=i, x2=j).values.ravel()
        if norm:
            want = want / want.mean()
        np.testing.assert_allclose(df.iloc[row].values, want)


@pytest.mark.parametrize("units", [None, "count/s"])
def test_norm_leaves_empty_positions_zero(units):
    da = spatial_map()
    da[{"x1": 0, "x2": 1}] = 0
    if units:
        da = da.pint.quantify(units)
    df = da.ML.ML_pre_proc()
    assert np.isfinite(df.values).all()
    assert (df.iloc[1] == 0).all()


def test_ml_tools_only_in_ml_namespace():
    import peaks.ML.clustering as clustering
    import peaks.ML.denoise as denoise

    da = spatial_map()
    for name in ("ML_pre_proc", "PCA_explore", "clusters_explore", "clusters", "SM_PCA"):
        func = getattr(clustering, name, None) or getattr(denoise, name)
        assert func.__doc__ in getattr(xr.DataArray.ML, name).__doc__  # shown by `?`
        assert callable(getattr(da.ML, name))
        assert not hasattr(xr.DataArray, name)


def test_ml_pre_proc_edc_and_bad_extract():
    da = spatial_map()
    df = da.ML.ML_pre_proc(extract="EDC", k=0, norm=False)
    np.testing.assert_allclose(df.iloc[1].values, da.isel(x1=0, x2=1).sel(theta_par=0))
    with pytest.raises(ValueError, match="extract must be"):
        da.ML.ML_pre_proc(extract="FS")


def test_clusters_average_each_cluster(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    da = spatial_map()
    labels, averages = da.ML.clusters(num_clusters=2, use_PCA=False, n_init=1)
    for cluster, average in enumerate(averages):
        members = [
            da.sel(x1=x1, x2=x2)
            for x1 in da.x1.values
            for x2 in da.x2.values
            if labels.sel(x1=x1, x2=x2) == cluster
        ]
        np.testing.assert_allclose(average, sum(members) / len(members))
    quantified = da.pint.quantify("count/s")
    _, averages = quantified.ML.clusters(num_clusters=2, use_PCA=False)
    assert all(average.pint.units == quantified.pint.units for average in averages)
    plt.close("all")


@pytest.mark.parametrize("order", [None, ("eV", "theta_par", "x2", "x1")])
def test_sm_pca_keeps_dims_and_reconstructs_exactly(order):
    da = spatial_map() if order is None else spatial_map().transpose(*order)
    result = da.ML.SM_PCA(PCs=6)  # as many components as positions: exact
    assert result.dims == da.dims
    np.testing.assert_allclose(result, da)


def test_clusters_reproducible_with_random_state(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    da = spatial_map()
    first, _ = da.ML.clusters(num_clusters=3, PCs=2, random_state=1)
    second, _ = da.ML.clusters(num_clusters=3, PCs=2, random_state=1)
    xr.testing.assert_equal(first, second)
    plt.close("all")


def two_region_map():
    # Left and right halves have different spectra, plus noise
    rng = np.random.default_rng(1)
    spectra = rng.random((2, 4, 5)) * 10
    region = (np.arange(8)[:, None] >= 4) * np.ones((8, 6), int)  # x1 >= 4: region 1
    values = spectra[region] + rng.normal(0, 0.3, (8, 6, 4, 5))
    return xr.DataArray(
        values,
        dims=("x1", "x2", "eV", "theta_par"),
        coords={
            "x1": np.arange(8.0), "x2": np.arange(6.0), "eV": np.linspace(-0.3, 0, 4),
            "theta_par": np.linspace(-2, 2, 5),
        },
    ), region  # fmt: skip


def same_partition(a, b):
    # Equal up to the (arbitrary) numbering of the clusters
    pairs = set(zip(np.ravel(a), np.ravel(b), strict=True))
    return len(pairs) == len(set(np.ravel(a))) == len(set(np.ravel(b)))


@pytest.fixture
def small_blocks(monkeypatch):
    import matplotlib.pyplot as plt

    import peaks.ML.clustering as clustering

    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(clustering, "_BLOCK_BYTES", 500)  # a few positions per block
    monkeypatch.setattr(
        pks.opts.FileIO, "lazy_size", 0
    )  # lazy tables are processed in blocks
    yield
    plt.close("all")


@pytest.mark.parametrize("use_PCA", [True, False])
def test_clusters_of_lazy_data_in_blocks(small_blocks, use_PCA):
    da, region = two_region_map()
    lazy = da.chunk({"x1": 3})
    labels, averages = lazy.ML.clusters(
        num_clusters=2, PCs=2, use_PCA=use_PCA, random_state=0
    )
    assert same_partition(labels, region)
    for cluster, average in enumerate(averages):
        assert average.chunks is None  # computed, in one pass
        members = da.where(labels == cluster).mean(["x1", "x2"])
        np.testing.assert_allclose(average, members)


@pytest.mark.parametrize("kmeans_method", ["exact", "minibatch"])
def test_clusters_kmeans_method(small_blocks, kmeans_method):
    da, region = two_region_map()
    labels, _ = da.ML.clusters(
        num_clusters=2, use_PCA=False, kmeans_method=kmeans_method, random_state=0
    )
    assert same_partition(labels, region)
    with pytest.raises(ValueError, match="kmeans_method must be"):
        da.ML.clusters(num_clusters=2, kmeans_method="fast")


def test_lazy_pca_matches_in_memory(small_blocks):
    import peaks.ML.clustering as clustering

    da, _ = two_region_map()
    X = clustering._features(da.chunk({"x1": 3}), "dispersion", 0, 0, 0, 0, False, False)
    assert clustering._is_lazy(X)
    # The two regions give one component above the noise: batched and exact PCA agree on it
    lazy = clustering._fit_pca(X, 1)[0].explained_variance_ratio_
    exact = clustering._fit_pca(X.compute(), 1)[0].explained_variance_ratio_
    np.testing.assert_allclose(lazy, exact, rtol=1e-3)

    result = da.chunk({"x1": 3}).ML.SM_PCA(PCs=1)
    assert result.chunks is not None  # reconstructed lazily
    # Batched PCA is approximate: equal well within the noise (0.3)
    np.testing.assert_allclose(result.compute(), da.ML.SM_PCA(PCs=1), atol=0.01)


def test_pca_method_overrides_auto(small_blocks):
    da, region = two_region_map()
    lazy = da.chunk({"x1": 3})
    exact = da.ML.SM_PCA(PCs=1)
    # exact on lazy data: loaded into memory, so reconstructed in memory and exactly as for in-memory data
    forced_exact = lazy.ML.SM_PCA(PCs=1, pca_method="exact")
    assert forced_exact.chunks is None
    np.testing.assert_allclose(forced_exact, exact, rtol=1e-6)
    # incremental on in-memory data: block by block, close to exact
    np.testing.assert_allclose(
        da.ML.SM_PCA(PCs=1, pca_method="incremental"), exact, atol=0.01
    )
    labels, _ = da.ML.clusters(
        num_clusters=2, PCs=1, pca_method="incremental", random_state=0
    )
    assert same_partition(labels, region)
    with pytest.raises(ValueError, match="pca_method must be"):
        da.ML.PCA_explore(pca_method="fast")


def test_ml_pre_proc_scale_matches_standard_scaler():
    from sklearn.preprocessing import StandardScaler

    da = spatial_map()
    want = StandardScaler().fit_transform(da.ML.ML_pre_proc().values)
    np.testing.assert_allclose(da.ML.ML_pre_proc(scale=True).values, want, atol=1e-12)
