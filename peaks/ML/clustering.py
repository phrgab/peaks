"""PCA and k-means clustering of spatial maps, to find regions with similar spectra.

Lazily loaded (dask) maps whose feature table (one row per position, one column per pixel of the spectrum) is
larger than ``pks.opts.FileIO.lazy_size`` (1 GB by default, the size above which ``load`` loads files lazily) are
processed in blocks of positions, so that the table is never held in memory as a whole: PCA is then fitted
incrementally (scikit-learn's IncrementalPCA, a few times slower than PCA of the whole table), and k-means on the full
table (``use_PCA=False``) uses mini-batches by default. Smaller tables are computed and processed as a whole. The
``pca_method`` and ``kmeans_method`` options override this choice.
"""

# Brendan Edwards 31/10/2023

from math import ceil

import dask
import dask.array as da
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA, IncrementalPCA

from peaks.core.display.plotting import plot_grid
from peaks.core.options import opts
from peaks.core.utils.misc import analysis_warning


def ML_pre_proc(
    data, extract="dispersion", E=0, dE=0, k=0, dk=0, scale=False, norm=True
):
    """Represent spatial mapping data as a tabular pandas DataFrame where each spatial position is a feature.
    This DataFrame format is used to represent data in machine learning functions.

    Parameters
    ----------
    data : xarray.DataArray
        The spatial mapping data to change to a tabular pandas dataframe.

    extract : str, optional
        Determines what is extracted from spatial mapping data. Defaults to dispersion. Valid entries are:
            dispersion
            MDC
            EDC

    E : float, optional
        Energy of MDCs to extract. Defaults to 0.

    dE : float, optional
        MDC Integration range (represents the total range, i.e. integrates over +/- dE/2). Defaults to 0.

    k : float, optional
        k or theta_par value of EDCs to extract. Defaults to 0.

    dk : float, optional
        EDC integration range (represents the total range, i.e. integrates over +/- dk/2). Defaults to 0.

    scale : bool, optional
        Whether to apply standard scaling to data (i.e. center all values in each dimension around zero with unit
        standard deviation). Defaults to False.

    norm : bool, optional
        Whether to divide the spectrum at each spatial position by its mean, so that positions are compared by spectral
        shape rather than overall intensity (which can follow topography or focus). Defaults to True.

    Returns
    -------
    df : pandas.DataFrame
        The spatial mapping data represented as a tabular pandas dataframe.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM.ibw')

        # Get spatial mapping data in a tabular pandas dataframe format
        SM_df1 = SM.ML.ML_pre_proc()

        # Get spatial mapping MDCs in a tabular pandas dataframe format
        SM_df2 = SM.ML.ML_pre_proc(extract='MDC', E=73.42, dE=0.02)

    """
    X = _features(data, extract, E, dE, k, dk, scale, norm)
    return pd.DataFrame(data=X.compute() if _is_lazy(X) else X)


# Size of the blocks of positions that large lazy tables are processed in: IncrementalPCA does an SVD of each block,
# so smaller blocks are faster and need less memory (32 MiB: ~130 MiB peak), down to where per-block overheads dominate
_BLOCK_BYTES = 32 * 2**20
# Mini-batch k-means: update steps over the data (at least 2 passes)
_MINIBATCH_STEPS = 30


def _is_lazy(X):
    return isinstance(X, da.Array)


def _features(data, extract, E, dE, k, dk, scale, norm):
    """Feature table (positions x features) as an array: dask (lazy) if the data are lazy and it is larger than
    opts.FileIO.lazy_size."""
    if extract not in ("dispersion", "MDC", "EDC"):
        raise ValueError("extract must be 'dispersion', 'MDC' or 'EDC'.")

    # Normalise each spectrum by its mean: less sensitive to noise than its maximum (one pixel)
    if norm:
        data = data.pint.dequantify()  # dimensionless after normalising anyway
        mean = data.mean([d for d in data.dims if d not in ("x1", "x2")])
        data = data / mean.where(
            mean != 0, 1
        )  # empty positions stay zero rather than NaN

    # Extract MDCs or EDCs at every spatial position at once
    if extract == "MDC":
        data = data.MDC(E=E, dE=dE)
    elif extract == "EDC":
        data = data.EDC(k=k, dk=dk)

    # One row per spatial position (x2 fastest), one column per pixel of the spectrum
    values = data.pint.dequantify().transpose("x1", "x2", ...).data
    X = values.reshape(data.sizes["x1"] * data.sizes["x2"], -1)
    if _is_lazy(X) and X.nbytes <= opts.FileIO.lazy_size:
        X = X.compute()  # small enough to load: process it as a whole (exact, and several times faster)

    if scale:
        # Zero mean and unit standard deviation for each feature (as sklearn's StandardScaler), computed once
        mean, std = X.mean(axis=0), X.std(axis=0)
        if _is_lazy(X):
            mean, std = dask.compute(mean, std)
        X = (X - mean) / (std + (std == 0))
    return X


def _block_edges(X, min_rows=1):
    """Row (position) boundaries of blocks of X of about _BLOCK_BYTES, each at least min_rows rows."""
    n = X.shape[0]
    rows = max(min_rows, _BLOCK_BYTES // max(1, X.shape[1] * X.dtype.itemsize))
    starts = list(range(0, n, rows))
    if len(starts) > 1 and n - starts[-1] < min_rows:
        starts.pop()  # merge a short last block into the one before
    return list(zip(starts, starts[1:] + [n], strict=True))


def _row_blocks(X, min_rows=1):
    """Blocks of rows of X (see _block_edges) as numpy arrays, computed one at a time if X is lazy."""
    for start, stop in _block_edges(X, min_rows):
        block = X[start:stop]
        yield block.compute() if _is_lazy(block) else block


def _fit_pca(X, n_components, random_state=None, method="auto"):
    """PCA fitted to X (see pca_method in clusters), and X as used: loaded into memory for an exact fit."""
    if method == "auto":
        method = "incremental" if _is_lazy(X) else "exact"
    if method == "exact":
        X = X.compute() if _is_lazy(X) else X
        return PCA(n_components=n_components, random_state=random_state).fit(X), X
    if method != "incremental":
        raise ValueError("pca_method must be 'auto', 'exact' or 'incremental'.")
    pca = IncrementalPCA(n_components=n_components)
    for block in _row_blocks(X, n_components):
        pca.partial_fit(block)
    return pca, X


def _pca_scores(pca, X):
    """Principal component scores (positions x components) of X, as a numpy array."""
    if not _is_lazy(X):
        return pca.transform(X)
    return np.concatenate([pca.transform(b) for b in _row_blocks(X, pca.n_components)])


def _kmeans(X, ks, n_init, random_state, method):
    """k-means of the rows of X for each number of clusters in ks: a list of (model, labels, inertia)."""
    if method == "auto":
        method = "minibatch" if _is_lazy(X) else "exact"
    if method == "exact":
        X = X.compute() if _is_lazy(X) else X
        fits = [perform_k_means(X, k, n_init, random_state) for k in ks]
        return [(model, labels, model.inertia_) for model, labels in fits]
    if method != "minibatch":
        raise ValueError("kmeans_method must be 'auto', 'exact' or 'minibatch'.")

    # n_init restarts for each k, all updated from the same blocks, so each pass reads the data once
    n_runs = 1 if n_init == "auto" else n_init
    seeds = np.random.RandomState(random_state).randint(2**31 - 1, size=n_runs)
    models = {
        k: [MiniBatchKMeans(n_clusters=k, n_init=1, random_state=seed) for seed in seeds]
        for k in ks
    }
    n_blocks = len(_block_edges(X, max(ks)))
    for _ in range(max(2, ceil(_MINIBATCH_STEPS / n_blocks))):
        for block in _row_blocks(X, max(ks)):
            for runs in models.values():
                for model in runs:
                    model.partial_fit(block)

    # Final pass: labels and inertia of every run; keep the lowest-inertia run for each k
    labels = {k: [[] for _ in runs] for k, runs in models.items()}
    inertia = {k: np.zeros(len(runs)) for k, runs in models.items()}
    for block in _row_blocks(X, max(ks)):
        for k, runs in models.items():
            for i, model in enumerate(runs):
                labels[k][i].append(model.predict(block))
                inertia[k][i] -= model.score(block)
    result = []
    for k, runs in models.items():
        best = int(np.argmin(inertia[k]))
        result.append((runs[best], np.concatenate(labels[k][best]), inertia[k][best]))
    return result


def perform_k_means(data, k=3, n_init=10, random_state=None):
    """Perform k-means clustering using scikit-learn.

    Parameters
    ----------
    data : pandas.DataFrame
        The data represented as a tabular pandas dataframe to perform clustering analysis on.

    k : int, optional
        Number of clusters. Defaults to 3.

    n_init : int, string, optional
        Number of times the k-means algorithm will be run with different centroid seeds. The final results will be the
        best output of n_init consecutive runs in terms of inertia. Required since the kmeans algorithm can fall into
        local minima, so repeats are required to check for this. Defaults to 10; 'auto' uses scikit-learn's
        default (a single run with k-means++ initialisation).

    random_state : int, optional
        Seed for the random starts of k-means (and of the randomised PCA solver), for reproducible clusters and
        cluster numbering. Defaults to None (different on each call).

    Returns
    -------
    model : sklearn.cluster._kmeans.KMeans
        K-means clustering analysis model information.

    labels : numpy.ndarray
        Array of spatially-dependent cluster assignments.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM.ibw')

        # Get spatial mapping data in a tabular pandas dataframe format
        SM_df = SM.ML.ML_pre_proc()

        # Perform k-means clustering analysis for 3 clusters
        model1, labels1 = perform_k_means(SM_df)

        # Perform k-means clustering analysis for 4 clusters
        model2, labels2 = perform_k_means(SM_df, k=4)

    """
    # Create a k-means clustering model
    model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)

    # Fit the model; labels_ holds the cluster of each sample
    model.fit(data)

    return model, model.labels_


def clusters_explore(
    data,
    cluster_range=None,
    n_init=10,
    random_state=None,
    kmeans_method="auto",
    use_PCA=True,
    pca_method="auto",
    PCs=3,
    extract="dispersion",
    E=0,
    dE=0,
    k=0,
    dk=0,
    scale=False,
    norm=True,
):
    """Perform an exploratory k-means clustering analysis on a spatial map for a range of number of clusters.

    Parameters
    ----------
    data : xarray.DataArray
        The spatial mapping data to perform an exploratory k-means clustering analysis on.

    cluster_range : range, optional
        Range of number of clusters to perform k-means clustering analysis for. Defaults to range(1,7).

    n_init : int, string, optional
        Number of times the k-means algorithm will be run with different centroid seeds. The final results will be the
        best output of n_init consecutive runs in terms of inertia. Required since the kmeans algorithm can fall into
        local minima, so repeats are required to check for this. Defaults to 10; 'auto' uses scikit-learn's
        default (a single run with k-means++ initialisation).

    random_state : int, optional
        Seed for the random starts of k-means (and of the randomised PCA solver), for reproducible clusters and
        cluster numbering. Defaults to None (different on each call).

    kmeans_method : {"auto", "exact", "minibatch"}, optional
        k-means algorithm. "exact" runs scikit-learn's KMeans on the whole table of features (or of principal
        component scores), loading it into memory if the data are lazy. "minibatch" updates the clusters from one block
        of positions at a time (MiniBatchKMeans), so the table is never held in memory as a whole; it is an
        approximation, usually very close to the exact result. Defaults to "auto": "exact", unless the table is lazy and
        larger than ``pks.opts.FileIO.lazy_size`` (1 GB by default), which happens only for large lazily loaded data
        with ``use_PCA=False``.

    use_PCA : bool, optional
        Whether to apply a principal component analysis to the data. Defaults to True.

    pca_method : {"auto", "exact", "incremental"}, optional
        PCA algorithm. "exact" fits scikit-learn's PCA to the whole table of features, loading it into memory if the
        data are lazy. "incremental" fits IncrementalPCA to one block of positions at a time, so the table is never
        held in memory as a whole; it is several times slower, and its components that describe the signal agree
        closely with the exact ones. Defaults to "auto": "incremental" if the data are lazy and the table is larger
        than ``pks.opts.FileIO.lazy_size`` (1 GB by default), otherwise "exact".

    PCs: int, optional
        Number of principal components. Defaults to 3.

    extract : str, optional
        Determines what is extracted from spatial mapping data. Defaults to dispersion. Valid entries are:
            dispersion
            MDC
            EDC

    E : float, optional
        Energy of MDCs to extract. Defaults to 0.

    dE : float, optional
        MDC Integration range (represents the total range, i.e. integrates over +/- dE/2). Defaults to 0.

    k : float, optional
        k or theta_par value of EDCs to extract. Defaults to 0.

    dk : float, optional
        EDC integration range (represents the total range, i.e. integrates over +/- dk/2). Defaults to 0.

    scale : bool, optional
        Whether to apply standard scaling to data (i.e. center all values in each dimension around zero with unit
        standard deviation). Defaults to False.

    norm : bool, optional
        Whether to divide the spectrum at each spatial position by its mean, so that positions are compared by spectral
        shape rather than overall intensity (which can follow topography or focus). Defaults to True.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM.ibw')

        # Perform an exploratory k-means clustering analysis for numbers of clusters ranging from 1 to 6, applying a
        # principal component analysis to the spatial mapping data using 3 principal components
        SM.ML.clusters_explore()

        # Perform an exploratory k-means clustering analysis on spatial mapping MDCs for numbers of clusters ranging
        # from 1 to 10
        SM.ML.clusters_explore(cluster_range=range(1,11), use_PCA=False, extract='MDC', E=73.42, dE=0.02)

    """
    if cluster_range is None:
        # Default range of number of clusters to test
        cluster_range = range(1, 7)

    X = _features(data, extract, E, dE, k, dk, scale, norm)
    if use_PCA:
        pca, X = _fit_pca(X, PCs, random_state, pca_method)
        X = _pca_scores(pca, X)

    # Perform k-means clustering analysis for the range of number of clusters (k) requested
    k_titles = ["k=" + str(k) for k in cluster_range]  # Titles for plots
    fits = _kmeans(X, list(cluster_range), n_init, random_state, kmeans_method)
    inertias = [inertia for _, _, inertia in fits]
    classification_maps = [
        xr.DataArray(
            labels.reshape(len(data.x1), len(data.x2)),
            dims=("x1", "x2"),
            coords={"x1": data.x1, "x2": data.x2},
        )
        for _, labels, _ in fits
    ]

    inertias_xarray = xr.DataArray(
        inertias, dims="num_clusters", coords={"num_clusters": cluster_range}
    )  # Create xarray of inertias

    # Find optimal number of clusters
    for item in abs(inertias_xarray.differentiate("num_clusters")).norm():
        # If rate of decrease in inertia is below 20% of the initial decrease, found optimal number of clusters
        if float(item) < 0.2:
            recommended_num_clusters = int(item.num_clusters)
            break
        # Else continue through loop
        else:
            recommended_num_clusters = int(item.num_clusters)

    # Plot model inertia against number of clusters, and indicate recommended number of clusters
    inertias_xarray.plot(marker="o", figsize=(15, 4))
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.axvline(recommended_num_clusters, c="black", linestyle="--")
    plt.title(r"Optimal k$\approx$" + str(recommended_num_clusters))
    plt.show()

    # Plot classification map dependence on number of clusters
    plot_grid(classification_maps, ncols=3, titles=k_titles, cmap="cividis", y="x2")
    plt.show()


def clusters(
    data,
    num_clusters=3,
    n_init=10,
    random_state=None,
    kmeans_method="auto",
    use_PCA=True,
    pca_method="auto",
    PCs=3,
    extract="dispersion",
    E=0,
    dE=0,
    k=0,
    dk=0,
    scale=False,
    norm=True,
    robust=False,
    vmin=None,
    vmax=None,
):
    """Perform a k-means clustering analysis on a spatial map.

    Parameters
    ----------
    data : xarray.DataArray
        The spatial mapping data to perform an exploratory k-means clustering analysis on.

    num_clusters : int, optional
        Number of clusters to perform k-means clustering analysis for. Defaults to 3.

    n_init : int, string, optional
        Number of times the k-means algorithm will be run with different centroid seeds. The final results will be the
        best output of n_init consecutive runs in terms of inertia. Required since the kmeans algorithm can fall into
        local minima, so repeats are required to check for this. Defaults to 10; 'auto' uses scikit-learn's
        default (a single run with k-means++ initialisation).

    random_state : int, optional
        Seed for the random starts of k-means (and of the randomised PCA solver), for reproducible clusters and
        cluster numbering. Defaults to None (different on each call).

    kmeans_method : {"auto", "exact", "minibatch"}, optional
        k-means algorithm. "exact" runs scikit-learn's KMeans on the whole table of features (or of principal
        component scores), loading it into memory if the data are lazy. "minibatch" updates the clusters from one block
        of positions at a time (MiniBatchKMeans), so the table is never held in memory as a whole; it is an
        approximation, usually very close to the exact result. Defaults to "auto": "exact", unless the table is lazy and
        larger than ``pks.opts.FileIO.lazy_size`` (1 GB by default), which happens only for large lazily loaded data
        with ``use_PCA=False``.

    use_PCA : bool, optional
        Whether to apply a principal component analysis to the data. Defaults to True.

    pca_method : {"auto", "exact", "incremental"}, optional
        PCA algorithm. "exact" fits scikit-learn's PCA to the whole table of features, loading it into memory if the
        data are lazy. "incremental" fits IncrementalPCA to one block of positions at a time, so the table is never
        held in memory as a whole; it is several times slower, and its components that describe the signal agree
        closely with the exact ones. Defaults to "auto": "incremental" if the data are lazy and the table is larger
        than ``pks.opts.FileIO.lazy_size`` (1 GB by default), otherwise "exact".

    PCs: int, optional
        Number of principal components. Defaults to 3.

    extract : str, optional
        Determines what is extracted from spatial mapping data. Defaults to dispersion. Valid entries are:
            dispersion
            MDC
            EDC

    E : float, optional
        Energy of MDCs to extract. Defaults to 0.

    dE : float, optional
        MDC Integration range (represents the total range, i.e. integrates over +/- dE/2). Defaults to 0.

    k : float, optional
        k or theta_par value of EDCs to extract. Defaults to 0.

    dk : float, optional
        EDC integration range (represents the total range, i.e. integrates over +/- dk/2). Defaults to 0.

    scale : bool, optional
        Whether to apply standard scaling to data (i.e. center all values in each dimension around zero with unit
        standard deviation). Defaults to False.

    norm : bool, optional
        Whether to divide the spectrum at each spatial position by its mean, so that positions are compared by spectral
        shape rather than overall intensity (which can follow topography or focus). Defaults to True.

    robust : bool, optional
        Whether the argument robust=True is passed to the plots. Defaults to False.

    vmin : float, optional
        Matplotlib vmin value used in plots of dispersions. Defaults to None.

    vmax : float, optional
        Matplotlib vmax value used in plots of dispersions. Defaults to None.

    Returns
    -------
    classification_map : xarray.DataArray
        Spatial map of cluster labels.

    cluster_center_disps : list
        Dispersions for each cluster center.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM.ibw')

        # Perform a k-means clustering analysis using 3 clusters, applying a principal component analysis to the spatial
        # mapping data using 4 principal components
        cluster_map1, cluster_disps1 = SM.ML.clusters(num_clusters=3, PCs=4)

        # Perform a k-means clustering analysis using 3 clusters on spatial mapping MDCs
        cluster_map2, cluster_disps2 = SM.ML.clusters(num_clusters=3, use_PCA=False, extract='MDC', E=73.42, dE=0.02)

    """
    X = _features(data, extract, E, dE, k, dk, scale, norm)
    if use_PCA:
        pca, X = _fit_pca(X, PCs, random_state, pca_method)
        X = _pca_scores(pca, X)

    # Perform k-means clustering analysis for the number of clusters (k) requested
    model, labels, _ = _kmeans(X, [num_clusters], n_init, random_state, kmeans_method)[0]
    classification_map_data = labels.reshape(
        len(data.x1), len(data.x2)
    )  # Reshape 1D labels to 2D
    classification_map = xr.DataArray(
        classification_map_data,
        dims=("x1", "x2"),
        coords={"x1": data.x1, "x2": data.x2},
    )

    # Extract cluster center of each cluster (not done using cluster centers so that we can get dispersions if MDC/EDC
    # extraction is used)
    # One indexed mean per cluster, rather than copying every position of it
    # Dequantified, as dask.compute drops pint units: restored on return
    plain = data.pint.dequantify()
    cluster_average_disps = []
    for cluster in range(num_clusters):
        x1_idx, x2_idx = np.nonzero(classification_map_data == cluster)
        cluster_disps = plain.isel(
            x1=xr.DataArray(x1_idx, dims="position"),
            x2=xr.DataArray(x2_idx, dims="position"),
        )
        cluster_average_disps.append(cluster_disps.mean("position", keep_attrs=True))
    # Lazy data: all of the averages in one pass over the data
    cluster_average_disps = list(dask.compute(*cluster_average_disps))

    # Find maximum vmax of the averaged cluster dispersions so intensity variations between terminations can be observed
    if not robust and not vmax:
        max_cluster_disps_vmax = 0
        for disp in cluster_average_disps:
            if float(disp.max()) > max_cluster_disps_vmax:
                max_cluster_disps_vmax = float(disp.max())

    # Plot integrated spectral weight and k-means clustering labels spatial maps
    fig, axes = plt.subplots(figsize=(12, 5), ncols=2)
    data.tot().plot(
        ax=axes[0], cmap="cividis", y="x2", cbar_kwargs={"label": "Intensity"}
    )
    classification_map.plot(
        ax=axes[1],
        cmap="cividis",
        y="x2",
        cbar_kwargs={"ticks": range(num_clusters), "label": "Cluster"},
    )
    axes[0].set_title("Integrated spectral weight")
    axes[1].set_title("k-means clustering (k=" + str(num_clusters) + ")")
    plt.tight_layout()
    plt.show()

    # Plot average dispersion of each cluster
    cluster_average_titles = [
        "Cluster " + str(i) for i in range(num_clusters)
    ]  # Titles for plots
    if vmax:
        plot_grid(
            cluster_average_disps,
            titles=cluster_average_titles,
            cmap="binary",
            y="eV",
            ncols=num_clusters,
            vmin=vmin,
            vmax=vmax,
            cbar_kwargs={"label": None},
        )
    else:
        if not robust:
            plot_grid(
                cluster_average_disps,
                titles=cluster_average_titles,
                cmap="binary",
                y="eV",
                ncols=num_clusters,
                vmin=vmin,
                vmax=max_cluster_disps_vmax,
                cbar_kwargs={"label": None},
            )
        else:
            plot_grid(
                cluster_average_disps,
                titles=cluster_average_titles,
                cmap="binary",
                y="eV",
                ncols=num_clusters,
                robust=True,
                cbar_kwargs={"label": None},
            )
    plt.tight_layout()
    plt.show()

    # If a PCA was used on full dispersions, plot also the reconstructed cluster centers
    if use_PCA and extract == "dispersion":
        # Get non-spatial coordinates
        coords = list(data.dims)
        coords.remove("x1")
        coords.remove("x2")

        # Get reconstructed cluster center dispersions from reduced dimensionality dataset
        reconstructed_cluster_centers = pca.inverse_transform(
            model.cluster_centers_
        ).reshape(num_clusters, len(data.coords[coords[0]]), len(data.coords[coords[1]]))
        reconstructed_cluster_centers_disps = []
        for center in reconstructed_cluster_centers:
            disp_xarray = xr.DataArray(
                center,
                dims=(coords[0], coords[1]),
                coords={
                    coords[0]: data.coords[coords[0]],
                    coords[1]: data.coords[coords[1]],
                },
            )
            reconstructed_cluster_centers_disps.append(disp_xarray)

        # Find maximum vmax of the reconstructed cluster center dispersions so intensity variations between
        # terminations can be observed
        if not robust and not vmax:
            max_reconstructed_cluster_disps_vmax = 0
            for disp in reconstructed_cluster_centers_disps:
                if float(disp.max()) > max_reconstructed_cluster_disps_vmax:
                    max_reconstructed_cluster_disps_vmax = float(disp.max())

        # reconstructed cluster center dispersions
        reconstructed_cluster_centers_titles = [
            "Cluster " + str(i) + " (reconstructed)" for i in range(num_clusters)
        ]  # Titles for plots
        if vmax:
            plot_grid(
                reconstructed_cluster_centers_disps,
                titles=reconstructed_cluster_centers_titles,
                cmap="binary",
                y="eV",
                ncols=num_clusters,
                vmin=vmin,
                vmax=vmax,
                cbar_kwargs={"label": None},
            )
        else:
            if not robust:
                plot_grid(
                    reconstructed_cluster_centers_disps,
                    titles=reconstructed_cluster_centers_titles,
                    cmap="binary",
                    y="eV",
                    ncols=num_clusters,
                    vmin=vmin,
                    vmax=max_reconstructed_cluster_disps_vmax,
                    cbar_kwargs={"label": None},
                )
            else:
                plot_grid(
                    reconstructed_cluster_centers_disps,
                    titles=reconstructed_cluster_centers_titles,
                    cmap="binary",
                    y="eV",
                    ncols=num_clusters,
                    robust=True,
                    cbar_kwargs={"label": None},
                )
        plt.tight_layout()
        plt.show()

    return classification_map, [disp.pint.quantify() for disp in cluster_average_disps]


def PCA_explore(
    data,
    PCs_range=None,
    threshold=0.95,
    extract="dispersion",
    E=0,
    dE=0,
    k=0,
    dk=0,
    scale=False,
    norm=True,
    pca_method="auto",
):
    """Perform an exploratory principal component analysis on a spatial map for a range of principal components.

    Parameters
    ----------
    data : xarray.DataArray
        The spatial mapping data to perform an exploratory principal component analysis on.

    PCs_range : range, optional
        Range of number of principal components to perform PCA for. Defaults to range(1,6).

    threshold : float, optional
        Required threshold for the explained variance fraction of the dimensionally reduced dataset. Defaults to 0.95.

    extract : str, optional
        Determines what is extracted from spatial mapping data. Defaults to dispersion. Valid entries are:
            dispersion
            MDC
            EDC

    E : float, optional
        Energy of MDCs to extract. Defaults to 0.

    dE : float, optional
        MDC Integration range (represents the total range, i.e. integrates over +/- dE/2). Defaults to 0.

    k : float, optional
        k or theta_par value of EDCs to extract. Defaults to 0.

    dk : float, optional
        EDC integration range (represents the total range, i.e. integrates over +/- dk/2). Defaults to 0.

    scale : bool, optional
        Whether to apply standard scaling to data (i.e. center all values in each dimension around zero with unit
        standard deviation). Defaults to False.

    norm : bool, optional
        Whether to divide the spectrum at each spatial position by its mean, so that positions are compared by spectral
        shape rather than overall intensity (which can follow topography or focus). Defaults to True.

    pca_method : {"auto", "exact", "incremental"}, optional
        PCA algorithm. "exact" fits scikit-learn's PCA to the whole table of features, loading it into memory if the
        data are lazy. "incremental" fits IncrementalPCA to one block of positions at a time, so the table is never
        held in memory as a whole; it is several times slower, and its components that describe the signal agree
        closely with the exact ones. Defaults to "auto": "incremental" if the data are lazy and the table is larger
        than ``pks.opts.FileIO.lazy_size`` (1 GB by default), otherwise "exact".

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM.ibw')

        # Perform an exploratory PCA on spatial mapping data for numbers of principal components ranging from 1 to 5
        SM.ML.PCA_explore()

        # Perform an exploratory PCA on spatial mapping MDCs for numbers of principal components ranging from 1 to 10
        SM.ML.PCA_explore(PCs_range=range(1,11), extract='MDC', E=73.42, dE=0.02)

    """
    if PCs_range is None:
        # Default range of principal components to test
        PCs_range = range(1, 6)

    # One fit with the most components gives the explained variance of every smaller number of them
    X = _features(data, extract, E, dE, k, dk, scale, norm)
    model, _ = _fit_pca(X, max(PCs_range), method=pca_method)
    cumulative = np.cumsum(model.explained_variance_ratio_)
    summed_var_ratio = [cumulative[n - 1] for n in PCs_range]
    # Check minimum number of principal axes required to exceed explained variance fraction threshold
    num_principal_axes = "Unknown"
    for i, item in enumerate(summed_var_ratio):
        if item >= threshold:
            num_principal_axes = PCs_range[i]
            break

    # If explained variance could not exceed threshold, display a warning
    if num_principal_axes == "Unknown":
        analysis_warning(
            "Explained variance could not exceed threshold. Either reduce threshold or "
            "increase PCA_range.",
            title="Analysis info",
            warn_type="danger",
        )

    # Plot results of exploratory PCA, and suggest minimum required number of principal axes (if the explained
    # variance threshold has been exceeded)
    plt.figure(figsize=(8, 5))
    plt.plot(PCs_range, summed_var_ratio, "o-")
    plt.axhline(threshold, c="black", linestyle="--")
    if num_principal_axes != "Unknown":
        plt.axvline(num_principal_axes, c="black", linestyle="--")
    plt.xlabel("Principal axes")
    plt.ylabel("Explained variance fraction")
    plt.title(r"Minimum number of required principal axes$=$" + str(num_principal_axes))
    plt.show()
