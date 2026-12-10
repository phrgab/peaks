"""PCA denoising of spatial maps."""

# Brendan Edwards 31/10/2023

import dask.array as da

from peaks.core.utils.misc import dequantify, read_only_result
from peaks.ML.clustering import _features, _fit_pca, _is_lazy, _pca_scores


@read_only_result
def SM_PCA(data, PCs=10, pca_method="auto"):
    """Perform a principal component analysis on a spatial map, and then reconstruct the spatial map using the reduced
    dimensionality dataset and PCA eigenvectors. Results in a reduction in the information retained by the spatial map,
    but this lost information can just be noise. Thus, this function can act to markedly denoise spatial mapping data.
    The effect becomes more apparent for lower numbers of principal components, but too low will oversimplify data.

    Parameters
    ----------
    data : xarray.DataArray
        The spatial mapping data to perform a principal component analysis on.

    PCs : int, optional
        The number of principal components used to perform PCA. Defaults to 10.

    pca_method : {"auto", "exact", "incremental"}, optional
        PCA algorithm. "exact" fits scikit-learn's PCA to the whole table of features, loading it into memory if the
        data are lazy. "incremental" fits IncrementalPCA to one block of positions at a time, so the table is never
        held in memory as a whole; it is several times slower, and its components that describe the signal agree
        closely with the exact ones. Defaults to "auto": "incremental" if the data are lazy and the table is larger
        than ``pks.opts.FileIO.lazy_size`` (1 GB by default), otherwise "exact".

    Returns
    -------
    Reconstructed_SM : xarray.DataArray
        The reconstructed spatial map, with the units of the data in its attributes. Lazy (dask) for lazily loaded data
        whose feature table is larger than ``pks.opts.FileIO.lazy_size`` (1 GB by default), unless
        ``pca_method="exact"``: the PCA is then fitted block by block, and the map is reconstructed when computed.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM.ibw')

        # Use a 10 principal components PCA to reduce the information contained a spatial map, effectively denoising it
        reconstructed_SM1 = SM.ML.SM_PCA()

        # Use a 30 principal components PCA to reduce the information contained a spatial map, effectively denoising it
        reconstructed_SM2 = SM.ML.SM_PCA(PCs=30)

    """
    # Positions first, so the reconstruction reshapes straight back to these dims, whatever their input order
    ordered = data.transpose("x1", "x2", ...)

    # Fit the PCA, and reconstruct the spatial map from the principal component scores and eigenvectors
    X = _features(ordered, "dispersion", 0, 0, 0, 0, scale=False, norm=False)
    pca, X = _fit_pca(X, PCs, method=pca_method)
    scores = _pca_scores(pca, X)
    if _is_lazy(X):
        scores = da.from_array(scores, chunks=(X.chunks[0], -1))
    reconstructed = (scores @ pca.components_ + pca.mean_).astype(X.dtype)

    # Same dims, coords and attrs as the input, in its dim order
    reconstructed = reconstructed.reshape(ordered.shape)
    return dequantify(ordered).copy(data=reconstructed).transpose(*data.dims)
