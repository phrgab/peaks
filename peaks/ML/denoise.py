"""Functions that utilise machine learning techniques to denoise data."""

# Brendan Edwards 31/10/2023

import xarray as xr
from sklearn.decomposition import PCA

from peaks.core.accessors.accessor_methods import register_accessor


@register_accessor(xr.DataArray)
def SM_PCA(data, PCs=10):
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

    Returns
    -------
    Reconstructed_SM : xarray.DataArray
        The reconstructed spatial map.

    Examples
    --------
    Example usage is as follows::

        from peaks import *

        SM = load('SM.ibw')

        # Use a 10 principal components PCA to reduce the information contained a spatial map, effectively denoising it
        reconstructed_SM1 = SM.SM_PCA()

        # Use a 30 principal components PCA to reduce the information contained a spatial map, effectively denoising it
        reconstructed_SM2 = SM.SM_PCA(PCs=30)

    """
    # Positions first, so the reconstruction reshapes straight back to these dims, whatever their input order
    ordered = data.transpose("x1", "x2", ...)

    # Represent spatial mapping data as a tabular pandas DataFrame
    df = ordered.ML_pre_proc(extract="dispersion", scale=False)

    # Perform PCA, and reconstruct the spatial map from the reduced dimensionality dataset and PCA eigenvectors
    pca = PCA(n_components=PCs)
    principal_components = pca.fit_transform(df)
    reconstructed_data = pca.inverse_transform(principal_components).reshape(
        ordered.shape
    )

    # Same dims, coords and attrs as the input, in its dim order
    return ordered.pint.dequantify().copy(data=reconstructed_data).transpose(*data.dims)
