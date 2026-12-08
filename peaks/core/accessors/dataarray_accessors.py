import importlib

import xarray as xr

from peaks.core.accessors.accessor_methods import register_lazy_accessor

# List of function names and the module they belong to
functions_to_register = {
    "display.plotting": [
        "plot_DCs",
        "plot_3d_stack",
        "plot_fit_test",
        "plot_nanofocus",
    ],
    "fileIO.data_saving": [
        "save",
    ],
    "fitting.fit": ["fit", "fit_gold", "estimate_EF"],
    "GUI.disp_panels.disp": ["disp"],
    "process.data_select": [
        "drop_nan_borders",
        "drop_zero_borders",
        "DC",
        "MDC",
        "EDC",
        "DOS",
        "tot",
        "radial_cuts",
        "extract_cut",
        "mask_data",
        "disp_from_hv",
    ],
    "process.differentiate": [
        "deriv",
        "d2E",
        "d2k",
        "dEdk",
        "dkdE",
        "curvature",
        "min_gradient",
    ],
    "process.k_conversion": ["k_convert"],
    "process.tools": [
        "norm",
        "bgs",
        "bin_data",
        "bin_spectra",
        "smooth",
        "rotate",
        "sym",
        "sym_nfold",
        "degrid",
        "estimate_sym_point",
        "correct_isolated_bad_pixels",
        "correct_swept_scan_bad_pixels",
        "flat_field_correction",
        "norm_by_I0",
    ],
}


# Register each function as a lazy accessor on DataArray
for module_name, func_names in functions_to_register.items():
    for func_name in func_names:
        accessor_property = register_lazy_accessor(
            func_name, f"peaks.core.{module_name}", xr.DataArray
        )

# The ML tools (optional ML extra, needs scikit-learn), in the .ML namespace, e.g. da.ML.clusters():
# each module is only imported when one of its functions is called
ml_functions = {
    "ML_pre_proc": "peaks.ML.clustering",
    "PCA_explore": "peaks.ML.clustering",
    "clusters_explore": "peaks.ML.clustering",
    "clusters": "peaks.ML.clustering",
    "SM_PCA": "peaks.ML.denoise",
}


def _ml_method(func_name, module_name):
    def method(self, *args, **kwargs):
        func = getattr(importlib.import_module(module_name), func_name)
        return func(self._obj, *args, **kwargs)

    method.__name__ = method.__qualname__ = func_name
    method.__doc__ = (
        f"Accessor to :func:`{module_name}.{func_name}`, acting on the DataArray. Needs "
        "scikit-learn (``pip install 'peaks-arpes[ML]'``)."
    )
    return method


@xr.register_dataarray_accessor("ML")
class MLAccessor:
    """Machine learning tools for spatial maps (PCA and k-means clustering), e.g.
    ``da.ML.clusters(...)``. They need scikit-learn (``pip install 'peaks-arpes[ML]'``).
    """

    def __init__(self, xarray_obj):
        self._obj = xarray_obj


for _name, _module in ml_functions.items():
    setattr(MLAccessor, _name, _ml_method(_name, _module))
