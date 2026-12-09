import dask
import numpy as np
import pytest
import xarray as xr
import zarr

from peaks.core.fileIO.base_data_classes.base_data_class import _spatial_map_chunks
from peaks.core.fileIO.data_loading import load
from peaks.core.metadata.metadata_methods import display_metadata
from peaks.core.utils.sample_data import ExampleData


@pytest.fixture(scope="session")
def disp():
    return ExampleData.dispersion()


class TestSave:
    def test_save_load_roundtrip_preserves_metadata(self, disp, tmp_path):
        fpath = tmp_path / "peaks_saved_disp.nc"
        original_data = disp.copy(deep=True)
        original_data.save(str(fpath))
        result = load(str(fpath))

        assert set(result.metadata.keys()) == set(original_data.metadata.keys())
        assert display_metadata(result) == display_metadata(original_data)

    def test_lazy_load_chunks_spatial_maps_only_along_spatial_dims(self, disp, tmp_path):
        spatial_map = disp.expand_dims(x1=np.arange(3.0), x2=np.arange(4.0))
        map_path, disp_path = tmp_path / "map.nc", tmp_path / "disp.nc"
        spatial_map.save(str(map_path))
        disp.save(str(disp_path))

        # A small dask chunk size, so that "auto" would split these small files
        with dask.config.set({"array.chunk-size": "64KiB"}):
            lazy_map = load(str(map_path), lazy=True).pint.dequantify()
            lazy_disp = load(str(disp_path), lazy=True).pint.dequantify()
            auto_disp = xr.open_dataarray(disp_path, chunks="auto")
        assert all(len(lazy_map.chunksizes[dim]) == 1 for dim in disp.dims), (
            lazy_map.chunksizes
        )
        np.testing.assert_array_equal(
            lazy_map.values,
            load(str(map_path), lazy=False).pint.dequantify().values,
        )

        # Non-spatial data are chunked as before
        assert lazy_disp.chunks == auto_disp.chunks
        assert max(len(c) for c in lazy_disp.chunks) > 1

    def test_spatial_map_chunks(self):
        assert _spatial_map_chunks(("eV", "theta_par"), (10, 10), np.float32) == "auto"
        chunks = _spatial_map_chunks(
            ("x1", "x2", "eV", "theta_par"), (50, 60, 1000, 1000), np.float32
        )
        assert chunks[2:] == ((1000,), (1000,))
        assert max(chunks[0]) * max(chunks[1]) * 1000 * 1000 * 4 <= 64 * 2**20
        # One spectrum per chunk when a single spectrum exceeds the target
        chunks = _spatial_map_chunks(("eV", "x1", "x2"), (2**25, 3, 2), np.float32)
        assert chunks == ((2**25,), (1, 1, 1), (1, 1))

    def test_lazy_load_datatree_chunks_spatial_maps_only_along_spatial_dims(
        self, disp, tmp_path
    ):
        spatial_map = disp.expand_dims(x1=np.arange(3.0), x2=np.arange(4.0))
        tree = xr.DataTree.from_dict(
            {
                "map": spatial_map.to_dataset(name="data"),
                "disp": disp.to_dataset(name="data"),
            }
        )
        fpath = tmp_path / "tree.zarr"
        tree.save(str(fpath))
        stored = zarr.open_group(fpath)

        lazy = load(str(fpath), lazy=True, quiet=True)
        lazy_map = lazy["map"]["data"].pint.dequantify()
        assert all(len(lazy_map.chunksizes[dim]) == 1 for dim in disp.dims), (
            lazy_map.chunksizes
        )
        np.testing.assert_array_equal(
            lazy_map.values, spatial_map.pint.dequantify().values
        )

        # Non-spatial data keep the stored chunks
        lazy_disp = lazy["disp"]["data"].pint.dequantify()
        assert lazy_disp.data.chunksize == stored["disp"]["data"].chunks

    def test_save_with_wrong_extension_raises(self, disp, tmp_path):
        with pytest.raises(ValueError, match="File path must have a .nc extension"):
            disp.save(str(tmp_path / "disp.zarr"))


class TestManipulatorMetadataPickles:
    # The manipulator model is built at run time for each loader's axes, which pickle cannot find by name
    def test_pickle_round_trip(self, disp):
        import pickle

        manipulator = disp.attrs["_manipulator"]
        restored = pickle.loads(pickle.dumps(manipulator))
        assert type(restored) is type(manipulator)  # the same class for the same axes
        assert restored == manipulator

    def test_save_fit_with_metadata(self, disp, tmp_path):
        from peaks.core.fitting.fit import load_fit, save_fit

        fit_result = disp.MDC(E=disp.eV.values[200], dE=0.02).quick_fit.gaussian()
        fit_result.attrs["_manipulator"] = disp.attrs["_manipulator"]
        save_fit(fit_result, tmp_path / "fit.pkl")
        loaded = load_fit(tmp_path / "fit.pkl")
        assert loaded.attrs["_manipulator"] == disp.attrs["_manipulator"]

    def test_netcdf_rebuilds_without_the_loader(self, disp, tmp_path):
        # The axes come from the file, so an unknown loc does not matter
        data = disp.copy(deep=True)
        data.attrs["_scan"] = data.attrs["_scan"].model_copy(update={"loc": "Unknown"})
        data.save(str(tmp_path / "d.nc"))
        assert (
            load(str(tmp_path / "d.nc")).attrs["_manipulator"]
            == disp.attrs["_manipulator"]
        )
