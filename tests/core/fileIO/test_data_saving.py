import pytest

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
