import dask.array
import numpy as np
import pytest
import xarray as xr

from peaks.core.fileIO.data_loading import _natural_key, load
from peaks.core.utils.sample_data import ZenodoDownloader


@pytest.fixture(scope="session")
def test_disp_path():
    # temporary example data before the data simulation module is available
    with ZenodoDownloader(["i05-59819.nxs"]) as downloader:
        downloader.download()
        yield downloader.downloaded_files["i05-59819.nxs"]


class TestLoad:
    def test_returns_xarray(self, test_disp_path):
        result = load(test_disp_path)
        assert isinstance(result, (xr.DataArray, xr.Dataset, xr.DataTree))

    def test_data_not_empty(self, test_disp_path):
        result = load(test_disp_path)
        assert result.size > 0


class TestLoadMetadata:
    def test_metadata_loaded_by_default(self, test_disp_path):
        result = load(test_disp_path)
        eV = result.attrs["_analyser"].scan.eV
        assert len(result.attrs) > 0
        assert eV is not None

    def test_metadata_skipped(self, test_disp_path):
        result = load(test_disp_path, metadata=False)
        eV = result.attrs["_analyser"].scan.eV
        assert eV is None


class TestLoadLazy:
    def test_lazy_true(self, test_disp_path):
        result = load(test_disp_path, lazy=True)
        assert type(result.data.magnitude) is dask.array.Array

    def test_lazy_false(self, test_disp_path):
        result = load(test_disp_path, lazy=False)
        assert type(result.data.magnitude) is np.ndarray


class TestLoadErrorHandling:
    def test_missing_file_raises(self):
        with pytest.raises(Exception, match="No valid file paths could be found"):
            load("/whatever/path.ext")


class TestLoadOrder:
    @pytest.fixture(scope="class")
    def xy_files(self):
        names = [f"210326_GM2-667_GK_{i}.xy" for i in (1, 2, 3)]
        with ZenodoDownloader(names) as downloader:
            downloader.download()
            yield [downloader.downloaded_files[n] for n in names]

    @staticmethod
    def _names(tree):
        return [leaf.name[-1] for leaf in tree.leaves]

    def test_list_keeps_the_order_given(self, xy_files):
        f1, f2, f3 = xy_files
        assert self._names(load([f3, f1, f2], quiet=True)) == ["3", "1", "2"]
        assert self._names(load([f2, f3, f1], quiet=True)) == ["2", "3", "1"]

    def test_duplicates_dropped_and_wildcards_sorted(self, xy_files):
        f1, f2, f3 = xy_files
        assert self._names(load([f2, f1, f2], quiet=True)) == ["2", "1"]
        pattern = f1.replace("_GK_1.xy", "_GK_*.xy")
        assert self._names(load(pattern, quiet=True)) == ["1", "2", "3"]

    def test_wildcard_sort_is_natural(self):
        names = ["scan_10.xy", "scan_9.xy", "scan_1.xy", "scan_2b.xy", "scan_2a.xy"]
        assert sorted(names, key=_natural_key) == [
            "scan_1.xy",
            "scan_2a.xy",
            "scan_2b.xy",
            "scan_9.xy",
            "scan_10.xy",
        ]
