import mimetypes
import os
import shutil
import tempfile
import time
import zipfile
from base64 import b64encode
from copy import deepcopy
from pathlib import Path

import requests
from IPython.display import HTML, Video
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

from peaks.core.fileIO.data_loading import load
from peaks.core.utils.misc import analysis_warning

ROOT_URL = "https://zenodo.org/api/records/23835948/files"

COD_URLS = (
    "https://www.crystallography.net/cod/4515175.cif",
    "https://qiserver.ugr.es/cod/4515175.cif",
    "http://cod.ibt.lt/cod/4515175.cif",
)


class ZenodoDownloader:
    """Helper class to download files from Zenodo.

    If the data is not public, a Zenodo token must be provided. This will be taken
    from the environment variable ``ZENODO_TOKEN`` if not explicitly provided.

    If ``LOCAL_MIRROR_PATH`` is set, files will be copied from this local directory
    with Zenodo serving as the fallback (used in CI).
    """

    _mirror_warned = False

    def __init__(self, file_list, token=None):
        self.root_url = ROOT_URL.rstrip("/")
        self.file_list = file_list
        self.token = token or os.getenv("ZENODO_TOKEN")
        self.local_mirror = os.getenv("LOCAL_MIRROR_PATH") or ""
        self._in_ci = bool(os.getenv("CI"))
        self._log_source = bool(os.getenv("PEAKS_LOG_SAMPLE_DATA_SOURCE"))
        self._mirror_valid = bool(self.local_mirror) and os.path.isdir(self.local_mirror)
        self._tempdir_context = None
        self.downloaded_files = {}

        if self.local_mirror and not self._mirror_valid:
            self._warn_invalid_mirror()

    def _warn_invalid_mirror(self):
        if not self._in_ci:  # for users
            if not ZenodoDownloader._mirror_warned:
                analysis_warning(
                    f"<code>LOCAL_MIRROR_PATH</code> is set to <code>{self.local_mirror}</code>, "
                    f"but this is not a valid directory. Sample data will be downloaded from Zenodo instead.",
                    title="Invalid LOCAL_MIRROR_PATH",
                    warn_type="warning",
                )
                ZenodoDownloader._mirror_warned = True
        elif self._log_source:  # in tutorial tests
            print(
                f"[PEAKS WARNING] LOCAL_MIRROR_PATH={self.local_mirror!r} is not a valid directory. Falling back to Zenodo download.",
                flush=True,
            )

    def _log_sample_data_source(self, message):
        """Log line, printed only when ``PEAKS_LOG_SAMPLE_DATA_SOURCE`` is set."""
        if self._log_source:
            print(
                f"[PEAKS INFO] {message}",
                flush=True,
            )

    def _get_local_path(self, filename):
        """Check if local mirror available and if files exist there."""
        if self._mirror_valid:
            path = os.path.join(self.local_mirror, filename)
            if os.path.isfile(path):
                self._log_sample_data_source(f"found in mirror    | {filename}")
                return path
            self._log_sample_data_source(f"not in mirror      | {filename} -> Zenodo")
            if not self._in_ci:  # User sets LOCAL_MIRROR_PATH but file not found
                analysis_warning(
                    f"File <code>{filename}</code> was not found in local mirror at <code>{self.local_mirror}</code>. "
                    "Downloading from Zenodo instead.",
                    title="Local mirror miss",
                    warn_type="info",
                )
            return None
        self._log_sample_data_source(f"no mirror set      | {filename} -> Zenodo")
        return None

    def _make_headers_if_needed(self, url):
        if "draft" in url and self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    def _download_with_progress(self, url, dest_path):
        """Download a file from *url* to *dest_path* with a live progress bar."""
        headers = self._make_headers_if_needed(url)

        session = requests.Session()
        session.headers.update(
            {"User-Agent": "peaks (research software; https://github.com/phrgab/peaks)"}
        )
        retries = Retry(
            total=5,
            backoff_factor=1,
            status_forcelist=[429, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        proxies = {"http": os.getenv("http_proxy"), "https": os.getenv("https_proxy")}

        try:
            response = session.get(
                url,
                headers=headers,
                proxies=proxies,
                stream=True,
                timeout=(10, 300),  # (connect timeout, read timeout)
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to download {url}: {e}") from e

        total = int(response.headers.get("content-length", 0))

        with (
            open(dest_path, "wb") as f,
            tqdm(
                desc=os.path.basename(dest_path),
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                leave=False,
            ) as bar,
        ):
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:  # filter out keep-alive chunks
                    f.write(chunk)
                    f.flush()
                    bar.update(len(chunk))

    def download(self):
        """Download the specified files to a temporary directory and return a dict of local paths.

        Returns
        -------
        dict[str, str]
        Mapping of filename to its local path inside the temporary directory.
        """
        if self._tempdir_context is not None:
            return self.downloaded_files

        self._tempdir_context = tempfile.TemporaryDirectory()
        tmpdir = self._tempdir_context.name

        with tqdm(
            total=len(self.file_list), desc="Downloading sample file(s)", unit="file"
        ) as overall_bar:
            for filename in self.file_list:
                local_path = self._get_local_path(filename)
                dest_path = os.path.join(tmpdir, filename)
                if local_path:
                    shutil.copy(local_path, dest_path)
                else:
                    url = f"{self.root_url}/{filename}/content"
                    self._download_with_progress(url, dest_path)
                    time.sleep(1)  # pause between Zenodo API downloads for fair use
                self.downloaded_files[filename] = dest_path
                overall_bar.update(1)

        return self.downloaded_files

    @property
    def fpath(self):
        """Path to the temporary directory containing downloaded files."""
        if not self.downloaded_files:
            raise ValueError(
                "No files have been downloaded yet or the temporary files "
                "have been deleted. Call `download()` to download the files."
            )
        return self._tempdir_context.name

    def cleanup(self, quiet=False):
        """Delete the temporary directory and all downloaded files and reset download state.

        Parameters
        ----------
        quiet : bool, optional
        If ``True``, suppress the success notice. Defaults to ``False``.
        """
        if self._tempdir_context is not None:
            import gc

            import h5py

            tmpdir = self._tempdir_context.name
            for obj in gc.get_objects():  # handle win error 32 when data can't be deleted because of open file handles
                try:
                    if isinstance(obj, h5py.File) and obj.id.valid:
                        if obj.filename.startswith(tmpdir):
                            obj.close()
                except Exception:
                    continue
            gc.collect()

            try:
                self._tempdir_context.cleanup()
            except (PermissionError, OSError) as e:
                analysis_warning(
                    f"Some temporary files could not be deleted: {e}",
                    f"Clean them up manually at <code>{tmpdir}</code>.",
                    title="Cleanup incomplete",
                    warn_type="warning",
                )
                return

            self._tempdir_context = None
            self.downloaded_files = {}
            analysis_warning(
                "Temporary files have been deleted. You can now safely close the notebook.",
                title="Cleanup Complete",
                warn_type="success",
                quiet=quiet,
            )
        else:
            analysis_warning(
                "No temporary files to clean up. The cleanup method has already been "
                "called or no files were downloaded.",
                title="No Cleanup Needed",
                warn_type="info",
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup(quiet=True)


def get_tutorial1_data():
    """Download the tutorial 1 data from Zenodo."""
    file_list = ["i05-59818.nxs", "i05-59819.nxs", "i05-59853.nxs"]
    downloader = ZenodoDownloader(file_list)
    analysis_warning(
        "Downloading data files for the Tutorial to a temporary directory. The file path"
        " is available via the .fpath attribute. Make sure to call the `cleanup()` "
        "method at the end of the tutorial to delete the temporary files.",
        title="Sample Data Download",
        warn_type="warning",
    )
    downloader.download()

    return downloader


class ExampleData:
    """Class to access example data files for the Peaks package.

    The data is downloaded from Zenodo and cached for subsequent access.
    The files are available as class methods, e.g., `ExampleData.dispersion()`.
    """

    _cache = {}

    @classmethod
    def _get_and_load(cls, fname, **kwargs):
        """Load data from a file, downloading it if not already cached.

        kwargs are passed to the `load` function.
        """
        data = cls._cache.get(fname)
        if data is None:
            with ZenodoDownloader([fname]) as downloader:
                downloader.download()
                fpath = os.path.join(downloader.fpath, fname)
                data = load(fpath, **kwargs)
                cls._cache[fname] = data
        return data.copy(deep=True)  # Return a copy to avoid modifying the cached data

    @classmethod
    def _get_and_load_from_zip(cls, fname, **kwargs):
        """Load data from a file inside a zip archive, downloading it if not already cached.

        The zip file is downloaded, extracted, and the specified file is loaded.
        kwargs are passed to the `load` function.
        """
        data = cls._cache.get(fname)
        if data is None:
            with ZenodoDownloader([fname]) as downloader:
                downloader.download()
                fpath = os.path.join(downloader.fpath, fname)
                # unzip the file
                with zipfile.ZipFile(fpath, "r") as zip_ref:
                    zip_ref.extractall(downloader.fpath)
                # Load the data from the extracted file
                fpath = os.path.join(downloader.fpath, os.path.splitext(fname)[0])
                data = load(fpath, **kwargs)
                cls._cache[fname] = data
        return data.copy(deep=True)  # Return a copy to avoid modifying the cached data

    @classmethod
    def dispersion(cls):
        """Download sample dispersion data *dispersion* and load it."""
        return cls._get_and_load("i05-59819.nxs")

    @classmethod
    def dispersion2a(cls):
        """Download sample dispersion data *dispersion2a* and load it."""
        return cls._get_and_load("210326_GM2-667_GK_1.xy")

    @classmethod
    def dispersion2b(cls):
        """Download sample dispersion data *dispersion2b* and load it."""
        return cls._get_and_load("210326_GM2-667_GK_2.xy")

    @classmethod
    def dispersion2c(cls):
        """Download sample dispersion data *dispersion2c* and load it."""
        return cls._get_and_load("210326_GM2-667_GK_3.xy")

    @classmethod
    def dispersion3(cls):
        """Download sample dispersion data *dispersion3* and load it."""
        return cls._get_and_load("i05-1-34301.nxs")

    @classmethod
    def gold_reference(cls):
        """Download sample Au reference data *gold_reference* and load it."""
        return cls._get_and_load("i05-59853.nxs")

    @classmethod
    def gold_reference2(cls):
        """Download sample Au reference data *gold_reference2* and load it."""
        return cls._get_and_load("Gold.xy")

    @classmethod
    def gold_reference3(cls):
        """Download sample Au reference data *gold_reference3* and load it."""
        return cls._get_and_load("i05-70214.nxs")

    @classmethod
    def gold_reference4(cls):
        """Download sample Au reference data *gold_reference4* and load it."""
        return cls._get_and_load("Ep20eV.xy")

    @classmethod
    def FS(cls):
        """Download sample Fermi surface map *FS* and load it."""
        return cls._get_and_load("i05-59818.nxs")

    @classmethod
    def hv_map(cls):
        """Download sample photon energy scan *hv_map* and load it."""
        return cls._get_and_load("i05-69294.nxs")

    @classmethod
    def SM(cls):
        """Download sample spatial map *SM* and load it."""
        return cls._get_and_load("i05-1-24270_sm.nc")

    @classmethod
    def nano_focus(cls):
        """Download sample data *nano_focus* and load it."""
        return cls._get_and_load("i05-1-49292.nxs")

    @classmethod
    def tr_arpes(cls):
        """Download sample time-resolved data *tr_arpes* and load it."""
        # Need to download and unzip the file to simulate the original data structure
        return cls._get_and_load_from_zip("029 Gr.zip")

    @classmethod
    def tr_arpes2(cls):
        """Download sample time-resolved data *tr_arpes2* and load it."""
        return cls._get_and_load_from_zip("028 Gr.zip")

    @classmethod
    def mom_data(cls):
        """Download sample momentum microscope data *mom_data* and load it."""
        return cls._get_and_load("i09-2-7200.nc")

    @classmethod
    def mom_ff(cls):
        """Download sample momentum microscope flat-field data *mom_ff* and load it."""
        return cls._get_and_load(
            "Flatfield_24062026.tif", loc="Diamond_I09_Momentum_Microscope"
        )

    @classmethod
    def xps(cls):
        """Download sample XPS data *xps* and load it."""
        return cls._get_and_load("i05-1-49260.nxs")

    @classmethod
    def structure(cls):
        """Load the sample crystal structure.

        A copy of the CIF file bundled at ``docs/source/files/`` is used if present.
        Otherwise if ``LOCAL_MIRROR_PATH`` is set, it will be loaded from that directory
        with the COD servers as the fallback."""
        data = cls._cache.get("structure")
        if data is None:
            cif_file_dir = os.path.join(
                Path(__file__).resolve().parent.parent.parent.parent,
                "docs",
                "source",
                "files",
            )
            cif_path = os.path.join(cif_file_dir, "4515175.cif")
            if os.path.exists(cif_path):
                data = load(cif_path)
                if os.getenv("PEAKS_LOG_SAMPLE_DATA_SOURCE"):
                    print(
                        "[PEAKS INFO] found in docs     | 4515175.cif",
                        flush=True,
                    )
            local_mirror = os.getenv("LOCAL_MIRROR_PATH")
            if data is None and local_mirror:
                local_path = os.path.join(local_mirror, "4515175.cif")
                if os.path.exists(local_path):
                    data = load(local_path)
                    if os.getenv("PEAKS_LOG_SAMPLE_DATA_SOURCE"):
                        print(
                            "[PEAKS INFO] found in mirror    | 4515175.cif", flush=True
                        )
            if data is None:
                if os.getenv("PEAKS_LOG_SAMPLE_DATA_SOURCE"):
                    msg = (
                        "not in mirror      " if local_mirror else "no mirror set      "
                    )
                    print(
                        f"[PEAKS INFO] {msg}| 4515175.cif -> COD",
                        flush=True,
                    )
                errors = []
                for url in COD_URLS:
                    try:
                        response = requests.get(url, timeout=(30, 60))
                        response.raise_for_status()
                    except requests.exceptions.RequestException as e:
                        errors.append(f"Failed to download from {url}: {e}")
                        continue
                    tmp = tempfile.NamedTemporaryFile("w+", suffix=".cif", delete=False)
                    try:
                        tmp.write(response.text)
                        tmp.close()
                        data = load(tmp.name)
                    finally:
                        os.unlink(tmp.name)
                    break
                else:
                    raise ValueError(
                        "Failed to download CIF from any known mirrors:\n  "
                        + "\n  ".join(errors)
                    )
            cls._cache["structure"] = data
        return deepcopy(data)

    @classmethod
    def cleanup(cls):
        """Clear the cached data."""
        cls._cache.clear()


def plot_tutorial_example_figure(fname, max_width="100%", call=".disp()"):
    """Plot an example figure/video in the tutorial notebooks.

    ``call`` is the method named in the note shown when the figure is not available,
    e.g. ``".fit_panel()"``.
    """
    tutorial_dir = os.path.join(
        Path(__file__).resolve().parent.parent.parent.parent, "tutorials", "figs"
    )
    fig_path = os.path.join(tutorial_dir, fname)
    if not os.path.exists(fig_path):
        analysis_warning(
            f"See <code>{fname}</code> in <code>tutorials/figs/</code> in the <a href='https://github.com/phrgab/peaks'>peaks repo</a>. "
            "This cell only plots the figure inline during the docs build. "
            f"To run this interactively, call <code>{call}</code> on the loaded data.",
            title="Tutorial figure not shown inline",
            warn_type="info",
        )
        return

    style = f"max-width:{max_width}; height:auto"

    if Path(fname).suffix.lower() == ".mp4":
        return Video(
            fig_path,
            embed=True,
            html_attributes=f'controls muted playsinline style="{style}"',
        )

    mime, _ = mimetypes.guess_type(fig_path)
    with open(fig_path, "rb") as f:
        encoded = b64encode(f.read()).decode("ascii")
    return HTML(f'<img src="data:{mime};base64,{encoded}" style="{style}" />')
