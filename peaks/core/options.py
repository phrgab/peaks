"""Classes to store peaks options."""

from peaks.core.utils.misc import format_colored_dict


class FileIOOptions:
    """Class used to set default options for file loading user-defined file paths, file extensions, and location.

    This class allows setting file paths, extensions, and location through its properties. Multiple paths and extensions
    can be provided as lists. The reset methods are used to reset specific options.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Define file paths
        pks.opts.FileIO.path = ['sample1/i05-1-12', 'sample2/i05-1-12']

        # Define file extensions
        pks.opts.FileIO.ext = ['nxs', 'zip']

        # Define location
        pks.opts.FileIO.loc = 'Diamond I05-nano'

        # Show file options
        pks.opts.FileIO

        # Reset all FileIO optsions
        pks.opts.FileIO.reset()

        # Reset all options
        pks.opts.reset()
    """

    def __init__(self):
        self._path = None
        self._ext = None
        self._loc = None
        self._lazy_size = 1000000000  # Default lazy load size

    @property
    def path(self):
        """Return the file path(s)."""
        return self._path

    @path.setter
    def path(self, value):
        if value is None:
            self._path = None
        elif isinstance(value, str) or (
            isinstance(value, list) and all(isinstance(p, str) for p in value)
        ):
            self._path = value
        else:
            raise TypeError(
                "Path must be a string or a list of strings pointing to desired file paths."
            )

    @path.deleter
    def path(self):
        self._path = None

    @property
    def ext(self):
        """Return the file extension(s)."""
        return self._ext

    @ext.setter
    def ext(self, value):
        if value is None:
            self._ext = None
        elif isinstance(value, str) or (
            isinstance(value, list) and all(isinstance(e, str) for e in value)
        ):
            self._ext = value
        else:
            raise TypeError(
                "Extension must be a string or a list of strings pointing to desired file extensions."
            )

    @ext.deleter
    def ext(self):
        self._ext = None

    @property
    def loc(self):
        """Return the location where the data were collected."""
        return self._loc

    @loc.setter
    def loc(self, value):
        if value is None:
            self._loc = None
        elif isinstance(value, str):
            from peaks.core.fileIO.loc_registry import LOC_REGISTRY

            if value in LOC_REGISTRY:
                self._loc = value
            else:
                raise ValueError(
                    f"Location '{value}' is not in the list of available locations: {set(LOC_REGISTRY.keys())}"
                )
        else:
            raise TypeError(
                f"Location must be a string specifying an available file loader from {set(LOC_REGISTRY.keys())}."
            )

    @loc.deleter
    def loc(self):
        self._loc = None

    @property
    def lazy_size(self):
        """Return the lazy loading file size threshold (in bytes)."""
        return self._lazy_size

    @lazy_size.setter
    def lazy_size(self, value):
        if isinstance(value, int):
            self._lazy_size = value
        else:
            raise TypeError(
                "Lazy size must be an integer representing the file size (in bytes) for lazy loading."
            )

    @lazy_size.deleter
    def lazy_size(self):
        self._lazy_size = 1000000000  # Reset to default

    def reset(self):
        """Reset the file path, extension, location, and lazy size."""
        self._path = None
        self._ext = None
        self._loc = None
        self._lazy_size = 1000000000

    def __repr__(self):
        """Return a string representation of the current file variables."""
        return format_colored_dict(self.dict())

    def set(self, **kwargs):
        """Set the file path, extension, location, and lazy size.

        Parameters
        ----------
        kwargs : dict
            A dictionary of keyword arguments to set the file path, extension, location, and lazy size.
        """
        if "path" in kwargs:
            self.path = kwargs.pop("path")
        if "ext" in kwargs:
            self.ext = kwargs.pop("ext")
        if "loc" in kwargs:
            self.loc = kwargs.pop("loc")
        if "lazy_size" in kwargs:
            self.lazy_size = kwargs.pop("lazy_size")

        if kwargs:
            raise ValueError(
                f"Invalid keyword argument(s): {set(kwargs.keys())}. "
                f"Expected options from {set(self.dict().keys())}"
            )

    def dict(self):
        """Return a dictionary representation of the current file variables."""
        raw_dict = vars(self)
        return {k.lstrip("_"): raw_dict[k] for k in raw_dict}


_DEFAULT_MAX_VIEWERS = 1
_DEFAULT_BACKEND = "qt"
_BACKENDS = ("qt", "notebook")


class GuiOptions:
    """Options controlling interactive display panel GUIs.

    This class allows setting the maximum number of display panels or other GUIs
    that may be open simultaneously. Setting ``max_viewers`` to ``None`` disables
    the limit. The limit is shared by native Qt windows and live inline notebook
    viewers; when it is reached, the oldest live inline viewer is suspended to make
    room. Native windows are never closed automatically.

    ``backend`` selects where new viewers are shown: ``"qt"`` (default) opens a
    native pop-out window, ``"notebook"`` embeds the viewer in the notebook output
    (JupyterLab or marimo; requires the ``notebook`` extra). The reset method
    restores the default display options.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Set the maximum number of simultaneously open display panels
        pks.opts.gui.max_viewers = 5

        # Disable the display panel limit
        pks.opts.gui.max_viewers = None

        # Show viewers inline in a JupyterLab or marimo notebook
        pks.opts.gui.backend = "notebook"

        # Show display options
        pks.opts.gui

        # Reset all Gui options
        pks.opts.gui.reset()

        # Reset all options
        pks.opts.reset()
    """

    def __init__(self):
        self._max_viewers = _DEFAULT_MAX_VIEWERS
        self._backend = _DEFAULT_BACKEND

    @property
    def max_viewers(self):
        """Return the maximum number of simultaneously open display panels."""
        return self._max_viewers

    @max_viewers.setter
    def max_viewers(self, value):
        if value is None:
            self._max_viewers = None
        elif isinstance(value, bool):
            raise TypeError("Maximum viewers must be a positive integer or None.")
        elif isinstance(value, int):
            if value < 1:
                raise ValueError("Maximum viewers must be greater than or equal to 1.")
            self._max_viewers = value
        else:
            raise TypeError("Maximum viewers must be a positive integer or None.")

    @max_viewers.deleter
    def max_viewers(self):
        self._max_viewers = _DEFAULT_MAX_VIEWERS

    @property
    def backend(self):
        """Return the backend used for new viewers: ``"qt"`` or ``"notebook"``."""
        return self._backend

    @backend.setter
    def backend(self, value):
        if value not in _BACKENDS:
            raise ValueError(f"GUI backend must be one of {_BACKENDS}, not {value!r}.")
        self._backend = value

    @backend.deleter
    def backend(self):
        self._backend = _DEFAULT_BACKEND

    def reset(self):
        """Reset display options to their defaults."""
        self._max_viewers = _DEFAULT_MAX_VIEWERS
        self._backend = _DEFAULT_BACKEND

    def __repr__(self):
        """Return a string representation of the display options."""
        return format_colored_dict(self.dict())

    def set(self, **kwargs):
        """Set display options."""
        if "max_viewers" in kwargs:
            self.max_viewers = kwargs.pop("max_viewers")
        if "backend" in kwargs:
            self.backend = kwargs.pop("backend")

        if kwargs:
            raise ValueError(
                f"Invalid keyword argument(s): {set(kwargs.keys())}. "
                f"Expected options from {set(self.dict().keys())}"
            )

    def dict(self):
        """Return a dictionary representation of the display options."""
        raw_dict = vars(self)
        return {k.lstrip("_"): raw_dict[k] for k in raw_dict}


_SYM_POINT_STYLE_PARTS = ("marker", "line", "text")


class BzOptions:
    """Options for Brillouin-zone plotting.

    ``sym_points`` sets your default style for
    :func:`peaks.bz.plotting.mark_sym_points`, as a dictionary with any of the keys
    ``"marker"`` (points on a map), ``"line"`` (lines on a dispersion) and ``"text"``
    (labels), each a dictionary of matplotlib keyword arguments. They update the
    built-in style, and a ``style`` passed to ``mark_sym_points`` updates them.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Red markers and larger labels for this session
        pks.opts.bz.sym_points = {"marker": {"color": "r"}, "text": {"fontsize": 12}}

        # Show and reset the options
        pks.opts.bz
        pks.opts.bz.reset()
    """

    def __init__(self):
        self._sym_points = None

    @property
    def sym_points(self):
        """Return the default style of mark_sym_points (None: the built-in style)."""
        return self._sym_points

    @sym_points.setter
    def sym_points(self, value):
        if value is not None:
            if not isinstance(value, dict) or not set(value) <= set(
                _SYM_POINT_STYLE_PARTS
            ):
                raise ValueError(
                    f"sym_points must be None or a dict with keys from "
                    f"{_SYM_POINT_STYLE_PARTS}, each a dict of matplotlib arguments."
                )
            if not all(isinstance(v, dict) for v in value.values()):
                raise ValueError("Each part of sym_points must be a dict.")
            value = {k: dict(v) for k, v in value.items()}
        self._sym_points = value

    @sym_points.deleter
    def sym_points(self):
        self._sym_points = None

    def reset(self):
        """Reset Brillouin-zone options to their defaults."""
        self._sym_points = None

    def __repr__(self):
        """Return a string representation of the Brillouin-zone options."""
        return format_colored_dict(self.dict())

    def set(self, **kwargs):
        """Set Brillouin-zone options."""
        if "sym_points" in kwargs:
            self.sym_points = kwargs.pop("sym_points")
        if kwargs:
            raise ValueError(
                f"Invalid keyword argument(s): {set(kwargs.keys())}. "
                f"Expected options from {set(self.dict().keys())}"
            )

    def dict(self):
        """Return a dictionary representation of the Brillouin-zone options."""
        return {"sym_points": self._sym_points}


class DataOptions:
    """Options for how peaks hands out data.

    ``read_only`` (default False) turns on strict read-only mode. Loaded data, the results of peaks tools
    (called as methods, ``da.norm()``, or as functions), and both sides of any data a tool shares are then
    read-only, so no data can change because another object was edited in place. Edit a ``.copy()``.
    See :doc:`/explanations/data_sharing`.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        pks.opts.data.read_only = True
    """

    def __init__(self):
        self._read_only = False

    @property
    def read_only(self):
        """Return True if strict read-only mode is on."""
        return self._read_only

    @read_only.setter
    def read_only(self, value):
        if not isinstance(value, bool):
            raise TypeError("read_only must be True or False.")
        self._read_only = value

    def reset(self):
        """Reset the data options to their defaults."""
        self._read_only = False

    def __repr__(self):
        """Return a string representation of the data options."""
        return format_colored_dict(self.dict())

    def set(self, **kwargs):
        """Set data options."""
        if "read_only" in kwargs:
            self.read_only = kwargs.pop("read_only")
        if kwargs:
            raise ValueError(
                f"Invalid keyword argument(s): {set(kwargs.keys())}. "
                f"Expected options from {set(self.dict().keys())}"
            )

    def dict(self):
        """Return a dictionary representation of the data options."""
        return {"read_only": self._read_only}


class Options:
    """
    Singleton class to hold all fixed option groups, such as FileIO.

    This class provides a centralized way to manage various options used in the `peaks` package.
    It provides methods to reset, display, and access these options, and can be used with a context manager.

    Attributes
    ----------
    FileIO : FileIOOptions
        An instance of the FileIOOptions class to manage file input/output settings.

    gui : GuiOptions
        Options controlling interactive display panels.

    bz : BzOptions
        Options for Brillouin-zone plotting.

    data : DataOptions
        Options for how data are handed out (strict read-only mode).

    Methods
    -------
    reset()
        Reset all option groups to their default values.

    Examples
    --------
    Example usage is as follows::

        import peaks as pks

        # Set some FileIO options
        pks.opts.FileIO.path = ['sample1/i05-1-12', 'sample2/i05-1-12']  # Default paths
        pks.opts.FileIO.ext = ['nxs', 'zip']  # Default extensions
        pks.opts.FileIO.loc = 'Diamond_I05_nano-ARPES'  # loc to use
        pks.opts.FileIO.lazy_size = 500000000  # Set lazy size to 500 Mb

        # Allow a fixed number of display panels to be open simultaneously
        pks.opts.gui.max_viewers = 3

        # Disable the display-panel limit
        pks.opts.gui.max_viewers = None

        # Reset display options
        pks.opts.gui.reset()  # Disables multiple panels by defualt


        # Display all the current options
        pks.opts

        # Clear the location
        del pks.opts.FileIO.loc

        # Reset all options
        pks.opts.reset()

    Can also be used as a context manager to temporarily set options::

            import peaks as pks

            with pks.opts as opts:
                opts.FileIO.path = 'sads'
                opts.FileIO.loc = None
                opts.FileIO.ext = ['nxs', 'zip']
                opts.FileIO.lazy_size = 500000000

                opts.gui.max_viewers = 3

                # Display all the current options
                print(pks.opts)

            # Options are reset to their original state
            pks.opts
    """

    _instance = None
    _old_opts = None

    def __new__(cls):
        """Return the singleton ``Options`` instance, creating it on first call."""
        if cls._instance is None:
            cls._instance = super(Options, cls).__new__(cls)
            cls._instance.FileIO = FileIOOptions()  # Initialize FileIO options
            cls._instance.gui = GuiOptions()  # Initialize GUI options
            cls._instance.bz = BzOptions()  # Initialize Brillouin-zone options
            cls._instance.data = DataOptions()  # Initialize data options
        return cls._instance

    def reset(self):
        """Reset all option groups."""
        self.FileIO.reset()
        self.gui.reset()
        self.bz.reset()
        self.data.reset()

    def dict(self):
        """Return a dictionary representation of the current options."""
        return {k: v.dict() for k, v in vars(self).items() if not k.startswith("_")}

    def __enter__(self):
        """Enter the context manager, storing the current state."""
        self._old_opts = {
            name: option_group.dict().copy()
            for name, option_group in vars(self).items()
            if not name.startswith("_")
        }
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Exit the context manager, restoring the previous state."""
        if self._old_opts is not None:
            for name, values in self._old_opts.items():
                getattr(self, name).set(**values)

        self._old_opts = None

    def __repr__(self):
        return format_colored_dict(self.dict())


# Create the global `opts` instance
opts = Options()
