"""Helper functions and xarray accessors for providing the user interface to metadata."""

import copy
import pprint

import numpy as np
import pint
import pint_xarray
import xarray as xr
from pydantic import BaseModel

from peaks.core.fileIO.base_data_classes.base_data_class import BaseDataLoader
from peaks.core.metadata.base_metadata_models import _replace_model
from peaks.core.utils.datatree_utils import _map_over_dt_containing_single_das
from peaks.core.utils.misc import shared_copy

ureg = pint_xarray.unit_registry

# Paul Tol's muted colour scheme; good for black/dark backgrounds
# https://sronpersonalpages.nl/~pault/
# Used in GUI
DARK_BG_PALETTE = [
    "#DDCC77",  # sand
    "#88CCEE",  # cyan
    "#CC6677",  # rose
    "#44AA99",  # teal
]

# Custom colour scheme. Optimised for white/light backgrounds
# but still legible on dark backgrounds
# Used in notebooks
LIGHT_BG_PALETTE = [
    "#BB5500",  # orange
    "#005AB5",  # blue
    "#D41159",  # magenta
    "#008577",  # green
]


def display_metadata(da_or_model, palette=None, mode="HTML"):
    """Render metadata as a colour-coded nested structure.

    Parameters
    ----------
    da_or_model : xarray.DataArray or pydantic.BaseModel or dict
        The object whose metadata is to be displayed.
    palette : list of str, optional
        Hex colour codes to cycle through, one per nesting level.
        Default to :data:`LIGHT_BG_PALETTE`.
    mode : {"HTML", "ANSI"}, optional
        Output format. ``"HTML"`` for notebooks/docs; ``"ANSI"`` for terminal output.
        Defaults to ``"HTML"``.

    Returns
    -------
    str
        The formatted metadata.
    """

    if palette is None:
        palette = LIGHT_BG_PALETTE

    # Recursive function to display dictionary with cycling colours for each indent level
    def display_coloured_dict_html(d, indent_level=0, col_cycle=0):
        indent = "&nbsp;" * 4 * indent_level
        current_colour = palette[col_cycle % len(palette)]  # Cycle through colors
        lines = []
        for key, value in d.items():
            if isinstance(value, dict):  # Nested dictionary (recursive case)
                lines.append(
                    f"{indent}<span style='color:{current_colour}'>{key}:</span>"
                )
                lines.extend(
                    display_coloured_dict_html(value, indent_level + 1, col_cycle + 1)
                )
            else:  # Base case (simple value)
                lines.append(
                    f"{indent}<span style='color:{current_colour}'>{key}:</span> {value}"
                )
        return lines

    def _hex_to_rgb(hex_col):
        hex_col = hex_col.lstrip("#")
        return tuple(int(hex_col[i : i + 2], 16) for i in (0, 2, 4))

    ansi_colours = [f"\x1b[38;2;{r};{g};{b}m" for (r, g, b) in map(_hex_to_rgb, palette)]
    RESET = "\x1b[0m"

    def display_coloured_dict_ansi(d, indent_level=0, col_cycle=0):
        indent = "    " * indent_level
        current_colour = ansi_colours[
            col_cycle % len(ansi_colours)
        ]  # Cycle through colors
        lines = []
        for key, value in d.items():
            if isinstance(value, dict):  # Nested dictionary (recursive case)
                lines.append(f"{indent}{current_colour}{key}{RESET}:")
                lines.extend(
                    display_coloured_dict_ansi(value, indent_level + 1, col_cycle + 1)
                )
            else:  # Base case (simple value)
                lines.append(f"{indent}{current_colour}{key}{RESET}: {value}")
        return lines

    # Display the model with colored keys
    try:
        metadata = {
            key.lstrip("_"): value.model_dump()
            for key, value in da_or_model.attrs.items()
            if key.startswith("_") and key not in ["_analysis_history"]
        }
    except AttributeError:
        metadata = (
            da_or_model if isinstance(da_or_model, dict) else da_or_model.model_dump()
        )
    if mode.upper() == "ANSI":
        return "\n".join(display_coloured_dict_ansi(metadata))
    elif mode.upper() == "HTML":
        return "<br>".join(display_coloured_dict_html(metadata))
    else:
        raise ValueError("mode must be 'HTML' or 'ANSI'.")


def compare_metadata(da_or_model1, da_or_model2):
    """Compare metadata between two DataArrays (or Pydantic metadata models)."""

    def get_metadata(da_or_model):
        try:
            metadata = {
                key.lstrip("_"): value.model_dump()
                for key, value in da_or_model.attrs.items()
                if key.startswith("_") and key not in ["_analysis_history"]
            }
        except AttributeError:
            metadata = da_or_model.model_dump()
        return metadata

    metadata1 = get_metadata(da_or_model1)
    metadata2 = get_metadata(da_or_model2)

    # Helper function to unwrap 'value' keys in dictionaries
    def unwrap_value(val):
        while isinstance(val, dict) and "value" in val and len(val) == 1:
            val = val["value"]
        return val

    # Helper function to compare values considering their types
    def values_equal(val1, val2):
        val1 = unwrap_value(val1)
        val2 = unwrap_value(val2)
        # Handle NoneType
        if val1 is None and val2 is None:
            return True
        if val1 is None or val2 is None:
            return False

        # Handle Pint quantities
        if isinstance(val1, pint.Quantity) and isinstance(val2, pint.Quantity):
            try:
                # Compare magnitudes after converting to common units
                return np.array_equal(
                    val1.to_base_units().magnitude,
                    val2.to_base_units().magnitude,
                )
            except pint.DimensionalityError:
                return False

        # Handle NumPy arrays
        if isinstance(val1, np.ndarray) and isinstance(val2, np.ndarray):
            return np.array_equal(val1, val2)

        # Handle lists or tuples
        if isinstance(val1, (list, tuple)) and isinstance(val2, (list, tuple)):
            if len(val1) != len(val2):
                return False
            return all(values_equal(v1, v2) for v1, v2 in zip(val1, val2, strict=True))

        # Handle dictionaries
        if isinstance(val1, dict) and isinstance(val2, dict):
            return compare_dicts(val1, val2) == {}

        # Default comparison
        return val1 == val2

    # Recursive function to compare two dictionaries
    def compare_dicts(d1, d2):
        differences = {}
        keys = set(d1.keys()).union(d2.keys())
        for key in keys:
            in_d1 = key in d1
            in_d2 = key in d2
            if in_d1 and in_d2:
                val1 = unwrap_value(d1[key])
                val2 = unwrap_value(d2[key])
                if isinstance(val1, dict) and isinstance(val2, dict):
                    sub_diff = compare_dicts(val1, val2)
                    if sub_diff:  # Only include if there is a difference
                        differences[key] = sub_diff
                else:
                    if not values_equal(val1, val2):
                        differences[key] = {"value1": val1, "value2": val2}
            elif in_d1:
                differences[key] = {"value1": d1[key], "value2": None}
            else:
                differences[key] = {"value1": None, "value2": d2[key]}
        return differences

    return compare_dicts(metadata1, metadata2)


@xr.register_dataset_accessor("metadata")
@xr.register_dataarray_accessor("metadata")
class Metadata:
    """Accessor for metadata on xarray DataArrays."""

    def __init__(self, xarray_obj):
        self._obj = xarray_obj

    def __repr__(self):
        return display_metadata(self._obj, palette=DARK_BG_PALETTE, mode="ANSI")

    def _repr_html_(self):
        return display_metadata(self._obj)

    def __getattr__(self, name):
        # Return a MetadataItem for the attribute
        if f"_{name}" in self._obj.attrs:
            return MetadataItem(self._obj.attrs[f"_{name}"], path=name, obj=self._obj)
        elif name == "history":  # Add a shortcut to the history attribute
            return self._obj.history
        else:
            raise AttributeError(f"'Metadata' object has no attribute '{name}'")

    def __dir__(self):
        # Include dynamic attributes in the list of available attributes
        return super().__dir__() + list(self.keys()) + ["history"]

    def keys(self):
        """Return the names of the metadata attributes.

        These are the leading-underscore-prefixed entries in ``self._obj.attrs``
        with the prefix stripped; ``_analysis_history`` is excluded.
        """
        return {
            k.lstrip("_"): v
            for k, v in self._obj.attrs.items()
            if k.startswith("_") and k != "_analysis_history"
        }.keys()

    # -------------- Special set methods --------------
    def set_normal_emission(self, norm_values=None, **kwargs):
        """Set the normal emission angles of the scan in place.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign_normal_emission` instead.
        """
        self._set_normal_emission(norm_values, **kwargs)

    def _set_normal_emission(self, norm_values=None, **kwargs):
        """Set the normal emission angles in place (internal; see :meth:`assign_normal_emission`)."""
        # Get loc and loader class
        loc = self._obj.metadata.scan.loc
        loader = BaseDataLoader.get_loader(loc)

        if not hasattr(loader, "_parse_manipulator_references"):
            raise NotImplementedError(
                "The loader for this data does not support setting normal emission angles."
            )

        # Get and apply the new reference data to the current dataarray
        normal_emission = self.get_normal_emission_from_values(norm_values, **kwargs)
        normal_emission_dict = {
            k: {"reference_value": v} for k, v in normal_emission.items()
        }  # For passing to the metadata set methods

        self._obj.metadata.manipulator._update(normal_emission_dict)

    def get_normal_emission_from_values(self, norm_values=None, **kwargs):
        """Get the normal emission angles for the scan corresponding to a dictionary of key: value pairs to
        specify the required angles.

        Parameters
        ----------
        norm_values : dict
            A dictionary of the normal emission angles to set.

        **kwargs :
            Additional keyword arguments. Alternative way to pass the normal emission angles to set.
            Takes precedence over values supplied in `norm_values`.

        Returns
        -------
        dict
            The manipulator reference values corresponding to the given normal emission angles.

        See Also
        --------
        assign_normal_emission : Return a copy of the data with the normal emission angles applied.
        """
        # Update the normal emission angles with any additional kwargs
        norm_values = {**(norm_values or {}), **kwargs}

        # Get relevant loader class
        loc = self._obj.metadata.scan.loc
        loader = BaseDataLoader.get_loader(loc)
        if not hasattr(loader, "_parse_manipulator_references"):
            raise NotImplementedError(
                "The loader for this data does not support setting normal emission angles."
            )

        # If a pint Quantity is passed in tuple format, convert it
        for key, value in norm_values.items():
            if isinstance(value, str):
                norm_values[key] = ureg.Quantity(value)

        # Get the normal emission angles
        normal_emission = loader._parse_manipulator_references(self._obj, norm_values)

        return normal_emission

    def _assign(self, setter, *args, **kwargs):
        """Return a copy of the data (sharing the data array) with the ``setter`` method applied to it."""
        new = shared_copy(self._obj)
        getattr(new.metadata, setter)(*args, **kwargs)
        return new

    def assign_normal_emission(self, norm_values=None, **kwargs):
        """Return a copy of the data with the normal emission angles applied.

        The returned :class:`xarray.DataArray` shares the data with the original, which is left unchanged.

        Parameters
        ----------
        norm_values : dict, optional
            A dictionary of the normal emission angles to set, e.g. ``{"theta_par": 12, "polar": 5}``.
        **kwargs :
            Alternative way to pass the normal emission angles. Takes precedence over values in `norm_values`.

        Returns
        -------
        xarray.DataArray
            The data with the updated normal emission angles.

        See Also
        --------
        get_normal_emission_from_values : The manipulator reference values for given normal emission angles.
        assign_normal_emission_like : Set the normal emission to match another scan.

        Examples
        --------
        Example usage is as follows::

            import peaks as pks

            FS = pks.load("path/to/data")
            FS = FS.metadata.assign_normal_emission(theta_par=12, polar=5)
        """
        return self._assign("_set_normal_emission", norm_values, **kwargs)

    def set_normal_emission_like(self, da):
        """Set the normal emission angles of the scan in place to match another scan.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign_normal_emission_like` instead.
        """
        self._set_normal_emission_like(da)

    def _set_normal_emission_like(self, da):
        """Set the normal emission like another scan, in place (internal)."""
        # Get any set reference data in da
        current_reference_data = self._get_normal_emission_dict(da)
        # Apply the new reference data to the current dataarray
        self._apply_normal_emission(self._obj, current_reference_data)

    def assign_normal_emission_like(self, da):
        """Return a copy of the data with the normal emission angles set to match another scan.

        The returned :class:`xarray.DataArray` shares the data with the original, which is left unchanged.

        Parameters
        ----------
        da : xarray.DataArray
            The data array to match the normal emission angles to.

        Returns
        -------
        xarray.DataArray
            The data with the updated normal emission angles.
        """
        return self._assign("_set_normal_emission_like", da)

    @staticmethod
    def _apply_normal_emission(da, normal_emission_dict):
        """Apply the normal emission angles to the scan in place. Used by :meth:`assign_normal_emission_like`.

        Parameters
        ----------
        da : xarray.DataArray
            The data array to apply the normal emission angles to.

        normal_emission_dict : dict
            A dictionary of the normal emission angles to apply.
        """
        scan_name = normal_emission_dict["scan_name"]
        normal_emission_data = {
            k: v for k, v in normal_emission_dict.items() if k != "scan_name"
        }
        if normal_emission_dict:
            # Apply the new reference data to the current dataarray
            da.metadata.manipulator._update(normal_emission_data)
            # Patch the analysis history
            new_history = da._analysis_history.records[-1].record.replace(
                "were manually updated from a dictionary",
                f"were set to match the reference values from scan {scan_name}",
            )
            _replace_model(
                da,
                "_analysis_history",
                lambda h: setattr(h.records[-1], "record", new_history),
            )

    @staticmethod
    def _get_normal_emission_dict(da):
        """Get the normal emission angles for the scan.

        Parameters
        ----------
        da : xarray.DataArray
            The data array to get the normal emission angles of.

        Returns
        -------
        dict
            A dictionary of the normal emission angles and also scan name.
        """
        # Get the axis names in da
        axes = list(da._manipulator.model_dump().keys())
        # Get any set reference data in da
        current_reference_data = {
            axis: {
                "reference_value": getattr(da.metadata.manipulator, axis).reference_value
            }
            for axis in axes
            if getattr(da.metadata.manipulator, axis).reference_value is not None
        }
        current_reference_data["scan_name"] = da.name
        return current_reference_data

    def set_EF_correction(self, EF_correction):
        """Set the Fermi level correction in place.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign_EF_correction` instead.
        """
        self._set_EF_correction(EF_correction)

    def _set_EF_correction(self, EF_correction):
        """Set the Fermi level correction in place (internal; see :meth:`assign_EF_correction`)."""
        # Do some checks on the EF_correction format
        if isinstance(EF_correction, xr.Dataset):
            EF_correction = copy.deepcopy(EF_correction.attrs.get("EF_correction"))
            correction_type = "gold fit result"
        else:
            correction_type = type(EF_correction)
        if not isinstance(EF_correction, (float, int, dict)):
            raise ValueError(
                "EF_correction must be a float, int, dict of fit coefficients or xarray.Dataset containing the fit_result "
                "of the `.fit_gold` function."
            )
        if isinstance(EF_correction, dict):
            expected_keys = [f"c{i}" for i in range(len(EF_correction))]
            if not all(key in EF_correction for key in expected_keys):
                raise ValueError(
                    f"EF_correction dictionary must contain keys {expected_keys} for the polynomial fit."
                )
            for value in EF_correction.values():
                if not isinstance(value, (float, int)):
                    raise ValueError(
                        "EF_correction dictionary must contain only floats or ints as values in the form "
                        "{'c0': 16.82, 'c1': -0.001, ...} specifying the coefficients of a polynomial fit to the Fermi edge."
                    )

        self._obj.metadata.calibration._set(
            "EF_correction", copy.deepcopy(EF_correction), add_history=False
        )
        # The public name, as before the in-place and copy-returning forms shared this method
        self._obj.history._add(
            f"EF_correction set to {EF_correction} from a passed {correction_type}.",
            "set_EF_correction",
        )

    def set_EF_correction_like(self, da_to_set_like):
        """Set the Fermi level correction in place to match another DataArray.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign_EF_correction_like` instead.
        """
        self._set_EF_correction_like(da_to_set_like)

    def _set_EF_correction_like(self, da_to_set_like):
        """Set the Fermi level correction like another DataArray, in place (internal)."""
        EF_correction = copy.deepcopy(da_to_set_like.metadata.get_EF_correction())
        self._obj.metadata.calibration._set(
            "EF_correction",
            EF_correction,
            add_history=False,
        )
        self._obj.history._add(
            f"EF_correction set to {EF_correction} to match scan `{da_to_set_like.name}`.",
            "set_EF_correction_like",
        )

    def assign_EF_correction(self, EF_correction):
        """Return a copy of the data with the Fermi level correction set.

        The returned :class:`xarray.DataArray` shares the data with the original, which is left unchanged.

        Parameters
        ----------
        EF_correction : float, int, dict or xarray.Dataset
            Fermi level correction to apply:

            - a dictionary of the form ``{'c0': 16.82, 'c1': -0.001, ...}``, the coefficients of a polynomial fit
              to the Fermi edge;
            - a float or int, taken as a constant shift in energy;
            - an :class:`xarray.Dataset` holding the fit result returned by
              :func:`~peaks.core.fitting.fit.fit_gold`.

        Returns
        -------
        xarray.DataArray
            The data with the Fermi level correction set.

        Examples
        --------
        Example usage is as follows::

            gold_fit = gold.fit_gold()
            disp = disp.metadata.assign_EF_correction(gold_fit)
        """
        return self._assign("_set_EF_correction", EF_correction)

    def assign_EF_correction_like(self, da_to_set_like):
        """Return a copy of the data with the Fermi level correction set to match another DataArray.

        The returned :class:`xarray.DataArray` shares the data with the original, which is left unchanged.

        Parameters
        ----------
        da_to_set_like : xarray.DataArray
            DataArray to copy the Fermi level correction from.

        Returns
        -------
        xarray.DataArray
            The data with the Fermi level correction set.
        """
        return self._assign("_set_EF_correction_like", da_to_set_like)

    def assign(self, metadata_dict=None, **groups):
        """Return a copy of the data with metadata in one or more groups updated.

        The copy-returning alternative to assigning metadata values (e.g. ``da.metadata.photon.hv = 21.2``),
        which changes the data in place. The returned object shares the data with the original, which is left
        unchanged.

        Parameters
        ----------
        metadata_dict : dict, optional
            Mapping of metadata group names to dictionaries of updates.
        **groups : dict
            Alternative way to pass the updates, e.g. ``photon={"hv": 21.2}``. Nested dictionaries update
            nested entries. Plain numbers take the units of the current value.

        Returns
        -------
        xarray.DataArray or xarray.Dataset
            The data with the updated metadata.

        Examples
        --------
        Example usage is as follows::

            disp2 = disp.metadata.assign(photon={"hv": 21.2}, temperature={"sample": 15})

        See Also
        --------
        MetadataItem.assign : Update a single group, e.g. ``disp.metadata.photon.assign(hv=21.2)``.
        """
        groups = {**(metadata_dict or {}), **groups}
        new = shared_copy(self._obj)
        for group, updates in groups.items():
            if not isinstance(updates, dict):
                raise TypeError(
                    f"The updates for metadata group '{group}' must be a dict, e.g. {group}={{...}}; got {type(updates).__name__}."
                )
            getattr(new.metadata, group)._update(updates)
        return new

    def get_EF_correction(self):
        """Get the Fermi level correction for a :class:`xarray.DataArray`.

        Returns
        -------
        dict or float or int
            Fermi level correction dictionary.
        """
        EF_correction = self._obj.metadata.calibration.EF_correction
        if isinstance(EF_correction, MetadataItem):
            return EF_correction._data
        return EF_correction


@xr.register_datatree_accessor("metadata")
class MetadataDT:
    """Accessor for metadata on xarray DataTrees."""

    def __init__(self, xarray_obj):
        self._obj = xarray_obj

    def __call__(self, metadata_dict=None, **kwargs):
        """Apply metadata updates to all scans in the DataTree, in place.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign` instead.
        """
        return self._update(metadata_dict, **kwargs)

    def _update(self, metadata_dict=None, **kwargs):
        """Apply metadata updates to all scans in the DataTree, in place (internal)."""
        if metadata_dict is None:
            metadata_dict = {}
        metadata_dict.update(kwargs)

        def apply_metadata_to_ds(ds):
            # Apply the metadata to the dataset if it exists at dataset level
            if len(ds.metadata.keys()) > 0:
                for key, value in metadata_dict.items():
                    getattr(ds.metadata, key)._update(value)
            else:
                # Otherwise map over all dataarrays in the dataset
                for key, value in metadata_dict.items():
                    ds.map(
                        lambda da, key=key, value=value: (
                            getattr(da.metadata, key)._update(value),
                            da,
                        )[1],
                        keep_attrs=False,
                    )

            return ds

        for _key, _value in metadata_dict.items():
            self._obj.map_over_datasets(apply_metadata_to_ds)

        return self

    def set_normal_emission(self):
        """Set the normal emission angles for each scan in the DataTree.

        .. note:: Not yet implemented; raises :class:`NotImplementedError`.
        """
        raise NotImplementedError("This method is not yet implemented.")

    def set_normal_emission_like(self, da):
        """Set the normal emission angles of each scan in the DataTree in place, to match another scan.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign_normal_emission_like` instead.
        """
        # Get any set reference data in da
        current_reference_data = Metadata._get_normal_emission_dict(da)

        def apply_normal_to_ds(ds):
            # Apply the metadata to the dataset if it exists at dataset level
            if len(ds.metadata.keys()) > 0:
                Metadata._apply_normal_emission(ds, current_reference_data)
            else:
                # Otherwise map over all dataarrays in the dataset
                ds.map(
                    lambda da: (
                        Metadata._apply_normal_emission(da, current_reference_data) or da
                    )
                )
            return ds

        self._obj.map_over_datasets(apply_normal_to_ds)

    def set_EF_correction(self, EF_correction):
        """Set the Fermi level correction of each scan in the DataTree in place.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign_EF_correction` instead.
        """
        _map_over_dt_containing_single_das(
            self._obj, lambda da: da.metadata._set_EF_correction(EF_correction)
        )

    def set_EF_correction_like(self, da_to_set_like):
        """Set the Fermi level correction of each scan in the DataTree in place, to match another DataArray.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign_EF_correction_like` instead.
        """
        _map_over_dt_containing_single_das(
            self._obj, lambda da: da.metadata._set_EF_correction_like(da_to_set_like)
        )

    def _assign(self, method, *args, **kwargs):
        """Return a new DataTree with ``Metadata.<method>`` (a non-mutating ``assign_*``) applied to every scan."""

        def apply(ds):
            if len(ds.metadata.keys()) > 0:  # Metadata held at Dataset level
                return getattr(ds.metadata, method)(*args, **kwargs)
            if list(ds.data_vars) == ["data"]:  # A single scan stored as `data`
                da = getattr(ds["data"].metadata, method)(*args, **kwargs)
                return da.to_dataset(name="data").assign_attrs(ds.attrs)
            return ds

        return self._obj.map_over_datasets(apply)

    def assign(self, metadata_dict=None, **groups):
        """Return a new DataTree with metadata updated in every scan.

        Arguments as for
        :meth:`Metadata.assign`, e.g. ``dt.metadata.assign(photon={"hv": 21.2})``. The original DataTree is left
        unchanged.

        Returns
        -------
        xarray.DataTree
            The DataTree with the updated metadata.
        """
        return self._assign("assign", metadata_dict, **groups)

    def assign_normal_emission_like(self, da):
        """Return a new DataTree with the normal emission angles of every scan set to match another scan.

        The original DataTree is left unchanged.

        Parameters
        ----------
        da : xarray.DataArray
            The data array to match the normal emission angles to.

        Returns
        -------
        xarray.DataTree
            The DataTree with the updated normal emission angles.
        """
        return self._assign("assign_normal_emission_like", da)

    def assign_EF_correction(self, EF_correction):
        """Return a new DataTree with the Fermi level correction set for every scan.

        Arguments as for :meth:`Metadata.assign_EF_correction`; the original DataTree is left unchanged.

        Returns
        -------
        xarray.DataTree
            The DataTree with the Fermi level correction set.
        """
        return self._assign("assign_EF_correction", EF_correction)

    def assign_EF_correction_like(self, da_to_set_like):
        """Return a new DataTree with the Fermi level correction of every scan set to match another DataArray.

        The original DataTree is left unchanged.

        Parameters
        ----------
        da_to_set_like : xarray.DataArray
            DataArray to copy the Fermi level correction from.

        Returns
        -------
        xarray.DataTree
            The DataTree with the Fermi level correction set.
        """
        return self._assign("assign_EF_correction_like", da_to_set_like)


class MetadataItem:
    """Class to handle metadata items."""

    def __init__(self, data, path="", obj=None):
        self._data = data
        self._path = path  # Path to the current attribute
        self._obj = obj  # Reference to the parent object

    @property
    def _data(self):
        # Edits replace the models (copy-on-write), so read the current one from the array
        cached = self.__dict__["_cached"]
        obj, path = self.__dict__.get("_obj"), self.__dict__.get("_path")
        if obj is None or not path:
            return cached
        group, *rest = path.split(".")
        try:
            data = obj.attrs[f"_{group}"]
            for part in rest:
                data = data[part] if isinstance(data, dict) else getattr(data, part)
        except (KeyError, AttributeError):
            return cached
        return data

    @_data.setter
    def _data(self, value):
        self.__dict__["_cached"] = value

    def __repr__(self):
        return display_metadata(self._data, palette=DARK_BG_PALETTE, mode="ANSI")

    def _repr_html_(self):
        return display_metadata(self._data)

    def __getattr__(self, name):
        if name in (
            "_data",
            "_path",
            "_obj",
            "__class__",
            "__dict__",
            "__weakref__",
            "__module__",
        ):
            return object.__getattribute__(self, name)
        data = self._data
        new_path = f"{self._path}.{name}" if self._path else name
        if isinstance(data, BaseModel):
            if hasattr(data, name):
                attr = getattr(data, name)
                if isinstance(attr, (BaseModel, dict)):
                    return MetadataItem(
                        attr, path=new_path, obj=self._obj
                    )  # Pass self._obj
                else:
                    return attr  # Return the value directly
            else:
                raise AttributeError(
                    f"'{data.__class__.__name__}' object has no attribute '{name}'"
                )
        elif isinstance(data, dict):
            if name in data:
                attr = data[name]
                if isinstance(attr, (BaseModel, dict)):
                    return MetadataItem(
                        attr, path=new_path, obj=self._obj
                    )  # Pass self._obj
                else:
                    return attr  # Return the value directly
            else:
                raise AttributeError(f"Dict has no key '{name}'")
        else:
            raise AttributeError(
                f"Cannot access attribute '{name}' on type {type(data)}"
            )

    def __setattr__(self, name, value):
        if name in ("_data", "_path", "_obj"):
            object.__setattr__(self, name, value)
        else:
            self._set(name, value)

    def _edit(self, edit):
        """Apply ``edit`` to a copy of this item and rebind the copy on ``self._obj`` only (copy-on-write)."""
        group, *rest = self._path.split(".")

        def resolve(root):
            for part in rest:
                root = root[part] if isinstance(root, dict) else getattr(root, part)
            return root

        model = _replace_model(self._obj, f"_{group}", lambda m: edit(resolve(m)))
        self._data = resolve(model)

    def set(self, name, value, add_history=True):
        """Set the value of a metadata attribute in place.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign` instead, e.g.
            ``da = da.metadata.photon.assign(hv=21.2)``.
        """
        self._set(name, value, add_history)

    def _set(self, name, value, add_history=True):
        """Set the value of a metadata attribute in place, with optional history logging (internal).

        The metadata model is replaced by an updated copy on this array only, so arrays that share it (slices,
        results of operations, or the array this one was derived from) are not changed.

        Parameters
        ----------
        name : str
            Attribute name to set on the underlying metadata model or dict.
        value : Any
            New value. If the existing value is a ``pint.Quantity`` and ``value`` is not,
            the existing units are reapplied.
        add_history : bool, default True
            Whether to append an entry to the analysis history.
        """
        data = self._data
        full_path = f"{self._path}.{name}" if self._path else name
        if isinstance(data, BaseModel):
            if not hasattr(data, name):
                raise AttributeError(
                    f"'{data.__class__.__name__}' object has no attribute '{name}'"
                )
            current_value = getattr(data, name)
        elif isinstance(data, dict):
            current_value = data.get(name)
        else:
            raise AttributeError(f"Cannot set attribute '{name}' on type {type(data)}")
        if isinstance(current_value, pint.Quantity) and not isinstance(
            value, pint.Quantity
        ):
            new_value = value * current_value.units
        else:
            new_value = value
        if isinstance(data, BaseModel):
            self._edit(lambda d: setattr(d, name, new_value))
        else:
            self._edit(lambda d: d.__setitem__(name, new_value))
        if add_history:
            self._obj.history._add(
                f"Metadata attribute '{full_path}' was manually set to {new_value}",
                ".metadata",
            )

    def __call__(self, value=None):
        """Update the metadata from a dictionary, in place.

        .. note::
            Changes the data in place. To keep the original, or in marimo (which
            does not track changes made in place), use :meth:`assign` instead, e.g.
            ``da = da.metadata.photon.assign(**updates)``.
        """
        return self._update(value)

    def _update(self, value=None):
        """Update the metadata from a dictionary, in place (internal).

        The metadata model is replaced by an updated copy on this array only.

        Parameters
        ----------
        value : dict, optional
            Mapping of attribute names to new values. Nested mappings are applied
            recursively to nested models/dicts. If ``None``, no update is performed.

        Returns
        -------
        MetadataItem
            ``self``
        """
        if value is not None:
            data = self._data
            path = self._path
            if isinstance(data, BaseModel):
                if isinstance(value, dict):
                    self._edit(lambda d: self._update_model(d, value, path))
                else:
                    raise ValueError(
                        "Value must be a dictionary to update the pydantic model."
                    )
            elif isinstance(data, dict):
                if isinstance(value, dict):
                    self._edit(lambda d: self._update_dict(d, value, path))
                else:
                    raise ValueError("Value must be a dictionary to update the dict.")
            else:
                raise TypeError(
                    "Underlying data is neither a pydantic model nor a dict."
                )
            # After all updates, add a single history entry
            if self._obj is not None and hasattr(self._obj, "history"):
                # Format the passed dictionary for readability
                value_str = pprint.pformat(value)
                self._obj.history._add(
                    f"Metadata attributes for '{path}' were manually updated from a dictionary: {value_str}",
                    ".metadata",
                )
        else:
            print("No value provided to update the metadata.")
        return self

    def assign(self, **updates):
        """Return a copy of the data with entries of this metadata group updated.

        The returned object shares the data with the original, which is left unchanged.

        Parameters
        ----------
        **updates
            New values, e.g. ``hv=21.2``. Dictionaries update nested entries. Plain numbers take the units of
            the current value.

        Returns
        -------
        xarray.DataArray or xarray.Dataset
            The data with the updated metadata.

        Examples
        --------
        Example usage is as follows::

            disp2 = disp.metadata.photon.assign(hv=21.2)
        """
        if self._obj is None:
            raise TypeError("This metadata item is not attached to any data.")
        new = shared_copy(self._obj)
        MetadataItem(self._data, path=self._path, obj=new)._update(updates)
        return new

    def _update_model(self, model, updates, path):
        for key, value in updates.items():
            if hasattr(model, key):
                current_value = getattr(model, key)
                full_path = f"{path}.{key}" if path else key
                if isinstance(current_value, BaseModel):
                    if isinstance(value, dict):
                        self._update_model(current_value, value, full_path)
                    else:
                        raise ValueError(
                            f"Expected dict for updating '{key}', got {type(value)}"
                        )
                else:
                    if isinstance(current_value, pint.Quantity) and not isinstance(
                        value, pint.Quantity
                    ):
                        new_value = value * current_value.units
                    else:
                        new_value = value
                    setattr(model, key, new_value)
            else:
                raise AttributeError(
                    f"'{model.__class__.__name__}' object has no attribute '{key}'"
                )

    def _update_dict(self, data_dict, updates, path):
        for key, value in updates.items():
            current_value = data_dict.get(key)
            full_path = f"{path}.{key}" if path else key
            if isinstance(current_value, dict):
                if isinstance(value, dict):
                    self._update_dict(current_value, value, full_path)
                else:
                    raise ValueError(
                        f"Expected dict for updating '{key}', got {type(value)}"
                    )
            else:
                if isinstance(current_value, pint.Quantity) and not isinstance(
                    value, pint.Quantity
                ):
                    new_value = value * current_value.units
                else:
                    new_value = value
                data_dict[key] = new_value

    def __dir__(self):
        data = self._data
        if isinstance(data, BaseModel):
            return super().__dir__() + list(data.__fields__.keys())
        elif isinstance(data, dict):
            return super().__dir__() + list(data.keys())
        else:
            return super().__dir__()
