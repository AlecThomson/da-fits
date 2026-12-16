"""An xarray backend for FITS images, and a `.dafits.to_fits` accessor.

Open an image with `xr.open_dataset(path, engine="dafits")`, or
`open_dataarray`. Dimensions are named from the CTYPEs, axes with a linear
world coordinate get it as a coordinate, and the header is kept as a string
in the `fits_header` attribute. Pass `chunks={}` for dask chunks that read
each block in as few runs of bytes as possible.

Importing this module registers `DataArray.dafits.to_fits`, which writes an
array back with its header, updating CRVAL, CRPIX and CDELT from the
coordinates so a sliced array keeps a correct WCS.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable, Mapping

import numpy as np
from astropy.io import fits
from dask.delayed import Delayed
from numpy.typing import NDArray
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing

import xarray as xr
from dafits.chunks import _name_axes, choose_chunks
from dafits.core import DataLocation, Ext, locate, read_region
from dafits.mirror import open as open_fits
from dafits.mirror import writeto


class _FitsBackendArray(BackendArray):
    """An image's data on disk, read a region at a time as xarray indexes it."""

    def __init__(self, location: DataLocation) -> None:
        """Wrap a located image."""
        self.location = location
        self.shape = location.shape
        self.dtype = np.dtype(location.dtype)

    def __getitem__(self, key: indexing.ExplicitIndexer) -> NDArray[np.generic]:
        """Read the region a basic index selects."""
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._read
        )

    def _read(self, key: tuple[int | slice, ...]) -> NDArray[np.generic]:
        """Read a region given by ints and slices."""
        return read_region(self.location, key)


def _mixes_axes(header: fits.Header, axis: int, naxis: int) -> bool:
    """Whether a PC or CD term mixes a FITS axis with another."""
    return any(
        header.get(f"{prefix}{row}_{column}", 0)
        for prefix in ("PC", "CD")
        for other in range(1, naxis + 1)
        if other != axis
        for row, column in ((axis, other), (other, axis))
    )


def _find_linear_step(header: fits.Header, axis: int, naxis: int) -> float | None:
    """Find the world step per pixel of a FITS axis, if it is linear on its own.

    An axis is linear on its own when its CTYPE has no algorithm code, such
    as the "-SIN" of "RA---SIN", and no PC or CD term mixes it with another.
    """
    ctype = str(header.get(f"CTYPE{axis}", "")).strip()
    if not ctype or "-" in ctype or _mixes_axes(header, axis, naxis):
        return None
    if f"CD{axis}_{axis}" in header:
        return float(header[f"CD{axis}_{axis}"])
    return float(header.get(f"CDELT{axis}", 1.0)) * float(
        header.get(f"PC{axis}_{axis}", 1.0)
    )


def _build_coordinate(
    header: fits.Header, axis: int, naxis: int, dim: str, size: int
) -> tuple[str, NDArray[np.floating], dict[str, str]] | None:
    """The coordinate of a FITS axis, as (dim, values, attrs), if it is linear."""
    step = _find_linear_step(header, axis, naxis)
    if step is None:
        return None
    pixels = np.arange(size) + 1 - float(header.get(f"CRPIX{axis}", 0.0))
    values = float(header.get(f"CRVAL{axis}", 0.0)) + pixels * step
    attrs = {"units": str(header[f"CUNIT{axis}"])} if f"CUNIT{axis}" in header else {}
    return dim, values, attrs


def _open_image_dataset(
    path: str | os.PathLike[str],
    ext: Ext,
    do_not_scale_image_data: bool,
    uint: bool,
    storage_options: Mapping[str, object] | None,
) -> xr.Dataset:
    """Open a FITS image as a dataset with one variable, "data", read lazily."""
    with open_fits(
        path,
        fsspec_kwargs=dict(storage_options or {}),
        do_not_scale_image_data=do_not_scale_image_data,
        uint=uint,
    ) as hdul:
        header = hdul[ext].header.copy()
    location = locate(
        os.fspath(path), ext, do_not_scale_image_data, uint, storage_options
    )
    dims = _name_axes(header, location.ndim)
    attrs = {"fits_header": header.tostring()}
    if "BUNIT" in header:
        attrs["units"] = str(header["BUNIT"])
    chunks = choose_chunks(location.shape, location.dtype)
    variable = xr.Variable(
        dims,
        indexing.LazilyIndexedArray(_FitsBackendArray(location)),
        attrs,
        encoding={"preferred_chunks": dict(zip(dims, chunks, strict=True))},
    )
    coords = {
        dim: _build_coordinate(header, location.ndim - index, location.ndim, dim, size)
        for index, (dim, size) in enumerate(zip(dims, location.shape, strict=True))
    }
    linear = {dim: coord for dim, coord in coords.items() if coord is not None}
    return xr.Dataset({"data": variable}, coords=linear)


class DafitsBackendEntrypoint(BackendEntrypoint):
    """Open FITS images in xarray, lazily, with `engine="dafits"`."""

    description = "Open FITS images lazily with dafits"
    url = "https://github.com/AlecThomson/da-fits"
    open_dataset_parameters = (
        "filename_or_obj",
        "drop_variables",
        "ext",
        "do_not_scale_image_data",
        "uint",
        "storage_options",
    )

    def open_dataset(
        self,
        filename_or_obj: object,
        drop_variables: str | Iterable[str] | None = None,
        ext: Ext = 0,
        do_not_scale_image_data: bool = False,
        uint: bool = True,
        storage_options: Mapping[str, object] | None = None,
    ) -> xr.Dataset:
        """Open a FITS image as a dataset with one variable, "data", read lazily.

        Args:
            filename_or_obj (object): File, a path or URL.
            drop_variables (str | Iterable[str] | None, optional): Variables
                to leave out. Defaults to None.
            ext (Ext, optional): HDU of the image. Defaults to 0.
            do_not_scale_image_data (bool, optional): Read stored values,
                ignoring BSCALE and BZERO. Defaults to False.
            uint (bool, optional): Read BZERO-offset integers as unsigned.
                Defaults to True.
            storage_options (Mapping[str, object] | None, optional): fsspec
                options for a URL. Defaults to None.

        Returns:
            xr.Dataset: The image, its dimensions named from the CTYPEs.

        Raises:
            TypeError: Raised for anything but a path or URL.
        """
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            msg = f"dafits opens FITS files by path or URL, not {type(filename_or_obj).__name__}"
            raise TypeError(msg)
        dataset = _open_image_dataset(
            filename_or_obj, ext, do_not_scale_image_data, uint, storage_options
        )
        if drop_variables is None:
            return dataset
        return dataset.drop_vars(drop_variables, errors="ignore")

    def guess_can_open(self, filename_or_obj: object) -> bool:
        """Claim paths that end like FITS files.

        Args:
            filename_or_obj (object): What xarray was asked to open.

        Returns:
            bool: Whether it is a path or URL ending in .fits, .fit, .fts or .fz.
        """
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            return False
        name = os.fspath(filename_or_obj).lower()
        return re.search(r"\.(fits|fit|fts)(\.fz)?$|\.fz$", name) is not None


def _update_axis_from_coordinate(
    header: fits.Header, axis: int, values: NDArray[np.generic]
) -> bool:
    """Set an axis's CRVAL, CRPIX and step from its coordinate values.

    Returns:
        bool: False if the values are not evenly spaced, leaving the header.
    """
    steps = np.diff(values)
    if steps.size and not np.allclose(steps, steps[0], rtol=1e-9, atol=0):
        return False
    if steps.size and f"CD{axis}_{axis}" in header:
        header[f"CD{axis}_{axis}"] = float(steps[0])
    elif steps.size:
        pc = float(header.get(f"PC{axis}_{axis}", 1.0))
        header[f"CDELT{axis}"] = float(steps[0]) / pc
    header[f"CRPIX{axis}"] = 1.0
    header[f"CRVAL{axis}"] = float(values[0])
    return True


def _update_axis(header: fits.Header, array: xr.DataArray, dim: str, axis: int) -> None:
    """Update a FITS axis's WCS from its DataArray dimension, warning where it cannot."""
    # Not coords.get: that gives a dimension without a coordinate a range
    if dim in array.coords and array.coords[dim].ndim == 1:
        values = np.asarray(array.coords[dim].values)
        if values.dtype.kind in "iuf" and _update_axis_from_coordinate(
            header, axis, values
        ):
            return
        msg = f"Axis {dim!r} is not evenly spaced, so CRVAL{axis} and CDELT{axis} are left as they were"
        warnings.warn(msg, stacklevel=5)
        return
    size = array.sizes[dim]
    if size != header.get(f"NAXIS{axis}", size):
        msg = (
            f"Axis {dim!r} changed size from {header[f'NAXIS{axis}']} to {size} "
            f"and has no coordinate to say where it starts, so CRPIX{axis} may "
            "no longer match the data"
        )
        warnings.warn(msg, stacklevel=5)


def _build_header_for(array: xr.DataArray) -> tuple[xr.DataArray, fits.Header]:
    """Build the header to write a DataArray with, in the axis order it names.

    Raises:
        ValueError: Raised if the header's axes and the array's dimensions
            no longer match, as when an axis was dropped.
    """
    stored = array.attrs.get("fits_header")
    header = fits.Header() if stored is None else fits.Header.fromstring(str(stored))
    naxis = int(header.get("NAXIS", 0))
    if stored is None or not naxis:
        return array, header
    names = _name_axes(header, naxis)
    if set(names) != set(array.dims) or len(names) != array.ndim:
        msg = (
            f"The header's axes {names} do not match the dimensions {array.dims}. "
            "Keep a single plane with isel(dim=slice(i, i + 1)) rather than "
            "isel(dim=i), so the axis stays."
        )
        raise ValueError(msg)
    array = array.transpose(*names)
    for index, dim in enumerate(names):
        _update_axis(header, array, dim, naxis - index)
    return array, header


@xr.register_dataarray_accessor("dafits")
class DafitsAccessor:
    """`DataArray.dafits`: write a DataArray as a FITS image."""

    def __init__(self, array: xr.DataArray) -> None:
        """Wrap a DataArray."""
        self.array = array

    def to_fits(
        self,
        path: str | os.PathLike[str],
        overwrite: bool = False,
        compute: bool = True,
    ) -> Delayed | None:
        """Write the array as a FITS image, dask data in parallel.

        The header kept in the `fits_header` attribute is written with it,
        its WCS updated from any linear coordinates.

        Args:
            path (str | os.PathLike[str]): File to write.
            overwrite (bool, optional): Replace an existing file. Defaults to False.
            compute (bool, optional): Write now, or return a `Delayed`.
                Defaults to True.

        Returns:
            Delayed | None: The delayed write when `compute` is False.
        """
        array, header = _build_header_for(self.array)
        return writeto(path, array.data, header, overwrite=overwrite, compute=compute)
