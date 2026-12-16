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
from typing import Any

import numpy as np
from astropy.io import fits
from dask.delayed import Delayed
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing

import xarray as xr
from dafits.axes import name_axes
from dafits.chunks import choose_chunks
from dafits.convenience import open as open_fits
from dafits.convenience import writeto
from dafits.core import DataLocation, locate, read_region


class FitsBackendArray(BackendArray):
    """An image's data on disk, read a region at a time as xarray indexes it."""

    def __init__(self, location: DataLocation) -> None:
        """Wrap a located image."""
        self.location = location
        self.shape = location.shape
        self.dtype = np.dtype(location.dtype)

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray[Any, Any]:
        """Read the region a basic index selects."""
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self.read
        )

    def read(self, key: tuple[Any, ...]) -> np.ndarray[Any, Any]:
        """Read a region given by ints and slices."""
        return read_region(self.location, key)


def find_linear_step(header: fits.Header, axis: int, naxis: int) -> float | None:
    """Find the world step per pixel of a FITS axis, if it is linear on its own.

    An axis is linear on its own when its CTYPE has no algorithm code, such
    as the "-SIN" of "RA---SIN", and no PC or CD term mixes it with another.
    """
    ctype = str(header.get(f"CTYPE{axis}", "")).strip()
    if not ctype or "-" in ctype:
        return None
    for other in range(1, naxis + 1):
        if other == axis:
            continue
        for prefix in ("PC", "CD"):
            if header.get(f"{prefix}{axis}_{other}", 0) or header.get(
                f"{prefix}{other}_{axis}", 0
            ):
                return None
    if f"CD{axis}_{axis}" in header:
        return float(header[f"CD{axis}_{axis}"])
    return float(header.get(f"CDELT{axis}", 1.0)) * float(
        header.get(f"PC{axis}_{axis}", 1.0)
    )


def build_coordinates(
    header: fits.Header, shape: tuple[int, ...], dims: tuple[str, ...]
) -> dict[str, Any]:
    """Build a coordinate for each axis whose world coordinate is linear."""
    naxis = len(shape)
    coords: dict[str, Any] = {}
    for index, (dim, size) in enumerate(zip(dims, shape, strict=True)):
        axis = naxis - index
        step = find_linear_step(header, axis, naxis)
        if step is None:
            continue
        values = (
            float(header.get(f"CRVAL{axis}", 0.0))
            + (np.arange(size) + 1 - float(header.get(f"CRPIX{axis}", 0.0))) * step
        )
        attrs = {}
        if f"CUNIT{axis}" in header:
            attrs["units"] = str(header[f"CUNIT{axis}"])
        coords[dim] = xr.Variable(dim, values, attrs)
    return coords


def open_image_dataset(
    path: str | os.PathLike[str],
    *,
    ext: int | str | tuple[str, int] = 0,
    do_not_scale_image_data: bool = False,
    uint: bool = True,
    storage_options: Mapping[str, Any] | None = None,
) -> xr.Dataset:
    """Open a FITS image as a dataset with one variable, "data", read lazily.

    Args:
        path (str | os.PathLike[str]): File, a path or URL.
        ext (int | str | tuple[str, int], optional): HDU of the image.
            Defaults to 0.
        do_not_scale_image_data (bool, optional): Read stored values,
            ignoring BSCALE and BZERO. Defaults to False.
        uint (bool, optional): Read BZERO-offset integers as unsigned.
            Defaults to True.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
            for a URL. Defaults to None.

    Returns:
        xr.Dataset: The image, its dimensions named from the CTYPEs.
    """
    options = {} if storage_options is None else dict(storage_options)
    with open_fits(
        path,
        fsspec_kwargs=options,
        do_not_scale_image_data=do_not_scale_image_data,
        uint=uint,
    ) as hdul:
        header = hdul[ext].header.copy()
    location = locate(
        os.fspath(path),
        ext,
        do_not_scale_image_data=do_not_scale_image_data,
        uint=uint,
        storage_options=storage_options,
    )
    dims = name_axes(header, location.ndim)
    attrs: dict[str, Any] = {"fits_header": header.tostring()}
    if "BUNIT" in header:
        attrs["units"] = str(header["BUNIT"])
    data = indexing.LazilyIndexedArray(FitsBackendArray(location))
    chunks = choose_chunks(location.shape, location.dtype)
    variable = xr.Variable(
        dims,
        data,
        attrs,
        encoding={"preferred_chunks": dict(zip(dims, chunks, strict=True))},
    )
    return xr.Dataset(
        {"data": variable}, coords=build_coordinates(header, location.shape, dims)
    )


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
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None = None,
        ext: int | str | tuple[str, int] = 0,
        do_not_scale_image_data: bool = False,
        uint: bool = True,
        storage_options: Mapping[str, Any] | None = None,
    ) -> xr.Dataset:
        """Open a FITS image as a dataset. See `open_image_dataset`.

        Raises:
            TypeError: Raised for anything but a path or URL.
        """
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            msg = f"dafits opens FITS files by path or URL, not {type(filename_or_obj).__name__}"
            raise TypeError(msg)
        dataset = open_image_dataset(
            filename_or_obj,
            ext=ext,
            do_not_scale_image_data=do_not_scale_image_data,
            uint=uint,
            storage_options=storage_options,
        )
        if drop_variables is not None:
            dataset = dataset.drop_vars(drop_variables, errors="ignore")
        return dataset

    def guess_can_open(self, filename_or_obj: Any) -> bool:
        """Claim paths that end like FITS files."""
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            return False
        name = os.fspath(filename_or_obj).lower()
        return re.search(r"\.(fits|fit|fts)(\.fz)?$|\.fz$", name) is not None


def update_axis_from_coordinate(
    header: fits.Header, axis: int, values: np.ndarray[Any, Any]
) -> bool:
    """Set an axis's CRVAL, CRPIX and step from its coordinate values.

    Returns:
        bool: False if the values are not evenly spaced, leaving the header.
    """
    if len(values) > 1:
        steps = np.diff(values)
        if not np.allclose(steps, steps[0], rtol=1e-9, atol=0):
            return False
        step = float(steps[0])
        if f"CD{axis}_{axis}" in header:
            header[f"CD{axis}_{axis}"] = step
        else:
            header[f"CDELT{axis}"] = step / float(header.get(f"PC{axis}_{axis}", 1.0))
    header[f"CRPIX{axis}"] = 1.0
    header[f"CRVAL{axis}"] = float(values[0])
    return True


def build_header_for(array: xr.DataArray) -> tuple[xr.DataArray, fits.Header]:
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
    names = name_axes(header, naxis)
    if set(names) != set(array.dims) or len(names) != array.ndim:
        msg = (
            f"The header's axes {names} do not match the dimensions {array.dims}. "
            "Keep a single plane with isel(dim=slice(i, i + 1)) rather than "
            "isel(dim=i), so the axis stays."
        )
        raise ValueError(msg)
    array = array.transpose(*names)
    for index, dim in enumerate(names):
        axis = naxis - index
        size = array.sizes[dim]
        if dim in array.coords and array.coords[dim].ndim == 1:
            values = np.asarray(array.coords[dim].values)
            if values.dtype.kind in "iuf" and update_axis_from_coordinate(
                header, axis, values
            ):
                continue
            msg = f"Axis {dim!r} is not evenly spaced, so CRVAL{axis} and CDELT{axis} are left as they were"
            warnings.warn(msg, stacklevel=3)
        elif size != header.get(f"NAXIS{axis}", size):
            msg = (
                f"Axis {dim!r} changed size from {header[f'NAXIS{axis}']} to {size} "
                f"and has no coordinate to say where it starts, so CRPIX{axis} may "
                "no longer match the data"
            )
            warnings.warn(msg, stacklevel=3)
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
        *,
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
        array, header = build_header_for(self.array)
        return writeto(path, array.data, header, overwrite=overwrite, compute=compute)
