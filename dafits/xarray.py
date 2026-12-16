"""An xarray backend for FITS images, and a `.dafits.to_fits` accessor.

Open an image with `xr.open_dataset(path, engine="dafits")`, or
`open_dataarray`. Dimensions are named from the CTYPEs, axes with a world
coordinate of their own get it as a coordinate, and the header is kept as a
string in the `fits_header` attribute. Pass `chunks={}` for dask chunks that
read each block in as few runs of bytes as possible.

Every dimension also gets a pixel coordinate, such as `ra_pixel`: where each
value sits in the original image, counting from 0. It follows the data as
xarray slices or averages them.

Importing this module registers `DataArray.dafits.to_fits`, which writes an
array back with its header, using the pixel coordinates to keep the WCS correct.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from astropy.io import fits
from astropy.utils.exceptions import AstropyWarning
from astropy.wcs import WCS, WcsError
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


def _read_wcs(header: fits.Header, key: str = " ") -> WCS:
    """Read one of a header's WCSs, refusing any that needs tables from other HDUs."""
    for keyword, value in header.items():
        if keyword.startswith(("CPDIS", "CQDIS", "D2IMDIS")) or (
            keyword.startswith("CTYPE") and "-TAB" in str(value)
        ):
            msg = f"The WCS needs a table from another HDU: {keyword} = {value!r}"
            raise NotImplementedError(msg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AstropyWarning)
        return WCS(header, key=key, preserve_units=True)


def _world_values(
    wcs: WCS, axis: int, pixels: NDArray[np.floating]
) -> NDArray[np.floating] | None:
    """World values of a FITS axis at 0-based pixels, or None if it has none of its own."""
    index = axis - 1
    if index >= wcs.naxis or not wcs.wcs.ctype[index]:
        return None
    points = np.tile(wcs.wcs.crpix - 1, (pixels.size, 1))
    points[:, index] = pixels
    # Not wcs.sub([axis]), which crashes Python for mixed axes in astropy 8.0.3
    try:
        mixed = wcs.axis_correlation_matrix != np.eye(wcs.naxis, dtype=bool)
        if mixed[index].any() or mixed[:, index].any():
            return None
        return np.asarray(wcs.wcs_pix2world(points, 0)[:, index], dtype=float)
    except WcsError:
        return None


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
    try:
        wcs = _read_wcs(header)
    except (NotImplementedError, ValueError, WcsError):
        wcs = None  # the image can still be read
    coords: dict[str, tuple[object, ...]] = {}
    for index, (dim, size) in enumerate(zip(dims, location.shape, strict=True)):
        axis = location.ndim - index
        coords[f"{dim}_pixel"] = (dim, np.arange(size))
        world = None if wcs is None else _world_values(wcs, axis, np.arange(size * 1.0))
        if wcs is not None and world is not None:
            unit = str(wcs.wcs.cunit[axis - 1])
            coords[dim] = (dim, world, {"units": unit} if unit else {})
    return xr.Dataset({"data": variable}, coords=coords)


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


def _find_spacing(values: NDArray[np.generic], name: str) -> tuple[float, float]:
    """The first value of a coordinate and the even step between its values."""
    numbers = np.atleast_1d(values).astype(float)
    steps = np.diff(numbers)
    step = float(steps[0]) if steps.size else 1.0
    even = np.allclose(steps, step, rtol=1e-6, atol=0)
    if not np.isfinite(numbers).all() or not step or not even:
        msg = f"{name!r} is not evenly spaced, so no FITS header can describe it"
        raise ValueError(msg)
    return float(numbers[0]), step


def _move_wcs(
    header: fits.Header, starts: Sequence[float], steps: Sequence[float]
) -> fits.Header:
    """Move every WCS of a header to a new pixel grid.

    Args:
        header (fits.Header): Header of the original image.
        starts (Sequence[float]): Original 0-based pixel of the first new one,
            per FITS axis.
        steps (Sequence[float]): Original pixels between new ones, per FITS axis.

    Returns:
        fits.Header: The header, its WCS as astropy writes it.

    Raises:
        NotImplementedError: Raised for a flip with SIP distortion, or a WCS
            that needs tables from other HDUs.
    """
    cards = r"(?:CTYPE|CRPIX|CRVAL|CDELT|(?:CD|PC)\d+_)\d+([A-Z]?)"
    found = [re.fullmatch(cards, keyword) for keyword in header]
    moved = header.copy()
    # astropy leaves these out at their defaults, or writes PC for CD and CROTA
    for keyword in header:
        if re.fullmatch(r"(CRPIX|CROTA|(PC|CD)\d+_)\d+[A-Z]?|PC\d{6}", keyword):
            moved.remove(keyword, ignore_missing=True)
    for key in {match.group(1) or " " for match in found if match}:
        wcs = _read_wcs(header, key)
        # The header may describe more axes than the image has, or fewer
        start = np.array([*starts, *[0.0] * wcs.naxis][: wcs.naxis])
        step = np.array([*steps, *[1.0] * wcs.naxis][: wcs.naxis])
        sign = np.sign(step)
        if wcs.sip is not None and (sign < 0).any():
            msg = "Flipping an image with SIP distortion is not supported"
            raise NotImplementedError(msg)
        crpix = (wcs.wcs.crpix - 1 - start) / step + 1
        wcs.pixel_shape = None  # slice refuses one shorter than the WCS
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AstropyWarning)
            sliced = wcs.slice([slice(0, None, abs(size)) for size in step[::-1]])
        # Read back so the matrix is PC and CDELT, whatever the header had
        new = _read_wcs(sliced.to_header(relax=True), key)
        new.wcs.crpix = crpix  # slice gives the centres of bins, wrong for strides
        new.wcs.pc = sign[:, None] * new.wcs.get_pc() * sign
        new.wcs.cdelt = new.wcs.cdelt * sign
        moved.update(new.to_header(relax=True))
    return moved


def _write_changed_coordinates(header: fits.Header, array: xr.DataArray) -> fits.Header:
    """Put linear world coordinates the user changed, such as a shifted freq, in a header."""
    header = header.copy()
    wcs = _read_wcs(header)
    for axis, dim in enumerate(reversed(array.dims), start=1):
        size = array.sizes[dim]
        original = _world_values(wcs, axis, np.arange(size + 1.0))
        # The hundreds digit of wcslib's axis type is 0 or 1 for a linear axis
        if (
            dim not in array.coords
            or original is None
            or wcs.wcs.axis_types[axis - 1] // 100 % 10 > 1
        ):
            continue
        values = array.coords[dim].values
        tolerance = 1e-6 * abs(original[1] - original[0])
        if np.allclose(values, original[:-1], rtol=1e-14, atol=tolerance):
            continue
        start, step = _find_spacing(values, str(dim))
        header[f"CRPIX{axis}"] = 1.0
        header[f"CRVAL{axis}"] = start
        if size > 1:
            header.remove(f"PC{axis}_{axis}", ignore_missing=True)
            header[f"CDELT{axis}"] = step
        if "units" in array.coords[dim].attrs:
            header[f"CUNIT{axis}"] = str(array.coords[dim].attrs["units"])
    return header


def _build_header_for(array: xr.DataArray) -> tuple[xr.DataArray, fits.Header]:
    """Build the header to write a DataArray with, in the axis order it names.

    Raises:
        ValueError: Raised if no header can describe the array's axes.
        NotImplementedError: Raised for a WCS `_move_wcs` cannot move.
    """
    stored = array.attrs.get("fits_header")
    header = fits.Header() if stored is None else fits.Header.fromstring(str(stored))
    naxis = int(header.get("NAXIS", 0))
    if not naxis:
        return array, header
    names = _name_axes(header, naxis)
    # An integer index drops an axis but leaves its pixel, so it can come back
    dropped = [
        dim for dim in names if dim not in array.dims and f"{dim}_pixel" in array.coords
    ]
    array = array.expand_dims(dropped)
    if set(names) != set(array.dims):
        msg = f"The header's axes {names} do not match the dimensions {array.dims}"
        raise ValueError(msg)
    array = array.transpose(*names)
    starts, steps = [], []
    for axis, dim in enumerate(reversed(names), start=1):
        name = f"{dim}_pixel"
        if name not in array.coords and array.sizes[dim] != header[f"NAXIS{axis}"]:
            msg = f"Axis {dim!r} changed size, and has no {name!r} to say which pixels it kept"
            raise ValueError(msg)
        pixels = array.coords[name].values if name in array.coords else np.arange(2)
        start, step = _find_spacing(pixels, name)
        starts.append(start)
        steps.append(step)
    header = _write_changed_coordinates(_move_wcs(header, starts, steps), array)
    if "units" in array.attrs:
        header["BUNIT"] = str(array.attrs["units"])
    for keyword in ("DATAMIN", "DATAMAX"):
        header.remove(keyword, ignore_missing=True)
    if header.get("CASAMBM"):
        msg = "The BEAMS table that CASAMBM refers to is not written"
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
        overwrite: bool = False,
        compute: bool = True,
    ) -> Delayed | None:
        """Write the array as a FITS image, dask data in parallel.

        The header kept in the `fits_header` attribute is written with it, its
        WCS moved to the pixels the array kept. An axis dropped by an integer
        index is written with length 1. BUNIT follows the `units` attribute.

        Args:
            path (str | os.PathLike[str]): File to write.
            overwrite (bool, optional): Replace an existing file. Defaults to False.
            compute (bool, optional): Write now, or return a `Delayed`.
                Defaults to True.

        Returns:
            Delayed | None: The delayed write when `compute` is False.

        Raises:
            ValueError: Raised if no header can describe the array's axes, as
                when they are unevenly spaced.
            NotImplementedError: Raised if the WCS needs tables from other
                HDUs, or for a flipped image with SIP distortion.
        """
        array, header = _build_header_for(self.array)
        return writeto(path, array.data, header, overwrite=overwrite, compute=compute)
