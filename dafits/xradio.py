"""Opening a FITS image as an xradio image Dataset, with pixels read by dafits.

xradio's own FITS reader takes the primary HDU of a local, uncompressed,
unscaled file. `to_xradio_image` lets xradio build everything but the pixels
from the header, then puts in dafits' lazy array, so tile-compressed,
scaled, remote and extension images open too.

xradio reads the header from a stand-in: a sparse local file with the same
header and no real pixels, plus a copy of any BEAMS table. Then a probe, a
small file whose pixels count up in file order, shows how xradio lays the
pixels out: which FITS axis became which dimension, and which axes it
reversed or reordered.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import dask.array as da
import numpy as np
from astropy.io import fits
from dask.array.core import slices_from_chunks
from numpy.typing import NDArray
from xradio.image import open_image

import xarray as xr
from dafits.chunks import AxisName, ChunkSpec
from dafits.core import Ext, create, write_region
from dafits.mirror import open as open_fits


def to_xradio_image(
    path: str | os.PathLike[str],
    ext: Ext = 0,
    image_type: str = "sky",
    chunks: ChunkSpec = "auto",
    whole_axes: Sequence[AxisName] = (),
    do_sky_coords: bool = True,
    compute_mask: bool = True,
    fsspec_kwargs: Mapping[str, object] | None = None,
) -> xr.Dataset:
    """Open a FITS image HDU as an xradio image Dataset, reading pixels lazily.

    The Dataset is what `xradio.image.open_image` gives for the same image,
    except that the image variable is a dafits dask array. A BEAMS table in
    the file is read as xradio reads it.

    Args:
        path (str | os.PathLike[str]): Local path or URL of the FITS file.
        ext (Ext, optional): The image HDU, by index or name. Defaults to 0.
        image_type (str, optional): What the image holds, such as "sky" or
            "residual", which xradio names the variables for. Defaults to
            "sky".
        chunks (ChunkSpec, optional): Chunks along the FITS axes, as
            `dafits.open` takes them. Defaults to "auto".
        whole_axes (Sequence[AxisName], optional): Axes each chunk spans
            whole, as `dafits.open` takes them. Defaults to ().
        do_sky_coords (bool, optional): Add right ascension and declination
            coordinates, as `open_image` does. Defaults to True.
        compute_mask (bool, optional): Look for NaNs and, if there are any,
            add a variable that flags them, as `open_image` does. The scan
            reads chunks in turn until it finds a NaN, so an image without
            any is read whole. Defaults to True.
        fsspec_kwargs (Mapping[str, object] | None, optional): Options for
            fsspec when reading a URL. Defaults to None.

    Returns:
        xr.Dataset: The image as xradio lays it out, with lazy pixels.
    """
    with open_fits(
        path,
        chunks=chunks,
        whole_axes=whole_axes,
        fsspec_kwargs=fsspec_kwargs,
    ) as hdul:
        header = hdul[ext].header.copy()
        data = hdul[ext].data
        beams = hdul["BEAMS"].copy() if "BEAMS" in hdul else None
    has_nan = compute_mask and data.dtype.kind == "f" and _has_nan(data)
    with tempfile.TemporaryDirectory() as scratch:
        stand_in = Path(scratch) / "image.fits"
        location = create(stand_in, _unscaled_header(header), data.shape, data.dtype)
        if has_nan:
            # One NaN is enough for xradio to add and name the flag variable
            nan = np.full((1,) * data.ndim, np.nan, dtype=data.dtype)
            write_region(location, (slice(0, 1),) * data.ndim, nan)
        if beams is not None:
            fits.append(stand_in, beams.data, beams.header)
        xds = open_image(
            {image_type: str(stand_in)},
            compute_mask=has_nan,
            do_sky_coords=do_sky_coords,
        )
        probe_shape, layout = _probe_layout(header, data.shape, image_type, scratch)
        name, flag = _image_variables(xds)
        pixels = _arrange(data, probe_shape, layout)
        lazy = {name: xr.Variable(xds[name].dims, pixels, xds[name].attrs)}
        if flag:
            lazy[flag] = xr.Variable(xds[flag].dims, da.isnan(pixels), xds[flag].attrs)
        # Read everything else now, so nothing reads the stand-in later
        xds = xds.drop_vars(list(lazy)).load()
    return xds.assign(lazy)


def _image_variables(xds: xr.Dataset) -> tuple[str, str | None]:
    """The names of the image variable and of its flag, if it has one.

    xradio names them for the image type. Both span every dimension of the
    image, and the flag is boolean.
    """
    dims = max((variable.dims for variable in xds.data_vars.values()), key=len)
    names = [
        str(name) for name, variable in xds.data_vars.items() if variable.dims == dims
    ]
    flags = [name for name in names if xds[name].dtype == bool]
    (image,) = [name for name in names if name not in flags]
    return image, flags[0] if flags else None


def _unscaled_header(header: fits.Header) -> fits.Header:
    """The header without scaling or blank cards, as xradio reads it.

    dafits already applies BSCALE, BZERO and BLANK, and xradio refuses
    scaled images. Removing BSCALE and BZERO leaves blank cards, which
    xradio would keep as an empty user attribute.
    """
    unscaled = header.copy()
    for keyword in ("BSCALE", "BZERO", "BLANK"):
        unscaled.remove(keyword, ignore_missing=True)
    unscaled.remove("", ignore_missing=True, remove_all=True)
    return unscaled


def _probe_layout(
    header: fits.Header,
    shape: tuple[int, ...],
    image_type: str,
    scratch: str,
) -> tuple[tuple[int, ...], NDArray[np.int64]]:
    """Where xradio puts each pixel of an image with this header.

    The probe keeps the header but cuts every axis but STOKES to at most
    two pixels, enough to see whether xradio reverses it. A STOKES axis is
    kept whole, since xradio reorders polarizations. Each probe pixel holds
    its flat index in the file.

    Returns:
        tuple[tuple[int, ...], NDArray[np.int64]]: The probe's shape, and
        the flat file index of each pixel as xradio lays the probe out.
    """
    naxis = len(shape)
    probe_header = _unscaled_header(header)
    # Per-plane beams do not move pixels, and the probe has no BEAMS table
    probe_header.remove("CASAMBM", ignore_missing=True)
    probe_shape = []
    for axis, size in enumerate(shape):
        number = naxis - axis
        ctype = str(header.get(f"CTYPE{number}", ""))
        kept = size if ctype.upper().startswith("STOKES") else min(size, 2)
        probe_header[f"NAXIS{number}"] = kept
        probe_shape.append(kept)
    values = np.arange(np.prod(probe_shape), dtype=np.float64)
    path = Path(scratch) / "probe.fits"
    fits.PrimaryHDU(values.reshape(probe_shape), probe_header).writeto(path)
    probed = open_image(
        {image_type: str(path)}, compute_mask=False, do_sky_coords=False
    )
    layout = probed[_image_variables(probed)[0]].values.astype(np.int64)
    return tuple(probe_shape), layout


def _arrange(
    data: da.Array,
    probe_shape: tuple[int, ...],
    layout: NDArray[np.int64],
) -> da.Array:
    """Lay dafits' array out as xradio laid out the probe.

    Each of xradio's dimensions either follows one FITS axis, forwards,
    backwards or reordered, or is a length-one dimension of its own. FITS
    axes no dimension follows have length one and are dropped. Moving axes
    adds nothing to the graph; reversing or reordering adds a task a chunk.
    """
    positions = np.unravel_index(layout, probe_shape)
    followed: list[int | None] = []
    orders: list[NDArray[np.int64]] = []
    for dim in range(layout.ndim):
        line = tuple(slice(None) if d == dim else 0 for d in range(layout.ndim))
        varying = [axis for axis, at in enumerate(positions) if np.ptp(at[line]) > 0]
        if not varying:
            followed.append(None)
            orders.append(np.zeros(1, dtype=np.int64))
            continue
        (axis,) = varying
        followed.append(axis)
        orders.append(_full_order(positions[axis][line], data.shape[axis]))
    arranged = _move_axes(data, followed)
    flips = tuple(
        slice(None, None, -1) if _is_reversed(order) else slice(None)
        for order in orders
    )
    if any(flip.step for flip in flips):
        arranged = arranged[flips]
    for dim, order in enumerate(orders):
        if not _is_reversed(order) and not np.array_equal(order, np.arange(order.size)):
            arranged = da.take(arranged, order, axis=dim)
    return arranged


def _move_axes(data: da.Array, followed: Sequence[int | None]) -> da.Array:
    """Move FITS axes to the dimensions that follow them, in a single step.

    FITS axes no dimension follows are dropped, and dimensions that follow
    none are added. Working block by block fuses with the read, so this adds
    no tasks to the graph.
    """
    kept = [axis for axis in followed if axis is not None]
    dropped = tuple(axis for axis in range(data.ndim) if axis not in kept)
    remaining = [axis for axis in range(data.ndim) if axis in kept]
    order = tuple(remaining.index(axis) for axis in kept)
    added = tuple(dim for dim, axis in enumerate(followed) if axis is None)
    in_index = tuple(f"axis{axis}" for axis in range(data.ndim))
    out_index = tuple(
        f"added{dim}" if axis is None else in_index[axis]
        for dim, axis in enumerate(followed)
    )
    return da.blockwise(
        partial(_move_block_axes, dropped=dropped, order=order, added=added),
        out_index,
        data,
        in_index,
        new_axes={f"added{dim}": 1 for dim in added},
        concatenate=True,
        dtype=data.dtype,
    )


def _move_block_axes(
    block: NDArray[np.generic],
    dropped: tuple[int, ...],
    order: tuple[int, ...],
    added: tuple[int, ...],
) -> NDArray[np.generic]:
    """One block of `_move_axes`."""
    return np.expand_dims(np.squeeze(block, dropped).transpose(order), added)


def _is_reversed(order: NDArray[np.int64]) -> bool:
    return order.size > 1 and np.array_equal(order, np.arange(order.size)[::-1])


def _full_order(probed: NDArray[np.intp], size: int) -> NDArray[np.int64]:
    """The order of a whole axis, from the order xradio gave its probe."""
    if probed.size == size:
        return probed.astype(np.int64)
    forwards = np.arange(size, dtype=np.int64)
    if np.array_equal(probed, np.arange(probed.size)):
        return forwards
    if np.array_equal(probed, np.arange(probed.size)[::-1]):
        return forwards[::-1]
    msg = f"xradio reordered an axis of {size} pixels other than by reversing it"
    raise NotImplementedError(msg)


def _has_nan(data: da.Array) -> bool:
    """Whether any value is NaN, reading one chunk at a time until one is found.

    NaN-blanked images usually have NaNs in their first chunk, so this reads
    far less than checking the whole array at once.
    """
    return any(
        bool(np.isnan(data[block]).any().compute())
        for block in slices_from_chunks(data.chunks)
    )
