"""Reading and writing regions of an image's data by byte offset."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from astropy.io import fits
from numpy.typing import ArrayLike, NDArray

from dafits.core.codecs import lock_codec
from dafits.core.files import (
    PositionalFile,
    choose_max_gap,
    open_file,
    read_into,
    write_all,
)
from dafits.core.location import DataLocation

Index = Any
"""Anything numpy accepts as a basic index: ints, slices and Ellipsis"""


class Box(NamedTuple):
    """The step-1 box of an array an index touches, and how to get the index's result from it"""

    starts: tuple[int, ...]
    """First index of the box on each axis"""
    stops: tuple[int, ...]
    """One past the last index of the box on each axis"""
    view: tuple[int | slice, ...]
    """Index into the box that gives what was asked for: steps, and ints that drop axes"""

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the box."""
        return tuple(
            stop - start for start, stop in zip(self.starts, self.stops, strict=True)
        )

    @property
    def is_simple(self) -> bool:
        """Whether the index is the box itself, up to ints that drop axes."""
        return all(isinstance(v, int) or v == slice(None) for v in self.view)


class Runs(NamedTuple):
    """The byte runs that make up a box of an array, in the order the box holds them"""

    offsets: NDArray[np.int64]
    """Byte offset in the file of each run, ascending"""
    nbytes: int
    """Bytes in every run"""


def find_box(index: Index, shape: tuple[int, ...]) -> Box:
    """The box of an array of `shape` that a basic index touches.

    Raises:
        TypeError: Raised for an index that is not ints, slices and Ellipsis.
        IndexError: Raised for too many indices, or an int out of range.
    """
    items = index if isinstance(index, tuple) else (index,)
    if any(item is None or isinstance(item, (np.ndarray, list)) for item in items):
        msg = f"Only ints, slices and Ellipsis can index a FITS region, not {index!r}"
        raise TypeError(msg)
    n_ellipsis = sum(item is Ellipsis for item in items)
    if n_ellipsis > 1:
        msg = "An index can only have a single ellipsis"
        raise IndexError(msg)
    if n_ellipsis:
        at = next(i for i, item in enumerate(items) if item is Ellipsis)
        fill = (slice(None),) * (len(shape) - len(items) + 1)
        items = (*items[:at], *fill, *items[at + 1 :])
    if len(items) > len(shape):
        msg = f"Too many indices for an array of {len(shape)} dimensions: {index!r}"
        raise IndexError(msg)
    items = (*items, *(slice(None),) * (len(shape) - len(items)))

    starts: list[int] = []
    stops: list[int] = []
    view: list[int | slice] = []
    for item, size in zip(items, shape, strict=True):
        if isinstance(item, slice):
            steps = range(*item.indices(size))
            if not steps:
                starts.append(0)
                stops.append(0)
                view.append(slice(None))
                continue
            low = min(steps)
            starts.append(low)
            stops.append(max(steps) + 1)
            local = slice(steps.start - low, None, steps.step)
            view.append(slice(None) if local == slice(0, None, 1) else local)
            continue
        position = int(item)
        if not -size <= position < size:
            msg = f"Index {position} is out of bounds for an axis of size {size}"
            raise IndexError(msg)
        position %= size
        starts.append(position)
        stops.append(position + 1)
        view.append(0)
    return Box(tuple(starts), tuple(stops), tuple(view))


def plan_runs(
    shape: tuple[int, ...],
    box: Box,
    itemsize: int,
    offset: int,
) -> Runs:
    """The contiguous byte runs a box of a C-ordered array occupies.

    Trailing axes the box spans fully join each run, so a box of whole rows is
    one run per plane, and a box of whole planes is a single run.
    """
    partial = [
        axis
        for axis, (start, stop, size) in enumerate(
            zip(box.starts, box.stops, shape, strict=True)
        )
        if (start, stop) != (0, size)
    ]
    if not partial:
        return Runs(np.array([offset], dtype=np.int64), math.prod(shape) * itemsize)
    last = partial[-1]
    strides = [math.prod(shape[axis + 1 :]) for axis in range(len(shape))]
    run_values = (box.stops[last] - box.starts[last]) * strides[last]
    first = box.starts[last] * strides[last]
    if last == 0:
        elements = np.array([first], dtype=np.int64)
    else:
        grids = np.ix_(
            *(
                np.arange(box.starts[axis], box.stops[axis], dtype=np.int64)
                * strides[axis]
                for axis in range(last)
            )
        )
        elements = (sum(grids, np.int64(first))).reshape(-1)
    return Runs(offset + elements * itemsize, run_values * itemsize)


def merge_runs(runs: Runs, max_gap: int, max_span: int) -> list[tuple[int, int]]:
    """Group runs into spans that are cheaper to read whole than run by run.

    Runs join a span while the gap to the next is at most `max_gap` bytes,
    and a span stops growing at about `max_span` bytes, which bounds the
    scratch buffer a read needs.

    Returns:
        list[tuple[int, int]]: (first, stop) run indices of each span.
    """
    offsets = runs.offsets
    count = len(offsets)
    if count == 1:
        return [(0, 1)]
    gaps = offsets[1:] - offsets[:-1] - runs.nbytes
    new_group = np.concatenate(([True], gaps > max_gap))
    group = np.cumsum(new_group) - 1
    group_start = offsets[np.flatnonzero(new_group)][group]
    piece = (offsets - group_start) // max(max_span, 1)
    breaks = np.flatnonzero(
        np.concatenate(([True], (np.diff(group) != 0) | (np.diff(piece) != 0)))
    )
    stops = np.append(breaks[1:], count)
    return list(zip(breaks.tolist(), stops.tolist(), strict=True))


def decode_in_place(stored: NDArray[Any], location: DataLocation) -> NDArray[Any]:
    """Turn freshly read big-endian bytes into native values, without a copy."""
    flip = location.sign_flip
    if flip:
        unsigned = stored.view(stored.dtype.str.replace("i", "u"))
        unsigned ^= np.array(flip, dtype=unsigned.dtype)
    if not stored.dtype.isnative:
        stored = stored.byteswap(inplace=True).view(stored.dtype.newbyteorder("="))
    return stored.view(location.dtype)


def encode_values(values: NDArray[Any], location: DataLocation) -> NDArray[Any]:
    """Big-endian stored bytes for some values, as a new array."""
    stored = np.dtype(location.stored)
    flip = location.sign_flip
    if not flip:
        return values.astype(stored)
    native = values.astype(location.dtype, copy=False)
    unsigned = native.view(f"u{native.dtype.itemsize}").astype(
        stored.str.replace("i", "u")
    )
    unsigned ^= np.array(flip, dtype=unsigned.dtype)
    return unsigned.view(stored)


def read_with_astropy(location: DataLocation, index: Index) -> NDArray[Any]:
    """Read a region through astropy's section, for scaled or compressed data."""
    with fits.open(
        location.path, memmap=False, lazy_load_hdus=True, **dict(location.open_kwargs)
    ) as hdul:
        hdu = hdul[location.ext]
        codec = hdu.compression_type if isinstance(hdu, fits.CompImageHDU) else None
        with lock_codec(codec):
            data = np.asarray(hdu.section[index])
    if data.dtype.isnative:
        return data
    return data.byteswap(inplace=data.flags.owndata).view(data.dtype.newbyteorder("="))


def read_region(
    location: DataLocation,
    index: Index = Ellipsis,
    *,
    max_gap: int | None = None,
    max_span: int = 32 * 1024**2,
) -> NDArray[Any]:
    """Read a region of an image's data into memory.

    Only the bytes of the region are read, in as few reads as the gaps between
    them allow. Data that are scaled or compressed are read through astropy
    instead, which reads only the tiles the region needs.

    Args:
        location (DataLocation): Where the data lie, from `locate`.
        index (Index, optional): ints, slices and Ellipsis, as numpy takes them.
            Defaults to the whole array.
        max_gap (int | None, optional): Largest gap in bytes read through to
            merge two runs. Defaults to 64 KiB locally and 4 MiB for a URL.
        max_span (int, optional): Largest merged read, which bounds the scratch
            memory a read needs on top of its result. Defaults to 32 MiB.

    Returns:
        NDArray[Any]: The region, native byte order, a fresh array.
    """
    if not location.direct:
        return read_with_astropy(location, index)
    box = find_box(index, location.shape)
    stored = np.dtype(location.stored)
    out = np.empty(box.shape, dtype=stored)
    if out.size:
        runs = plan_runs(location.shape, box, stored.itemsize, location.offset)
        out_bytes = out.reshape(-1).view(np.uint8)
        span_limit = max(max_span, runs.nbytes)
        gap = choose_max_gap(location.path) if max_gap is None else max_gap
        with open_file(location.path, "rb", dict(location.storage_options)) as file:
            for first, stop in merge_runs(runs, gap, span_limit):
                read_span(file, runs, first, stop, out_bytes)
    return decode_in_place(out, location)[box.view]


def read_span(
    file: PositionalFile,
    runs: Runs,
    first: int,
    stop: int,
    out_bytes: NDArray[np.uint8],
) -> None:
    """Read runs `first` to `stop` into their place in a flat byte view of the result."""
    nbytes = runs.nbytes
    destination = out_bytes[first * nbytes : stop * nbytes]
    if stop - first == 1:
        read_into(file, memoryview(destination), int(runs.offsets[first]))
        return
    start = int(runs.offsets[first])
    relative = runs.offsets[first:stop] - start
    scratch = np.empty(int(relative[-1]) + nbytes, dtype=np.uint8)
    read_into(file, memoryview(scratch), start)
    steps = np.diff(relative)
    if np.all(steps == steps[0]):
        # Evenly spaced, as a box always is within one span of a plane: one copy.
        destination.reshape(stop - first, nbytes)[...] = (
            np.lib.stride_tricks.as_strided(
                scratch, shape=(stop - first, nbytes), strides=(int(steps[0]), 1)
            )
        )
        return
    for position, at in enumerate(relative.tolist()):
        destination[position * nbytes : (position + 1) * nbytes] = scratch[
            at : at + nbytes
        ]


def write_region(
    location: DataLocation,
    index: Index,
    block: ArrayLike,
    *,
    max_slab: int = 8 * 1024**2,
) -> None:
    """Write a block of values into a region of an image's data, in place.

    Each run of the region is written where it lies without reading or
    rewriting anything else, so processes may write disjoint regions of one
    file at once (on local disks and Lustre; NFS clients cache whole pages
    and can overwrite each other's bytes).

    Values are converted to the file's byte order a slab at a time, so a write
    needs at most `max_slab` bytes on top of the block.

    Args:
        location (DataLocation): Where the data lie, from `locate` or `create`.
        index (Index): ints and step-1 slices, as numpy takes them.
        block (ArrayLike): Values shaped as `index` selects.
        max_slab (int, optional): Bytes converted at a time. Defaults to 8 MiB.

    Raises:
        ValueError: Raised for scaled or compressed data, or a block of the
            wrong shape.
    """
    if not location.direct:
        msg = (
            f"HDU {location.ext} of {location.path} is scaled or compressed, so it "
            "cannot be written in place"
        )
        raise ValueError(msg)
    box = find_box(index, location.shape)
    if not box.is_simple:
        msg = f"Regions are written with ints and step-1 slices only, not {index!r}"
        raise ValueError(msg)
    values = np.asarray(block)
    expected = np.empty(box.shape, dtype=bool)[box.view].shape
    if values.shape != expected:
        msg = (
            f"A block of shape {values.shape} cannot fill a region of shape {expected}"
        )
        raise ValueError(msg)
    if not values.size:
        return
    flat = np.ascontiguousarray(values).reshape(-1)
    itemsize = np.dtype(location.stored).itemsize
    runs = plan_runs(location.shape, box, itemsize, location.offset)
    per_run = runs.nbytes // itemsize
    slab = max(1, max_slab // itemsize)
    with open_file(location.path, "r+b") as file:
        for begin in range(0, flat.size, slab):
            end = min(begin + slab, flat.size)
            data = memoryview(encode_values(flat[begin:end], location).view(np.uint8))
            for run in range(begin // per_run, (end - 1) // per_run + 1):
                low = max(begin, run * per_run)
                high = min(end, (run + 1) * per_run)
                write_all(
                    file,
                    data[(low - begin) * itemsize : (high - begin) * itemsize],
                    int(runs.offsets[run]) + (low - run * per_run) * itemsize,
                )
