"""Choosing dask chunks that suit how FITS lays data out on disk, and naming axes."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import TypeAlias

import dask
import dask.array as da
import numpy as np
from astropy.io import fits
from dask.utils import parse_bytes
from numpy.typing import DTypeLike

AxisName: TypeAlias = int | str
"""An axis by numpy index, or by the start of its CTYPE, such as "FREQ" or "RA\""""

AxisChunks: TypeAlias = int | str | tuple[int, ...] | None
"""Chunks along one axis: a size, -1 or None for the whole axis, "auto", or explicit sizes"""

ChunkSpec: TypeAlias = AxisChunks | Sequence[AxisChunks] | Mapping[AxisName, AxisChunks]
"""Chunks as dask takes them, "auto" for `choose_chunks`, or a dict keyed by AxisName"""


def _read_chunk_target() -> int:
    """The bytes a chunk should hold, from dask's `array.chunk-size` setting."""
    return int(parse_bytes(dask.config.get("array.chunk-size")))


def _resolve_axis(axis: AxisName, ndim: int, header: fits.Header | None) -> int:
    """The numpy index of an axis given by index or by the start of its CTYPE.

    A name matches an axis whose CTYPE starts with it, case aside, so "RA"
    matches "RA---SIN". NumPy axis `a` is FITS axis `ndim - a`.
    """
    if isinstance(axis, int):
        if not -ndim <= axis < ndim:
            msg = f"Axis {axis} is out of range for {ndim} axes"
            raise ValueError(msg)
        return axis % ndim
    ctypes = [
        str((header or {}).get(f"CTYPE{ndim - a}", "")).upper() for a in range(ndim)
    ]
    matches = [a for a, ctype in enumerate(ctypes) if ctype.startswith(axis.upper())]
    if len(matches) != 1:
        msg = f"Axis {axis!r} matches {len(matches)} of the CTYPEs {ctypes}"
        raise ValueError(msg)
    return matches[0]


def _resolve_axes(
    axes: Sequence[AxisName], ndim: int, header: fits.Header | None = None
) -> tuple[int, ...]:
    """The numpy indices of axes given by index or CTYPE."""
    return tuple(_resolve_axis(axis, ndim, header) for axis in axes)


def _ctype_name(header: fits.Header | None, fits_axis: int) -> str:
    """An axis's CTYPE without its projection, lowercased: "RA---SIN" gives "ra"."""
    ctype = str((header or {}).get(f"CTYPE{fits_axis}", "")).strip()
    return re.split(r"-{1,4}", ctype, maxsplit=1)[0].lower()


def _name_axes(header: fits.Header | None, ndim: int) -> tuple[str, ...]:
    """Name each numpy axis from its CTYPE, as dimension names.

    An array with fewer axes than the header, its length-1 axes squeezed out,
    is named from the header's other axes. Axes without a CTYPE, or sharing a
    name, are named "axisN" after their FITS axis number.
    """
    fits_axes = list(range(ndim, 0, -1))
    naxis = int(header.get("NAXIS", ndim)) if header is not None else ndim
    if header is not None and naxis > ndim:
        kept = [a for a in range(naxis, 0, -1) if header.get(f"NAXIS{a}") != 1]
        fits_axes = kept if len(kept) == ndim else fits_axes
    found = [_ctype_name(header, axis) for axis in fits_axes]
    return tuple(
        name if name and found.count(name) == 1 else f"axis{axis}"
        for axis, name in zip(fits_axes, found, strict=True)
    )


def choose_chunks(
    shape: tuple[int, ...],
    dtype: DTypeLike,
    target_bytes: int | None = None,
    whole_axes: Sequence[int] = (),
    tile_shape: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Choose a chunk shape whose blocks read in as few runs of bytes as possible.

    Axes fill from the last, which varies fastest on disk, until a block would
    pass `target_bytes`: the axis where that happens is split and every axis
    before it gets 1. A block is then a single run of bytes, or, with
    `whole_axes`, one run per index of those axes.

    Args:
        shape (tuple[int, ...]): Shape of the array.
        dtype (DTypeLike): Dtype of its values.
        target_bytes (int | None, optional): Bytes a block should hold.
            Defaults to dask's `array.chunk-size`.
        whole_axes (Sequence[int], optional): Axes never split, whatever the
            block size, such as the spectral axis. Defaults to ().
        tile_shape (tuple[int, ...] | None, optional): Compression tile shape;
            split axes are rounded to whole tiles. Defaults to None.

    Returns:
        tuple[int, ...]: Size of a chunk along each axis.
    """
    target = _read_chunk_target() if target_bytes is None else target_bytes
    whole = set(whole_axes)
    whole_values = math.prod(shape[a] for a in whole)
    budget = max(1, target // (np.dtype(dtype).itemsize * whole_values))
    chunks = list(shape)
    for axis in reversed(range(len(shape))):
        if axis in whole:
            continue
        if shape[axis] <= budget:
            budget //= shape[axis]
            continue
        chunks[axis] = max(1, budget)
        budget = 1
    if tile_shape is None:
        return tuple(chunks)
    return tuple(
        size if size == full else max(tile, size - size % tile)
        for size, full, tile in zip(chunks, shape, tile_shape, strict=True)
    )


def _normalize_with_dask(
    spec: ChunkSpec, shape: tuple[int, ...], dtype: DTypeLike
) -> tuple[tuple[int, ...], ...]:
    """Explicit chunks from dask's `normalize_chunks`, with dafits' chunk target."""
    return da.core.normalize_chunks(
        spec, shape, dtype=np.dtype(dtype), limit=_read_chunk_target()
    )


def _normalize_chunk_spec(
    spec: ChunkSpec,
    shape: tuple[int, ...],
    dtype: DTypeLike,
    header: fits.Header | None = None,
    whole_axes: Sequence[AxisName] = (),
    tile_shape: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """The explicit chunks dask wants, from a chunk spec.

    "auto" uses `choose_chunks`. Anything else goes to dask's own
    `normalize_chunks`, after any axis names in a dict are resolved.
    """
    axes = _resolve_axes(whole_axes, len(shape), header)
    if spec == "auto":
        spec = choose_chunks(shape, dtype, whole_axes=axes, tile_shape=tile_shape)
    if isinstance(spec, Mapping):
        resolved: dict[AxisName, AxisChunks] = dict.fromkeys(axes, -1)
        for axis, size in spec.items():
            resolved[_resolve_axis(axis, len(shape), header)] = size
        return _normalize_with_dask(resolved, shape, dtype)
    return _normalize_with_dask(spec, shape, dtype)
