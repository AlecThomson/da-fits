"""Choosing dask chunks that suit how FITS lays data out on disk."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import dask
import dask.array as da
import numpy as np
from astropy.io import fits
from dask.utils import parse_bytes
from numpy.typing import DTypeLike

AxisName = int | str
"""An axis by numpy index, or by the start of its CTYPE, such as "FREQ" or "RA\""""

ChunkSpec = Any
"""Anything dask.array accepts as chunks, "auto", or a dict keyed by AxisName"""


def read_chunk_target() -> int:
    """Read the bytes a chunk should hold from dask's `array.chunk-size` setting."""
    return int(parse_bytes(dask.config.get("array.chunk-size")))


def resolve_axes(
    axes: Sequence[AxisName], ndim: int, header: fits.Header | None = None
) -> tuple[int, ...]:
    """Turn axes given by index or CTYPE into numpy axis indices.

    A name matches an axis whose CTYPE starts with it, case aside, so "FREQ"
    matches "FREQ" and "RA" matches "RA---SIN". NumPy axis `a` is FITS axis
    `ndim - a`.

    Raises:
        ValueError: Raised for a name no axis matches, or an index out of range.
    """
    resolved = []
    for axis in axes:
        if isinstance(axis, str):
            ctypes = {
                index: str((header or {}).get(f"CTYPE{ndim - index}", "")).upper()
                for index in range(ndim)
            }
            matches = [
                i for i, ctype in ctypes.items() if ctype.startswith(axis.upper())
            ]
            if len(matches) != 1:
                msg = f"Axis {axis!r} matches {len(matches)} of the CTYPEs {list(ctypes.values())}"
                raise ValueError(msg)
            resolved.append(matches[0])
            continue
        if not -ndim <= axis < ndim:
            msg = f"Axis {axis} is out of range for {ndim} axes"
            raise ValueError(msg)
        resolved.append(axis % ndim)
    return tuple(resolved)


def choose_chunks(
    shape: tuple[int, ...],
    dtype: DTypeLike,
    *,
    target_bytes: int | None = None,
    whole_axes: Sequence[int] = (),
    tile_shape: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Choose a chunk shape whose blocks read in as few runs of bytes as possible.

    Axes fill from the last, which varies fastest on disk, until a block would
    pass `target_bytes`: the axis where that happens is split and every axis
    before it gets 1. A block is then a single run of bytes, or, with
    `whole_axes`, one run per index of those axes.

    `whole_axes` are never split, whatever that costs: use them for an axis
    the work needs whole, such as the spectrum of each pixel.

    Args:
        shape (tuple[int, ...]): Shape of the array.
        dtype (DTypeLike): Dtype of its values.
        target_bytes (int | None, optional): Bytes a block should hold.
            Defaults to dask's `array.chunk-size`.
        whole_axes (Sequence[int], optional): Axes never split. Defaults to ().
        tile_shape (tuple[int, ...] | None, optional): Compression tile shape;
            split axes are rounded to whole tiles. Defaults to None.

    Returns:
        tuple[int, ...]: Size of a chunk along each axis.
    """
    target = read_chunk_target() if target_bytes is None else target_bytes
    whole = set(whole_axes)
    budget = max(
        1, target // (np.dtype(dtype).itemsize * math.prod(shape[a] for a in whole))
    )
    chunks = list(shape)
    for axis in reversed(range(len(shape))):
        if axis in whole:
            continue
        if shape[axis] <= budget:
            budget //= shape[axis]
            continue
        chunks[axis] = max(1, budget)
        budget = 1
    if tile_shape is not None:
        for axis, (chunk, tile) in enumerate(zip(chunks, tile_shape, strict=True)):
            if chunk < shape[axis]:
                chunks[axis] = max(tile, chunk - chunk % tile)
    return tuple(chunks)


def normalize_chunk_spec(
    spec: ChunkSpec,
    shape: tuple[int, ...],
    dtype: DTypeLike,
    *,
    header: fits.Header | None = None,
    whole_axes: Sequence[AxisName] = (),
    tile_shape: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Turn a chunk spec into the explicit chunks dask wants.

    "auto" uses `choose_chunks`. Anything else is passed to dask's own
    `normalize_chunks`, after any axis names in a dict are resolved.
    """
    axes = resolve_axes(whole_axes, len(shape), header)
    if isinstance(spec, str) and spec == "auto":
        spec = choose_chunks(shape, dtype, whole_axes=axes, tile_shape=tile_shape)
    elif isinstance(spec, Mapping):
        spec = {
            resolve_axes([axis], len(shape), header)[0]: value
            for axis, value in spec.items()
        }
        spec = {**dict.fromkeys(axes, -1), **spec}
    return da.core.normalize_chunks(
        spec, shape, dtype=np.dtype(dtype), limit=read_chunk_target()
    )
