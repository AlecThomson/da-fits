"""Copying images between FITS and zarr.

The FITS header is kept as a string in the store's `fits_header` attribute,
so the WCS survives the trip back.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
from astropy.io import fits
from dask.delayed import Delayed
from numpy.typing import DTypeLike

import zarr
from dafits.chunks import AxisName, ChunkSpec, _name_axes, _normalize_chunk_spec
from dafits.core import Ext
from dafits.hdulist import _check_known_shape, _store_blocks
from dafits.mirror import open as open_fits
from dafits.mirror import writeto

if TYPE_CHECKING:
    from zarr.core.array import CompressorsLike
    from zarr.storage import StoreLike


def _align_to_units(
    chunks: tuple[tuple[int, ...], ...],
    unit: tuple[int, ...],
    shape: tuple[int, ...],
) -> tuple[int, ...]:
    """Round each axis's largest block to the nearest whole number of units.

    Rechunking to blocks near the old ones keeps the rechunk graph close to
    the number of blocks; rechunking to the unit itself can multiply it many
    times over when the unit is small.
    """
    return tuple(
        min(size, max(1, round(max(axis) / step)) * step)
        for axis, step, size in zip(chunks, unit, shape, strict=True)
    )


def _create_store_array(
    store: StoreLike,
    name: str | None,
    array: da.Array,
    header: fits.Header | None,
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None,
    compressors: CompressorsLike,
    overwrite: bool,
    storage_options: Mapping[str, object] | None,
) -> zarr.Array:
    """Create a zarr array to hold a dask array, its header in the attributes."""
    # The key rm-lite's stores use, so they read here and back
    attributes = {} if header is None else {"fits_header": header.tostring()}
    return zarr.create_array(
        store=store,
        name=name,
        shape=array.shape,
        dtype=np.dtype(array.dtype).newbyteorder("="),
        chunks=chunks,
        shards=shards,
        compressors=compressors,
        attributes=attributes,
        dimension_names=None if header is None else _name_axes(header, array.ndim),
        overwrite=overwrite,
        storage_options=None if storage_options is None else dict(storage_options),
    )


def _prepare_source(
    array: da.Array,
    chunks: tuple[int, ...] | None,
    shards: tuple[int, ...] | None,
) -> tuple[da.Array, tuple[int, ...]]:
    """Rechunk a dask array, if needed, so each block covers whole write units.

    A write unit is a shard, or a chunk without shards: two tasks writing
    chunks of one shard would race over its single file. Zarr chunks default
    to the largest block on each axis, as `dask.array.to_zarr` chooses them.

    Returns:
        tuple[da.Array, tuple[int, ...]]: The array to store, and its zarr chunks.
    """
    _check_known_shape(array)
    store_chunks = chunks or tuple(max(1, *axis) for axis in array.chunks)
    unit = shards or store_chunks
    aligned = all(
        size % step == 0
        for axis, step in zip(array.chunks, unit, strict=True)
        for size in axis[:-1]
    )
    if aligned:
        return array, store_chunks
    target = _align_to_units(array.chunks, unit, tuple(array.shape))
    msg = (
        f"Rechunking from blocks of {tuple(max(axis) for axis in array.chunks)} "
        f"to {target}, whole numbers of the {unit} zarr writes, so no two "
        "tasks write one file. Chunk the array that way to avoid it."
    )
    warnings.warn(msg, stacklevel=3)
    return da.rechunk(array, target), store_chunks


def write_zarr_group(
    store: StoreLike,
    arrays: Mapping[str, da.Array],
    headers: Mapping[str, fits.Header] | None = None,
    chunks: Mapping[str, tuple[int, ...]] | None = None,
    shards: Mapping[str, tuple[int, ...]] | None = None,
    compressors: CompressorsLike = "auto",
    overwrite: bool = False,
    storage_options: Mapping[str, object] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Write dask arrays into one zarr group, in a single dask computation.

    One computation for them all, rather than one per array, so arrays that
    share upstream tasks compute those once.

    Args:
        store (StoreLike): Path, URL or zarr store of the group.
        arrays (Mapping[str, da.Array]): Arrays by name.
        headers (Mapping[str, fits.Header] | None, optional): FITS headers by
            array name. Defaults to None.
        chunks (Mapping[str, tuple[int, ...]] | None, optional): Zarr chunks
            by array name. Others take their largest dask block. Defaults to None.
        shards (Mapping[str, tuple[int, ...]] | None, optional): Zarr shards by
            array name, each a whole number of chunks. Defaults to None.
        compressors (CompressorsLike, optional): Zarr compressors, for every array.
            Defaults to "auto", zarr's default.
        overwrite (bool, optional): Replace existing arrays. Defaults to False.
        storage_options (Mapping[str, object] | None, optional): fsspec options
            for a URL. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    headers, chunks, shards = headers or {}, chunks or {}, shards or {}
    sources: list[da.Array] = []
    sinks: list[zarr.Array] = []
    for name, array in arrays.items():
        source, store_chunks = _prepare_source(
            array, chunks.get(name), shards.get(name)
        )
        sources.append(source)
        sinks.append(
            _create_store_array(
                store,
                name,
                source,
                headers.get(name),
                store_chunks,
                shards.get(name),
                compressors,
                overwrite,
                storage_options,
            )
        )
    return _store_blocks(sources, sinks, compute=compute)


def to_zarr(
    array: da.Array,
    store: StoreLike,
    header: fits.Header | None = None,
    name: str | None = None,
    chunks: tuple[int, ...] | None = None,
    shards: tuple[int, ...] | None = None,
    compressors: CompressorsLike = "auto",
    overwrite: bool = False,
    storage_options: Mapping[str, object] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Write a dask array to a zarr array, with its FITS header.

    Each dask block must cover whole shards, or whole chunks without shards,
    so that no two tasks write the same file. The array is rechunked to the
    shard or chunk shape if it does not.

    Args:
        array (da.Array): Data to write.
        store (StoreLike): Path, URL or zarr store.
        header (fits.Header | None, optional): FITS header to keep with it.
            Its CTYPEs name the dimensions. Defaults to None.
        name (str | None, optional): Array name within a group. Defaults to
            None, the store's root.
        chunks (tuple[int, ...] | None, optional): Zarr chunk shape. Defaults
            to the largest dask block.
        shards (tuple[int, ...] | None, optional): Zarr shard shape, a whole
            number of chunks. Defaults to None, a file per chunk.
        compressors (CompressorsLike, optional): Zarr compressors. Defaults to "auto".
        overwrite (bool, optional): Replace an existing array. Defaults to False.
        storage_options (Mapping[str, object] | None, optional): fsspec options
            for a URL. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    source, store_chunks = _prepare_source(array, chunks, shards)
    sink = _create_store_array(
        store,
        name,
        source,
        header,
        store_chunks,
        shards,
        compressors,
        overwrite,
        storage_options,
    )
    return _store_blocks([source], [sink], compute=compute)


def read_zarr(
    store: StoreLike,
    name: str | None = None,
    storage_options: Mapping[str, object] | None = None,
) -> tuple[da.Array, fits.Header | None]:
    """Lazily read a zarr array at its stored chunks, with any FITS header it carries.

    Args:
        store (StoreLike): Path, URL or zarr store.
        name (str | None, optional): Array name within a group. Defaults to
            None, the store's root.
        storage_options (Mapping[str, object] | None, optional): fsspec options
            for a URL. Defaults to None.

    Returns:
        tuple[da.Array, fits.Header | None]: The data, and the header if the
        store has one.
    """
    array = zarr.open_array(
        store,
        mode="r",
        path=name or "",
        storage_options=None if storage_options is None else dict(storage_options),
    )
    stored = array.attrs.get("fits_header")
    header = None if stored is None else fits.Header.fromstring(str(stored))
    return da.from_zarr(array), header


def choose_store_layout(
    shape: tuple[int, ...],
    dtype: DTypeLike,
    chunk_bytes: int,
    shard_bytes: int,
    whole_axes: Sequence[int] = (),
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Zarr chunks and shards for an image: square tiles, in shards of whole rows.

    A zarr store keeps each chunk separately, so a tile reads a region more
    cheaply than the full-width band a FITS file is read in. The tile is the
    squarest of `chunk_bytes` across the image plane, the last two axes longer
    than 1 outside `whole_axes`, spread evenly over the width so that no thin
    tile is left at its edge. Axes in `whole_axes` are never split, and any
    other axis is chunked by 1.

    A shard is a run of whole rows of tiles, so fine chunks do not mean a file
    each. `fits_to_zarr` reads a shard per task, so a shard holds at most
    `shard_bytes`, and a tile is never taller than a shard.

    Args:
        shape (tuple[int, ...]): Shape of the image.
        dtype (DTypeLike): Dtype of its values.
        chunk_bytes (int): Bytes a chunk should hold at most.
        shard_bytes (int): Bytes a shard should hold at most.
        whole_axes (Sequence[int], optional): Axes never split, such as the
            spectral axis. Defaults to ().

    Returns:
        tuple[tuple[int, ...], tuple[int, ...]]: The chunk and shard shapes.

    Raises:
        ValueError: Raised if fewer than two axes are left to tile.
    """
    whole = set(whole_axes)
    plane = [a for a, size in enumerate(shape) if a not in whole and size > 1][-2:]
    if len(plane) != 2:
        msg = f"No image plane to tile in shape {shape} with whole axes {whole_axes}."
        raise ValueError(msg)
    y_axis, x_axis = plane
    ny, nx = shape[y_axis], shape[x_axis]
    pixel_bytes = np.dtype(dtype).itemsize * math.prod(shape[a] for a in whole)
    area = min(ny * nx, max(1, chunk_bytes // pixel_bytes))
    band_rows = min(ny, max(1, shard_bytes // (pixel_bytes * nx)))

    rows = max(1, min(band_rows, math.isqrt(area)))
    cols = min(nx, max(1, area // rows))
    # zarr stores a partial edge chunk at its full width, so spread the width
    cols = math.ceil(nx / math.ceil(nx / cols))
    # The area the evening-up freed goes back to rows: fewer chunks, same memory
    rows = max(1, min(band_rows, area // cols))
    shard_rows = band_rows - band_rows % rows

    chunks = [shape[a] if a in whole else 1 for a in range(len(shape))]
    shards = list(chunks)
    chunks[y_axis], chunks[x_axis] = rows, cols
    shards[y_axis], shards[x_axis] = shard_rows, math.ceil(nx / cols) * cols
    return tuple(chunks), tuple(shards)


def _choose_store_shape(
    spec: ChunkSpec,
    shape: tuple[int, ...],
    dtype: DTypeLike,
    header: fits.Header,
    whole_axes: Sequence[AxisName],
) -> tuple[int, ...]:
    """The zarr chunk or shard shape a chunk spec gives: its largest block per axis."""
    blocks = _normalize_chunk_spec(spec, shape, dtype, header, whole_axes)
    return tuple(max(axis) for axis in blocks)


def fits_to_zarr(
    fits_path: str | os.PathLike[str],
    store: StoreLike,
    ext: Ext = 0,
    chunks: ChunkSpec = "auto",
    shards: ChunkSpec = None,
    whole_axes: Sequence[AxisName] = (),
    compressors: CompressorsLike = "auto",
    overwrite: bool = False,
    storage_options: Mapping[str, object] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Copy a FITS image into a zarr array, a shard per task, header included.

    The image is read in blocks of whole shards, or whole chunks without
    shards, so memory per task stays near one shard.

    Args:
        fits_path (str | os.PathLike[str]): FITS file, a path or URL.
        store (StoreLike): Path, URL or zarr store to write.
        ext (Ext, optional): HDU of the image.
            Defaults to 0.
        chunks (ChunkSpec, optional): Zarr chunks, as dafits.open takes them,
            axis names included. Defaults to "auto".
        shards (ChunkSpec, optional): Zarr shards, likewise, rounded up to
            whole chunks. Defaults to None, a file per chunk.
        whole_axes (Sequence[AxisName], optional): Axes never split, such as
            "FREQ". Defaults to ().
        compressors (CompressorsLike, optional): Zarr compressors. Defaults to "auto".
        overwrite (bool, optional): Replace an existing store. Defaults to False.
        storage_options (Mapping[str, object] | None, optional): fsspec options
            for both URLs. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    options = dict(storage_options or {})
    with open_fits(fits_path, fsspec_kwargs=options) as hdul:
        header = hdul[ext].header.copy()
        shape, dtype = tuple(hdul[ext].data.shape), hdul[ext].data.dtype
    store_chunks = _choose_store_shape(chunks, shape, dtype, header, whole_axes)
    store_shards = None
    if shards is not None:
        # Clipped to the image, a shard can stop part of the way into a chunk,
        # and zarr wants whole chunks
        clipped = _choose_store_shape(shards, shape, dtype, header, whole_axes)
        store_shards = tuple(
            math.ceil(shard / chunk) * chunk
            for shard, chunk in zip(clipped, store_chunks, strict=True)
        )
    with open_fits(
        fits_path, fsspec_kwargs=options, chunks=store_shards or store_chunks
    ) as hdul:
        data = hdul[ext].data
    return to_zarr(
        data,
        store,
        header=header,
        chunks=store_chunks,
        shards=store_shards,
        compressors=compressors,
        overwrite=overwrite,
        storage_options=storage_options,
        compute=compute,
    )


def zarr_to_fits(
    store: StoreLike,
    fits_path: str | os.PathLike[str],
    name: str | None = None,
    overwrite: bool = False,
    storage_options: Mapping[str, object] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Write a zarr array to a FITS file, with the header it carries.

    Args:
        store (StoreLike): Path, URL or zarr store.
        fits_path (str | os.PathLike[str]): FITS file to write.
        name (str | None, optional): Array name within a group. Defaults to None.
        overwrite (bool, optional): Replace an existing file. Defaults to False.
        storage_options (Mapping[str, object] | None, optional): fsspec options
            for a URL. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    data, header = read_zarr(store, name=name, storage_options=storage_options)
    return writeto(fits_path, data, header, overwrite=overwrite, compute=compute)
