"""Copying images between FITS and zarr, the FITS header kept in the store.

Zarr keeps each chunk on its own, so a region costs only the chunks it
touches, where a FITS image read across its fast axis costs every row in
between. A store written here carries the FITS header as a string in its
`fits_header` attribute, so the WCS survives the trip back.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import dask.array as da
import numpy as np
from astropy.io import fits
from dask.delayed import Delayed

import zarr
from dafits.axes import name_axes
from dafits.chunks import AxisName, ChunkSpec, normalize_chunk_spec
from dafits.convenience import open as open_fits
from dafits.convenience import writeto
from dafits.graph import store_blocks


def is_aligned(chunks: tuple[tuple[int, ...], ...], unit: tuple[int, ...]) -> bool:
    """Check whether every dask block covers whole units, such as zarr shards."""
    return all(
        all(size % step == 0 for size in axis[:-1])
        for axis, step in zip(chunks, unit, strict=True)
    )


def align_to_units(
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


def choose_store_chunks(array: da.Array) -> tuple[int, ...]:
    """Choose zarr chunks from a dask array's own, as `dask.array.to_zarr` does.

    The largest block on each axis, at least 1, since zarr rejects 0.
    """
    return tuple(max(1, *axis) for axis in array.chunks)


def find_write_unit(
    chunks: tuple[int, ...], shards: tuple[int, ...] | None
) -> tuple[int, ...]:
    """Find what one write task must own: a shard, or a chunk without shards.

    Two tasks writing chunks of one shard would race over its single file.
    """
    return chunks if shards is None else shards


def create_store_array(
    store: Any,
    name: str | None,
    array: da.Array,
    *,
    header: fits.Header | None,
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None,
    compressors: Any,
    overwrite: bool,
    storage_options: Mapping[str, Any] | None,
) -> Any:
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
        dimension_names=name_axes(header, array.ndim) if header is not None else None,
        overwrite=overwrite,
        storage_options=None if storage_options is None else dict(storage_options),
    )


def prepare_source(
    array: da.Array,
    chunks: tuple[int, ...] | None,
    shards: tuple[int, ...] | None,
) -> tuple[da.Array, tuple[int, ...]]:
    """Rechunk a dask array, if needed, so each block covers whole write units.

    Returns:
        tuple[da.Array, tuple[int, ...]]: The array to store, and its zarr chunks.
    """
    if any(math.isnan(size) for size in array.shape):
        msg = "Dask arrays of unknown shape cannot be written: call compute_chunk_sizes() first"
        raise ValueError(msg)
    store_chunks = chunks or choose_store_chunks(array)
    unit = find_write_unit(store_chunks, shards)
    if not is_aligned(array.chunks, unit):
        aligned = align_to_units(array.chunks, unit, tuple(array.shape))
        msg = (
            f"Rechunking from blocks of {tuple(max(axis) for axis in array.chunks)} "
            f"to {aligned}, whole numbers of the {unit} zarr writes, so no two "
            "tasks write one file. Chunk the array that way to avoid it."
        )
        warnings.warn(msg, stacklevel=3)
        array = array.rechunk(aligned)
    return array, store_chunks


def write_zarr_group(
    store: Any,
    arrays: Mapping[str, da.Array],
    *,
    headers: Mapping[str, fits.Header] | None = None,
    chunks: Mapping[str, tuple[int, ...]] | None = None,
    shards: Mapping[str, tuple[int, ...]] | None = None,
    compressors: Any = "auto",
    overwrite: bool = False,
    storage_options: Mapping[str, Any] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Write dask arrays into one zarr group, in a single dask computation.

    One computation for them all, rather than one per array, so arrays that
    share upstream tasks compute those once.

    Args:
        store (Any): Path, URL or zarr store of the group.
        arrays (Mapping[str, da.Array]): Arrays by name.
        headers (Mapping[str, fits.Header] | None, optional): FITS headers by
            array name. Defaults to None.
        chunks (Mapping[str, tuple[int, ...]] | None, optional): Zarr chunks
            by array name. Others take their largest dask block. Defaults to None.
        shards (Mapping[str, tuple[int, ...]] | None, optional): Zarr shards by
            array name, each a whole number of chunks. Defaults to None.
        compressors (Any, optional): Zarr compressors, for every array.
            Defaults to "auto", zarr's default.
        overwrite (bool, optional): Replace existing arrays. Defaults to False.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
            for a URL. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    headers, chunks, shards = headers or {}, chunks or {}, shards or {}
    sources: list[Any] = []
    sinks: list[Any] = []
    for name, array in arrays.items():
        source, store_chunks = prepare_source(array, chunks.get(name), shards.get(name))
        sources.append(source)
        sinks.append(
            create_store_array(
                store,
                name,
                source,
                header=headers.get(name),
                chunks=store_chunks,
                shards=shards.get(name),
                compressors=compressors,
                overwrite=overwrite,
                storage_options=storage_options,
            )
        )
    return store_blocks(sources, sinks, compute=compute)


def to_zarr(
    array: da.Array,
    store: Any,
    *,
    header: fits.Header | None = None,
    name: str | None = None,
    chunks: tuple[int, ...] | None = None,
    shards: tuple[int, ...] | None = None,
    compressors: Any = "auto",
    overwrite: bool = False,
    storage_options: Mapping[str, Any] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Write a dask array to a zarr array, with its FITS header.

    Each dask block must cover whole shards, or whole chunks without shards,
    so that no two tasks write the same file. The array is rechunked to the
    shard or chunk shape if it does not.

    Args:
        array (da.Array): Data to write.
        store (Any): Path, URL or zarr store.
        header (fits.Header | None, optional): FITS header to keep with it.
            Its CTYPEs name the dimensions. Defaults to None.
        name (str | None, optional): Array name within a group. Defaults to
            None, the store's root.
        chunks (tuple[int, ...] | None, optional): Zarr chunk shape. Defaults
            to the largest dask block.
        shards (tuple[int, ...] | None, optional): Zarr shard shape, a whole
            number of chunks. Defaults to None, a file per chunk.
        compressors (Any, optional): Zarr compressors. Defaults to "auto".
        overwrite (bool, optional): Replace an existing array. Defaults to False.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
            for a URL. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    source, store_chunks = prepare_source(array, chunks, shards)
    sink = create_store_array(
        store,
        name,
        source,
        header=header,
        chunks=store_chunks,
        shards=shards,
        compressors=compressors,
        overwrite=overwrite,
        storage_options=storage_options,
    )
    return store_blocks([source], [sink], compute=compute)


def read_zarr(
    store: Any,
    *,
    name: str | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> tuple[da.Array, fits.Header | None]:
    """Lazily read a zarr array at its stored chunks, with any FITS header it carries.

    Args:
        store (Any): Path, URL or zarr store.
        name (str | None, optional): Array name within a group. Defaults to
            None, the store's root.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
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


def fits_to_zarr(
    fits_path: str | os.PathLike[str],
    store: Any,
    *,
    ext: int | str | tuple[str, int] = 0,
    chunks: ChunkSpec = "auto",
    shards: ChunkSpec = None,
    whole_axes: Sequence[AxisName] = (),
    compressors: Any = "auto",
    overwrite: bool = False,
    storage_options: Mapping[str, Any] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Copy a FITS image into a zarr array, a shard per task, header included.

    The image is read in blocks of whole shards, or whole chunks without
    shards, so memory per task stays near one shard.

    Args:
        fits_path (str | os.PathLike[str]): FITS file, a path or URL.
        store (Any): Path, URL or zarr store to write.
        ext (int | str | tuple[str, int], optional): HDU of the image.
            Defaults to 0.
        chunks (ChunkSpec, optional): Zarr chunks, as dafits.open takes them,
            axis names included. Defaults to "auto".
        shards (ChunkSpec, optional): Zarr shards, likewise, each a whole
            number of chunks. Defaults to None, a file per chunk.
        whole_axes (Sequence[AxisName], optional): Axes never split, such as
            "FREQ". Defaults to ().
        compressors (Any, optional): Zarr compressors. Defaults to "auto".
        overwrite (bool, optional): Replace an existing store. Defaults to False.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
            for both URLs. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    options = {} if storage_options is None else dict(storage_options)
    with open_fits(fits_path, fsspec_kwargs=options) as hdul:
        hdu = hdul[ext]
        header = hdu.header.copy()
        shape = tuple(hdu.data.shape)
        dtype = np.dtype(hdu.data.dtype)
        store_chunks = tuple(
            max(axis)
            for axis in normalize_chunk_spec(
                chunks, shape, dtype, header=header, whole_axes=whole_axes
            )
        )
        store_shards = None
        if shards is not None:
            store_shards = tuple(
                max(axis)
                for axis in normalize_chunk_spec(
                    shards, shape, dtype, header=header, whole_axes=whole_axes
                )
            )
        unit = find_write_unit(store_chunks, store_shards)
    with open_fits(fits_path, fsspec_kwargs=options, chunks=unit) as hdul:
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
    store: Any,
    fits_path: str | os.PathLike[str],
    *,
    name: str | None = None,
    overwrite: bool = False,
    storage_options: Mapping[str, Any] | None = None,
    compute: bool = True,
) -> Delayed | None:
    """Write a zarr array to a FITS file, with the header it carries.

    Args:
        store (Any): Path, URL or zarr store.
        fits_path (str | os.PathLike[str]): FITS file to write.
        name (str | None, optional): Array name within a group. Defaults to None.
        overwrite (bool, optional): Replace an existing file. Defaults to False.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
            for a URL. Defaults to None.
        compute (bool, optional): Write now, or return a `Delayed`. Defaults
            to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    data, header = read_zarr(store, name=name, storage_options=storage_options)
    return writeto(fits_path, data, header, overwrite=overwrite, compute=compute)
