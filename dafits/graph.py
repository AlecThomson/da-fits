"""Building dask graphs that read and write FITS data, one task per block."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import dask.array as da
import numpy as np
from dask.base import compute as compute_all
from dask.base import tokenize
from dask.delayed import Delayed, delayed
from numpy.typing import NDArray

from dafits.core import DataLocation, read_region
from dafits.core.files import fingerprint_file


def read_block(
    location: DataLocation, block_info: dict[Any, Any] | None = None
) -> NDArray[Any]:
    """Read the block of an image that dask's `block_info` places."""
    if block_info is None:
        msg = "read_block is called by dask.array.map_blocks, which passes block_info"
        raise ValueError(msg)
    bounds = block_info[None]["array-location"]
    return read_region(location, tuple(slice(start, stop) for start, stop in bounds))


def build_dask_array(
    location: DataLocation, chunks: tuple[tuple[int, ...], ...]
) -> da.Array:
    """Build a dask array whose tasks each read one block of an image.

    One graph layer however many blocks, and each task carries only the
    location and its bounds, never data, so the graph is small to build,
    pickle and send to a cluster. Task names come from the file's identity
    (inode, size and modification time, or the remote equivalents), so two
    reads of an unchanged file share their tasks, and a rewritten file gets
    new ones.

    Args:
        location (DataLocation): The image, from `dafits.core.locate`.
        chunks (tuple[tuple[int, ...], ...]): Explicit chunks, as from
            `dafits.chunks.normalize_chunk_spec`.

    Returns:
        da.Array: The lazy image.
    """
    identity = fingerprint_file(location.path, dict(location.storage_options))
    name = f"read-fits-{tokenize(location, identity, chunks)}"
    return da.map_blocks(
        read_block,
        location=location,
        chunks=chunks,
        dtype=np.dtype(location.dtype),
        meta=np.empty((0,) * location.ndim, dtype=location.dtype),
        name=name,
    )


def finish_stores(_stored: Any) -> None:
    """Stand for a set of stores as one task, once they are all done."""


def store_blocks(
    sources: Sequence[Any], targets: Sequence[Any], *, compute: bool
) -> Delayed | None:
    """Store dask arrays into targets in one computation, without a lock.

    Each target takes `target[region] = block` from many tasks at once, so
    it must be safe to write to in parallel.

    Returns:
        Delayed | None: None once written, or a single `Delayed` for the
        stores when `compute` is False.
    """
    if not sources:
        return None
    stored = da.store(list(sources), list(targets), lock=False, compute=False)
    if compute:
        compute_all(stored)
        return None
    return delayed(finish_stores, pure=False)(stored)
