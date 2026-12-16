"""Building dask graphs that read and write FITS data, one task per block."""

from __future__ import annotations

import dataclasses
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


def read_fancy_region(location: DataLocation, index: Any) -> NDArray[Any]:
    """Read a region whose index holds integer or boolean arrays.

    The bounding box of each array is read, then indexed in memory, which
    gives what numpy would.
    """
    key = index if isinstance(index, tuple) else (index,)
    if Ellipsis in key:
        at = key.index(Ellipsis)
        fill = (slice(None),) * (location.ndim - len(key) + 1)
        key = key[:at] + fill + key[at + 1 :]
    key = key + (slice(None),) * (location.ndim - len(key))
    box: list[Any] = []
    within: list[Any] = []
    for item, size in zip(key, location.shape, strict=True):
        if isinstance(item, slice):
            box.append(item)
            within.append(slice(None))
        elif isinstance(item, (list, np.ndarray)):
            values = np.asarray(item)
            if values.dtype == np.bool_:
                values = np.flatnonzero(values)
            values = values % size if size else values
            low = int(np.min(values)) if values.size else 0
            high = int(np.max(values)) + 1 if values.size else 0
            box.append(slice(low, high))
            within.append(values - low)
        else:
            position = int(item) % size
            box.append(slice(position, position + 1))
            within.append(0)
    return read_region(location, tuple(box))[tuple(within)]


@dataclasses.dataclass(frozen=True)
class RegionReader:
    """An image on disk that dask slices like an array, reading only what is asked.

    Dask fuses slices taken from a block into the read of that block, so
    `data[k].compute()` reads plane k and not the block around it.
    """

    location: DataLocation
    """Where the image lies"""

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the image"""
        return self.location.shape

    @property
    def dtype(self) -> np.dtype[Any]:
        """Dtype of its values"""
        return np.dtype(self.location.dtype)

    @property
    def ndim(self) -> int:
        """Number of axes"""
        return self.location.ndim

    def __getitem__(self, index: Any) -> NDArray[Any]:
        """Read a region."""
        key = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, (list, np.ndarray)) for item in key):
            return read_fancy_region(self.location, index)
        return read_region(self.location, index)


def build_dask_array(
    location: DataLocation, chunks: tuple[tuple[int, ...], ...]
) -> da.Array:
    """Build a dask array whose tasks each read one block of an image.

    Each task carries only the location and its bounds, never data, so the
    graph is small to build, pickle and send to a cluster. Slices of a block
    are fused into its read. Task names come from the file's identity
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
    # fancy=False would stop dask fusing slices into the read: its slice
    # fusion skips getter_nofancy tasks unless the index is fancy
    return da.from_array(
        RegionReader(location),
        chunks=chunks,
        name=name,
        asarray=False,
        inline_array=True,
        meta=np.empty((0,) * location.ndim, dtype=location.dtype),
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
