"""Running astropy's tile codecs from parallel threads."""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Generator


@functools.cache
def hcompress_lock() -> threading.Lock:
    """The lock this process holds while astropy runs HCOMPRESS_1.

    cfitsio's HCompress code keeps its state in C globals, and astropy releases
    the GIL around it, so two threads running it at once corrupt each other's
    tiles. The other codecs are safe to run in parallel.
    """
    return threading.Lock()


@contextlib.contextmanager
def lock_codec(compression_type: str | None) -> Generator[None]:
    """Hold `hcompress_lock` if the codec is HCOMPRESS_1, otherwise do nothing.

    Args:
        compression_type (str | None): The ZCMPTYPE of the data, or None if
            they are not compressed.
    """
    if compression_type != "HCOMPRESS_1":
        yield
        return
    with hcompress_lock():
        yield
