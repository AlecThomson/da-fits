"""The building blocks of dafits, without dask: where an image's data lie, and
reading and writing regions of it by byte offset.

`dafits` is built on these, and they suit any other way of running tasks
(threads, processes, `concurrent.futures`) just as well.
"""

from __future__ import annotations

from dafits.core.codecs import lock_codec
from dafits.core.create import append_image, build_image_header, create
from dafits.core.location import DataLocation, locate, locate_in_hdulist
from dafits.core.regions import read_region, write_region
from dafits.core.target import FitsTarget

__all__ = [
    "DataLocation",
    "FitsTarget",
    "append_image",
    "build_image_header",
    "create",
    "locate",
    "locate_in_hdulist",
    "lock_codec",
    "read_region",
    "write_region",
]
