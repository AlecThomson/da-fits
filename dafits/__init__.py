"""astropy.io.fits for dask arrays: lazy, chunked FITS image reads, and
parallel writes that work under any dask scheduler.

`dafits` mirrors `astropy.io.fits`: `open`, `getdata` and the rest take the
same arguments and return astropy's own objects, with image data as dask
arrays. `dafits.core` holds the building blocks, which need no dask.
"""

from __future__ import annotations

from astropy.io.fits import (
    BinTableHDU,
    Card,
    ColDefs,
    Column,
    CompImageHDU,
    GroupsHDU,
    Header,
    ImageHDU,
    PrimaryHDU,
    TableHDU,
    getheader,
    getval,
    info,
)

from dafits._version import version as __version__
from dafits.convenience import append, fitsopen, getdata, open, writeto
from dafits.hdulist import HDUList

__all__ = [
    "BinTableHDU",
    "Card",
    "ColDefs",
    "Column",
    "CompImageHDU",
    "GroupsHDU",
    "HDUList",
    "Header",
    "ImageHDU",
    "PrimaryHDU",
    "TableHDU",
    "__version__",
    "append",
    "fitsopen",
    "getdata",
    "getheader",
    "getval",
    "info",
    "open",
    "writeto",
]
