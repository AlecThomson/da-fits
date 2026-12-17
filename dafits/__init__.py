"""astropy.io.fits with dask arrays for image data.

`open`, `getdata` and the rest take astropy's arguments and return astropy's
objects. `dafits.core` holds the building blocks, which need no dask.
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
from dafits.hdulist import HDUList
from dafits.mirror import append, fitsopen, getdata, open, writeto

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
