---
file_format: mystnb
kernelspec:
  name: python3
---

# Building blocks

`dafits.core` is the layer underneath the astropy mirror, for tools that
manage their own reads and writes, such as mosaickers that write many images
into one file.

`create` lays out a file's header and leaves its data as a sparse hole, which
reads as zeros and takes no disk until written:

```{code-cell} python
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from dafits.core import create, locate, read_region, write_region

tmp = Path(tempfile.mkdtemp())
header = fits.Header()
header["CTYPE3"] = "FREQ"
location = create(tmp / "mosaic.fits", header, shape=(16, 400, 400), dtype="float32")
location
```

A `DataLocation` says where the data lie: the file, the byte offset, the
shape and the dtype on disk. `write_region` writes a block into a region of
it by byte offset, touching nothing outside the region:

```{code-cell} python
tile = np.ones((16, 200, 200), dtype=np.float32)
write_region(location, (slice(None), slice(0, 200), slice(200, 400)), tile)
```

So many processes may write regions that do not overlap at once. That holds
on local disks and Lustre, but not on NFS, whose clients cache whole pages.

`locate` finds the data of an existing file from its headers alone, and
`read_region` reads a region into memory:

```{code-cell} python
location = locate(tmp / "mosaic.fits")
plane = read_region(location, (0, slice(None), slice(None)))
plane[0, 199:202], plane[0, 199:202].sum()
```

Bytes up to `max_gap` apart are read in one go and the gap dropped, so a
strided read of nearby values costs one read rather than many. A region those
reads would mostly spend on gaps, such as a window narrower than the image, is
read through a memory map instead, which copies only the pages it touches.
Pass `memmap` to choose either way. Scaled or tile-compressed data, and gzip,
bzip2 or zip files, are read through astropy.

`out` reads a region into an array you already have, cast to its dtype as it
is copied:

```{code-cell} python
window = np.empty((16, 50, 50))
read_region(location, (slice(None), slice(175, 225), slice(175, 225)), out=window)
window[0, 23:27, 23:27]
```

`FitsTarget` lets `dask.array.store` write into a file laid out this way,
each task writing its own block. Use `lock=False`: no two blocks share bytes.

```{code-cell} python
import dask.array as da

from dafits.core import FitsTarget

stack = da.ones((16, 400, 400), chunks=(4, 400, 400), dtype=np.float32)
location = create(tmp / "stack.fits", header, shape=stack.shape, dtype=stack.dtype)
da.store(stack, FitsTarget(location), lock=False)
float(fits.getdata(tmp / "stack.fits").sum())
```

`append_image` adds an image extension to an existing file in the same way,
its data left to fill:

```{code-cell} python
from dafits.core import append_image

weights = append_image(tmp / "mosaic.fits", shape=(400, 400), dtype="float32")
write_region(weights, (slice(None), slice(None)), np.full((400, 400), 0.5, np.float32))
```

The file stays a normal FITS file throughout, so astropy can add to it, for
example a table of beams after the image:

```{code-cell} python
beams = fits.BinTableHDU.from_columns(
    [fits.Column(name="BMAJ", format="E", array=np.full(16, 1.5))], name="BEAMS"
)
fits.append(tmp / "mosaic.fits", beams.data, beams.header)
fits.info(tmp / "mosaic.fits")
```
