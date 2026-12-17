---
file_format: mystnb
kernelspec:
  name: python3
---

# Writing

`dafits.writeto` writes a dask array to a FITS file, each task writing its
own block. It follows `astropy.io.fits.writeto`.

```{code-cell} python
import tempfile
from pathlib import Path

import dask.array as da
import numpy as np
from astropy.io import fits

import dafits

tmp = Path(tempfile.mkdtemp())
header = fits.Header()
header["CTYPE3"] = "FREQ"
cube = da.random.default_rng(0).normal(size=(32, 256, 256), chunks=(32, 64, 256))
dafits.writeto(tmp / "cube.fits", cube.astype(np.float32), header)
fits.getdata(tmp / "cube.fits").shape
```

The file is written beside its final name and renamed into place once every
block is written, so a failed write leaves nothing behind. It works under any
scheduler, `dask.distributed` included:

```python
from distributed import Client

with Client():
    cube = dafits.getdata("cube.fits")
    dafits.writeto("scaled.fits", cube * 2, dafits.getheader("cube.fits"))
```

Pass `compute=False` to get a `Delayed`, and write several things in one
computation:

```{code-cell} python
import dask

doubled = dafits.getdata(tmp / "cube.fits") * 2
first = dafits.writeto(tmp / "doubled.fits", doubled, header, compute=False)
second = dafits.writeto(tmp / "halved.fits", doubled / 4, header, compute=False)
dask.compute(first, second);
```

## Several HDUs

`dafits.append` adds an extension to a file, and `dafits.HDUList(...).writeto`
writes several HDUs at once: images in parallel, tables through astropy.

```{code-cell} python
plane = dafits.getdata(tmp / "cube.fits")[0]
dafits.HDUList(
    [fits.PrimaryHDU(), fits.ImageHDU(plane, name="FIRST")]
).writeto(tmp / "two.fits")
dafits.append(tmp / "two.fits", plane * 0)
dafits.info(tmp / "two.fits")
```

## Tile compression

A `CompImageHDU` holding a dask array is compressed in parallel, block by
block. The file decompresses to exactly what astropy would have written,
quantized and dithered images included.

```{code-cell} python
cube = dafits.getdata(tmp / "cube.fits")
hdu = fits.CompImageHDU(cube, compression_type="RICE_1", quantize_level=16)
dafits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp / "cube.fits.fz")
fits.getdata(tmp / "cube.fits.fz", 1).shape
```

Each block must be a run of whole tiles in the order FITS stores them, so
other chunks are rechunked first, with a warning naming chunks that would not
need it. cfitsio's HCOMPRESS_1 code is not safe to run on two threads at once,
so with that compression a process compresses or decompresses one block at a
time. Use processes (`dask.distributed`) to run it in parallel.
