---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  execution_timeout: 300
---

# Reading

`dafits.open` returns an astropy `HDUList` whose image data are dask arrays.
Nothing is read until you compute something, and then only the bytes that
computation needs.

To have something to read, write a small cube with astropy: 64 channels of
128 x 128 pixels, with a frequency axis.

```{code-cell} python
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

tmp = Path(tempfile.mkdtemp())
header = fits.Header()
header["CTYPE1"], header["CTYPE2"], header["CTYPE3"] = "RA---SIN", "DEC--SIN", "FREQ"
header["CRVAL3"], header["CDELT3"], header["CUNIT3"] = 1.0e9, 1.0e6, "Hz"
values = np.arange(64 * 128 * 128, dtype=np.float32).reshape(64, 128, 128)
fits.PrimaryHDU(values, header).writeto(tmp / "cube.fits")
```

```{code-cell} python
import dafits

with dafits.open(tmp / "cube.fits") as hdul:
    cube = hdul[0].data
    header = hdul[0].header
cube
```

The array stays usable after the file is closed: each task opens the file
for its own read. A task also checks the file has not changed since it was
opened, and raises `OSError` if it has.

`getdata`, `getheader`, `getval` and `info` behave as astropy's do:

```{code-cell} python
cube = dafits.getdata(tmp / "cube.fits")
dafits.getval(tmp / "cube.fits", "CTYPE3")
```

Scaled (BSCALE/BZERO), unsigned and tile-compressed images read as astropy
reads them.

## Chunks

By default a block is one run of bytes on disk: the fastest axes fill first,
up to dask's `array.chunk-size`. `chunks` takes anything dask takes, with axes
by index or by CTYPE. `whole_axes` names axes a block must never split, such
as the spectral axis when each task needs whole spectra.

```{code-cell} python
whole_spectra = dafits.getdata(tmp / "cube.fits", whole_axes=["FREQ"])
tiles = dafits.getdata(tmp / "cube.fits", chunks={"FREQ": -1, "RA": 32, "DEC": 32})
whole_spectra.chunksize, tiles.chunksize
```

`dafits.chunks.choose_chunks` gives the same default for a shape you have not
opened yet, so you can plan a computation's chunks before reading. For a cube
of 288 channels of 8000 x 8000 pixels, in blocks of 64 MiB:

```{code-cell} python
from dafits.chunks import choose_chunks

shape, block = (288, 8000, 8000), 64 * 1024**2
choose_chunks(shape, "float32", block), choose_chunks(shape, "float32", block, whole_axes=[0])
```

The first is a run of whole rows of one plane. The second keeps every
channel, so a block is 7 rows of each plane: 288 runs of bytes.

## Reading part of a block

A slice of a block is folded into its read, so `cube[k]` reads plane `k`
rather than the block around it, and a spectrum reads one value per plane:

```{code-cell} python
spectrum = cube[:, 64, 64].compute()
spectrum[:4]
```

## Remote files

Paths that are URLs (`s3://`, `gs://`, `https://`, ...) are read through
fsspec, with the `remote` extra and the filesystem's own package, such as
`s3fs`. Pass credentials and other options as `fsspec_kwargs`.

This is the Hubble image the astropy documentation reads from Amazon S3, 224 MB
in all:

```{code-cell} python
:tags: [raises-exception]

url = "s3://stpubdata/hst/public/j8pu/j8pu0y010/j8pu0y010_drc.fits"
with dafits.open(url, fsspec_kwargs={"anon": True}) as hdul:
    science = hdul["SCI"].data
science.shape, science[1000:1004, 2000:2004].compute()
```

Opening it reads the headers. The cutout reads only the four rows it crosses.
