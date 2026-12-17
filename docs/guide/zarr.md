---
file_format: mystnb
kernelspec:
  name: python3
---

# zarr

`dafits.zarr` copies images between FITS and zarr, keeping the header in the
store's `fits_header` attribute. It needs the `zarr` extra.

```{code-cell} python
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

import dafits.zarr

tmp = Path(tempfile.mkdtemp())
header = fits.Header()
header["CTYPE1"], header["CTYPE2"], header["CTYPE3"] = "RA---SIN", "DEC--SIN", "FREQ"
values = np.random.default_rng(0).normal(size=(32, 128, 128)).astype(np.float32)
fits.PrimaryHDU(values, header).writeto(tmp / "cube.fits")

dafits.zarr.fits_to_zarr(
    tmp / "cube.fits", tmp / "cube.zarr", chunks={"FREQ": -1, "RA": 32, "DEC": 32}
)
data, stored_header = dafits.zarr.read_zarr(tmp / "cube.zarr")
data.chunksize, stored_header["CTYPE3"]
```

A zarr store keeps each chunk separately, so reading a region costs only the
chunks it covers. In a FITS file, a block narrower than the image is
scattered across the file, one run per row. The store's dimension names come
from the CTYPEs.

## Chunks and shards

A store of many small chunks makes many small files. Shards group chunks into
one file each, so a store can have chunks small enough to read a small region
cheaply, without a file per chunk. `choose_store_layout` picks both for a cube
that will be read a region at a time: square tiles across the image, of
`chunk_bytes`, whole along the axes named in `whole_axes`, in shards that are
bands of whole rows of at most `shard_bytes`:

```{code-cell} python
chunks, shards = dafits.zarr.choose_store_layout(
    values.shape, values.dtype, chunk_bytes=128 * 1024, shard_bytes=1024**2, whole_axes=[0]
)
dafits.zarr.fits_to_zarr(tmp / "cube.fits", tmp / "tiled.zarr", chunks=chunks, shards=shards)
chunks, shards
```

Each chunk here holds every channel of a 32 x 32 tile, and each shard two rows
of tiles. Each task of the conversion writes one shard.

## Back to FITS

`zarr_to_fits` goes the other way:

```{code-cell} python
dafits.zarr.zarr_to_fits(tmp / "cube.zarr", tmp / "back.fits")
np.array_equal(fits.getdata(tmp / "back.fits"), values)
```

## Writing dask arrays

`to_zarr` writes a dask array, and `write_zarr_group` writes several into one
group in a single computation, so work they share runs once:

```{code-cell} python
cube = dafits.getdata(tmp / "cube.fits")
dafits.zarr.write_zarr_group(
    tmp / "products.zarr",
    {"peak": cube.max(axis=0), "mean": cube.mean(axis=0)},
    headers={"peak": header},
)
```

Each block must cover whole shards, or whole chunks without shards, so no two
tasks write the same file. Arrays whose blocks do not are rechunked first.
