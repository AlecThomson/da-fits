# da-fits

FITS images as dask arrays, read and written in parallel without pulling the
whole file into memory.

`dafits` mirrors `astropy.io.fits`: `dafits.open` gives an astropy `HDUList`
whose image `.data` are dask arrays, and `dafits.writeto` writes dask arrays
back, with each task reading or writing its own block of the file. It works
under any dask scheduler, including `dask.distributed`, where astropy's own
writer silently writes zeros
([astropy#11159](https://github.com/astropy/astropy/issues/11159)).

<img src="fine.webp" alt="fine" width="400"/>

## Installation

```bash
pip install dafits
```

Optional extras: `dafits[zarr]`, `dafits[remote]` (fsspec URLs),
`dafits[tables]` (binary tables as dask DataFrames), `dafits[xarray]`, or
`dafits[all]`.

## Upgrading from 2.x

- `writeto(filename, data, header, output_verify, overwrite, ...)` follows
  astropy, so `overwrite` is no longer the fourth argument: write
  `overwrite=True`. A `True` there is taken as astropy's `output_verify`, and fails.
- `getdata` chunks with `"auto"` (see `dafits.chunks.choose_chunks`). 2.x
  gave each index of the first axis its own chunk; pass `chunks={0: 1}` for
  that.
- `dafits.io` and `init_fits_image` are gone: use `dafits.writeto`, or
  `dafits.core.create` to lay out a file and fill it later.
- Python 3.11 or later is needed.

## Reading

```python
import dafits

with dafits.open("cube.fits") as hdul:
    cube = hdul[0].data  # dask array, nothing read yet
    header = hdul[0].header  # as astropy would leave it after reading

spectrum = cube[:, 512, 512].compute()  # reads one value per plane
```

`dafits.getdata`, `getheader`, `getval` and `info` behave as astropy's do.
Scaled (BSCALE/BZERO), unsigned and tile-compressed images read as astropy
reads them.

Chunks default to blocks that are one run of bytes on disk, filling the
fastest axes first up to dask's `array.chunk-size`. Give `chunks` as dask
takes them, with axes by index or by CTYPE, and `whole_axes` for axes a
block must never split:

```python
cube = dafits.getdata("cube.fits", whole_axes=["FREQ"])  # whole spectra
cube = dafits.getdata("cube.fits", chunks={"FREQ": -1, "RA": 256, "DEC": 256})
```

A slice of a block is folded into its read, so `cube[k]` reads plane `k`
rather than the block around it. URLs (`s3://`, `https://`, ...) are read
through fsspec.

## Writing

```python
import dafits
from distributed import Client

with Client():
    cube = dafits.getdata("cube.fits")
    dafits.writeto("scaled.fits", cube * 2, dafits.getheader("cube.fits"))
```

The file is written beside its final name and renamed into place once every
block is written, so a failed write leaves nothing behind. Pass
`compute=False` to get a `Delayed` instead. `dafits.append` adds an
extension, and `dafits.HDUList(...).writeto` writes several HDUs, images in
parallel and tables through astropy.

A `CompImageHDU` holding a dask array is tile-compressed in parallel, block
by block, and decompresses to exactly what astropy would have written,
quantized and dithered images included:

```python
from astropy.io import fits

hdu = fits.CompImageHDU(cube, header, compression_type="RICE_1", quantize_level=16)
dafits.HDUList([fits.PrimaryHDU(), hdu]).writeto("cube.fits.fz")
```

Each block must be a run of whole tiles in the order FITS stores them, so
other chunks are rechunked first, with a warning naming chunks that would not
need it. cfitsio's HCOMPRESS_1 code is not safe to run on two threads at once,
so with that compression a process compresses or decompresses one block at a
time. Use processes (`dask.distributed`) to run it in parallel.

## Building blocks

`dafits.core` is the layer underneath, for tools such as mosaickers that
write many images into one file:

```python
from dafits.core import create, locate, read_region, write_region

location = create("mosaic.fits", header, shape=(288, 8000, 8000), dtype="float32")
write_region(location, (slice(0, 1), slice(0, 4000), slice(0, 4000)), tile)

location = locate("cube.fits")
plane = read_region(location, (10, slice(None), slice(None)))
```

`create` lays out the header and leaves the data as a sparse hole, so it
costs no disk until written. `write_region` writes by byte offset, touching
nothing outside its region, so many processes may write regions that do
not overlap at once. That holds on local disks and Lustre, but not on NFS,
whose clients cache whole pages.

## zarr

```python
import dafits.zarr

dafits.zarr.fits_to_zarr(
    "cube.fits", "cube.zarr", chunks={"FREQ": -1, "RA": 128, "DEC": 128}
)
data, header = dafits.zarr.read_zarr("cube.zarr")
dafits.zarr.zarr_to_fits("cube.zarr", "back.fits")
```

The header is kept in the store's `fits_header` attribute. `to_zarr` and
`write_zarr_group` write dask arrays, a group in a single computation.

`choose_store_layout` picks chunks and shards for a cube that will be read a
region at a time: square tiles across the image of a given size, whole along
axes such as frequency, in shards of whole rows that one task can hold:

```python
chunks, shards = dafits.zarr.choose_store_layout(
    (288, 8000, 8000),
    "float32",
    chunk_bytes=64 * 1024**2,
    shard_bytes=256 * 1024**2,
    whole_axes=[0],
)
dafits.zarr.fits_to_zarr("cube.fits", "cube.zarr", chunks=chunks, shards=shards)
```

## xarray

```python
import xarray as xr
import dafits.xarray  # registers DataArray.dafits

cube = xr.open_dataarray("cube.fits", engine="dafits", chunks={})
cube.isel(freq=slice(0, 10)).dafits.to_fits("first-ten.fits")
```

Dimensions are named from the CTYPEs (`ra`, `dec`, `freq`, ...). Axes with a
world coordinate of their own get it as a coordinate, and every axis gets a
pixel coordinate (`ra_pixel`, ...) that follows the data as you select.
`to_fits` uses it to move the WCS, with astropy, so a cropped, strided, flipped
or binned image keeps a correct one:

- `isel(freq=3)` is written with a length-1 axis, so it keeps its frequency.
- If you change a linear coordinate, such as `freq`, your values are written.
- BUNIT follows `attrs["units"]`. The beam is left as it was.
- What a single header cannot describe is refused: unevenly spaced pixels, and
  a WCS that needs tables from other HDUs (`-TAB` axes, distortion tables).
  So is flipping an image with SIP distortion.

Only the xarray interface does this. Slicing a dask array from `dafits.open` or
`getdata` leaves its header alone, as slicing an array from astropy does.

## Tables

```python
import dafits.tables

catalogue = dafits.tables.read_table("catalogue.fits", "SOURCES")  # dask DataFrame
dafits.tables.write_table(catalogue[catalogue.flux > 1], "bright.fits")
```

Tables are loaded lazily. Columns of several values per row become Arrow
fixed-size lists, and variable-length columns Arrow lists.

## Development

```bash
uv run pytest -n auto
uv run prek run --hook-stage manual --all-files
```

## License

`da-fits` is distributed under the terms of the
[MIT](https://spdx.org/licenses/MIT.html) license.
