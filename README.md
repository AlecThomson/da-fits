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

## xarray

```python
import xarray as xr
import dafits.xarray  # registers DataArray.dafits

cube = xr.open_dataarray("cube.fits", engine="dafits", chunks={})
cube.isel(freq=slice(0, 10)).dafits.to_fits("first-ten.fits")
```

Dimensions are named from the CTYPEs (`ra`, `dec`, `freq`, ...). Axes with
a linear world coordinate get it as a coordinate, and `to_fits` sets CRVAL,
CRPIX and CDELT from them, so a slice keeps a correct WCS.

## Tables

```python
import dafits.tables

catalogue = dafits.tables.read_table("catalogue.fits", "SOURCES")  # dask DataFrame
dafits.tables.write_table(catalogue[catalogue.flux > 1], "bright.fits")
```

Columns of several values per row become Arrow fixed-size lists, and
variable-length columns Arrow lists.

## Compared with astropy

`benchmarks/compare_astropy.py` times both on a cube of noise and traces
the memory each holds. On a 512 MiB float32 cube, with 4 dask threads on a
local disk:

| case                     | astropy s | MiB | dafits s | MiB |
| ------------------------ | --------: | --: | -------: | --: |
| sum of the cube          |      0.55 | 512 |     0.31 | 512 |
| one plane                |     0.005 |   4 |    0.025 |   8 |
| spectra of a 64 x 64 box |      0.80 |   4 |    0.073 |   4 |
| write twice the cube     |      1.03 | 512 |     0.74 | 912 |

dafits holds about a block per dask thread, so its memory follows
`array.chunk-size` and the number of threads, not the size of the file.

## Development

```bash
uv run pytest -n auto
uv run prek run --hook-stage manual --all-files
```

## License

`da-fits` is distributed under the terms of the
[MIT](https://spdx.org/licenses/MIT.html) license.
