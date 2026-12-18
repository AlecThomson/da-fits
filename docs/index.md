# dafits

FITS images as dask arrays, read and written in parallel without pulling the
whole file into memory.

`dafits` mirrors `astropy.io.fits`: `dafits.open` gives an astropy `HDUList`
whose image `.data` are dask arrays, and `dafits.writeto` writes dask arrays
back, with each task reading or writing its own block of the file. It works
under any dask scheduler, including `dask.distributed`, where astropy's own
writer silently writes zeros
([astropy#11159](https://github.com/astropy/astropy/issues/11159)).

```bash
pip install dafits
```

Optional extras: `dafits[zarr]`, `dafits[remote]` (fsspec URLs),
`dafits[tables]` (binary tables as dask DataFrames), `dafits[xarray]`,
`dafits[xradio]` (FITS images as xradio image Datasets), or `dafits[all]`.

```{toctree}
:maxdepth: 1
:caption: Guide

guide/reading
guide/writing
guide/core
guide/zarr
guide/xarray
guide/xradio
guide/tables
guide/upgrading
```

```{toctree}
:maxdepth: 1
:caption: Reference

api/dafits/index
```
