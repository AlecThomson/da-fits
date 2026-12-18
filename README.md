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

```bash
pip install dafits
```

```python
import dafits

with dafits.open("cube.fits") as hdul:
    cube = hdul[0].data  # dask array, nothing read yet
    header = hdul[0].header

spectrum = cube[:, 512, 512].compute()  # reads one value per plane
dafits.writeto("scaled.fits", cube * 2, header)
```

Optional extras: `dafits[zarr]`, `dafits[remote]` (fsspec URLs),
`dafits[tables]` (binary tables as dask DataFrames), `dafits[xarray]`,
`dafits[xradio]` (FITS images as xradio image Datasets), or `dafits[all]`.

The [documentation](https://da-fits.readthedocs.io) covers reading, writing
(tile compression included), the building blocks in `dafits.core`, zarr,
xarray, xradio and tables, and
[upgrading from 2.x](https://da-fits.readthedocs.io/en/latest/guide/upgrading.html).

## Development

```bash
uv run pytest -n auto
uv run prek run --hook-stage manual --all-files
uv run --group docs sphinx-build -W -b html docs docs/_build/html
```

## License

`da-fits` is distributed under the terms of the
[MIT](https://spdx.org/licenses/MIT.html) license.
