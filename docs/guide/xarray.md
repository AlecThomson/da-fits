---
file_format: mystnb
kernelspec:
  name: python3
---

# xarray

With the `xarray` extra, dafits is an xarray backend, and
`DataArray.dafits.to_fits` writes a selection back with its WCS moved to
match.

```{code-cell} python
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr
from astropy.io import fits

import dafits.xarray  # registers DataArray.dafits

tmp = Path(tempfile.mkdtemp())
header = fits.Header()
for key, value in {
    "CTYPE1": "RA---SIN", "CRVAL1": 150.0, "CDELT1": -0.001, "CRPIX1": 33.0, "CUNIT1": "deg",
    "CTYPE2": "DEC--SIN", "CRVAL2": -30.0, "CDELT2": 0.001, "CRPIX2": 33.0, "CUNIT2": "deg",
    "CTYPE3": "FREQ", "CRVAL3": 1.0e9, "CDELT3": 1.0e6, "CRPIX3": 1.0, "CUNIT3": "Hz",
}.items():
    header[key] = value
values = np.random.default_rng(0).normal(size=(16, 64, 64)).astype(np.float32)
fits.PrimaryHDU(values, header).writeto(tmp / "cube.fits")

cube = xr.open_dataarray(tmp / "cube.fits", engine="dafits", chunks={})
cube
```

Dimensions are named from the CTYPEs. Axes with a world coordinate of their
own get it as a coordinate, here `freq`, and every axis gets a pixel
coordinate (`ra_pixel`, ...) that follows the data as you select.

`to_fits` uses those pixel coordinates to move the WCS, so a cropped,
strided, flipped or binned image keeps a correct one:

```{code-cell} python
cube.isel(freq=slice(4, 8), ra=slice(10, 30)).dafits.to_fits(tmp / "cut.fits")
cut = fits.getheader(tmp / "cut.fits")
cut["CRPIX1"], cut["CRVAL3"]
```

- `isel(freq=3)` is written with a length-1 axis, so it keeps its frequency.
- If you change a linear coordinate, such as `freq`, your values are written.
- BUNIT follows `attrs["units"]`. The beam is left as it was.
- What a single header cannot describe is refused: unevenly spaced pixels, and
  a WCS that needs tables from other HDUs (`-TAB` axes, distortion tables).
  So is flipping an image with SIP distortion.

Only the xarray interface does this. Slicing a dask array from `dafits.open` or
`getdata` leaves its header alone, as slicing an array from astropy does.
