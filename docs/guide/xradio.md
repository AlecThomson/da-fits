---
file_format: mystnb
kernelspec:
  name: python3
---

# xradio

With the `xradio` extra, `dafits.xradio.to_xradio_image` opens a FITS image
as an [xradio](https://github.com/casangi/xradio) image Dataset. The Dataset
is what `xradio.image.open_image` gives, but the pixels are a dafits dask
array. So it also opens images xradio's own reader refuses:
tile-compressed, scaled, in an extension, or behind a URL.

```{code-cell} python
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from dafits.xradio import to_xradio_image

tmp = Path(tempfile.mkdtemp())
header = fits.Header()
for key, value in {
    "CTYPE1": "RA---SIN", "CRVAL1": 150.0, "CDELT1": -0.001, "CRPIX1": 33.0, "CUNIT1": "deg",
    "CTYPE2": "DEC--SIN", "CRVAL2": -30.0, "CDELT2": 0.001, "CRPIX2": 33.0, "CUNIT2": "deg",
    "CTYPE3": "FREQ", "CRVAL3": 1.0e9, "CDELT3": 1.0e6, "CRPIX3": 1.0, "CUNIT3": "Hz",
    "CTYPE4": "STOKES", "CRVAL4": 1.0, "CDELT4": 1.0, "CRPIX4": 1.0,
    "BUNIT": "Jy/beam", "BMAJ": 0.01, "BMIN": 0.005, "BPA": 30.0,
    "EQUINOX": 2000.0, "RADESYS": "FK5", "SPECSYS": "LSRK", "DATE-OBS": "2025-01-01",
}.items():
    header[key] = value
values = np.random.default_rng(0).normal(size=(2, 16, 64, 64)).astype(np.float32)
values[:, :, :4, :4] = np.nan  # a blanked corner
lossless = {"compression_type": "GZIP_2", "quantize_level": 0.0}
hdus = [fits.PrimaryHDU(), fits.CompImageHDU(values, header, **lossless)]
fits.HDUList(hdus).writeto(tmp / "cube.fits")

xds = to_xradio_image(tmp / "cube.fits", ext=1, chunks={"FREQ": 1})
xds
```

The image keeps dafits' chunks, here one plane per channel, and nothing is
read until it is computed:

```{code-cell} python
float(xds["SKY"].isel(frequency=3).mean())
```

## Masks

Like `open_image`, `to_xradio_image` looks for NaNs and, if there are any,
adds a lazy `FLAG_SKY` variable. The scan stops at the first chunk with a
NaN, so a blanked image is cheap to check, but an image with none is read
whole. Pass `compute_mask=False` to skip it.

## Image types

`image_type` says what the image holds, and xradio names the variables for
it: `"residual"` gives `SKY_RESIDUAL`, `"psf"` gives `POINT_SPREAD_FUNCTION`.

```{code-cell} python
list(to_xradio_image(tmp / "cube.fits", ext=1, image_type="residual").data_vars)
```

## How it works

xradio builds the Dataset from the header of a stand-in file: the same
header over a sparse hole, so it takes no disk space and no time. A second
small file, whose pixels count up in file order, shows how xradio lays the
pixels out. dafits' array is then laid out the same way. Moving axes adds
nothing to the dask graph; an axis xradio reverses, such as a frequency axis
that runs downwards, adds one task per chunk.

xradio's image data model is still settling, so a weekly CI job checks
`to_xradio_image` against xradio's latest release and its main branch.

## Writing

dafits does not write xradio Datasets back to FITS yet. Only a private
xradio function builds a FITS header from a Dataset, and dafits relies only
on public xradio functions. Until xradio offers one, write with
`xradio.image.write_image(xds, path, out_format="fits")`.
