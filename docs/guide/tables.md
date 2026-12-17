---
file_format: mystnb
kernelspec:
  name: python3
---

# Tables

With the `tables` extra, `dafits.tables` reads binary tables as dask
DataFrames and writes them back.

```{code-cell} python
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

import dafits.tables

tmp = Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
columns = [
    fits.Column(name="NAME", format="8A", array=[f"src{i}" for i in range(1000)]),
    fits.Column(name="FLUX", format="E", array=rng.lognormal(size=1000)),
    fits.Column(name="SPECTRUM", format="4E", array=rng.normal(size=(1000, 4))),
]
fits.BinTableHDU.from_columns(columns, name="SOURCES").writeto(tmp / "catalogue.fits")

catalogue = dafits.tables.read_table(tmp / "catalogue.fits", "SOURCES")
catalogue
```

Tables load lazily, and a partition reads only the columns a computation
uses. Columns of several values per row become Arrow fixed-size lists, and
variable-length columns Arrow lists.

```{code-cell} python
bright = catalogue[catalogue.FLUX > 1]
dafits.tables.write_table(bright, tmp / "bright.fits")
len(fits.getdata(tmp / "bright.fits"))
```
