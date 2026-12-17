# Upgrading from 2.x

- `writeto(filename, data, header, output_verify, overwrite, ...)` follows
  astropy, so `overwrite` is no longer the fourth argument: write
  `overwrite=True`. A `True` there is taken as astropy's `output_verify`, and
  fails.
- `getdata` chunks with `"auto"` (see `dafits.chunks.choose_chunks`). 2.x
  gave each index of the first axis its own chunk; pass `chunks={0: 1}` for
  that.
- `dafits.io` and `init_fits_image` are gone: use `dafits.writeto`, or
  `dafits.core.create` to lay out a file and fill it later.
- Python 3.11 or later is needed.
