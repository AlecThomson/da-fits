"""Shared fixtures: FITS files of every kind the readers must handle."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import dafits
import dask.array as da
import numpy as np
import pytest
from astropy.io import fits
from dafits.chunks import AxisName, ChunkSpec


def values_of(
    dtype: str, shape: tuple[int, ...], seed: int = 0
) -> np.ndarray[Any, Any]:
    """Values spanning a dtype's range, so sign and byte-order mistakes show."""
    rng = np.random.default_rng(seed)
    kind = np.dtype(dtype)
    if kind.kind == "f":
        return rng.normal(0, 1e3, shape).astype(dtype)
    info = np.iinfo(kind)
    return rng.integers(info.min, info.max, shape, dtype=dtype, endpoint=True)


def radio_header() -> fits.Header:
    """A header for an image cube as a radio imager writes it."""
    header = fits.Header()
    cards: list[tuple[str, Any]] = [
        ("CTYPE1", "RA---SIN"),
        ("CRVAL1", 180.0),
        ("CDELT1", -0.001),
        ("CRPIX1", 8.0),
        ("CUNIT1", "deg"),
        ("CTYPE2", "DEC--SIN"),
        ("CRVAL2", -30.0),
        ("CDELT2", 0.001),
        ("CRPIX2", 6.0),
        ("CUNIT2", "deg"),
        ("CTYPE3", "FREQ"),
        ("CRVAL3", 1.4e9),
        ("CDELT3", 1e6),
        ("CRPIX3", 1.0),
        ("CUNIT3", "Hz"),
        ("CTYPE4", "STOKES"),
        ("CRVAL4", 1.0),
        ("CDELT4", 1.0),
        ("CRPIX4", 1.0),
        ("BUNIT", "Jy/beam"),
        ("EQUINOX", 2000.0),
        ("RADESYS", "FK5"),
        ("SPECSYS", "LSRK"),
        ("BMAJ", 0.01),
        ("BMIN", 0.005),
        ("BPA", 30.0),
        ("DATE-OBS", "2020-01-01T00:00:00"),
    ]
    for keyword, value in cards:
        header[keyword] = value
    return header


def read_image(
    path: str | Path,
    *args: int | str,
    chunks: ChunkSpec = "auto",
    whole_axes: tuple[AxisName, ...] = (),
) -> da.Array:
    """`dafits.getdata` for an image HDU, typed as the dask array it returns."""
    data = dafits.getdata(path, *args, chunks=chunks, whole_axes=whole_axes)
    assert isinstance(data, da.Array)
    return data


def wcs_header(naxis: int) -> fits.Header:
    """A header with a WCS card per axis and some commentary, to check they carry over."""
    header = fits.Header()
    for axis in range(1, naxis + 1):
        header[f"CTYPE{axis}"] = ["RA---SIN", "DEC--SIN", "FREQ", "STOKES", "TIME"][
            axis - 1
        ]
        header[f"CRPIX{axis}"] = 1.0
        header[f"CRVAL{axis}"] = float(axis)
        header[f"CDELT{axis}"] = 0.5
    header["BUNIT"] = "Jy/beam"
    header["HISTORY"] = "made for a test"
    header["HISTORY"] = "a second line"
    return header


@pytest.fixture
def write_fits(tmp_path: Path) -> Callable[..., Path]:
    """Write data to a FITS file with astropy, the reference writer."""

    def write(
        data: np.ndarray[Any, Any],
        name: str = "image.fits",
        *,
        header: fits.Header | None = None,
        as_extension: bool = False,
    ) -> Path:
        path = tmp_path / name
        if as_extension:
            hdus = [fits.PrimaryHDU(), fits.ImageHDU(data, header, name="SCI")]
            fits.HDUList(hdus).writeto(path, overwrite=True)
        else:
            fits.writeto(path, data, header, overwrite=True)
        return path

    return write
