"""Reading through fsspec, opening dafits files in xradio, and memory use."""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import dafits
import dask
import dask.array as da
import numpy as np
import pytest
from astropy.io import fits

from .conftest import read_image, values_of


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


def test_xradio_opens_dafits_writes(tmp_path: Path) -> None:
    xradio_image = pytest.importorskip("xradio.image")
    values = values_of("float32", (2, 5, 12, 16))
    path = tmp_path / "cube.fits"
    dafits.writeto(path, da.from_array(values, chunks=(1, 2, 12, 16)), radio_header())
    sky = xradio_image.open_image(str(path))["SKY"]
    assert sky.dims == ("time", "frequency", "polarization", "l", "m")
    np.testing.assert_array_equal(sky.values[0], values.transpose(1, 0, 3, 2))
    np.testing.assert_allclose(sky["frequency"], 1.4e9 + 1e6 * np.arange(5))


@pytest.fixture
def memory_url(tmp_path: Path) -> Iterator[tuple[str, np.ndarray[Any, Any]]]:
    """A cube in fsspec's in-memory filesystem, read like any remote file."""
    fsspec = pytest.importorskip("fsspec")
    values = values_of("int16", (4, 20, 30))
    path = tmp_path / "cube.fits"
    fits.writeto(path, values, fits.Header({"BUNIT": "K"}))
    memory = fsspec.filesystem("memory")
    memory.pipe("/dafits-test/cube.fits", path.read_bytes())
    try:
        yield "memory:///dafits-test/cube.fits", values
    finally:
        memory.rm("/dafits-test", recursive=True)


def test_open_reads_through_fsspec(
    memory_url: tuple[str, np.ndarray[Any, Any]],
) -> None:
    url, values = memory_url
    with dafits.open(url, chunks=(1, 7, 30)) as hdul:
        assert hdul[0].header["BUNIT"] == "K"
        np.testing.assert_array_equal(hdul[0].data[1:3, 5:].compute(), values[1:3, 5:])


def test_open_reads_through_a_filesystem_strict_about_options(
    memory_url: tuple[str, np.ndarray[Any, Any]],
) -> None:
    """s3fs refuses options it does not know, so a file's options stay off it."""
    fsspec = pytest.importorskip("fsspec")

    class StrictMemoryFileSystem(type(fsspec.filesystem("memory"))):  # type: ignore[misc]
        protocol = "strictmem"

        def __init__(self, anon: bool = False) -> None:
            super().__init__()
            self.anon = anon

        @classmethod
        def _strip_protocol(cls, path: str) -> str:
            return str(super()._strip_protocol(path.removeprefix("strictmem://")))

    fsspec.register_implementation("strictmem", StrictMemoryFileSystem, clobber=True)
    url, values = memory_url
    url = url.replace("memory://", "strictmem://")
    with dafits.open(url, fsspec_kwargs={"anon": True}, chunks=(1, 7, 30)) as hdul:
        np.testing.assert_array_equal(hdul[0].data[1:3, 5:].compute(), values[1:3, 5:])


def test_zarr_from_fsspec(
    tmp_path: Path, memory_url: tuple[str, np.ndarray[Any, Any]]
) -> None:
    dzarr = pytest.importorskip("dafits.zarr")
    url, values = memory_url
    dzarr.fits_to_zarr(url, tmp_path / "c.zarr")
    data, _ = dzarr.read_zarr(tmp_path / "c.zarr")
    np.testing.assert_array_equal(data.compute(), values)


def test_file_urls_read_locally(write_fits: Callable[..., Path]) -> None:
    values = values_of("float64", (6, 5))
    path = write_fits(values)
    np.testing.assert_array_equal(read_image(f"file://{path}").compute(), values)


def measure_peak(function: Callable[[], Any]) -> int:
    """Run a function and return the most memory numpy and Python held at once."""
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.fixture
def big_cube(tmp_path: Path) -> tuple[Path, int]:
    """A 64 MiB cube, written without holding it in memory."""
    shape = (16, 1024, 1024)
    path = tmp_path / "big.fits"
    with dask.config.set(scheduler="threads"):
        dafits.writeto(path, da.ones(shape, chunks=(1, 1024, 1024), dtype="float32"))
    return path, 4 * int(np.prod(shape))


def test_reading_holds_a_few_blocks(big_cube: tuple[Path, int]) -> None:
    path, nbytes = big_cube
    with dask.config.set(
        {"array.chunk-size": "4MiB"}, scheduler="threads", num_workers=2
    ):
        data = read_image(path)
        peak = measure_peak(lambda: float(data.sum().compute()))
    assert peak < nbytes / 4, f"peak {peak / 2**20:.1f} MiB"
    astropy_peak = measure_peak(lambda: float(fits.getdata(path, memmap=False).sum()))
    assert astropy_peak > nbytes


def test_writing_holds_a_few_blocks(tmp_path: Path) -> None:
    shape = (16, 1024, 1024)
    lazy = da.arange(np.prod(shape), chunks=2**20, dtype="float32").reshape(shape)
    with dask.config.set(scheduler="threads", num_workers=2):
        peak = measure_peak(lambda: dafits.writeto(tmp_path / "w.fits", lazy))
    assert peak < 4 * np.prod(shape) / 2, f"peak {peak / 2**20:.1f} MiB"
    np.testing.assert_array_equal(
        fits.getdata(tmp_path / "w.fits")[3, 5, :4], 3 * 2**20 + 5 * 1024 + np.arange(4)
    )
