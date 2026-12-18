"""dafits.xradio gives what xradio's own reader gives, for more kinds of file."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from dask.base import optimize

from .conftest import radio_header, read_image, values_of

if TYPE_CHECKING:
    from xarray import Dataset

xr = pytest.importorskip("xarray")
xradio_image = pytest.importorskip("xradio.image")
dxradio = pytest.importorskip("dafits.xradio")

AXIS_CARDS = ("CTYPE", "CRVAL", "CDELT", "CRPIX", "CUNIT")


def open_with_xradio(path: Path) -> Dataset:
    """xradio's own reading of a plain FITS image, loaded."""
    xds: Dataset = xradio_image.open_image(str(path)).load()
    return xds


def write_plain(path: Path, values: np.ndarray, header: fits.Header) -> Path:
    fits.PrimaryHDU(values, header).writeto(path)
    return path


def leave_as_written(header: fits.Header) -> None:
    pass


def swap_frequency_and_stokes(header: fits.Header) -> None:
    for key in AXIS_CARDS:
        header[f"{key}3"], header[f"{key}4"] = (
            header.get(f"{key}4", ""),
            header.get(f"{key}3", ""),
        )


def drop_spectral_and_stokes(header: fits.Header) -> None:
    for number in (3, 4):
        for key in AXIS_CARDS:
            header.remove(f"{key}{number}", ignore_missing=True)


def drop_stokes(header: fits.Header) -> None:
    for key in AXIS_CARDS:
        header.remove(f"{key}4", ignore_missing=True)


def decrease_frequency(header: fits.Header) -> None:
    header["CDELT3"] = -1e6


def circular_out_of_order(header: fits.Header) -> None:
    """RR, LL, RL, LR, which xradio puts in the order RR, RL, LR, LL."""
    header["CRVAL4"], header["CDELT4"] = -1.0, -1.0


@pytest.mark.parametrize(
    ("edit", "shape"),
    [
        (leave_as_written, (2, 5, 12, 16)),
        (decrease_frequency, (2, 5, 12, 16)),
        (swap_frequency_and_stokes, (5, 2, 12, 16)),
        (circular_out_of_order, (4, 5, 12, 16)),
        (drop_stokes, (5, 12, 16)),
        (drop_spectral_and_stokes, (12, 16)),
    ],
    ids=["freq-stokes", "decreasing-freq", "stokes-freq", "circular", "3d", "2d"],
)
def test_layout_matches_xradio(
    tmp_path: Path, edit: Callable[[fits.Header], None], shape: tuple[int, ...]
) -> None:
    header = radio_header()
    edit(header)
    path = write_plain(tmp_path / "cube.fits", values_of("float32", shape), header)
    got = dxradio.to_xradio_image(path)
    assert isinstance(got["SKY"].data, da.Array)
    xr.testing.assert_identical(got.compute(), open_with_xradio(path))


def test_tile_compressed_extension(tmp_path: Path) -> None:
    """xradio refuses compressed images; dafits reads them."""
    values = values_of("float32", (2, 5, 12, 16))
    values[:, :, :2, :2] = np.nan
    header = radio_header()
    packed = tmp_path / "packed.fits"
    # Lossless: astropy writes RICE_1 floats unquantized as garbage
    compressed = fits.CompImageHDU(
        values, header, compression_type="GZIP_2", quantize_level=0.0
    )
    fits.HDUList([fits.PrimaryHDU(), compressed]).writeto(packed)
    plain = write_plain(tmp_path / "plain.fits", values, header)
    want = open_with_xradio(plain)
    assert "FLAG_SKY" in want
    xr.testing.assert_identical(dxradio.to_xradio_image(packed, ext=1).compute(), want)


def test_scaled_image_with_blanks_is_flagged(tmp_path: Path) -> None:
    """xradio refuses scaled images; dafits scales them, and blanks become flagged NaNs."""
    stored = values_of("int16", (2, 5, 12, 16))
    stored[:, :, :3, :3] = -32768
    hdu = fits.PrimaryHDU(stored, radio_header())
    # Set after the data, or astropy takes the values as already scaled
    hdu.header["BSCALE"], hdu.header["BZERO"], hdu.header["BLANK"] = 0.001, 0.0, -32768
    scaled = tmp_path / "scaled.fits"
    hdu.writeto(scaled)
    decoded = fits.getdata(scaled).astype(np.float32)
    plain = write_plain(tmp_path / "plain.fits", decoded, radio_header())
    want = open_with_xradio(plain)
    got = dxradio.to_xradio_image(scaled)
    assert "FLAG_SKY" in want
    xr.testing.assert_identical(got.compute(), want)


def test_mask_scan_can_be_skipped(tmp_path: Path) -> None:
    values = values_of("float32", (2, 5, 12, 16))
    values[0, 0, 0, 0] = np.nan
    path = write_plain(tmp_path / "cube.fits", values, radio_header())
    assert "FLAG_SKY" in dxradio.to_xradio_image(path)
    assert "FLAG_SKY" not in dxradio.to_xradio_image(path, compute_mask=False)


def test_beams_table(tmp_path: Path) -> None:
    header = radio_header()
    header["CASAMBM"] = True
    for keyword in ("BMAJ", "BMIN", "BPA"):
        header.remove(keyword)
    columns = {
        "BMAJ": np.linspace(10, 14, 10),
        "BMIN": np.linspace(5, 9, 10),
        "BPA": np.zeros(10),
        "CHAN": np.tile(np.arange(5), 2).astype(np.int32),
        "POL": np.repeat(np.arange(2), 5).astype(np.int32),
    }
    beams = fits.table_to_hdu(Table(columns))
    beams.name = "BEAMS"
    for keyword, unit in (
        ("TUNIT1", "arcsec"),
        ("TUNIT2", "arcsec"),
        ("TUNIT3", "deg"),
    ):
        beams.header[keyword] = unit
    beams.header["NCHAN"], beams.header["NPOL"] = 5, 2
    path = tmp_path / "cube.fits"
    values = values_of("float32", (2, 5, 12, 16))
    fits.HDUList([fits.PrimaryHDU(values, header), beams]).writeto(path)
    got = dxradio.to_xradio_image(path).compute()
    assert "BEAM_FIT_PARAMS_SKY" in got
    xr.testing.assert_identical(got, open_with_xradio(path))


@pytest.fixture
def memory_cube(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """A radio cube in fsspec's in-memory filesystem, and the same file on disk."""
    fsspec = pytest.importorskip("fsspec")
    path = write_plain(
        tmp_path / "cube.fits", values_of("float32", (2, 5, 12, 16)), radio_header()
    )
    memory = fsspec.filesystem("memory")
    memory.pipe("/dafits-xradio/cube.fits", path.read_bytes())
    try:
        yield "memory:///dafits-xradio/cube.fits", path
    finally:
        memory.rm("/dafits-xradio", recursive=True)


def test_reads_through_fsspec(memory_cube: tuple[str, Path]) -> None:
    url, path = memory_cube
    got = dxradio.to_xradio_image(url).compute()
    xr.testing.assert_identical(got, open_with_xradio(path))


@pytest.mark.parametrize("image_type", ["residual", "psf", "mask"])
def test_image_types_are_named_by_xradio(tmp_path: Path, image_type: str) -> None:
    values = values_of("float32", (2, 5, 12, 16))
    values[0, 0, 0, 0] = np.nan
    path = write_plain(tmp_path / "cube.fits", values, radio_header())
    got = dxradio.to_xradio_image(path, image_type=image_type)
    want = xradio_image.open_image({image_type: str(path)}).load()
    xr.testing.assert_identical(got.compute(), want)


def test_chunks_follow_fits_axes(tmp_path: Path) -> None:
    path = write_plain(
        tmp_path / "cube.fits", values_of("float32", (2, 5, 12, 16)), radio_header()
    )
    got = dxradio.to_xradio_image(path, chunks={"FREQ": 1})
    assert got["SKY"].chunksizes["frequency"] == (1,) * 5


@pytest.mark.parametrize(
    ("edit", "tasks_per_chunk"), [(leave_as_written, 1), (decrease_frequency, 2)]
)
def test_only_reversing_adds_tasks(
    tmp_path: Path, edit: Callable[[fits.Header], None], tasks_per_chunk: int
) -> None:
    """Moving axes fuses with the read; reversing one adds a task a chunk."""
    header = radio_header()
    edit(header)
    path = write_plain(
        tmp_path / "cube.fits", values_of("float32", (2, 5, 12, 16)), header
    )
    read = read_image(path, chunks={"FREQ": 1})
    sky = dxradio.to_xradio_image(path, chunks={"FREQ": 1}, compute_mask=False)
    (optimized,) = optimize(sky["SKY"].data)
    assert len(optimized.__dask_graph__()) == tasks_per_chunk * math.prod(
        read.numblocks
    )
