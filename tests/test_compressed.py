"""Tile-compressed writes of dask data, checked against astropy's own."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import dafits
import dask
import dask.array as da
import numpy as np
import pytest
from astropy.io import fits
from dafits.hdulist import (
    _append_to_file,
    _check_runs_in_order,
    _choose_seed_for_row,
    _choose_tile_chunks,
    _is_tile_ordered,
    _TileRun,
)

from .conftest import values_of, wcs_header

CASES: list[tuple[str, dict[str, Any]]] = [
    ("float32", {"compression_type": "GZIP_2", "quantize_level": 0}),
    ("float64", {"compression_type": "GZIP_1", "quantize_level": 0}),
    (
        "float32",
        {
            "compression_type": "RICE_1",
            "quantize_level": 8,
            "quantize_method": 1,
            "dither_seed": 42,
        },
    ),
    (
        "float64",
        {
            "compression_type": "GZIP_2",
            "quantize_level": 16,
            "quantize_method": 2,
            "dither_seed": 9999,
        },
    ),
    ("float32", {"compression_type": "RICE_1", "quantize_level": 4}),
    ("int16", {"compression_type": "RICE_1"}),
    ("uint16", {"compression_type": "RICE_1"}),
    ("int32", {"compression_type": "GZIP_2"}),
    ("uint8", {"compression_type": "PLIO_1"}),
    ("int8", {"compression_type": "GZIP_1"}),
    ("float32", {"compression_type": "NOCOMPRESS"}),
]


def cube_of(dtype: str) -> np.ndarray[Any, Any]:
    """A cube with NaNs if floats, to check blanks survive quantization."""
    values = values_of(dtype, (5, 20, 30))
    if values.dtype.kind == "f":
        values[1, 3, 4] = np.nan
        values[4, 19, :] = np.nan
    return values


def read_back(path: Path) -> tuple[np.ndarray[Any, Any], fits.Header]:
    """Read a compressed image with astropy."""
    with fits.open(path) as hdul:
        return hdul[1].data.copy(), hdul[1].header.copy()


@pytest.mark.parametrize(("dtype", "settings"), CASES)
def test_compressed_write_matches_astropy(
    tmp_path: Path, dtype: str, settings: dict[str, Any]
) -> None:
    """Dask blocks compressed apart decompress to what astropy's own file holds."""
    values = cube_of(dtype)
    tile = (1, 8, 30)
    reference = tmp_path / "astropy.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.CompImageHDU(values, wcs_header(3), tile_shape=tile, **settings),
        ]
    ).writeto(reference)
    # Chunks that are not runs of whole tiles, so they must be rechunked
    lazy = da.from_array(values, chunks=(2, 7, 30))
    ours = tmp_path / "dafits.fits"
    hdus = dafits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.CompImageHDU(lazy, wcs_header(3), tile_shape=tile, **settings),
        ]
    )
    with pytest.warns(
        UserWarning, match=r"from blocks of \(2, 7, 30\) to \(1, 8, 30\)"
    ):
        hdus.writeto(ours)
    expected, expected_header = read_back(reference)
    got, got_header = read_back(ours)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)
    assert list(got_header.items()) == list(expected_header.items())
    assert not list(tmp_path.glob(".*"))


@pytest.mark.parametrize("dither_seed", [0, 1234])
def test_compressed_write_is_reproducible(tmp_path: Path, dither_seed: int) -> None:
    """The same array compresses to the same bytes, and with a seed given,
    whatever the chunks."""
    values = cube_of("float32")
    chunkings = [(1, 20, 30), (1, 20, 30)]
    if dither_seed:
        chunkings += [(5, 20, 30), (3, 11, 30)]
    contents = set()
    for number, chunks in enumerate(chunkings):
        path = tmp_path / f"{number}.fits"
        hdu = fits.CompImageHDU(
            da.from_array(values, chunks=chunks),
            compression_type="RICE_1",
            quantize_level=4,
            quantize_method=1,
            dither_seed=dither_seed,
            tile_shape=(1, 4, 30),
        )
        with warnings.catch_warnings():
            # (3, 11, 30) is rechunked to whole tiles, and says so
            warnings.simplefilter("ignore", UserWarning)
            dafits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
        contents.add(path.read_bytes())
    assert len(contents) == 1


def test_open_reads_compressed_writes(tmp_path: Path) -> None:
    values = values_of("int32", (4, 16, 16))
    path = tmp_path / "rice.fits"
    hdu = fits.CompImageHDU(da.from_array(values, chunks=(1, 16, 16)), name="SCI")
    dafits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    with dafits.open(path) as hdul:
        assert hdul["SCI"].header["EXTNAME"] == "SCI"
        np.testing.assert_array_equal(hdul["SCI"].data.compute(), values)


@pytest.mark.parametrize("compute", [True, False])
def test_compressed_beside_plain_images(tmp_path: Path, compute: bool) -> None:
    """Compressed and uncompressed dask images, and a table, in one file."""
    plain = values_of("float32", (6, 10, 12), seed=1)
    packed = values_of("int16", (3, 40, 50), seed=2)
    after = values_of("float64", (5, 7), seed=3)
    table = fits.BinTableHDU.from_columns([fits.Column("A", "J", array=[1, 2, 3])])
    path = tmp_path / "mixed.fits"
    written = dafits.HDUList(
        [
            fits.PrimaryHDU(da.from_array(plain, chunks=(2, 10, 12))),
            fits.CompImageHDU(
                da.from_array(packed, chunks=(1, 20, 50)), tile_shape=(1, 10, 50)
            ),
            table,
            fits.ImageHDU(da.from_array(after, chunks=(2, 7))),
        ]
    ).writeto(path, compute=compute)
    if not compute:
        assert not path.exists()
        assert written is not None
        written.compute()
    with fits.open(path) as hdul:
        np.testing.assert_array_equal(hdul[0].data, plain)
        np.testing.assert_array_equal(hdul[1].data, packed)
        np.testing.assert_array_equal(hdul[2].data["A"], [1, 2, 3])
        np.testing.assert_array_equal(hdul[3].data, after)
    assert not list(tmp_path.glob(".*"))


@pytest.mark.parametrize("compute", [True, False])
def test_shared_work_is_computed_once(tmp_path: Path, compute: bool) -> None:
    """An image and a compressed copy of it compute their source blocks once."""
    calls: list[int] = []

    def counted(block: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        calls.append(block.size)
        return block

    values = values_of("int16", (4, 20, 30))
    source = da.from_array(values, chunks=(1, 20, 30)).map_blocks(counted)
    written = dafits.HDUList(
        [
            fits.PrimaryHDU(source),
            fits.CompImageHDU(source, tile_shape=(1, 20, 30)),
        ]
    ).writeto(tmp_path / "twice.fits", compute=compute)
    if written is not None:
        written.compute()
    # astropy's CompImageHDU probes the data with a tiny block of its own
    assert calls.count(20 * 30) == 4
    with fits.open(tmp_path / "twice.fits") as hdul:
        np.testing.assert_array_equal(hdul[0].data, values)
        np.testing.assert_array_equal(hdul[1].data, values)


def test_compressed_append(tmp_path: Path) -> None:
    path = tmp_path / "grow.fits"
    fits.writeto(path, np.zeros((2, 2), "float32"))
    values = values_of("uint16", (10, 10))
    _append_to_file(path, [fits.CompImageHDU(da.from_array(values, chunks=(5, 10)))])
    with fits.open(path) as hdul:
        np.testing.assert_array_equal(hdul[0].data, np.zeros((2, 2)))
        np.testing.assert_array_equal(hdul[1].data, values)
    assert not list(tmp_path.glob(".*"))


def test_failed_compression_leaves_no_spill(tmp_path: Path) -> None:
    def explode(_block: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        msg = "boom"
        raise RuntimeError(msg)

    lazy = da.zeros((4, 8, 8), chunks=(1, 8, 8), dtype="float32").map_blocks(
        explode, dtype="float32"
    )
    hdu = fits.CompImageHDU(lazy, compression_type="GZIP_2")
    with pytest.raises(RuntimeError, match="boom"):
        dafits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / "x.fits")
    assert not list(tmp_path.iterdir())


def test_tile_order() -> None:
    tile = (1, 8, 30)
    assert _is_tile_ordered(((1, 1, 1), (20,), (30,)), tile)
    assert _is_tile_ordered(((1, 1), (8, 8, 4), (30,)), tile)
    assert _is_tile_ordered(((2,), (20,), (30,)), tile)
    assert not _is_tile_ordered(((2,), (8, 8, 4), (30,)), tile)
    assert not _is_tile_ordered(((1, 1), (7, 7, 6), (30,)), tile)
    assert not _is_tile_ordered(((1,), (20,), (15, 15)), tile)


def test_runs_must_cover_every_row_once() -> None:
    def run(first_row: int, tiles: int) -> _TileRun:
        return _TileRun("", first_row, {"COMPRESSED_DATA": [1] * tiles}, {})

    _check_runs_in_order([run(0, 2), run(2, 3)], "COMPRESSED_DATA")
    for runs in ([run(0, 2), run(3, 1)], [run(0, 2), run(1, 2)], [run(1, 2)]):
        with pytest.raises(RuntimeError, match="follow row"):
            _check_runs_in_order(runs, "COMPRESSED_DATA")


def test_seed_for_row_wraps() -> None:
    assert _choose_seed_for_row(1, 0) == 1
    assert _choose_seed_for_row(42, 10) == 52
    assert _choose_seed_for_row(9999, 2) == 1
    assert _choose_seed_for_row(10000, 10000) == 10000


def test_compressed_write_under_distributed(tmp_path: Path) -> None:
    distributed = pytest.importorskip("distributed")
    values = values_of("float32", (6, 32, 64))
    with (
        distributed.LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None
        ) as cluster,
        distributed.Client(cluster),
    ):
        lazy = da.from_array(values, chunks=(1, 32, 64)) * 2
        hdu = fits.CompImageHDU(
            lazy, compression_type="GZIP_2", quantize_level=0, tile_shape=(1, 8, 64)
        )
        dafits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / "out.fits")
    with fits.open(tmp_path / "out.fits") as hdul:
        np.testing.assert_array_equal(hdul[1].data, values * 2)


@pytest.mark.parametrize("hcomp_scale", [0, 2.5])
def test_hcompress_matches_astropy(tmp_path: Path, hcomp_scale: float) -> None:
    values = values_of("int32", (64, 48)) // 1024
    settings: dict[str, Any] = {
        "compression_type": "HCOMPRESS_1",
        "hcomp_scale": hcomp_scale,
        "tile_shape": (16, 48),
    }
    reference = tmp_path / "astropy.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(values, **settings)]).writeto(
        reference
    )
    ours = tmp_path / "dafits.fits"
    lazy = da.from_array(values, chunks=(32, 48))
    dafits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(lazy, **settings)]).writeto(
        ours
    )
    np.testing.assert_array_equal(read_back(ours)[0], read_back(reference)[0])


def test_hcompress_on_parallel_threads(tmp_path: Path) -> None:
    # cfitsio's HCompress is not thread-safe, so blocks must take turns
    values = values_of("int32", (1024, 64)) // 1024
    settings: dict[str, Any] = {
        "compression_type": "HCOMPRESS_1",
        "tile_shape": (16, 64),
    }
    path = tmp_path / "hcompress.fits"
    lazy = da.from_array(values, chunks=(16, 64))
    with dask.config.set(scheduler="threads", num_workers=8):
        dafits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(lazy, **settings)]
        ).writeto(path)
        np.testing.assert_array_equal(read_back(path)[0], values)
        with dafits.open(path, chunks=(16, 64)) as hdul:
            np.testing.assert_array_equal(hdul[1].data.compute(), values)


def test_choose_tile_chunks_keeps_cuts_or_chooses_afresh() -> None:
    shape, dtype, tile = (1000, 4000, 4000), np.dtype("float32"), (1, 8, 30)
    ordered = da.core.normalize_chunks((1, 400, 4000), shape)
    assert _choose_tile_chunks(ordered, shape, dtype, tile) == ordered
    near = da.core.normalize_chunks((2, 7, 4000), shape)
    assert _choose_tile_chunks(near, shape, dtype, tile) == (1, 8, 4000)
    # Whole spectra: cutting the leading axes would make 1 x 8 x 90 blocks
    spectra = da.core.normalize_chunks((1000, 100, 100), shape)
    chosen = da.core.normalize_chunks(
        _choose_tile_chunks(spectra, shape, dtype, tile), shape
    )
    assert _is_tile_ordered(chosen, tile)
    assert 2 * math.prod(max(axis) for axis in chosen) >= 1000 * 100 * 100
