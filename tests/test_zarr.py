"""Copying images between FITS and zarr."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import dafits
import dask.array as da
import numpy as np
import pytest
from astropy.io import fits
from dafits.chunks import _name_axes

from .conftest import values_of, wcs_header

zarr = pytest.importorskip("zarr")
dzarr = pytest.importorskip("dafits.zarr")


def test_fits_to_zarr_and_back(tmp_path: Path, write_fits: Callable[..., Path]) -> None:
    values = values_of("float32", (8, 30, 40))
    source = write_fits(values, header=wcs_header(3))
    store = tmp_path / "cube.zarr"
    dzarr.fits_to_zarr(
        source, store, chunks={"FREQ": -1, "DEC": 10, "RA": 20}, shards=(8, 30, 40)
    )
    stored = zarr.open_array(store, mode="r")
    assert stored.chunks == (8, 10, 20)
    assert stored.shards == (8, 30, 40)
    assert stored.metadata.to_dict()["dimension_names"] == ("freq", "dec", "ra")
    data, header = dzarr.read_zarr(store)
    np.testing.assert_array_equal(data.compute(), values)
    assert header is not None
    assert header["CTYPE3"] == "FREQ"
    back = tmp_path / "back.fits"
    dzarr.zarr_to_fits(store, back)
    with fits.open(back) as hdul:
        np.testing.assert_array_equal(hdul[0].data, values)
        assert hdul[0].header["CRVAL2"] == 2.0
        assert list(hdul[0].header["HISTORY"]) == ["made for a test", "a second line"]


def test_fits_to_zarr_reads_scaled_values(
    tmp_path: Path, write_fits: Callable[..., Path]
) -> None:
    """Values are stored as read, scaled, with the header astropy leaves."""
    values = values_of("uint16", (4, 6))
    source = write_fits(values)
    dzarr.fits_to_zarr(source, tmp_path / "u.zarr")
    data, header = dzarr.read_zarr(tmp_path / "u.zarr")
    assert data.dtype == np.uint16
    np.testing.assert_array_equal(data.compute(), values)
    assert header is not None


def test_fits_to_zarr_from_an_extension(
    tmp_path: Path, write_fits: Callable[..., Path]
) -> None:
    values = values_of("int16", (5, 7))
    source = write_fits(values, as_extension=True)
    dzarr.fits_to_zarr(source, tmp_path / "e.zarr", ext="SCI")
    data, header = dzarr.read_zarr(tmp_path / "e.zarr")
    np.testing.assert_array_equal(data.compute(), values)
    assert header is not None
    assert header["EXTNAME"] == "SCI"


def test_to_zarr_aligns_blocks_to_shards(tmp_path: Path) -> None:
    """Blocks that split a shard are rechunked, so no two tasks write one file."""
    values = values_of("float64", (20, 30))
    lazy = da.from_array(values, chunks=(7, 11))
    with pytest.warns(
        UserWarning, match=r"Rechunking from blocks of \(7, 11\) to \(10, 30\)"
    ):
        dzarr.to_zarr(lazy, tmp_path / "s.zarr", chunks=(5, 10), shards=(10, 30))
    np.testing.assert_array_equal(zarr.open_array(tmp_path / "s.zarr")[:], values)


def test_to_zarr_takes_chunks_from_dask(tmp_path: Path) -> None:
    lazy = da.from_array(values_of("int32", (9, 10)), chunks=(4, 10))
    dzarr.to_zarr(lazy, tmp_path / "c.zarr")
    stored = zarr.open_array(tmp_path / "c.zarr")
    assert stored.chunks == (4, 10)
    data, header = dzarr.read_zarr(tmp_path / "c.zarr")
    assert header is None
    assert data.chunks == ((4, 4, 1), (10,))


def test_write_zarr_group_computes_shared_work_once(tmp_path: Path) -> None:
    calls: list[int] = []

    def counted(block: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        if block.size:
            calls.append(1)
        return block * 2

    base = da.from_array(values_of("float32", (6, 8)), chunks=(3, 8))
    shared = base.map_blocks(counted, dtype="float32")
    written = dzarr.write_zarr_group(
        tmp_path / "g.zarr",
        {"double": shared, "quad": shared * 2},
        headers={"double": wcs_header(2)},
        compute=False,
    )
    assert written is not None
    assert not calls
    written.compute()
    assert len(calls) == 2
    double, header = dzarr.read_zarr(tmp_path / "g.zarr", name="double")
    quad, no_header = dzarr.read_zarr(tmp_path / "g.zarr", name="quad")
    np.testing.assert_array_equal(quad.compute(), 2 * double.compute())
    assert header is not None
    assert no_header is None


def test_write_zarr_group_of_mixed_shapes_stays_linear(tmp_path: Path) -> None:
    """A cube and a map written together, without dask aligning their chunks.

    Aligning them made dask warn of 81 * 81 blocks, an error under this suite's
    filterwarnings, though the gather task only ever listed each block once.
    """
    cube = da.from_array(values_of("float32", (3, 9, 9)), chunks=(3, 1, 1))
    peak = cube.max(axis=0)
    written = dzarr.write_zarr_group(
        tmp_path / "g.zarr", {"cube": cube, "peak": peak}, compute=False
    )
    assert written is not None
    assert len(written.__dask_graph__()) < 10 * (cube.npartitions + peak.npartitions)
    written.compute()
    stored, _ = dzarr.read_zarr(tmp_path / "g.zarr", name="peak")
    np.testing.assert_array_equal(stored.compute(), peak.compute())


def test_read_zarr_reads_rm_lite_stores(tmp_path: Path) -> None:
    """A store made the way rm-lite makes them."""
    header = wcs_header(3)
    values = values_of("float32", (4, 5, 6))
    sink = zarr.create_array(
        store=str(tmp_path / "rm.zarr"),
        shape=values.shape,
        chunks=(4, 2, 6),
        dtype=values.dtype,
    )
    sink[:] = values
    sink.attrs["fits_header"] = header.tostring()
    data, read_header = dzarr.read_zarr(tmp_path / "rm.zarr")
    np.testing.assert_array_equal(data.compute(), values)
    assert read_header is not None
    assert read_header["CTYPE1"] == "RA---SIN"


def test_existing_store_needs_overwrite(tmp_path: Path) -> None:
    lazy = da.zeros((2, 2), chunks=1)
    dzarr.to_zarr(lazy, tmp_path / "o.zarr")
    with pytest.raises(Exception, match=r"exists|contains"):
        dzarr.to_zarr(lazy, tmp_path / "o.zarr")
    dzarr.to_zarr(lazy + 1, tmp_path / "o.zarr", overwrite=True)
    np.testing.assert_array_equal(zarr.open_array(tmp_path / "o.zarr")[:], 1)


def test_name_axes() -> None:
    assert _name_axes(wcs_header(4), 4) == ("stokes", "freq", "dec", "ra")
    assert _name_axes(None, 2) == ("axis2", "axis1")
    header = fits.Header({"CTYPE1": "FREQ", "CTYPE2": "FREQ"})
    assert _name_axes(header, 3) == ("axis3", "axis2", "axis1")


def test_name_axes_of_squeezed_arrays() -> None:
    """Length-1 axes dropped from the array are skipped, wherever they sit."""
    header = wcs_header(4)  # RA, DEC, FREQ, STOKES
    header.update({"NAXIS": 4, "NAXIS1": 8, "NAXIS2": 6, "NAXIS3": 5, "NAXIS4": 1})
    assert _name_axes(header, 3) == ("freq", "dec", "ra")
    header["CTYPE3"], header["CTYPE4"] = "STOKES", "FREQ"
    header["NAXIS3"], header["NAXIS4"] = 1, 5
    assert _name_axes(header, 3) == ("freq", "dec", "ra")
    # Not a squeeze of this header: name the first axes, as for a full array
    assert _name_axes(header, 2) == ("dec", "ra")


def test_to_zarr_names_squeezed_dimensions(tmp_path: Path) -> None:
    header = wcs_header(4)
    header["CTYPE3"], header["CTYPE4"] = "STOKES", "FREQ"
    header.update({"NAXIS": 4, "NAXIS1": 4, "NAXIS2": 3, "NAXIS3": 1, "NAXIS4": 2})
    cube = da.zeros((2, 3, 4), dtype="f4")
    dzarr.to_zarr(cube, tmp_path / "s.zarr", header=header)
    names = zarr.open_array(tmp_path / "s.zarr").metadata.to_dict()["dimension_names"]
    assert names == ("freq", "dec", "ra")


def test_dafits_open_matches_after_round_trip(
    tmp_path: Path, write_fits: Callable[..., Path]
) -> None:
    values = values_of("float64", (3, 4, 5))
    source = write_fits(values, header=wcs_header(3))
    dzarr.fits_to_zarr(source, tmp_path / "r.zarr", compute=True)
    dzarr.zarr_to_fits(tmp_path / "r.zarr", tmp_path / "r.fits")
    with dafits.open(tmp_path / "r.fits") as hdul, fits.open(source) as reference:
        np.testing.assert_array_equal(hdul[0].data.compute(), reference[0].data)
        assert hdul[0].header["CTYPE1"] == reference[0].header["CTYPE1"]
