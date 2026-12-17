"""The astropy mirror: dafits must read and write what astropy does, lazily."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dafits
import dask.array as da
import numpy as np
import pytest
from astropy.io import fits
from dafits.chunks import _resolve_axes, choose_chunks
from dafits.core import _find_box, _plan_runs, read_region
from dask.callbacks import Callback

from .conftest import read_image, values_of, wcs_header


def count_computes(function: Callable[[], Any]) -> int:
    """Run a function and count the dask computations it starts."""
    started: list[int] = []

    class Count(Callback):
        def _start(self, dsk: Any) -> None:
            started.append(len(dsk))

    with Count():
        function()
    return len(started)


@pytest.mark.parametrize(
    "dtype", ["float32", "int16", "uint16", "int8", "uint8", "float64"]
)
def test_open_matches_astropy(dtype: str, write_fits: Callable[..., Path]) -> None:
    """Data, dtype and header match astropy's once it has read the data."""
    data = values_of(dtype, (2, 5, 6, 7))
    path = write_fits(data, header=wcs_header(4))
    with dafits.open(path) as lazy, fits.open(path) as reference:
        assert isinstance(lazy, dafits.HDUList)
        assert isinstance(lazy[0].data, da.Array)
        expected = reference[0].data
        assert lazy[0].data.dtype == expected.dtype.newbyteorder("=")
        np.testing.assert_array_equal(lazy[0].data.compute(), expected)
        assert lazy[0].header == reference[0].header


def test_scaled_header_matches_astropy(tmp_path: Path) -> None:
    """A scaled image's header changes as astropy changes it on reading the data."""
    hdu = fits.PrimaryHDU(values_of("float32", (4, 5)) / 1e3)
    hdu.scale("int16", bscale=1e-3, bzero=1.5)
    path = tmp_path / "scaled.fits"
    hdu.writeto(path)
    with dafits.open(path) as lazy, fits.open(path) as reference:
        expected = reference[0].data
        np.testing.assert_array_equal(lazy[0].data.compute(), expected)
        assert lazy[0].header == reference[0].header


def test_open_reads_nothing(write_fits: Callable[..., Path]) -> None:
    """Opening, inspecting and slicing start no computation."""
    path = write_fits(values_of("float32", (8, 32, 32)))

    def inspect() -> None:
        with dafits.open(path) as hdul:
            hdul.info(output=False)
            _ = hdul[0].data[2:4, 5].shape
            hdul.verify("silentfix")

    assert count_computes(inspect) == 0


def test_graph_is_one_small_layer(write_fits: Callable[..., Path]) -> None:
    """One layer of tasks that carry a location, not data."""
    values = values_of("float32", (64, 64, 64))
    path = write_fits(values)
    data = read_image(path, chunks=(1, 64, 64))
    assert data.numblocks == (64, 1, 1)
    assert len(data.dask.layers) == 1
    assert len(pickle.dumps(dict(data.__dask_graph__()))) < values.nbytes / 20


def test_reads_refuse_a_rewritten_file(write_fits: Callable[..., Path]) -> None:
    """Offsets found at open are not trusted once the file is rewritten."""
    path = write_fits(values_of("float32", (4, 8)))
    data = read_image(path)
    header = fits.Header()
    header["HISTORY"] = "a longer header moves the data"
    write_fits(values_of("float32", (4, 8), seed=5), header=header)
    with pytest.raises(OSError, match="has changed since it was opened"):
        data.compute()


def test_task_names_follow_the_file(write_fits: Callable[..., Path]) -> None:
    """The same file read twice shares tasks; a rewritten one does not."""
    path = write_fits(values_of("float32", (4, 8)))
    first, again = read_image(path), read_image(path)
    assert first.name == again.name
    write_fits(values_of("float32", (4, 8), seed=5))
    assert read_image(path).name != first.name


def test_getdata_finds_extensions_as_astropy_does(tmp_path: Path) -> None:
    """No extension means the primary, or the first extension when the primary is empty."""
    data = values_of("int32", (3, 4))
    path = tmp_path / "ext.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, name="SCI")]).writeto(path)
    cases: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        ((), {}),
        ((1,), {}),
        (("SCI",), {}),
        (("SCI", 1), {}),
        ((), {"ext": 1}),
        ((), {"extname": "SCI"}),
    ]
    for args, kwargs in cases:
        np.testing.assert_array_equal(
            dafits.getdata(path, *args, **kwargs).compute(), data
        )
    _, header = dafits.getdata(path, header=True)
    assert header["EXTNAME"] == "SCI"
    empty = tmp_path / "empty.fits"
    fits.PrimaryHDU().writeto(empty)
    with pytest.raises(IndexError, match="No data in Primary HDU"):
        dafits.getdata(empty)


def test_tables_stay_astropys(tmp_path: Path) -> None:
    """Table HDUs come back as astropy reads them, loaded before the file closes."""
    table = fits.BinTableHDU.from_columns(
        [fits.Column(name="Flux", format="E", array=np.arange(4.0))]
    )
    path = tmp_path / "t.fits"
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    data = dafits.getdata(path, 1, upper=True)
    assert isinstance(data, fits.FITS_rec)
    np.testing.assert_array_equal(data["FLUX"], np.arange(4.0))


def test_compressed_open_aligns_chunks_to_tiles(tmp_path: Path) -> None:
    """Compressed images read through astropy, in chunks of whole tiles."""
    data = values_of("int32", (6, 40, 30))
    path = tmp_path / "c.fits"
    comp = fits.CompImageHDU(data, compression_type="RICE_1", tile_shape=(1, 8, 30))
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto(path)
    with dafits.open(path, chunks={1: 12}) as hdul:
        lazy = hdul[1].data
        np.testing.assert_array_equal(lazy.compute(), data)
    auto = read_image(path, 1)
    assert all(size % 8 == 0 for size in auto.chunks[1][:-1])


def test_whole_axes_by_name(write_fits: Callable[..., Path]) -> None:
    """A CTYPE name keeps that axis whole, and an unknown one is refused."""
    path = write_fits(values_of("float32", (1, 12, 50, 40)), header=wcs_header(4))
    data = read_image(path, whole_axes=("FREQ",))
    assert data.chunks[1] == (12,)
    with pytest.raises(ValueError, match="matches 0"):
        dafits.getdata(path, whole_axes=["VELO"])


def test_auto_chunks_are_contiguous() -> None:
    """Auto chunks fill from the last axis, so a block is one run of bytes."""
    shape = (100, 200, 300)
    chunks = choose_chunks(shape, "float32", target_bytes=4 * 300 * 200 * 7)
    assert chunks == (7, 200, 300)
    box = _find_box(tuple(slice(0, c) for c in chunks), shape)
    assert len(_plan_runs(shape, box, 4, 0).offsets) == 1
    banded = choose_chunks(
        shape, "float32", target_bytes=4 * 100 * 300 * 3, whole_axes=[0]
    )
    assert banded == (100, 3, 300)
    assert _resolve_axes([-1, 0], 3) == (2, 0)


def test_unsupported_modes_and_objects(write_fits: Callable[..., Path]) -> None:
    path = write_fits(values_of("float32", (2, 2)))
    with pytest.raises(NotImplementedError, match="read-only"):
        dafits.open(path, mode="update")
    with path.open("rb") as handle:
        not_a_path: Any = handle
        with pytest.raises(TypeError, match="path or URL"):
            dafits.open(not_a_path)


@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "int16", "uint16", "int8", "uint32", "int64"]
)
def test_writeto_round_trips(dtype: str, tmp_path: Path) -> None:
    """Dask data written by dafits read back in astropy, header and all."""
    data = values_of(dtype, (3, 20, 17))
    lazy = da.from_array(data, chunks=(2, 7, 5))
    header = wcs_header(3)
    path = tmp_path / "out.fits"
    dafits.writeto(path, lazy, header)
    with fits.open(path) as hdul:
        hdul.verify("exception")
        np.testing.assert_array_equal(hdul[0].data, data)
        assert hdul[0].header["CTYPE3"] == "FREQ"
        assert list(hdul[0].header["HISTORY"]) == list(header["HISTORY"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.fits"]


def test_writeto_refuses_to_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "out.fits"
    dafits.writeto(path, da.zeros((2, 2)))
    with pytest.raises(OSError, match="already exists"):
        dafits.writeto(path, da.ones((2, 2)))
    dafits.writeto(path, da.ones((2, 2)), overwrite=True)
    np.testing.assert_array_equal(fits.getdata(path), 1)


def test_failed_write_leaves_nothing(tmp_path: Path) -> None:
    """A block that fails to compute leaves neither the file nor a partial one."""

    def explode(_block: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        msg = "boom"
        raise RuntimeError(msg)

    bad = da.zeros((4, 4), chunks=2).map_blocks(explode, dtype=float)
    with pytest.raises(RuntimeError, match="boom"):
        dafits.writeto(tmp_path / "out.fits", bad)
    assert list(tmp_path.iterdir()) == []


def test_delayed_write(tmp_path: Path) -> None:
    """compute=False defers the data, and the file appears when it is computed."""
    path = tmp_path / "later.fits"
    pending = dafits.writeto(path, da.arange(12.0).reshape(3, 4), compute=False)
    assert pending is not None
    assert not path.exists()
    pending.compute()
    np.testing.assert_array_equal(fits.getdata(path), np.arange(12.0).reshape(3, 4))


def test_hdulist_with_tables_and_images(tmp_path: Path) -> None:
    """Images (dask and numpy) and tables in one file, in order."""
    lazy = da.from_array(values_of("float32", (5, 6)), chunks=2)
    eager = values_of("int16", (3, 3))
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="A", format="J", array=np.arange(5)),
            fits.Column(name="B", format="10A", array=["x"] * 5),
        ],
        name="CAT",
    )
    hdul = dafits.HDUList(
        [fits.PrimaryHDU(eager), table, fits.ImageHDU(lazy, name="LAZY")]
    )
    path = tmp_path / "multi.fits"
    hdul.writeto(path)
    with fits.open(path) as back:
        back.verify("exception")
        np.testing.assert_array_equal(back[0].data, eager)
        np.testing.assert_array_equal(back["CAT"].data["A"], np.arange(5))
        np.testing.assert_array_equal(back["LAZY"].data, lazy.compute())


def test_random_groups_round_trip(tmp_path: Path) -> None:
    """Random-groups (UVFITS) HDUs are written by astropy, as astropy writes them."""
    visibilities = values_of("float32", (6, 1, 1, 2, 3))
    groups = fits.GroupData(
        visibilities,
        parnames=["UU", "VV"],
        pardata=[np.arange(6.0), np.arange(6.0) * 2],
        bitpix=-32,
    )
    source = tmp_path / "vis.uvfits"
    fits.HDUList([fits.GroupsHDU(groups)]).writeto(source)
    with dafits.open(source) as hdul:
        hdul.writeto(tmp_path / "copy.uvfits")
    with fits.open(source) as want, fits.open(tmp_path / "copy.uvfits") as got:
        assert isinstance(got[0], fits.GroupsHDU)
        np.testing.assert_array_equal(got[0].data.data, want[0].data.data)
        np.testing.assert_array_equal(got[0].data.par("VV"), want[0].data.par("VV"))


def test_delayed_append_waits_for_compute(tmp_path: Path) -> None:
    """compute=False leaves the file alone until the write is computed."""
    path = tmp_path / "grow.fits"
    fits.writeto(path, np.zeros((2, 2), "float32"))
    before = path.read_bytes()
    values = values_of("float32", (4, 5))
    pending = dafits.append(path, da.from_array(values, chunks=2), compute=False)
    assert path.read_bytes() == before
    assert pending is not None
    pending.compute()
    np.testing.assert_array_equal(fits.getdata(path, 1), values)


def test_delayed_append_refuses_a_changed_file(tmp_path: Path) -> None:
    """A delayed append does not write over HDUs added since it was planned."""
    path = tmp_path / "grow.fits"
    fits.writeto(path, np.zeros((2, 2), "float32"))
    pending = dafits.append(path, da.zeros((3, 3), chunks=3), compute=False)
    fits.append(path, np.ones((2, 2), "float32"))
    assert pending is not None
    with pytest.raises(RuntimeError, match="no longer ends at byte"):
        pending.compute()
    np.testing.assert_array_equal(fits.getdata(path, 1), np.ones((2, 2)))


def test_append_sets_extend(tmp_path: Path) -> None:
    """A primary header saying EXTEND = F says T once extensions follow."""
    path = tmp_path / "grow.fits"
    hdu = fits.PrimaryHDU(np.zeros((2, 2), "float32"))
    hdu.header["EXTEND"] = False
    hdu.writeto(path)
    dafits.append(path, da.ones((2, 2), chunks=1))
    assert fits.getheader(path)["EXTEND"] is True
    assert len(fits.open(path)) == 2


def test_append_extends_in_place(tmp_path: Path) -> None:
    """append adds extensions after what is there, or starts the file."""
    path = tmp_path / "grow.fits"
    first = da.from_array(values_of("float32", (4, 4)), chunks=2)
    second = da.from_array(values_of("int32", (2, 3, 4)), chunks=1)
    dafits.append(path, first)
    dafits.append(path, second, fits.Header({"EXTNAME": "TWO"}))
    with fits.open(path) as hdul:
        assert len(hdul) == 2
        np.testing.assert_array_equal(hdul[0].data, first.compute())
        np.testing.assert_array_equal(hdul["TWO"].data, second.compute())


def test_failed_append_restores_the_file(tmp_path: Path) -> None:
    path = tmp_path / "keep.fits"
    dafits.writeto(path, da.ones((2, 2)))
    before = path.read_bytes()

    def explode(_block: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        msg = "boom"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        dafits.append(path, da.zeros((4, 4), chunks=2).map_blocks(explode, dtype=float))
    assert path.read_bytes() == before


def test_writes_under_distributed(
    tmp_path: Path, write_fits: Callable[..., Path]
) -> None:
    """Under distributed, dafits writes the data. astropy writes zeros in this case."""
    distributed = pytest.importorskip("distributed")
    source = write_fits(values_of("float32", (6, 64, 64)), header=wcs_header(3))
    with (
        distributed.LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None
        ) as cluster,
        distributed.Client(cluster),
    ):
        lazy, header = dafits.getdata(source, header=True, chunks=(2, 32, 64))
        assert isinstance(lazy, da.Array)
        dafits.writeto(tmp_path / "out.fits", lazy * 3, header)
        with dafits.open(tmp_path / "out.fits") as back:
            np.testing.assert_array_equal(
                back[0].data.compute(), fits.getdata(source) * 3
            )


def test_slices_read_only_their_region(
    write_fits: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slice of a block is fused into its read, so only the slice is read."""
    values = values_of("float32", (8, 16, 20))
    path = write_fits(values)
    reads: list[Any] = []

    def counted(location: Any, index: Any = ..., memmap: bool | None = None) -> Any:
        reads.append(index)
        return read_region(location, index, memmap=memmap)

    monkeypatch.setattr("dafits.mirror.read_region", counted)
    data = read_image(path, chunks=(4, 16, 20))
    np.testing.assert_array_equal(data[5].compute(), values[5])
    assert reads == [(5, slice(0, 16, None), slice(0, 20, None))]
    reads.clear()
    np.testing.assert_array_equal(data[:, 2:4, 7].compute(), values[:, 2:4, 7])
    assert [index[1:] for index in reads] == [(slice(2, 4, None), 7)] * 2


@pytest.mark.parametrize("memmap", [None, False, True])
def test_memmap_chooses_how_tasks_read(
    memmap: bool | None,
    write_fits: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """getdata and open pass memmap to each read, as astropy's open takes it."""
    values = values_of("float32", (8, 16, 20))
    path = write_fits(values)
    asked: list[bool | None] = []

    def counted(location: Any, index: Any = ..., memmap: bool | None = None) -> Any:
        asked.append(memmap)
        return read_region(location, index, memmap=memmap)

    monkeypatch.setattr("dafits.mirror.read_region", counted)
    data = dafits.getdata(path, memmap=memmap, chunks=(4, 16, 20))
    assert isinstance(data, da.Array)
    np.testing.assert_array_equal(data[:, 3:5, 2:9].compute(), values[:, 3:5, 2:9])
    with dafits.open(path, memmap=memmap, chunks=(8, 16, 20)) as hdul:
        np.testing.assert_array_equal(hdul[0].data.compute(), values)
    assert asked == [memmap] * 3


@pytest.mark.parametrize(
    "index",
    [
        (np.array([3, 1, 1]),),
        (slice(None), [0, 15, -1]),
        (2, slice(1, 5), np.array([19, 0])),
        (np.arange(8) % 2 == 0, 4),
        (Ellipsis, [2, 3]),
    ],
)
def test_fancy_indexing_matches_dask(
    write_fits: Callable[..., Path], index: tuple[Any, ...]
) -> None:
    """Fancy indexing gives what dask gives for the same values in memory.

    That is numpy's answer, except where dask's own differs, as when an int
    and an array are split by a slice.
    """
    values = values_of("int32", (8, 16, 20))
    data = read_image(write_fits(values), chunks=(3, 16, 20))
    expected = da.from_array(values, chunks=(3, 16, 20))[index].compute()
    np.testing.assert_array_equal(data[index].compute(), expected)
