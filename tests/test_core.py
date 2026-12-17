"""dafits.core against astropy as the reference."""

from __future__ import annotations

import pickle
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dafits.core
import numpy as np
import pytest
from astropy.io import fits
from dafits.core import (
    FitsTarget,
    _find_box,
    _merge_runs,
    _plan_runs,
    append_image,
    create,
    locate,
    read_region,
    write_region,
)

from .conftest import values_of, wcs_header

DTYPES = [
    "float32",
    "float64",
    "int16",
    "int32",
    "int64",
    "uint8",
    "int8",
    "uint16",
    "uint32",
    "uint64",
]


def random_index(rng: np.random.Generator, shape: tuple[int, ...]) -> tuple[Any, ...]:
    """A random basic index: ints, slices with steps of either sign, and full axes."""
    index: list[Any] = []
    for size in shape:
        match rng.integers(4):
            case 0:
                index.append(int(rng.integers(-size, size)))
            case 1:
                index.append(slice(None))
            case 2:
                start, stop = sorted(rng.integers(0, size + 1, 2))
                index.append(slice(int(start), int(stop)))
            case _:
                step = int(rng.choice([-3, -1, 2, 3]))
                index.append(slice(int(rng.integers(0, size)), None, step))
    return tuple(index)


@pytest.mark.parametrize("dtype", DTYPES)
def test_location_matches_astropy(dtype: str, write_fits: Callable[..., Path]) -> None:
    """Offset, shape and dtype agree with what astropy reports and reads."""
    data = values_of(dtype, (3, 4, 5))
    path = write_fits(data)
    location = locate(path)
    with fits.open(path) as hdul:
        assert location.offset == hdul.fileinfo(0)["datLoc"]
        reference = hdul[0].data
    assert location.direct
    assert location.shape == reference.shape
    assert np.dtype(location.dtype) == reference.dtype.newbyteorder("=")
    assert pickle.loads(pickle.dumps(location)) == location


@pytest.mark.parametrize("dtype", DTYPES)
def test_read_region_matches_astropy(
    dtype: str, write_fits: Callable[..., Path]
) -> None:
    """Any basic index reads the same values astropy does."""
    data = values_of(dtype, (4, 6, 7, 9))
    path = write_fits(data)
    location = locate(path)
    reference = fits.getdata(path)
    rng = np.random.default_rng(1)
    for _ in range(60):
        index = random_index(rng, data.shape)
        for memmap in (False, True):
            got = read_region(location, index, memmap=memmap)
            assert got.dtype.isnative
            np.testing.assert_array_equal(got, reference[index], err_msg=str(index))


@pytest.mark.parametrize(("max_gap", "max_span"), [(0, 1), (10**9, 10**9), (64, 200)])
def test_merging_does_not_change_values(
    max_gap: int, max_span: int, write_fits: Callable[..., Path]
) -> None:
    """Reading run by run, all in one span, or in between, gives the same values."""
    data = values_of("float32", (5, 40, 30))
    location = locate(write_fits(data))
    index = (slice(1, 4), slice(3, 31), slice(7, 19))
    got = read_region(location, index, max_gap=max_gap, max_span=max_span, memmap=False)
    np.testing.assert_array_equal(got, data[index])


def test_runs_join_whole_trailing_axes() -> None:
    """Whole rows are one run per plane, whole planes one run."""
    shape = (4, 10, 8)
    rows = _plan_runs(shape, _find_box((slice(1, 3), slice(2, 5)), shape), 4, 100)
    assert rows.nbytes == 3 * 8 * 4
    np.testing.assert_array_equal(
        rows.offsets, 100 + 4 * np.array([1 * 80 + 16, 2 * 80 + 16])
    )
    planes = _plan_runs(shape, _find_box(slice(1, 3), shape), 4, 0)
    assert len(planes.offsets) == 1
    assert planes.nbytes == 2 * 80 * 4


def test_spans_bounded() -> None:
    """A span stops growing near max_span, and splits at wide gaps."""
    shape = (1, 100, 100)
    runs = _plan_runs(shape, _find_box((0, slice(None), slice(0, 10)), shape), 4, 0)
    spans = _merge_runs(runs, max_gap=10**6, max_span=4000)
    assert spans[0] == (0, 10)
    assert sum(stop - first for first, stop in spans) == 100
    assert len(_merge_runs(runs, max_gap=0, max_span=10**9)) == 100


def test_extension_by_name(write_fits: Callable[..., Path]) -> None:
    """EXTNAME finds the HDU, and its index is recorded."""
    data = values_of("int32", (5, 6))
    path = write_fits(data, as_extension=True)
    location = locate(path, "SCI")
    assert location.ext == 1
    np.testing.assert_array_equal(read_region(location), data)


def test_scaled_data_read_through_astropy(tmp_path: Path) -> None:
    """BSCALE/BZERO data are read through astropy's section, and scaled."""
    data = values_of("float32", (4, 5, 6)) / 1e3
    hdu = fits.PrimaryHDU(data.copy())
    hdu.scale("int16", bscale=1e-3, bzero=0.25)
    path = tmp_path / "scaled.fits"
    hdu.writeto(path)
    location = locate(path)
    assert not location.direct
    reference = fits.getdata(path)
    assert np.dtype(location.dtype) == reference.dtype.newbyteorder("=")
    index = (slice(1, 3), 2, slice(None, None, 2))
    np.testing.assert_array_equal(read_region(location, index), reference[index])
    raw = locate(path, do_not_scale_image_data=True)
    assert raw.direct
    np.testing.assert_array_equal(
        read_region(raw), fits.getdata(path, do_not_scale_image_data=True)
    )


def test_compressed_data_read_through_astropy(tmp_path: Path) -> None:
    """Tile-compressed data are read through astropy's section."""
    data = values_of("int32", (4, 30, 20))
    path = tmp_path / "comp.fits"
    fits.HDUList(
        [fits.PrimaryHDU(), fits.CompImageHDU(data, compression_type="RICE_1")]
    ).writeto(path)
    location = locate(path, 1)
    assert not location.direct
    index = (slice(None), slice(5, 25), 3)
    np.testing.assert_array_equal(read_region(location, index), data[index])


@pytest.mark.parametrize("suffix", [".gz", ".bz2", ".zip"])
def test_whole_file_compression_read_through_astropy(
    suffix: str, tmp_path: Path
) -> None:
    """Offsets in a gzip, bzip2 or zip file are not file offsets, so astropy reads them.

    Random values barely compress, so a direct read would pass the size check.
    """
    data = values_of("int16", (300, 400))
    plain = tmp_path / "image.fits"
    fits.writeto(plain, data)
    path = tmp_path / f"image.fits{suffix}"
    if suffix == ".zip":
        with zipfile.ZipFile(path, "w") as archive:
            archive.write(plain, "image.fits")
    else:
        fits.writeto(path, data)
    location = locate(path)
    assert not location.direct
    index = (slice(100, 200), 7)
    np.testing.assert_array_equal(read_region(location, index), data[index])


@pytest.mark.parametrize(
    "index",
    [
        (slice(None, None, 5), slice(2, 30, 3), 4),
        (slice(None, None, -7), 3, slice(None)),
        (2, slice(1, None, 9), slice(None, None, 2)),
    ],
)
def test_wide_steps_read_value_by_value(
    index: tuple[int | slice, ...],
    write_fits: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step that skips more than max_gap reads its values, not the box between them."""
    data = values_of("float32", (20, 40, 50))
    location = locate(write_fits(data))
    boxes: list[tuple[int, ...]] = []
    read_box = dafits.core._read_box

    def counted(*args: Any) -> None:
        boxes.append(args[3].shape)
        read_box(*args)

    monkeypatch.setattr("dafits.core._read_box", counted)
    got = read_region(location, index, max_gap=0, memmap=False)
    np.testing.assert_array_equal(got, data[index])
    stepped = [
        axis
        for axis, item in enumerate(index)
        if isinstance(item, slice) and abs(item.step or 1) > 1
    ]
    assert all(shape[stepped[0]] == 1 for shape in boxes)


def test_stepped_regions_own_their_memory(write_fits: Callable[..., Path]) -> None:
    """A stepped region read through its box is copied, not a view holding the box."""
    data = values_of("float32", (10, 20, 30))
    location = locate(write_fits(data))
    index = (slice(None), slice(None, None, 2), slice(1, None, 3))
    region = read_region(location, index, max_gap=10**9, memmap=False)
    np.testing.assert_array_equal(region, data[index])
    owner = region if region.base is None else region.base
    assert owner.nbytes == region.nbytes


@pytest.mark.parametrize(
    ("index", "mapped"),
    [
        ((slice(None), slice(4, 12), slice(8, 16)), True),
        ((slice(None), 5, 7), True),
        ((slice(None, None, 3),), True),
        ((slice(None), slice(4, 12)), False),
        ((2,), False),
    ],
    ids=["window", "spectrum", "wide step", "bands", "plane"],
)
def test_sparse_regions_are_memmapped(
    index: tuple[int | slice, ...],
    mapped: bool,
    write_fits: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows, spectra and wide steps map the file; whole rows and planes read it."""
    data = values_of("float32", (20, 64, 512))
    location = locate(write_fits(data))
    calls: list[str] = []
    read_mapped, read_box = dafits.core._read_mapped, dafits.core._read_box

    def mapping(*args: Any) -> Any:
        calls.append("mapped")
        return read_mapped(*args)

    def reading(*args: Any) -> Any:
        calls.append("read")
        return read_box(*args)

    monkeypatch.setattr("dafits.core._read_mapped", mapping)
    monkeypatch.setattr("dafits.core._read_box", reading)
    np.testing.assert_array_equal(read_region(location, index), data[index])
    assert calls == ["mapped" if mapped else "read"]


@pytest.mark.parametrize("memmap", [False, True])
@pytest.mark.parametrize("dtype", ["int16", "uint16", "float32"])
def test_read_region_into_out(
    memmap: bool, dtype: str, write_fits: Callable[..., Path]
) -> None:
    """A region read into `out` is cast to its dtype, and `out` comes back."""
    data = values_of(dtype, (6, 10, 12))
    location = locate(write_fits(data))
    index = (slice(1, 5), slice(2, 9), 3)
    out = np.full((4, 7), np.nan)
    got = read_region(location, index, memmap=memmap, out=out)
    assert got is out
    np.testing.assert_array_equal(out, data[index].astype(np.float64))


def test_read_region_refuses_a_misshapen_out(write_fits: Callable[..., Path]) -> None:
    location = locate(write_fits(values_of("float32", (6, 10))))
    with pytest.raises(ValueError, match="out is shaped"):
        read_region(location, (slice(0, 2),), out=np.empty((2, 9)))


def test_read_region_maps_only_local_direct_data(tmp_path: Path) -> None:
    path = tmp_path / "image.fits.gz"
    fits.PrimaryHDU(np.arange(6, dtype=np.float32)).writeto(path)
    with pytest.raises(ValueError, match="cannot be memory mapped"):
        read_region(locate(path), memmap=True)


def test_truncated_file_refused(write_fits: Callable[..., Path]) -> None:
    """A file that ends before its data do is refused, not read short."""
    path = write_fits(values_of("float32", (10, 100)))
    with path.open("r+b") as file:
        file.truncate(4000)
    with pytest.raises(ValueError, match="ends at byte"):
        locate(path)


def test_bad_indices(write_fits: Callable[..., Path]) -> None:
    location = locate(write_fits(values_of("float32", (3, 4))))
    with pytest.raises(IndexError):
        read_region(location, (0, 0, 0))
    with pytest.raises(IndexError):
        read_region(location, 5)
    with pytest.raises(TypeError):
        read_region(location, np.array([0, 1]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_create_then_write_round_trips(dtype: str, tmp_path: Path) -> None:
    """A created file reads back in astropy with the header cards and values written."""
    data = values_of(dtype, (3, 7, 11))
    header = wcs_header(3)
    path = tmp_path / "new.fits"
    location = create(path, header, shape=data.shape, dtype=data.dtype)
    for plane in range(3):
        write_region(location, (plane, slice(2, 7)), data[plane, 2:7])
    write_region(location, (slice(None), slice(0, 2)), data[:, :2])

    with fits.open(path) as hdul:
        hdul.verify("exception")
        back = hdul[0].data
        written = hdul[0].header
    assert back.dtype == data.dtype.newbyteorder(">") or back.dtype == data.dtype
    np.testing.assert_array_equal(back, data)
    for key in ("CTYPE3", "CRVAL2", "BUNIT"):
        assert written[key] == header[key]
    assert list(written["HISTORY"]) == list(header["HISTORY"])


def test_created_data_start_as_zeros_and_use_no_space(tmp_path: Path) -> None:
    """The data unit is a hole until written."""
    path = tmp_path / "big.fits"
    location = create(path, shape=(64, 512, 512), dtype="float32")
    assert path.stat().st_size >= location.offset + location.nbytes
    assert path.stat().st_blocks * 512 < location.nbytes / 10
    np.testing.assert_array_equal(read_region(location, (5, slice(0, 3))), 0)


def test_create_refuses_to_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "x.fits"
    create(path, shape=(2, 2), dtype="float32")
    with pytest.raises(OSError, match="already exists"):
        create(path, shape=(2, 2), dtype="float32")
    create(path, shape=(3, 3), dtype="float32", overwrite=True)
    assert fits.getdata(path).shape == (3, 3)


def test_create_from_header_alone(tmp_path: Path) -> None:
    """Shape and dtype come from NAXISn, BITPIX and BZERO when not given."""
    header = fits.Header(
        {
            "SIMPLE": True,
            "BITPIX": 16,
            "NAXIS": 2,
            "NAXIS1": 5,
            "NAXIS2": 3,
            "BZERO": 32768,
            "BSCALE": 1,
        }
    )
    location = create(tmp_path / "u.fits", header)
    assert location.shape == (3, 5)
    assert np.dtype(location.dtype) == np.uint16


def test_append_image_after_tables(tmp_path: Path) -> None:
    """An image appended after other HDUs lands as the next extension."""
    path = tmp_path / "multi.fits"
    table = fits.BinTableHDU.from_columns(
        [fits.Column(name="A", format="E", array=np.arange(3.0))]
    )
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    data = values_of("float64", (4, 6))
    location = append_image(path, wcs_header(2), shape=data.shape, dtype=data.dtype)
    assert location.ext == 2
    write_region(location, ..., data)
    with fits.open(path) as hdul:
        assert len(hdul) == 3
        np.testing.assert_array_equal(hdul[2].data, data)
        np.testing.assert_array_equal(hdul[1].data["A"], np.arange(3.0))


def test_write_refuses_wrong_shapes_and_steps(tmp_path: Path) -> None:
    location = create(tmp_path / "x.fits", shape=(4, 4), dtype="float32")
    with pytest.raises(ValueError, match="cannot fill"):
        write_region(location, (slice(0, 2),), np.zeros((3, 4)))
    with pytest.raises(ValueError, match="step-1"):
        write_region(location, (slice(None, None, 2),), np.zeros((2, 4)))


@pytest.mark.parametrize("dtype", ["int32", "uint16", ">f4"])
def test_write_converts_in_bounded_slabs(dtype: str, tmp_path: Path) -> None:
    """Slabs smaller than one run, the last one partial, still write every value in place."""
    data = values_of(dtype.lstrip(">"), (3, 50, 41)).astype(dtype)
    location = create(tmp_path / "x.fits", shape=data.shape, dtype=data.dtype)
    write_region(location, ..., data, max_slab=104)
    np.testing.assert_array_equal(fits.getdata(tmp_path / "x.fits"), data)


def test_target_pickles_and_writes(tmp_path: Path) -> None:
    """FitsTarget takes assignments, scalars included, after a pickle round trip."""
    location = create(tmp_path / "t.fits", shape=(3, 4), dtype="float32")
    target = pickle.loads(pickle.dumps(FitsTarget(location)))
    target[1:3, :] = np.ones((2, 4))
    target[0] = 7.0
    np.testing.assert_array_equal(
        fits.getdata(tmp_path / "t.fits"), [[7] * 4, [1] * 4, [1] * 4]
    )
