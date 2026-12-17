"""Where an image's data lie in a file, and reading and writing regions of it
by byte offset. Needs no dask.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import io
import math
import mmap
import operator
import os
import re
import threading
import warnings
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import EllipsisType, ModuleType
from typing import NamedTuple, SupportsIndex, TypeAlias

import numpy as np
from astropy.io import fits
from numpy.typing import ArrayLike, DTypeLike, NDArray

__all__ = [
    "DataLocation",
    "Ext",
    "FitsTarget",
    "ImageHDUType",
    "Index",
    "append_image",
    "build_image_header",
    "create",
    "locate",
    "locate_in_hdulist",
    "lock_codec",
    "read_region",
    "write_region",
]


def _is_remote(path: str) -> bool:
    """Whether a path is a URL that needs fsspec, rather than a local file."""
    return "://" in path and not path.startswith("file://")


def _strip_file_scheme(path: str) -> str:
    """A local path with any file:// prefix removed."""
    return path.removeprefix("file://")


def _local_path(path: str | os.PathLike[str]) -> Path:
    """A path dafits can write to, refusing URLs."""
    if _is_remote(os.fspath(path)):
        msg = f"Writing to remote files is not supported: {path}"
        raise NotImplementedError(msg)
    return Path(_strip_file_scheme(os.fspath(path)))


def _choose_max_gap(path: str) -> int:
    """Largest gap in bytes between two runs worth reading as one.

    A remote request costs far more than the bytes it carries, so remote reads
    merge across much wider gaps than local ones.
    """
    return 4 * 1024**2 if _is_remote(path) else 64 * 1024


def _import_fsspec() -> ModuleType:
    """Import fsspec, saying which extra installs it if it is missing."""
    try:
        return importlib.import_module("fsspec")
    except ImportError as error:
        msg = "Reading remote files needs fsspec: pip install 'dafits[remote]'"
        raise ImportError(msg) from error


@contextlib.contextmanager
def _open_file(
    path: str, mode: str, storage_options: Mapping[str, object] | None = None
) -> Generator[io.RawIOBase]:
    """Open a file unbuffered for positional reads or writes, through fsspec for a URL."""
    if not _is_remote(path):
        with io.FileIO(_strip_file_scheme(path), mode) as file:
            yield file
        return
    if mode != "rb":
        msg = f"Writing to remote files is not supported: {path}"
        raise NotImplementedError(msg)
    # No read-ahead cache: reads are already planned and merged, and a cache
    # would fetch bytes no one asked for. It is the file's option, kept off the
    # filesystem: s3fs passes options it does not know on to its client.
    fs, fs_path = _import_fsspec().core.url_to_fs(path, **dict(storage_options or {}))
    with fs.open(fs_path, mode, cache_type="none") as file:
        yield file


def _read_into(file: io.RawIOBase, buffer: memoryview, offset: int) -> None:
    """Fill a buffer from a file starting at an offset, however many reads it takes."""
    file.seek(offset)
    got = 0
    while got < len(buffer):
        count = file.readinto(buffer[got:])
        if not count:
            msg = f"File ends {len(buffer) - got} bytes short of byte {offset + len(buffer)}"
            raise EOFError(msg)
        got += count


def _write_all(file: io.RawIOBase, data: memoryview, offset: int) -> None:
    """Write all of a buffer at an offset, however many writes it takes."""
    file.seek(offset)
    written = 0
    while written < len(data):
        count = file.write(data[written:])
        if not count:
            msg = f"Could not write at byte {offset + written}"
            raise OSError(msg)
        written += count


def _fingerprint_file(
    path: str, storage_options: Mapping[str, object] | None = None
) -> tuple[int | str, ...]:
    """Inode, size and mtime of a file, or a remote file's equivalents.

    Read tasks are named from it, and check it before reading, so a rewritten
    file is never read at its old offsets.
    """
    if not _is_remote(path):
        stat = Path(_strip_file_scheme(path)).stat()
        return (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    fs, fs_path = _import_fsspec().core.url_to_fs(path, **dict(storage_options or {}))
    info = fs.info(fs_path)
    keys = ("size", "mtime", "LastModified", "ETag", "etag", "generation", "md5Hash")
    return tuple(str(info[key]) for key in keys if key in info)


def _measure_file_size(
    path: str, storage_options: Mapping[str, object] | None = None
) -> int:
    """Size of a file in bytes."""
    if not _is_remote(path):
        return Path(_strip_file_scheme(path)).stat().st_size
    fs, fs_path = _import_fsspec().core.url_to_fs(path, **dict(storage_options or {}))
    return int(fs.size(fs_path))


Ext: TypeAlias = int | str | tuple[str, int]
"""An HDU by index, EXTNAME, or (EXTNAME, EXTVER), as astropy takes them"""

ImageHDUType: TypeAlias = fits.PrimaryHDU | fits.ImageHDU
"""An HDU astropy reads as an image (CompImageHDU subclasses ImageHDU)"""

FrozenOptions: TypeAlias = tuple[tuple[str, object], ...]
"""Keyword arguments as sorted (key, value) pairs, hashable and stable to tokenize"""


class DataLocation(NamedTuple):
    """Where the data of an image HDU lie, and how their bytes become values.

    Small and picklable, so it can be sent to any worker that can open `path`.
    """

    path: str
    """Local path or URL of the file"""
    ext: int
    """Index of the HDU in the file"""
    offset: int
    """Byte at which the data start, or -1 when they are not stored directly"""
    shape: tuple[int, ...]
    """Shape of the data, numpy order"""
    dtype: str
    """Native dtype of the values, as read"""
    stored: str
    """Dtype of the bytes on disk, big-endian"""
    direct: bool
    """Values decode straight from the bytes. If not (scaled or compressed), they are read through astropy"""
    open_kwargs: FrozenOptions = ()
    """Keyword arguments to `astropy.io.fits.open` for reads through astropy"""
    storage_options: FrozenOptions = ()
    """fsspec options for a remote file"""

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return len(self.shape)

    @property
    def nbytes(self) -> int:
        """Bytes of data on disk, unpadded."""
        return math.prod(self.shape) * np.dtype(self.stored).itemsize

    @property
    def sign_flip(self) -> int:
        """Bit to flip to turn stored integers into values, 0 if none."""
        stored, values = np.dtype(self.stored), np.dtype(self.dtype)
        if values.kind in {stored.kind, "f"}:
            return 0
        return 1 << (8 * values.itemsize - 1)


@functools.cache
def _hcompress_lock() -> threading.Lock:
    """The lock this process holds while astropy runs HCOMPRESS_1.

    cfitsio's HCompress code keeps its state in C globals, and astropy releases
    the GIL around it, so two threads running it at once corrupt each other's
    tiles. The other codecs are safe to run in parallel.
    """
    return threading.Lock()


@contextlib.contextmanager
def lock_codec(compression_type: str | None) -> Generator[None]:
    """Hold a lock per process while astropy runs a codec that is not thread-safe.

    Only HCOMPRESS_1 needs it. Hold it around any astropy call that compresses
    or decompresses tiles from a thread pool, such as reading a `section`.

    Args:
        compression_type (str | None): The ZCMPTYPE of the data, or None if
            they are not compressed.

    Yields:
        None: Once the lock is held, or at once for a thread-safe codec.
    """
    if compression_type != "HCOMPRESS_1":
        yield
        return
    with _hcompress_lock():
        yield


def _compression_type(hdu: ImageHDUType) -> str | None:
    """The ZCMPTYPE of a compressed image HDU, or None for any other HDU."""
    return hdu.compression_type if isinstance(hdu, fits.CompImageHDU) else None


def _bitpix_dtype(bitpix: int) -> str | None:
    """The big-endian dtype of a BITPIX, or None if FITS does not define it."""
    dtypes = {8: "|u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
    return dtypes.get(bitpix)


def _choose_storage(dtype: np.dtype[np.generic]) -> tuple[str, int, int]:
    """The on-disk dtype, BITPIX and BZERO that hold values of a dtype.

    BZERO marks values FITS cannot store directly: unsigned integers wider than
    a byte are stored signed, and signed bytes are stored unsigned.
    """
    bits = 8 * dtype.itemsize
    match dtype.kind, bits:
        case "f", 32 | 64:
            return f">f{dtype.itemsize}", -bits, 0
        case "u", 8:
            return "|u1", 8, 0
        case "i", 8:
            return "|u1", 8, -128
        case "i", 16 | 32 | 64:
            return f">i{dtype.itemsize}", bits, 0
        case "u", 16 | 32 | 64:
            return f">i{dtype.itemsize}", bits, 1 << (bits - 1)
    msg = f"FITS images cannot hold {dtype} values"
    raise TypeError(msg)


def _direct_dtype(header: fits.Header, do_not_scale: bool, uint: bool) -> str | None:
    """The dtype of the values if the bytes decode without astropy, else None."""
    stored = _bitpix_dtype(int(header["BITPIX"]))
    if stored is None:
        return None
    native = np.dtype(stored).newbyteorder("=")
    bscale, bzero = header.get("BSCALE", 1), header.get("BZERO", 0)
    if do_not_scale or (bscale, bzero) == (1, 0):
        return native.str
    if native.kind == "f" or bscale != 1:
        return None
    # Offsets astropy reads as signed bytes, or as unsigned wider integers
    if native.itemsize == 1:
        return np.dtype("i1").str if bzero == -128 else None
    if uint and bzero == 1 << (8 * native.itemsize - 1):
        return np.dtype(f"u{native.itemsize}").str
    return None


def _freeze(options: Mapping[str, object] | None) -> FrozenOptions:
    """Keyword arguments as sorted (key, value) pairs."""
    return tuple(sorted((options or {}).items()))


def _astropy_open_kwargs(
    path: str,
    do_not_scale_image_data: bool,
    uint: bool,
    storage_options: Mapping[str, object] | None,
) -> dict[str, object]:
    """The `astropy.io.fits.open` arguments that read a file as `locate` does."""
    kwargs: dict[str, object] = {
        "do_not_scale_image_data": do_not_scale_image_data,
        "uint": uint,
    }
    if _is_remote(path):
        kwargs["use_fsspec"] = True
        kwargs["fsspec_kwargs"] = dict(storage_options or {})
    return kwargs


def _read_dtype_through_astropy(hdu: ImageHDUType) -> str:
    """The dtype astropy scales or decompresses an HDU to, from one value.

    A one-value read is the only public way to learn it without reading the
    data. Length-1 slices, not ints: astropy scales a scalar to float64
    whatever the array would scale to.
    """
    with lock_codec(_compression_type(hdu)):
        probe = np.asarray(hdu.section[(slice(0, 1),) * len(hdu.shape)])
    return str(probe.dtype.newbyteorder("=").str)


def _check_file_holds(location: DataLocation, file_bytes: int) -> None:
    """Raise if a file ends before the data of a location do."""
    end = location.offset + location.nbytes
    if file_bytes < end:
        msg = (
            f"{location.path} ends at byte {file_bytes}, before the data of HDU "
            f"{location.ext} end at byte {end}"
        )
        raise ValueError(msg)


def locate_in_hdulist(
    hdul: fits.HDUList,
    path: str | Path,
    ext: Ext,
    do_not_scale_image_data: bool = False,
    uint: bool = True,
    storage_options: Mapping[str, object] | None = None,
    file_bytes: int | None = None,
) -> DataLocation:
    """Find where an image HDU's data lie, in a file already open in astropy.

    Use it to locate several HDUs of one file with one open. `hdul` must have
    been opened with the same `do_not_scale_image_data` and `uint`.

    Args:
        hdul (fits.HDUList): The open file.
        path (str | Path): Its local path or URL, for the tasks that will read it.
        ext (Ext): HDU index, EXTNAME or (EXTNAME, EXTVER).
        do_not_scale_image_data (bool, optional): See `locate`. Defaults to False.
        uint (bool, optional): See `locate`. Defaults to True.
        storage_options (Mapping[str, object] | None, optional): See `locate`.
            Defaults to None.
        file_bytes (int | None, optional): Size of the file, if already known.
            Defaults to None, measuring it.

    Returns:
        DataLocation: Where the data lie and how to decode them.

    Raises:
        TypeError: Raised if the HDU is not an image.
        ValueError: Raised if it holds no data, or the file ends before its
            data do.
    """
    path = str(path)
    hdu = hdul[ext]
    index = hdul.index_of(hdu)
    if not isinstance(hdu, ImageHDUType) or isinstance(hdu, fits.GroupsHDU):
        msg = f"HDU {ext} is a {type(hdu).__name__}, not an image"
        raise TypeError(msg)
    shape = tuple(hdu.shape)
    if not shape or 0 in shape:
        msg = f"HDU {ext} holds no image data"
        raise ValueError(msg)
    # Offsets in a gzip, bzip2 or zip file are into its decompressed stream,
    # so such files and tile-compressed images are read through astropy
    direct = None
    whole_file_compressed = getattr(hdul._file, "compression", None) is not None
    if not (whole_file_compressed or isinstance(hdu, fits.CompImageHDU)):
        direct = _direct_dtype(hdu.header, do_not_scale_image_data, uint)
    dtype = direct or _read_dtype_through_astropy(hdu)
    open_kwargs = _astropy_open_kwargs(
        path, do_not_scale_image_data, uint, storage_options
    )
    location = DataLocation(
        path=path,
        ext=index,
        offset=int(hdul.fileinfo(index)["datLoc"]) if direct else -1,
        shape=shape,
        dtype=dtype,
        stored=str(_bitpix_dtype(int(hdu.header["BITPIX"]))) if direct else dtype,
        direct=direct is not None,
        open_kwargs=_freeze(open_kwargs),
        storage_options=_freeze(storage_options),
    )
    if location.direct:
        if file_bytes is None:
            file_bytes = _measure_file_size(path, storage_options)
        _check_file_holds(location, file_bytes)
    return location


def locate(
    path: str | Path,
    ext: Ext = 0,
    do_not_scale_image_data: bool = False,
    uint: bool = True,
    storage_options: Mapping[str, object] | None = None,
) -> DataLocation:
    """Find where an image HDU's data lie, reading headers only.

    Args:
        path (str | Path): Local path or URL. URLs are read through fsspec.
        ext (Ext, optional): HDU index, EXTNAME or (EXTNAME, EXTVER).
            Defaults to 0.
        do_not_scale_image_data (bool, optional): Read stored values, ignoring
            BSCALE/BZERO, as astropy does. Defaults to False.
        uint (bool, optional): Read BZERO-offset integers as unsigned, as
            astropy does. Defaults to True.
        storage_options (Mapping[str, object] | None, optional): fsspec options
            for a URL. Defaults to None.

    Returns:
        DataLocation: Where the data lie and how to decode them.

    Raises:
        TypeError: Raised if the HDU is not an image.
        ValueError: Raised if it holds no data, or the file ends before its
            data do.
    """
    path = str(path)
    open_kwargs = _astropy_open_kwargs(
        path, do_not_scale_image_data, uint, storage_options
    )
    with warnings.catch_warnings():
        # Our error says how many bytes a truncated file lacks; astropy's
        # warning, on open and on each later header, does not.
        warnings.filterwarnings("ignore", "File may have been truncated")
        with fits.open(path, memmap=False, lazy_load_hdus=True, **open_kwargs) as hdul:
            return locate_in_hdulist(
                hdul, path, ext, do_not_scale_image_data, uint, storage_options
            )


def _check_appendable(path: Path) -> tuple[int, int]:
    """Check a file can take appended HDUs, giving its size and its HDU count.

    It must be FITS, a whole number of 2880-byte blocks long. A primary
    header with EXTEND = F is set to T, as it must be once extensions follow.
    """
    end = path.stat().st_size
    if end % 2880:
        msg = f"{path} is {end} bytes, not a whole number of 2880-byte FITS blocks"
        raise ValueError(msg)
    with fits.open(path, mode="update", memmap=False, lazy_load_hdus=False) as hdul:
        if hdul[0].header.get("EXTEND", True) is False:
            hdul[0].header["EXTEND"] = True
        return end, len(hdul)


def _pad_to_blocks(nbytes: int) -> int:
    """Bytes a FITS header or data unit takes once padded to whole 2880-byte blocks."""
    return -(-nbytes // 2880) * 2880


def _is_structural(keyword: str) -> bool:
    """Whether a keyword describes the layout of an HDU, so is set by the writer."""
    return keyword in {
        "SIMPLE",
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "EXTEND",
        "PCOUNT",
        "GCOUNT",
        "GROUPS",
        "BSCALE",
        "BZERO",
        "CHECKSUM",
        "DATASUM",
        "END",
    } or bool(re.fullmatch(r"NAXIS\d+", keyword))


def build_image_header(
    header: fits.Header | None,
    shape: tuple[int, ...],
    dtype: DTypeLike,
    primary: bool = True,
) -> fits.Header:
    """Build the header of an image HDU holding `shape` values of `dtype`.

    Structural cards come first and follow the data, whatever `header` says.
    Every other card of `header` follows in its order, so WCS, history and
    comments carry over.

    Args:
        header (fits.Header | None): Cards to carry over.
        shape (tuple[int, ...]): Shape of the data, numpy order.
        dtype (DTypeLike): Dtype of the values.
        primary (bool, optional): A primary HDU, else an IMAGE extension.
            Defaults to True.

    Returns:
        fits.Header: The header.

    Raises:
        TypeError: Raised for a dtype FITS images cannot hold.
    """
    _, bitpix, bzero = _choose_storage(np.dtype(dtype))
    first = ("SIMPLE", True) if primary else ("XTENSION", "IMAGE")
    cards: list[tuple[str, bool | int | str]] = [
        first,
        ("BITPIX", bitpix),
        ("NAXIS", len(shape)),
    ]
    cards += [(f"NAXIS{axis}", size) for axis, size in enumerate(reversed(shape), 1)]
    cards += [("EXTEND", True)] if primary else [("PCOUNT", 0), ("GCOUNT", 1)]
    if bzero:
        cards += [("BSCALE", 1), ("BZERO", bzero)]
    out = fits.Header(cards)
    for card in (header or fits.Header()).cards:
        if _is_structural(card.keyword) or (card.keyword == "BLANK" and bitpix < 0):
            continue
        out.append(fits.Card.fromstring(card.image), bottom=True)
    return out


def _reserve_hdu(
    path: str | Path, offset: int, header: fits.Header, nbytes: int
) -> int:
    """Write a header at `offset`, reserving a sparse hole for its padded data unit.

    Returns the byte the data unit starts at.
    """
    header_bytes = header.tostring().encode("ascii")
    data_offset = offset + len(header_bytes)
    end = data_offset + _pad_to_blocks(nbytes)
    with Path(_strip_file_scheme(str(path))).open("r+b") as file:
        file.seek(offset)
        file.write(header_bytes)
        if end > data_offset:
            file.seek(end - 1)
            file.write(b"\0")
    return data_offset


def _shape_from(header: fits.Header | None) -> tuple[int, ...]:
    """Shape of an image, numpy order, from a header's NAXISn."""
    if header is None:
        msg = "Give either a shape or a header with NAXISn cards"
        raise ValueError(msg)
    naxis = int(header["NAXIS"])
    return tuple(int(header[f"NAXIS{axis}"]) for axis in range(naxis, 0, -1))


def _dtype_from(header: fits.Header | None) -> np.dtype[np.generic]:
    """Dtype of an image's values, from a header's BITPIX and BZERO."""
    dtype = None if header is None else _direct_dtype(header, False, True)
    if dtype is None:
        msg = "Give a dtype, or a header with a BITPIX (and BZERO) that sets one"
        raise ValueError(msg)
    return np.dtype(dtype)


def _make_location(
    path: str | Path,
    ext: int,
    offset: int,
    shape: tuple[int, ...],
    dtype: np.dtype[np.generic],
) -> DataLocation:
    """The location of data written by dafits, which are always stored directly."""
    stored, _, _ = _choose_storage(dtype)
    return DataLocation(
        path=str(path),
        ext=ext,
        offset=offset,
        shape=shape,
        dtype=dtype.newbyteorder("=").str,
        stored=stored,
        direct=True,
    )


def _add_image(
    file: Path,
    ext: int,
    offset: int,
    header: fits.Header | None,
    shape: tuple[int, ...] | None,
    dtype: DTypeLike | None,
) -> DataLocation:
    """Write an image HDU's header at `offset` and reserve its data."""
    shape = _shape_from(header) if shape is None else tuple(shape)
    values = _dtype_from(header) if dtype is None else np.dtype(dtype)
    full_header = build_image_header(header, shape, values, primary=ext == 0)
    nbytes = math.prod(shape) * values.itemsize
    data_offset = _reserve_hdu(file, offset, full_header, nbytes)
    return _make_location(file, ext, data_offset, shape, values)


def create(
    path: str | Path,
    header: fits.Header | None = None,
    shape: tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
    overwrite: bool = False,
) -> DataLocation:
    """Create a FITS file with an image whose data are filled in later.

    The data start as a sparse hole that reads as zeros. Fill it with
    `write_region`, from many processes at once.

    Args:
        path (str | Path): File to create.
        header (fits.Header | None, optional): Cards to carry over, and the
            shape and dtype if they are not given. Defaults to None.
        shape (tuple[int, ...] | None, optional): Shape, numpy order. Defaults
            to the header's NAXISn.
        dtype (DTypeLike | None, optional): Values dtype. Defaults to the
            header's BITPIX (and BZERO, for unsigned or signed-byte values).
        overwrite (bool, optional): Replace an existing file. Defaults to False.

    Returns:
        DataLocation: Where to write the data.

    Raises:
        OSError: Raised if the file exists and `overwrite` is False.
        ValueError: Raised if neither the arguments nor the header give a
            shape and dtype.
    """
    file = Path(_strip_file_scheme(str(path)))
    if file.exists() and not overwrite:
        msg = f"File {str(file)!r} already exists."
        raise OSError(msg)
    file.write_bytes(b"")
    return _add_image(file, 0, 0, header, shape, dtype)


def append_image(
    path: str | Path,
    header: fits.Header | None = None,
    shape: tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
) -> DataLocation:
    """Add an IMAGE extension to the end of a FITS file, its data filled in later.

    Args:
        path (str | Path): Existing FITS file.
        header (fits.Header | None, optional): See `create`. Defaults to None.
        shape (tuple[int, ...] | None, optional): See `create`. Defaults to None.
        dtype (DTypeLike | None, optional): See `create`. Defaults to None.

    Returns:
        DataLocation: Where to write the data.

    Raises:
        ValueError: Raised if the file is not a whole number of FITS blocks, or
            neither the arguments nor the header give a shape and dtype.
    """
    file = Path(_strip_file_scheme(str(path)))
    end, ext = _check_appendable(file)
    return _add_image(file, ext, end, header, shape, dtype)


IndexItem: TypeAlias = SupportsIndex | slice | EllipsisType
"""One item of a basic index: an int, a slice or Ellipsis"""

Index: TypeAlias = IndexItem | tuple[IndexItem, ...]
"""A basic index, as numpy takes it: ints, slices and Ellipsis"""


class _Box(NamedTuple):
    """The step-1 box of an array an index touches, and how to get the index's result from it"""

    starts: tuple[int, ...]
    """First index of the box on each axis"""
    stops: tuple[int, ...]
    """One past the last index of the box on each axis"""
    view: tuple[int | slice, ...]
    """Index into the box that gives what was asked for: steps, and ints that drop axes"""

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the box."""
        return tuple(
            stop - start for start, stop in zip(self.starts, self.stops, strict=True)
        )

    @property
    def is_simple(self) -> bool:
        """Whether the index is the box itself, up to ints that drop axes."""
        return all(isinstance(v, int) or v == slice(None) for v in self.view)

    @property
    def result_shape(self) -> tuple[int, ...]:
        """Shape of what the index gives: the box, stepped, without dropped axes."""
        return tuple(
            len(range(*v.indices(size)))
            for v, size in zip(self.view, self.shape, strict=True)
            if isinstance(v, slice)
        )


class _Runs(NamedTuple):
    """The byte runs that make up a box of an array, in the order the box holds them"""

    offsets: NDArray[np.int64]
    """Byte offset in the file of each run, ascending"""
    nbytes: int
    """Bytes in every run"""


def _expand_ellipsis(index: Index, ndim: int) -> tuple[IndexItem, ...]:
    """An index as one item per axis, with Ellipsis and missing axes filled in."""
    items = index if isinstance(index, tuple) else (index,)
    count = sum(item is Ellipsis for item in items)
    if count > 1:
        msg = "An index can only have a single ellipsis"
        raise IndexError(msg)
    if count:
        at = next(i for i, item in enumerate(items) if item is Ellipsis)
        fill = (slice(None),) * (ndim - len(items) + 1)
        items = (*items[:at], *fill, *items[at + 1 :])
    if len(items) > ndim:
        msg = f"Too many indices for an array of {ndim} dimensions: {index!r}"
        raise IndexError(msg)
    return (*items, *(slice(None),) * (ndim - len(items)))


def _box_axis(item: IndexItem, size: int) -> tuple[int, int, int | slice]:
    """Start, stop and view of the box on one axis, for one index item."""
    if isinstance(item, slice):
        steps = range(*item.indices(size))
        if not steps:
            return 0, 0, slice(None)
        low = min(steps)
        local = slice(steps.start - low, None, steps.step)
        return low, max(steps) + 1, slice(None) if local == slice(0, None, 1) else local
    if isinstance(item, np.ndarray) or not isinstance(item, SupportsIndex):
        msg = f"Only ints, slices and Ellipsis can index a FITS region, not {item!r}"
        raise TypeError(msg)
    position = operator.index(item)
    if not -size <= position < size:
        msg = f"Index {position} is out of bounds for an axis of size {size}"
        raise IndexError(msg)
    position %= size
    return position, position + 1, 0


def _find_box(index: Index, shape: tuple[int, ...]) -> _Box:
    """The box of an array of `shape` that a basic index touches."""
    items = _expand_ellipsis(index, len(shape))
    axes = [_box_axis(item, size) for item, size in zip(items, shape, strict=True)]
    return _Box(
        tuple(start for start, _, _ in axes),
        tuple(stop for _, stop, _ in axes),
        tuple(view for _, _, view in axes),
    )


def _plan_runs(shape: tuple[int, ...], box: _Box, itemsize: int, offset: int) -> _Runs:
    """The contiguous byte runs a box of a C-ordered array occupies.

    Trailing axes the box spans fully join each run, so a box of whole rows is
    one run per plane, and a box of whole planes is a single run.
    """
    bounds = zip(box.starts, box.stops, shape, strict=True)
    partial = [axis for axis, (lo, hi, n) in enumerate(bounds) if (lo, hi) != (0, n)]
    if not partial:
        return _Runs(np.array([offset], dtype=np.int64), math.prod(shape) * itemsize)
    last = partial[-1]
    strides = [math.prod(shape[axis + 1 :]) for axis in range(len(shape))]
    first = box.starts[last] * strides[last]
    grids = np.ix_(
        *(
            np.arange(box.starts[axis], box.stops[axis], dtype=np.int64) * strides[axis]
            for axis in range(last)
        )
    )
    elements = np.reshape(sum(grids, np.int64(first)), -1)
    run_values = (box.stops[last] - box.starts[last]) * strides[last]
    return _Runs(offset + elements * itemsize, run_values * itemsize)


def _merge_runs(runs: _Runs, max_gap: int, max_span: int) -> list[tuple[int, int]]:
    """Group runs into spans that are cheaper to read whole than run by run.

    Runs join a span while the gap to the next is at most `max_gap` bytes, and
    a span stops growing at about `max_span` bytes, which bounds the scratch
    buffer a read needs. Returns the (first, stop) run indices of each span.
    """
    offsets = runs.offsets
    if len(offsets) == 1:
        return [(0, 1)]
    gaps = offsets[1:] - offsets[:-1] - runs.nbytes
    new_group = np.concatenate(([True], gaps > max_gap))
    group = np.cumsum(new_group) - 1
    group_start = offsets[np.flatnonzero(new_group)][group]
    piece = (offsets - group_start) // max_span
    breaks = np.flatnonzero(
        np.concatenate(([True], (np.diff(group) != 0) | (np.diff(piece) != 0)))
    )
    stops = np.append(breaks[1:], len(offsets))
    return list(zip(breaks.tolist(), stops.tolist(), strict=True))


def _decode_in_place(
    stored: NDArray[np.generic], location: DataLocation
) -> NDArray[np.generic]:
    """Turn freshly read big-endian bytes into native values, without a copy."""
    if location.sign_flip:
        unsigned = stored.view(stored.dtype.str.replace("i", "u"))
        unsigned ^= np.array(location.sign_flip, dtype=unsigned.dtype)
    if not stored.dtype.isnative:
        stored = stored.byteswap(inplace=True).view(stored.dtype.newbyteorder("="))
    return stored.view(location.dtype)


def _encode_values(
    values: NDArray[np.generic], location: DataLocation, scratch: NDArray[np.generic]
) -> NDArray[np.generic]:
    """Big-endian stored bytes for some values, in `scratch` unless the values are stored so already."""
    if not location.sign_flip and values.dtype == scratch.dtype:
        return values
    encoded = scratch[: values.size]
    if not location.sign_flip:
        np.copyto(encoded, values, casting="unsafe")
        return encoded
    native = values.astype(location.dtype, copy=False)
    unsigned = encoded.view(encoded.dtype.str.replace("i", "u"))
    np.copyto(unsigned, native.view(f"u{native.dtype.itemsize}"))
    unsigned ^= np.array(location.sign_flip, dtype=unsigned.dtype)
    return encoded


def _read_through_astropy(location: DataLocation, index: Index) -> NDArray[np.generic]:
    """Read a region through astropy's section, for scaled or compressed data."""
    with fits.open(
        location.path, memmap=False, lazy_load_hdus=True, **dict(location.open_kwargs)
    ) as hdul:
        hdu = hdul[location.ext]
        with lock_codec(_compression_type(hdu)):
            data = np.asarray(hdu.section[index])
    if data.dtype.isnative:
        return data
    return data.byteswap(inplace=data.flags.owndata).view(data.dtype.newbyteorder("="))


def _read_span(
    file: io.RawIOBase, runs: _Runs, first: int, stop: int, out: NDArray[np.uint8]
) -> None:
    """Read runs `first` to `stop` into their place in a flat byte view of the result."""
    nbytes = runs.nbytes
    destination = out[first * nbytes : stop * nbytes]
    start = int(runs.offsets[first])
    if stop - first == 1:
        _read_into(file, memoryview(destination), start)
        return
    relative = runs.offsets[first:stop] - start
    scratch = np.empty(int(relative[-1]) + nbytes, dtype=np.uint8)
    _read_into(file, memoryview(scratch), start)
    _gather_runs(scratch, relative, destination.reshape(stop - first, nbytes))


def _gather_runs(
    scratch: NDArray[np.uint8], relative: NDArray[np.int64], rows: NDArray[np.uint8]
) -> None:
    """Copy runs at `relative` offsets of a span read whole into rows of the result."""
    steps = np.diff(relative)
    if np.all(steps == steps[0]):
        # Evenly spaced, as runs within one plane are: one strided copy
        rows[...] = np.lib.stride_tricks.as_strided(
            scratch, shape=rows.shape, strides=(int(steps[0]), 1)
        )
        return
    for row, at in enumerate(relative.tolist()):
        rows[row] = scratch[at : at + rows.shape[1]]


def _read_box(
    location: DataLocation,
    runs: _Runs,
    spans: list[tuple[int, int]],
    out: NDArray[np.generic],
) -> None:
    """Read the bytes of a box, its runs merged into spans, into an array of its shape."""
    out_bytes = out.reshape(-1).view(np.uint8)
    with _open_file(location.path, "rb", dict(location.storage_options)) as file:
        for first, stop in spans:
            _read_span(file, runs, first, stop, out_bytes)


def _maps_faster(runs: _Runs, spans: list[tuple[int, int]], result_bytes: int) -> bool:
    """Whether a memory map reads a local region faster than its merged spans.

    A map copies only the pages a region touches, in one pass, but takes a
    page fault for each, where one large read does not. So it suits regions
    whose spans would mostly read gaps, or are many reads of under a page each.
    """
    firsts = runs.offsets[[first for first, _ in spans]]
    lasts = runs.offsets[[stop - 1 for _, stop in spans]]
    read_bytes = int(np.sum(lasts - firsts)) + len(spans) * runs.nbytes
    mostly_gaps = read_bytes > 2 * result_bytes
    many_small = len(spans) > 1 and read_bytes < len(spans) * mmap.PAGESIZE
    return mostly_gaps or many_small


def _read_mapped(
    location: DataLocation,
    items: tuple[IndexItem, ...],
    out: NDArray[np.generic] | None,
) -> NDArray[np.generic]:
    """Read a region of a local file through a memory map of its data."""
    mapped = np.memmap(
        _strip_file_scheme(location.path),
        dtype=location.stored,
        mode="r",
        offset=location.offset,
        shape=location.shape,
    )
    values = mapped[items]
    if out is not None and not location.sign_flip:
        # One pass: the copy swaps the bytes and casts as it goes
        out[...] = values
        return out
    native = np.dtype(location.stored).newbyteorder("=")
    return _fill(out, _decode_in_place(np.array(values, dtype=native), location))


def _fill(
    out: NDArray[np.generic] | None, region: NDArray[np.generic]
) -> NDArray[np.generic]:
    """The region itself, or `out` with the region copied in."""
    if out is None:
        return region
    out[...] = region
    return out


def _find_wide_step(
    location: DataLocation, items: tuple[IndexItem, ...], max_gap: int
) -> int | None:
    """The first axis whose step skips more than `max_gap` bytes between values."""
    itemsize = np.dtype(location.stored).itemsize
    for axis, item in enumerate(items):
        step = abs(item.step or 1) if isinstance(item, slice) else 1
        skipped = (step - 1) * math.prod(location.shape[axis + 1 :]) * itemsize
        if skipped > max_gap:
            return axis
    return None


def _read_step_by_step(
    location: DataLocation,
    items: tuple[IndexItem, ...],
    axis: int,
    max_gap: int,
    max_span: int,
) -> NDArray[np.generic]:
    """Read a region one value of a stepped axis at a time, and stack them."""
    item = items[axis]
    if not isinstance(item, slice):
        msg = f"Axis {axis} is not stepped: {item!r}"
        raise TypeError(msg)
    planes = [
        read_region(
            location,
            (*items[:axis], at, *items[axis + 1 :]),
            max_gap,
            max_span,
            memmap=False,
        )
        for at in range(*item.indices(location.shape[axis]))
    ]
    # Ints drop axes, so the stepped axis lands after the slices before it
    return np.stack(planes, axis=sum(isinstance(i, slice) for i in items[:axis]))


def read_region(
    location: DataLocation,
    index: Index = Ellipsis,
    max_gap: int | None = None,
    max_span: int = 32 * 1024**2,
    memmap: bool | None = None,
    out: NDArray[np.generic] | None = None,
) -> NDArray[np.generic]:
    """Read a region of an image's data into memory.

    Bytes up to `max_gap` apart are read in one go and the gap dropped; a
    step that skips more reads its values one at a time. A region of a local
    file that those reads would mostly spend on gaps, such as a window
    narrower than the image, or that would take many reads of under a page,
    such as a spectrum, is read through a memory map instead, which copies
    only the pages it touches. Scaled or tile-compressed data, and gzip, bzip2
    or zip files, are read through astropy.

    Args:
        location (DataLocation): Where the data lie, from `locate`.
        index (Index, optional): ints, slices and Ellipsis, as numpy takes
            them. Defaults to the whole array.
        max_gap (int | None, optional): Largest gap in bytes read through to
            merge two runs. Defaults to 64 KiB locally and 4 MiB for a URL.
        max_span (int, optional): Largest merged read, which bounds the scratch
            memory a read needs on top of its result. Defaults to 32 MiB.
        memmap (bool | None, optional): Read a local file through a memory
            map (True) or in merged reads (False). Defaults to None, choosing
            as above, and mapping whenever `out` is given, which a map fills
            in one pass.
        out (NDArray[np.generic] | None, optional): Array shaped as the region
            to read it into, cast as numpy assignment casts. Defaults to None,
            a fresh array.

    Returns:
        NDArray[np.generic]: The region, native byte order: `out`, or a fresh
            array.

    Raises:
        TypeError: Raised for an index that is not ints, slices and Ellipsis.
        IndexError: Raised for too many indices, or an int out of range.
        ValueError: Raised if `out` is not shaped as the region, or a memory
            map is asked of data that are remote, scaled or compressed.
    """
    items = _expand_ellipsis(index, location.ndim)
    box = _find_box(items, location.shape)
    if out is not None and out.shape != box.result_shape:
        msg = f"out is shaped {out.shape}, but the region is {box.result_shape}"
        raise ValueError(msg)
    if memmap and (not location.direct or _is_remote(location.path)):
        msg = f"HDU {location.ext} of {location.path} cannot be memory mapped"
        raise ValueError(msg)
    if not location.direct:
        return _fill(out, _read_through_astropy(location, index))
    if 0 in box.shape:
        empty = np.empty(box.result_shape, dtype=location.dtype)
        return _fill(out, empty)
    remote = _is_remote(location.path)
    if memmap is None and out is not None:
        # A map copies the region straight into out, so the runs need no plan
        memmap = not remote
    if memmap:
        return _read_mapped(location, items, out)
    gap = _choose_max_gap(location.path) if max_gap is None else max_gap
    itemsize = np.dtype(location.stored).itemsize
    runs = _plan_runs(location.shape, box, itemsize, location.offset)
    spans = _merge_runs(runs, gap, max(max_span, runs.nbytes))
    if memmap is None and not remote:
        result_bytes = math.prod(box.result_shape) * itemsize
        if _maps_faster(runs, spans, result_bytes):
            return _read_mapped(location, items, out)
    axis = _find_wide_step(location, items, gap)
    if axis is not None and 0 not in box.result_shape:
        return _fill(out, _read_step_by_step(location, items, axis, gap, max_span))
    stored = np.empty(box.shape, dtype=location.stored)
    _read_box(location, runs, spans, stored)
    if box.is_simple:
        return _fill(out, _decode_in_place(stored, location)[box.view])
    # Only the values a stepped view keeps are swapped, as they are copied out
    # of the box, which the copy then frees
    kept = np.array(stored[box.view], dtype=stored.dtype.newbyteorder("="))
    return _fill(out, _decode_in_place(kept, location))


def _check_writable(location: DataLocation, box: _Box, index: Index) -> None:
    """Raise unless a region can be written in place."""
    if not location.direct:
        msg = (
            f"HDU {location.ext} of {location.path} is scaled or compressed, so it "
            "cannot be written in place"
        )
        raise ValueError(msg)
    if not box.is_simple:
        msg = f"Regions are written with ints and step-1 slices only, not {index!r}"
        raise ValueError(msg)


def _write_slab(
    file: io.RawIOBase, runs: _Runs, data: memoryview, begin: int, itemsize: int
) -> None:
    """Write encoded values, starting at value `begin` of the region, into their runs."""
    per_run = runs.nbytes // itemsize
    end = begin + len(data) // itemsize
    for run in range(begin // per_run, (end - 1) // per_run + 1):
        low = max(begin, run * per_run)
        high = min(end, (run + 1) * per_run)
        _write_all(
            file,
            data[(low - begin) * itemsize : (high - begin) * itemsize],
            int(runs.offsets[run]) + (low - run * per_run) * itemsize,
        )


def write_region(
    location: DataLocation,
    index: Index,
    block: ArrayLike,
    max_slab: int = 8 * 1024**2,
) -> None:
    """Write a block of values into a region of an image's data, in place.

    Each run of the region is written where it lies without reading or
    rewriting anything else, so processes may write disjoint regions of one
    file at once (on local disks and Lustre; NFS clients cache whole pages and
    can overwrite each other's bytes).

    Values are converted to the file's byte order a slab at a time, so a write
    needs at most `max_slab` bytes on top of the block.

    Args:
        location (DataLocation): Where the data lie, from `locate` or `create`.
        index (Index): ints and step-1 slices, as numpy takes them.
        block (ArrayLike): Values shaped as `index` selects.
        max_slab (int, optional): Bytes converted at a time. Defaults to 8 MiB.

    Raises:
        ValueError: Raised for scaled or compressed data, or a block of the
            wrong shape.
    """
    box = _find_box(index, location.shape)
    _check_writable(location, box, index)
    values = np.asarray(block)
    if values.shape != box.result_shape:
        msg = f"A block of shape {values.shape} cannot fill a region of shape {box.result_shape}"
        raise ValueError(msg)
    if not values.size:
        return
    flat = np.ascontiguousarray(values).reshape(-1)
    stored = np.dtype(location.stored)
    runs = _plan_runs(location.shape, box, stored.itemsize, location.offset)
    slab = max(1, max_slab // stored.itemsize)
    # One buffer encodes every slab, as touching new memory for each costs
    # more than encoding into it
    scratch = np.empty(min(slab, flat.size), dtype=stored)
    with _open_file(location.path, "r+b") as file:
        for begin in range(0, flat.size, slab):
            data = _encode_values(flat[begin : begin + slab], location, scratch)
            _write_slab(
                file, runs, memoryview(data.view(np.uint8)), begin, stored.itemsize
            )


@dataclass(frozen=True)
class FitsTarget:
    """Writes assignments into a FITS image's data in place.

    Use it as the target of `dask.array.store` with `lock=False`: it carries
    only a `DataLocation`, so it pickles to any worker that can open the file,
    and each block is written by the task that made it.
    """

    location: DataLocation
    """Where the data lie"""

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the data."""
        return self.location.shape

    @property
    def dtype(self) -> np.dtype[np.generic]:
        """Dtype of the values."""
        return np.dtype(self.location.dtype)

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return self.location.ndim

    def __setitem__(self, index: Index, value: ArrayLike) -> None:
        """Write `value`, broadcast to the region `index` selects."""
        region = _find_box(index, self.shape).result_shape
        write_region(self.location, index, np.broadcast_to(value, region))
