"""Where an image HDU's data lies in its file, found from the headers alone."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from astropy.io import fits

from dafits.core.codecs import lock_codec
from dafits.core.files import is_remote, measure_file_size


class DataLocation(NamedTuple):
    """Where the data of an image HDU lies, and how its bytes become values.

    Small and picklable, so it can be sent to any worker that can open `path`.
    """

    path: str
    """Local path or URL of the file"""
    ext: int
    """Index of the HDU in the file"""
    offset: int
    """Byte at which the data starts, or -1 when the data are not stored directly"""
    shape: tuple[int, ...]
    """Shape of the data, numpy order"""
    dtype: str
    """Native dtype of the values, as read"""
    stored: str
    """Dtype of the bytes on disk, big-endian"""
    direct: bool
    """Values decode straight from the bytes. If not (scaled or compressed), they are read through astropy"""
    open_kwargs: tuple[tuple[str, Any], ...] = ()
    """Keyword arguments to `astropy.io.fits.open` for reads through astropy"""
    storage_options: tuple[tuple[str, Any], ...] = ()
    """fsspec options for a remote file"""

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Number of values."""
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Bytes of data on disk, unpadded."""
        return self.size * np.dtype(self.stored).itemsize

    @property
    def remote(self) -> bool:
        """Whether the file is a URL read through fsspec."""
        return is_remote(self.path)

    @property
    def sign_flip(self) -> int:
        """Bit to flip to turn stored integers into values, 0 if none."""
        stored, values = np.dtype(self.stored), np.dtype(self.dtype)
        if values.kind in {stored.kind, "f"}:
            return 0
        return 1 << (8 * values.itemsize - 1)


def lookup_bitpix_dtype(bitpix: int) -> str | None:
    """The big-endian on-disk dtype of a BITPIX, or None if it is not one FITS defines."""
    return {8: "|u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}.get(
        bitpix
    )


def lookup_unsigned_bzero(bitpix: int) -> int | None:
    """BZERO that marks unsigned values stored as signed ones, for an integer BITPIX.

    BITPIX 8 is unsigned already, and the offset for it (-128) marks signed
    bytes instead: see `lookup_int8_bzero`.
    """
    return 1 << (bitpix - 1) if bitpix in (16, 32, 64) else None


def lookup_int8_bzero() -> int:
    """BZERO that marks signed bytes stored as BITPIX 8, which is unsigned."""
    return -128


def choose_storage(dtype: np.dtype[Any]) -> tuple[str, int, int]:
    """The BITPIX, on-disk dtype and BZERO that hold values of a dtype.

    Raises:
        TypeError: Raised for a dtype FITS images cannot hold.
    """
    dtype = np.dtype(dtype)
    bits = 8 * dtype.itemsize
    match dtype.kind, bits:
        case "f", 32 | 64:
            return f">f{dtype.itemsize}", -bits, 0
        case "u", 8:
            return "|u1", 8, 0
        case "i", 8:
            return "|u1", 8, lookup_int8_bzero()
        case "i", 16 | 32 | 64:
            return f">i{dtype.itemsize}", bits, 0
        case "u", 16 | 32 | 64:
            return f">i{dtype.itemsize}", bits, 1 << (bits - 1)
    msg = f"FITS images cannot hold {dtype} values"
    raise TypeError(msg)


def find_direct_dtype(
    header: fits.Header, *, do_not_scale: bool, uint: bool
) -> str | None:
    """The values dtype if the bytes decode without astropy, else None."""
    bitpix = int(header["BITPIX"])
    stored = lookup_bitpix_dtype(bitpix)
    if stored is None:
        return None
    native = np.dtype(stored).newbyteorder("=").str
    if do_not_scale:
        return native
    bscale, bzero = header.get("BSCALE", 1), header.get("BZERO", 0)
    if bscale != 1:
        return None
    if bzero == 0:
        return native
    if uint and bzero == lookup_unsigned_bzero(bitpix):
        return np.dtype(f"u{bitpix // 8}").str
    if bitpix == 8 and bzero == lookup_int8_bzero():
        return np.dtype("i1").str
    return None


def freeze_mapping(mapping: Mapping[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    """A mapping as sorted (key, value) pairs, hashable and stable to tokenize."""
    return tuple(sorted((mapping or {}).items()))


class HDUFacts(NamedTuple):
    """What `locate` learns about an HDU from its file"""

    ext: int
    """Index of the HDU in the file"""
    shape: tuple[int, ...]
    """Shape of the data, numpy order"""
    dtype: str
    """Native dtype of the values, as read"""
    stored: str
    """Dtype of the bytes on disk"""
    offset: int
    """Byte at which the data start, or -1 when they are read through astropy"""


def inspect_hdu(
    hdul: fits.HDUList,
    ext: int | str | tuple[str, int],
    *,
    do_not_scale: bool,
    uint: bool,
) -> HDUFacts:
    """Shape, dtypes and data offset of an image HDU of an open file.

    Raises:
        TypeError: Raised if the HDU is not an image.
        ValueError: Raised if it holds no data.
    """
    hdu = hdul[ext]
    index = hdul.index_of(hdu)
    if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
        msg = f"HDU {ext} is a {type(hdu).__name__}, not an image"
        raise TypeError(msg)
    shape = tuple(hdu.shape)
    if not shape or 0 in shape:
        msg = f"HDU {ext} holds no image data"
        raise ValueError(msg)
    values = None
    if not isinstance(hdu, fits.CompImageHDU):
        values = find_direct_dtype(hdu.header, do_not_scale=do_not_scale, uint=uint)
    if values is not None:
        stored = str(lookup_bitpix_dtype(int(hdu.header["BITPIX"])))
        offset = int(hdul.fileinfo(index)["datLoc"])
        return HDUFacts(index, shape, np.dtype(values).str, stored, offset)
    # A one-value read is the only public way to learn the dtype astropy scales
    # or decompresses to without reading the data. Length-1 slices, not ints:
    # astropy scales a scalar to float64 whatever the array would scale to.
    codec = hdu.compression_type if isinstance(hdu, fits.CompImageHDU) else None
    with lock_codec(codec):
        probe = np.asarray(hdu.section[(slice(0, 1),) * len(shape)])
    values = probe.dtype.newbyteorder("=").str
    return HDUFacts(index, shape, values, values, -1)


def build_open_kwargs(
    path: str,
    *,
    do_not_scale_image_data: bool,
    uint: bool,
    storage_options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the `astropy.io.fits.open` arguments that read a file as `locate` does."""
    open_kwargs: dict[str, Any] = {
        "do_not_scale_image_data": do_not_scale_image_data,
        "uint": uint,
    }
    if is_remote(path):
        open_kwargs["use_fsspec"] = True
        open_kwargs["fsspec_kwargs"] = dict(storage_options or {})
    return open_kwargs


def locate_in_hdulist(
    hdul: fits.HDUList,
    path: str | Path,
    ext: int | str | tuple[str, int],
    *,
    do_not_scale_image_data: bool = False,
    uint: bool = True,
    storage_options: Mapping[str, Any] | None = None,
    file_bytes: int | None = None,
) -> DataLocation:
    """Find where an image HDU's data lie, in a file already open in astropy.

    Use it to locate several HDUs of one file with one open. `hdul` must have
    been opened with the same `do_not_scale_image_data` and `uint`.

    Args:
        hdul (fits.HDUList): The open file.
        path (str | Path): Its local path or URL, for the tasks that will read it.
        ext (int | str | tuple[str, int]): HDU index, EXTNAME or (EXTNAME, EXTVER).
        do_not_scale_image_data (bool, optional): See `locate`. Defaults to False.
        uint (bool, optional): See `locate`. Defaults to True.
        storage_options (Mapping[str, Any] | None, optional): See `locate`.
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
    facts = inspect_hdu(hdul, ext, do_not_scale=do_not_scale_image_data, uint=uint)
    location = DataLocation(
        path=path,
        ext=facts.ext,
        offset=facts.offset,
        shape=facts.shape,
        dtype=facts.dtype,
        stored=facts.stored,
        direct=facts.offset >= 0,
        open_kwargs=freeze_mapping(
            build_open_kwargs(
                path,
                do_not_scale_image_data=do_not_scale_image_data,
                uint=uint,
                storage_options=storage_options,
            )
        ),
        storage_options=freeze_mapping(storage_options),
    )
    if location.direct:
        available = (
            measure_file_size(path, storage_options)
            if file_bytes is None
            else file_bytes
        )
        if available < location.offset + location.nbytes:
            msg = (
                f"{path} ends at byte {available}, before the data of HDU {facts.ext} "
                f"end at byte {location.offset + location.nbytes}"
            )
            raise ValueError(msg)
    return location


def locate(
    path: str | Path,
    ext: int | str | tuple[str, int] = 0,
    *,
    do_not_scale_image_data: bool = False,
    uint: bool = True,
    storage_options: Mapping[str, Any] | None = None,
) -> DataLocation:
    """Find where an image HDU's data lie, reading headers only.

    Args:
        path (str | Path): Local path or URL. URLs are read through fsspec.
        ext (int | str | tuple[str, int], optional): HDU index, EXTNAME or
            (EXTNAME, EXTVER). Defaults to 0.
        do_not_scale_image_data (bool, optional): Read stored values, ignoring
            BSCALE/BZERO, as astropy does. Defaults to False.
        uint (bool, optional): Read BZERO-offset integers as unsigned, as
            astropy does. Defaults to True.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
            for a URL. Defaults to None.

    Returns:
        DataLocation: Where the data lie and how to decode them.

    Raises:
        TypeError: Raised if the HDU is not an image.
        ValueError: Raised if it holds no data, or the file ends before its
            data do.
    """
    path = str(path)
    open_kwargs = build_open_kwargs(
        path,
        do_not_scale_image_data=do_not_scale_image_data,
        uint=uint,
        storage_options=storage_options,
    )
    with warnings.catch_warnings():
        # A truncated file is refused with the bytes it lacks, which says more
        # than astropy's warning. astropy warns on open and again as it reads
        # later headers, so the filter covers both.
        warnings.filterwarnings("ignore", "File may have been truncated")
        with fits.open(path, memmap=False, lazy_load_hdus=True, **open_kwargs) as hdul:
            return locate_in_hdulist(
                hdul,
                path,
                ext,
                do_not_scale_image_data=do_not_scale_image_data,
                uint=uint,
                storage_options=storage_options,
            )
