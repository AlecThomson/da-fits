"""Making FITS image HDUs whose data are filled in later."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from numpy.typing import DTypeLike

from dafits.core.files import strip_file_scheme
from dafits.core.location import DataLocation, choose_storage, find_direct_dtype


def pad_to_blocks(nbytes: int) -> int:
    """Bytes a FITS header or data unit takes once padded to whole 2880-byte blocks."""
    return -(-nbytes // 2880) * 2880


def is_structural(keyword: str) -> bool:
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
    *,
    primary: bool = True,
) -> fits.Header:
    """The header of an image HDU holding `shape` values of `dtype`.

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
    """
    _, bitpix, bzero = choose_storage(np.dtype(dtype))
    cards: list[tuple[str, Any]] = (
        [("SIMPLE", True)] if primary else [("XTENSION", "IMAGE")]
    )
    cards += [("BITPIX", bitpix), ("NAXIS", len(shape))]
    cards += [(f"NAXIS{axis}", size) for axis, size in enumerate(reversed(shape), 1)]
    cards += [("EXTEND", True)] if primary else [("PCOUNT", 0), ("GCOUNT", 1)]
    if bzero:
        cards += [("BSCALE", 1), ("BZERO", bzero)]
    out = fits.Header(cards)
    for card in (header or fits.Header()).cards:
        if is_structural(card.keyword) or (card.keyword == "BLANK" and bitpix < 0):
            continue
        out.append(fits.Card.fromstring(card.image), bottom=True)
    return out


def reserve_hdu(path: str | Path, offset: int, header: fits.Header, nbytes: int) -> int:
    """Write a header at `offset` and reserve its padded data unit after it.

    The data unit is left as a hole, which reads as zeros and takes no disk
    space until it is written.

    Returns:
        int: Byte at which the data unit starts.
    """
    header_bytes = header.tostring().encode("ascii")
    data_offset = offset + len(header_bytes)
    end = data_offset + pad_to_blocks(nbytes)
    with Path(strip_file_scheme(str(path))).open("r+b") as file:
        file.seek(offset)
        file.write(header_bytes)
        if end > data_offset:
            file.seek(end - 1)
            file.write(b"\0")
    return data_offset


def resolve_shape_and_dtype(
    header: fits.Header | None,
    shape: tuple[int, ...] | None,
    dtype: DTypeLike | None,
) -> tuple[tuple[int, ...], np.dtype[Any]]:
    """Shape and dtype for a new image, from the arguments or else the header."""
    if shape is None:
        if header is None:
            msg = "Give either a shape or a header with NAXISn cards"
            raise ValueError(msg)
        naxis = int(header["NAXIS"])
        shape = tuple(int(header[f"NAXIS{axis}"]) for axis in range(naxis, 0, -1))
    if dtype is None:
        values = (
            None
            if header is None
            else find_direct_dtype(header, do_not_scale=False, uint=True)
        )
        if values is None:
            msg = "Give a dtype, or a header with a BITPIX (and BZERO) that sets one"
            raise ValueError(msg)
        dtype = values
    return tuple(shape), np.dtype(dtype)


def make_location(
    path: str | Path,
    ext: int,
    offset: int,
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
) -> DataLocation:
    """The location of data written by this module, which are always direct."""
    stored, _, _ = choose_storage(dtype)
    return DataLocation(
        path=str(path),
        ext=ext,
        offset=offset,
        shape=shape,
        dtype=dtype.newbyteorder("=").str,
        stored=stored,
        direct=True,
    )


def create(
    path: str | Path,
    header: fits.Header | None = None,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
    overwrite: bool = False,
) -> DataLocation:
    """Create a FITS file with an image whose data are filled in later.

    The data start as a hole in the file, which reads as zeros and costs no
    disk space or time to make. Fill it with `write_region`, from any number of
    processes at once. Tables can be added after it with `astropy.io.fits.append`.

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
    """
    file = Path(strip_file_scheme(str(path)))
    if file.exists() and not overwrite:
        msg = f"File {str(file)!r} already exists."
        raise OSError(msg)
    shape, values = resolve_shape_and_dtype(header, shape, dtype)
    file.write_bytes(b"")
    full_header = build_image_header(header, shape, values, primary=True)
    offset = reserve_hdu(file, 0, full_header, math.prod(shape) * values.itemsize)
    return make_location(file, 0, offset, shape, values)


def append_image(
    path: str | Path,
    header: fits.Header | None = None,
    *,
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
        ValueError: Raised if the file is not a whole number of FITS blocks.
    """
    file = Path(strip_file_scheme(str(path)))
    end = file.stat().st_size
    if end % 2880:
        msg = f"{file} is {end} bytes, not a whole number of 2880-byte FITS blocks"
        raise ValueError(msg)
    with fits.open(file, memmap=False, lazy_load_hdus=False) as hdul:
        ext = len(hdul)
    shape, values = resolve_shape_and_dtype(header, shape, dtype)
    full_header = build_image_header(header, shape, values, primary=False)
    offset = reserve_hdu(file, end, full_header, math.prod(shape) * values.itemsize)
    return make_location(file, ext, offset, shape, values)
