"""An astropy HDUList whose writeto writes dask data in parallel, and the writer behind it."""

from __future__ import annotations

import io
import math
import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
from astropy.io import fits
from dask.base import compute as compute_all
from dask.delayed import Delayed, delayed

from dafits.core import FitsTarget, build_image_header, write_region
from dafits.core.create import make_location, reserve_hdu
from dafits.core.files import is_remote, strip_file_scheme


def is_dask(data: Any) -> bool:
    """Check whether data are a dask array."""
    return isinstance(data, da.Array)


def is_plain_image(hdu: Any) -> bool:
    """Check whether an HDU is an uncompressed image, which dafits writes itself."""
    return isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)) and not isinstance(
        hdu, fits.CompImageHDU
    )


def serialize_with_astropy(hdu: Any, *, primary: bool, output_verify: str) -> bytes:
    """Serialize an HDU dafits does not write itself, such as a table, with astropy.

    An extension is written after an empty primary HDU, whose bytes are then
    dropped, so astropy gives it the header of an extension.
    """
    if primary:
        buffer = io.BytesIO()
        fits.HDUList([hdu]).writeto(buffer, output_verify=output_verify)
        return buffer.getvalue()
    lead = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU()]).writeto(lead)
    buffer = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(buffer, output_verify=output_verify)
    return buffer.getvalue()[len(lead.getvalue()) :]


def write_hdus_at(
    path: Path,
    hdus: Sequence[Any],
    offset: int,
    *,
    first_ext: int = 0,
    output_verify: str = "exception",
) -> list[tuple[da.Array, FitsTarget]]:
    """Write HDUs one after another from `offset`, leaving dask data to store.

    Headers, numpy data and astropy-serialized HDUs are written here. Dask
    data are only given their place, and returned with it, so that all of
    them can be stored in one dask computation.

    The HDU written first is HDU `first_ext` of the file, the primary when 0.

    Returns:
        list[tuple[da.Array, FitsTarget]]: Each dask array and where it goes.
    """
    pending: list[tuple[da.Array, FitsTarget]] = []
    for ext, hdu in enumerate(hdus, start=first_ext):
        primary = ext == 0
        if isinstance(hdu, fits.CompImageHDU) and is_dask(hdu.data):
            msg = "Writing dask data to a CompImageHDU is not supported yet"
            raise NotImplementedError(msg)
        if not is_plain_image(hdu):
            data = serialize_with_astropy(
                hdu, primary=primary, output_verify=output_verify
            )
            with path.open("r+b") as file:
                file.seek(offset)
                file.write(data)
            offset += len(data)
            continue
        data = hdu.data
        shape = () if data is None else tuple(data.shape)
        dtype = np.dtype("uint8") if data is None else np.dtype(data.dtype)
        if any(math.isnan(size) for size in shape):
            msg = "Dask arrays of unknown shape cannot be written: call compute_chunk_sizes() first"
            raise ValueError(msg)
        header = build_image_header(hdu.header, shape, dtype, primary=primary)
        nbytes = math.prod(shape) * dtype.itemsize if shape else 0
        data_offset = reserve_hdu(path, offset, header, nbytes)
        offset = data_offset + -(-nbytes // 2880) * 2880
        if data is None or not nbytes:
            continue
        location = make_location(path, ext, data_offset, shape, dtype)
        if is_dask(data):
            pending.append((data, FitsTarget(location)))
        else:
            write_region(location, ..., np.asarray(data))
    return pending


def store_pending(
    pending: Sequence[tuple[da.Array, FitsTarget]], *, compute: bool
) -> Delayed | None:
    """Store dask arrays into their places in one computation, or return it lazily."""
    if not pending:
        return None
    sources: list[Any] = [array for array, _ in pending]
    targets: list[Any] = [target for _, target in pending]
    stored = da.store(sources, targets, lock=False, compute=False)
    if compute:
        compute_all(stored)
        return None
    return stored


def rename_into_place(_stored: Any, partial: str, final: str) -> None:
    """Move a finished file into place, after the writes it depends on."""
    Path(partial).replace(final)


def write_new_file(
    path: str | os.PathLike[str],
    hdus: Sequence[Any],
    *,
    overwrite: bool = False,
    output_verify: str = "exception",
    compute: bool = True,
) -> Delayed | None:
    """Write HDUs to a new file, safely under dask's distributed scheduler.

    The file is written beside its final name and renamed into place once
    every block is written, so a failed write leaves no partial file behind.
    Every task writes its own block where it belongs in the file, so the data
    never pass through this process.

    Args:
        path (str | os.PathLike[str]): File to write. Must be visible to every
            worker at the same path.
        hdus (Sequence[Any]): HDUs to write, the first as the primary.
        overwrite (bool, optional): Replace an existing file. Defaults to False.
        output_verify (str, optional): See `astropy.io.fits.HDUList.writeto`.
            Defaults to "exception".
        compute (bool, optional): Write now. If False, the headers are written
            now and a `Delayed` that writes the data and renames the file is
            returned. Defaults to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.

    Raises:
        OSError: Raised if the file exists and `overwrite` is False.
    """
    final = Path(strip_file_scheme(os.fspath(path)))
    if is_remote(os.fspath(path)):
        msg = f"Writing to remote files is not supported: {path}"
        raise NotImplementedError(msg)
    if final.exists() and not overwrite:
        msg = (
            f"File {str(final)!r} already exists. If you mean to replace it then "
            'use the argument "overwrite=True".'
        )
        raise OSError(msg)
    checked = fits.HDUList(list(hdus))
    checked.verify(option=output_verify)
    partial = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}.partial")
    partial.write_bytes(b"")
    try:
        pending = write_hdus_at(partial, list(checked), 0, output_verify=output_verify)
        stored = store_pending(pending, compute=compute)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if compute:
        partial.replace(final)
        return None
    return delayed(rename_into_place)(stored, str(partial), str(final))


def append_to_file(
    path: str | os.PathLike[str],
    hdus: Sequence[Any],
    *,
    output_verify: str = "exception",
    compute: bool = True,
) -> Delayed | None:
    """Append HDUs as extensions to the end of an existing FITS file, in place.

    If writing fails, the file is cut back to its old length.

    Args:
        path (str | os.PathLike[str]): Existing FITS file.
        hdus (Sequence[Any]): HDUs to append.
        output_verify (str, optional): See `write_new_file`. Defaults to "exception".
        compute (bool, optional): See `write_new_file`. Defaults to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.

    Raises:
        ValueError: Raised if the file is not a whole number of FITS blocks.
    """
    target = Path(strip_file_scheme(os.fspath(path)))
    end = target.stat().st_size
    if end % 2880:
        msg = f"{target} is {end} bytes, not a whole number of 2880-byte FITS blocks"
        raise ValueError(msg)
    with fits.open(target, memmap=False, lazy_load_hdus=False) as hdul:
        existing = len(hdul)
    try:
        pending = write_hdus_at(
            target, list(hdus), end, first_ext=existing, output_verify=output_verify
        )
        return store_pending(pending, compute=compute)
    except BaseException:
        with target.open("r+b") as file:
            file.truncate(end)
        raise


class HDUList(fits.HDUList):  # type: ignore[misc]
    """An `astropy.io.fits.HDUList` that writes dask data in parallel.

    Everything but `writeto` is astropy's. `writeto` to a path writes each
    dask block from the task that computes it, under any dask scheduler
    including distributed, where astropy's own writer cannot.
    """

    def writeto(
        self,
        fileobj: Any,
        output_verify: str = "exception",
        overwrite: bool = False,
        checksum: bool = False,
        *,
        compute: bool = True,
    ) -> Delayed | None:
        """Write the HDUs to a file, as `astropy.io.fits.HDUList.writeto` does.

        Args:
            fileobj (Any): Path to write. File objects are written by astropy,
                and only if no HDU holds dask data.
            output_verify (str, optional): Defaults to "exception".
            overwrite (bool, optional): Defaults to False.
            checksum (bool, optional): Not supported yet with dask data.
                Defaults to False.
            compute (bool, optional): See `write_new_file`. Defaults to True.

        Returns:
            Delayed | None: The delayed write when `compute` is False.
        """
        holds_dask = any(is_dask(getattr(hdu, "data", None)) for hdu in self)
        if not isinstance(fileobj, (str, os.PathLike)):
            if holds_dask:
                msg = (
                    "Dask data are written by path, so that workers can open the "
                    f"file; got {type(fileobj).__name__}"
                )
                raise TypeError(msg)
            super().writeto(fileobj, output_verify, overwrite, checksum)
            return None
        if checksum:
            msg = "checksum=True is not supported yet"
            raise NotImplementedError(msg)
        return write_new_file(
            fileobj,
            list(self),
            overwrite=overwrite,
            output_verify=output_verify,
            compute=compute,
        )
