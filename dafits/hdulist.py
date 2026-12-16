"""An astropy HDUList whose writeto writes dask data in parallel, and the writer behind it."""

from __future__ import annotations

import io
import math
import os
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import dask.array as da
import numpy as np
from astropy.io import fits
from dask.base import compute as compute_all
from dask.base import tokenize
from dask.delayed import Delayed, delayed

from dafits.compressed import (
    CompressionSettings,
    TableColumn,
    TableTemplate,
    build_table_template,
    choose_tile_chunks,
    compress_block_to_file,
    find_first_row,
    read_compression_settings,
    write_compressed_hdu,
)
from dafits.core import DataLocation, FitsTarget, build_image_header, write_region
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


class ImagePlan(NamedTuple):
    """An uncompressed image to write"""

    header: fits.Header
    """Header as it will be written"""
    shape: tuple[int, ...]
    """Shape of the data"""
    dtype: np.dtype[Any]
    """Dtype of the values"""
    values: np.ndarray[Any, Any] | None
    """Values to write with the header, or None for dask data or none"""


class CompressedPlan(NamedTuple):
    """A tile-compressed image with dask data to write"""

    template: TableTemplate
    """Its table header and columns"""


class SerializedPlan(NamedTuple):
    """An HDU astropy serialized, such as a table"""

    data: bytes
    """Header and data"""


Plan = ImagePlan | CompressedPlan | SerializedPlan


class HDUPlans(NamedTuple):
    """What writing a run of HDUs takes"""

    plans: list[Plan]
    """One per HDU, in order"""
    images: list[tuple[int, da.Array]]
    """Each uncompressed dask image, with the index of its plan"""
    runs: list[da.Array | None]
    """Per HDU, a dask array of the TileRun of each block, for compressed dask images"""


def compress_block_in_task(
    block: np.ndarray[Any, Any],
    *,
    shape: tuple[int, ...],
    settings: CompressionSettings,
    columns: tuple[TableColumn, ...],
    spill_dir: str,
    index: int,
    block_info: dict[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """Compress one block of a dask image, as a map_blocks task.

    Returns:
        np.ndarray[Any, Any]: An object array holding the block's TileRun.
    """
    if block_info is None:
        msg = "compress_block_in_task needs the block_info map_blocks passes"
        raise ValueError(msg)
    info = block_info[0]
    starts = [start for start, _ in info["array-location"]]
    number = "-".join(str(n) for n in info["chunk-location"])
    run = compress_block_to_file(
        block,
        settings,
        columns,
        find_first_row(starts, shape, settings.tile_shape),
        str(Path(spill_dir) / f"{index}-{number}.tiles"),
    )
    out = np.empty((1,) * block.ndim, dtype=object)
    out[(0,) * block.ndim] = run
    return out


def plan_compressed_hdu(
    hdu: Any, spill_dir: Path, index: int
) -> tuple[CompressedPlan, da.Array]:
    """Plan a CompImageHDU with dask data, and the tasks compressing its blocks.

    Returns:
        tuple[CompressedPlan, da.Array]: The plan, and an object array of the
        TileRun each block compresses to.
    """
    array = check_known_shape(hdu.data)
    shape, dtype = tuple(array.shape), np.dtype(array.dtype)
    settings = read_compression_settings(hdu, shape, tokenize(array))
    template = build_table_template(hdu.header, shape, dtype, settings)
    array = array.rechunk(
        choose_tile_chunks(array.chunks, shape, dtype, settings.tile_shape)
    )
    spill_dir.mkdir(exist_ok=True)
    runs = array.map_blocks(
        compress_block_in_task,
        shape=shape,
        settings=settings,
        columns=template.columns,
        spill_dir=str(spill_dir),
        index=index,
        chunks=(1,) * array.ndim,
        dtype=object,
        meta=np.empty((0,) * array.ndim, dtype=object),
    )
    return CompressedPlan(template), runs


def check_known_shape(array: da.Array) -> da.Array:
    """Check a dask array's shape is known, as writing needs."""
    if any(math.isnan(size) for size in array.shape):
        msg = "Dask arrays of unknown shape cannot be written: call compute_chunk_sizes() first"
        raise ValueError(msg)
    return array


def plan_hdus(
    hdus: Sequence[Any], *, first_ext: int, output_verify: str, spill_dir: Path
) -> HDUPlans:
    """Plan how to write HDUs, serializing those dafits leaves to astropy.

    The HDU written first is HDU `first_ext` of the file, the primary when 0.
    """
    planned = HDUPlans([], [], [])
    for index, hdu in enumerate(hdus):
        primary = first_ext + index == 0
        runs: da.Array | None = None
        plan: Plan
        if isinstance(hdu, fits.CompImageHDU) and is_dask(hdu.data):
            plan, runs = plan_compressed_hdu(hdu, spill_dir, index)
        elif is_plain_image(hdu):
            data = hdu.data
            shape = () if data is None else tuple(data.shape)
            if is_dask(data) and math.prod(check_known_shape(data).shape):
                planned.images.append((index, data))
            dtype = np.dtype("uint8") if data is None else np.dtype(data.dtype)
            header = build_image_header(hdu.header, shape, dtype, primary=primary)
            values = None if data is None or is_dask(data) else np.asarray(data)
            plan = ImagePlan(header, shape, dtype, values)
        else:
            plan = SerializedPlan(
                serialize_with_astropy(
                    hdu, primary=primary, output_verify=output_verify
                )
            )
        planned.plans.append(plan)
        planned.runs.append(runs)
    return planned


def lay_out_hdus(
    path: Path,
    offset: int,
    first_ext: int,
    plans: Sequence[Plan],
    runs: Sequence[np.ndarray[Any, Any] | None],
) -> list[DataLocation | None]:
    """Write HDUs one after another from `offset`, leaving room for dask data.

    Headers, numpy data, astropy-serialized HDUs and compressed images from
    their spilled tiles are written here. Uncompressed dask data are only
    given their place.

    Returns:
        list[DataLocation | None]: Where each image's data go, None for others.
    """
    locations: list[DataLocation | None] = []
    for index, (plan, hdu_runs) in enumerate(zip(plans, runs, strict=True)):
        location = None
        match plan:
            case SerializedPlan(data):
                with path.open("r+b") as file:
                    file.seek(offset)
                    file.write(data)
                offset += len(data)
            case CompressedPlan(template):
                with path.open("r+b") as file:
                    file.seek(offset)
                    offset += write_compressed_hdu(
                        file, template, list(np.asarray(hdu_runs).ravel())
                    )
            case ImagePlan(header, shape, dtype, values):
                nbytes = math.prod(shape) * dtype.itemsize if shape else 0
                data_offset = reserve_hdu(path, offset, header, nbytes)
                offset = data_offset + -(-nbytes // 2880) * 2880
                if nbytes:
                    location = make_location(
                        path, first_ext + index, data_offset, shape, dtype
                    )
                if location is not None and values is not None:
                    write_region(location, ..., values)
        locations.append(location)
    return locations


def pick_target(locations: Sequence[DataLocation | None], index: int) -> FitsTarget:
    """Pick the target of an image whose place was decided in the same graph."""
    location = locations[index]
    if location is None:
        msg = f"HDU {index} was given no place for its data"
        raise RuntimeError(msg)
    return FitsTarget(location)


def finish_writes(_written: Any, spill_dir: str) -> None:
    """Remove the spill directory once every write is done."""
    shutil.rmtree(spill_dir, ignore_errors=True)


def write_hdus(
    path: Path,
    hdus: Sequence[Any],
    offset: int,
    *,
    first_ext: int = 0,
    output_verify: str = "exception",
    compute: bool = True,
) -> Delayed | None:
    """Write HDUs one after another from `offset`, dask data in parallel.

    Compressed dask images are compressed first, block by block, to spill
    files beside `path`. The file is then laid out, which needs their sizes,
    and uncompressed dask data are stored into their places.

    Args:
        path (Path): File to write into, which must exist.
        hdus (Sequence[Any]): HDUs to write.
        offset (int): Byte offset of the first HDU.
        first_ext (int, optional): HDU number of the first HDU. Defaults to 0.
        output_verify (str, optional): See `astropy.io.fits.HDUList.writeto`.
            Defaults to "exception".
        compute (bool, optional): Write now, or return the writes as a
            `Delayed`. Without compressed dask images, the headers are written
            now either way. Defaults to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    spill_dir = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tiles")
    try:
        planned = plan_hdus(
            hdus, first_ext=first_ext, output_verify=output_verify, spill_dir=spill_dir
        )
        compressing = any(runs is not None for runs in planned.runs)
        sources: list[Any] = [array for _, array in planned.images]
        if compressing and not compute:
            layout = delayed(lay_out_hdus, pure=False)(
                path, offset, first_ext, planned.plans, planned.runs
            )
            targets: list[Any] = [
                delayed(pick_target, pure=False)(layout, index)
                for index, _ in planned.images
            ]
            stored = store_pending(
                list(zip(sources, targets, strict=True)), compute=False
            )
            return delayed(finish_writes, pure=False)([layout, stored], str(spill_dir))
        runs = (
            list(compute_all(*planned.runs))
            if compressing
            else [None] * len(planned.plans)
        )
        locations = lay_out_hdus(path, offset, first_ext, planned.plans, runs)
        targets = [pick_target(locations, index) for index, _ in planned.images]
        return store_pending(list(zip(sources, targets, strict=True)), compute=compute)
    except BaseException:
        shutil.rmtree(spill_dir, ignore_errors=True)
        raise
    finally:
        if compute:
            shutil.rmtree(spill_dir, ignore_errors=True)


def store_pending(
    pending: Sequence[tuple[da.Array, FitsTarget | Delayed]], *, compute: bool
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
        stored = write_hdus(
            partial, list(checked), 0, output_verify=output_verify, compute=compute
        )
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
        return write_hdus(
            target,
            list(hdus),
            end,
            first_ext=existing,
            output_verify=output_verify,
            compute=compute,
        )
    except BaseException:
        with target.open("r+b") as file:
            file.truncate(end)
        raise


class HDUList(fits.HDUList):  # type: ignore[misc]
    """An `astropy.io.fits.HDUList` that writes dask data in parallel.

    Everything but `writeto` is astropy's. `writeto` to a path writes each
    dask block from the task that computes it, under any dask scheduler
    including distributed, where astropy's own writer cannot. A CompImageHDU
    holding dask data is tile-compressed block by block in parallel, and
    decompresses to what astropy would have written.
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
