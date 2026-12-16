"""An astropy HDUList whose writeto writes dask data in parallel, and the writer behind it.

Uncompressed dask images are given their place in the file, then each task
writes its block there. Tile-compressed dask images are compressed block by
block first: each block holds a run of whole tiles, consecutive in the order
FITS stores them, and its task spills the compressed bytes to a file of its
own. Once every block is done, the table is assembled and the spilled bytes
are copied into its heap in tile order, so the output does not depend on
which task finished first.
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, NamedTuple, TypeAlias, cast

import dask.array as da
import numpy as np
from astropy.io import fits
from dask.base import compute as compute_all
from dask.base import tokenize
from dask.delayed import Delayed, delayed
from numpy.typing import NDArray

from dafits.chunks import choose_chunks
from dafits.core import (
    DataLocation,
    FitsTarget,
    ImageHDUType,
    _check_appendable,
    _is_remote,
    _make_location,
    _pad_to_blocks,
    _reserve_hdu,
    _strip_file_scheme,
    build_image_header,
    lock_codec,
    write_region,
)

HDU: TypeAlias = fits.PrimaryHDU | fits.hdu.base.ExtensionHDU
"""Any HDU astropy writes"""


# Tile compression


class _CompressionSettings(NamedTuple):
    """How an image is tile-compressed, in CompImageHDU's terms"""

    compression_type: str
    """ZCMPTYPE, such as "RICE_1" or "GZIP_2\""""
    tile_shape: tuple[int, ...]
    """Tile shape in numpy order, no larger than the image"""
    quantize_level: float
    """Quantization steps per noise sigma for floats"""
    quantize_method: int
    """-1 for no dither, 1 or 2 for subtractive dither"""
    dither_seed: int
    """ZDITHER0, 1 to 10000"""
    hcomp_scale: float
    """HCOMPRESS scale"""
    hcomp_smooth: int
    """HCOMPRESS smoothing"""


class _TableColumn(NamedTuple):
    """A column of a compressed image's table"""

    name: str
    """TTYPE"""
    heap: bool
    """Whether cells live in the heap, behind a descriptor"""
    code: str
    """Element code of a heap column (such as "B"), or numpy dtype of a fixed one"""


class _TableTemplate(NamedTuple):
    """The table header and columns of a compressed image, before its tiles are known"""

    header: fits.Header
    """Header from compressing one tile with the image's header and settings"""
    columns: tuple[_TableColumn, ...]
    """Columns in TTYPE order"""


class _TileRun(NamedTuple):
    """A block's compressed tiles, spilled to a file"""

    path: str
    """File holding the heap bytes, tile after tile, columns in TTYPE order"""
    first_row: int
    """Table row of the block's first tile"""
    lengths: dict[str, list[int]]
    """Bytes of each heap column's cell for each tile"""
    fixed: dict[str, list[float]]
    """Value of each fixed column for each tile, such as ZSCALE"""


def _element_bytes(code: str) -> int:
    """Bytes per element of a FITS binary table type code."""
    sizes = {"B": 1, "L": 1, "A": 1, "X": 1, "I": 2, "J": 4, "E": 4, "K": 8, "D": 8}
    sizes |= {"C": 8, "M": 16}
    if code not in sizes:
        msg = f"Unknown FITS column type {code!r}"
        raise ValueError(msg)
    return sizes[code]


def _read_table_column(header: fits.Header, index: int) -> _TableColumn:
    """Column `index` (from 1) of a compressed image's table, from its header."""
    name, form = header[f"TTYPE{index}"], str(header[f"TFORM{index}"]).strip()
    heap = re.match(r"^1?[PQ]([A-Z])", form)
    if heap:
        return _TableColumn(name, heap=True, code=heap.group(1))
    dtypes = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}
    fixed = re.match(r"^1?([A-Z])$", form)
    if not fixed or fixed.group(1) not in dtypes:
        msg = f"Unexpected TFORM{index} {form!r} in a compressed image table"
        raise ValueError(msg)
    return _TableColumn(name, heap=False, code=dtypes[fixed.group(1)])


def _read_table_columns(header: fits.Header) -> tuple[_TableColumn, ...]:
    """The columns of a compressed image's table, from its header."""
    return tuple(_read_table_column(header, i) for i in range(1, header["TFIELDS"] + 1))


def _read_compression_settings(
    hdu: fits.CompImageHDU, shape: tuple[int, ...], token: str
) -> _CompressionSettings:
    """A CompImageHDU's compression settings, with a fixed dither seed.

    A dither seed below 1 asks astropy to pick one from the clock or the data.
    Here it is taken from `token`, the dask array's token, so the same array
    always compresses to the same bytes.
    """
    tile = tuple(hdu.tile_shape) or (1,) * (len(shape) - 1) + shape[-1:]
    seed = int(hdu.dither_seed)
    return _CompressionSettings(
        compression_type=str(hdu.compression_type),
        tile_shape=tuple(min(t, s) for t, s in zip(tile, shape, strict=True)),
        quantize_level=float(hdu.quantize_level),
        quantize_method=int(hdu.quantize_method),
        dither_seed=seed if seed >= 1 else int(token, 16) % 10000 + 1,
        hcomp_scale=float(hdu.hcomp_scale),
        hcomp_smooth=int(hdu.hcomp_smooth),
    )


def _choose_seed_for_row(dither_seed: int, row: int) -> int:
    """The seed that dithers a block's first tile as table row `row` would be.

    Astropy dithers row `row` with the random sequence of `row + ZDITHER0`.
    """
    return (dither_seed - 1 + row) % 10000 + 1


def _strip_gzip_mtime(cell: bytes) -> bytes:
    """Zero the timestamp in a gzip stream, so the same tile gives the same bytes."""
    if cell[:2] == b"\x1f\x8b":
        return cell[:4] + bytes(4) + cell[8:]
    return cell


def _read_heap_cells(
    data: bytes, heap_start: int, descriptors: NDArray[np.int64], size: int
) -> list[bytes]:
    """The heap cells (count, offset) descriptors point to, gzip timestamps zeroed."""
    return [
        _strip_gzip_mtime(
            data[heap_start + offset : heap_start + offset + count * size]
        )
        for count, offset in descriptors.tolist()
    ]


def _split_compressed_table(
    header: fits.Header, data: bytes, columns: Sequence[_TableColumn]
) -> tuple[dict[str, list[bytes]], dict[str, list[float]]]:
    """Split the raw bytes of a compressed table into each tile's heap and fixed cells."""
    nrows = header["NAXIS2"]
    row_dtype: list[tuple[str, str] | tuple[str, str, tuple[int]]] = []
    for index, column in enumerate(columns, start=1):
        if not column.heap:
            row_dtype.append((column.name, column.code))
            continue
        wide = str(header[f"TFORM{index}"]).lstrip("1").startswith("Q")
        row_dtype.append((column.name, ">i8" if wide else ">i4", (2,)))
    rows = np.frombuffer(data, dtype=np.dtype(row_dtype), count=nrows)
    heap_start = int(header.get("THEAP", nrows * header["NAXIS1"]))
    heap = {
        c.name: _read_heap_cells(data, heap_start, rows[c.name], _element_bytes(c.code))
        for c in columns
        if c.heap
    }
    fixed = {c.name: rows[c.name].tolist() for c in columns if not c.heap}
    return heap, fixed


def _compress_with_astropy(
    values: NDArray[np.generic], header: fits.Header, settings: _CompressionSettings
) -> tuple[fits.Header, bytes]:
    """Tile-compress an array with astropy, returning the table's header and raw data."""
    hdu = fits.CompImageHDU(
        values,
        header,
        compression_type=settings.compression_type,
        tile_shape=settings.tile_shape,
        quantize_level=settings.quantize_level,
        quantize_method=settings.quantize_method,
        dither_seed=settings.dither_seed,
        hcomp_scale=settings.hcomp_scale,
        hcomp_smooth=settings.hcomp_smooth,
    )
    buffer = io.BytesIO()
    with lock_codec(settings.compression_type):
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(buffer)
    raw = buffer.getvalue()
    with fits.open(io.BytesIO(raw), disable_image_compression=True) as hdul:
        table_header = hdul[1].header.copy()
        start = hdul.fileinfo(1)["datLoc"]
    nbytes = table_header["NAXIS1"] * table_header["NAXIS2"] + table_header["PCOUNT"]
    return table_header, raw[start : start + nbytes]


def _build_table_template(
    header: fits.Header,
    shape: tuple[int, ...],
    dtype: np.dtype[np.generic],
    settings: _CompressionSettings,
) -> _TableTemplate:
    """A compressed image's table header, from compressing one tile of zeros."""
    prepared = header.copy()
    for keyword in ("BSCALE", "BZERO", "CHECKSUM", "DATASUM"):
        prepared.remove(keyword, ignore_missing=True, remove_all=True)
    tile = np.zeros(settings.tile_shape, dtype=dtype)
    table_header, _ = _compress_with_astropy(tile, prepared, settings)
    for axis, size in enumerate(reversed(shape), start=1):
        table_header[f"ZNAXIS{axis}"] = size
    return _TableTemplate(table_header, _read_table_columns(table_header))


def _is_tile_ordered(
    chunks: tuple[tuple[int, ...], ...], tile_shape: tuple[int, ...]
) -> bool:
    """Whether every block is a run of whole tiles, consecutive in FITS order.

    That holds when the axes after some axis are whole, that axis is split on
    tile boundaries, and the axes before it are one tile thick.
    """
    split = max((a for a, c in enumerate(chunks) if len(c) > 1), default=-1)
    if split < 0:
        return True
    one_tile = all(
        all(size == tile_shape[a] for size in chunks[a][:-1])
        and chunks[a][-1] <= tile_shape[a]
        for a in range(split)
    )
    return one_tile and all(
        size % tile_shape[split] == 0 for size in chunks[split][:-1]
    )


def _choose_tile_chunks(
    chunks: tuple[tuple[int, ...], ...],
    shape: tuple[int, ...],
    dtype: np.dtype[np.generic],
    tile_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], ...] | tuple[int, ...]:
    """Keep chunks that are runs of whole tiles, or choose ones close to them.

    The leading axes are cut to one tile and the last split axis rounded to
    whole tiles. If that would shrink blocks to less than half their size, as
    for chunks holding whole spectra, chunks are chosen afresh instead, so a
    cube is never cut into far more blocks than it came in.
    """
    if _is_tile_ordered(chunks, tile_shape):
        return chunks
    blocks = [max(axis) for axis in chunks]
    split = max((a for a, size in enumerate(blocks) if size < shape[a]), default=-1)
    sizes = list(tile_shape[:split]) + list(shape[split:])
    if split >= 0:
        tile = tile_shape[split]
        sizes[split] = min(shape[split], max(1, round(blocks[split] / tile)) * tile)
    if 2 * math.prod(sizes) < math.prod(blocks):
        return choose_chunks(shape, dtype, tile_shape=tile_shape)
    return tuple(sizes)


def _find_first_row(
    starts: Sequence[int], shape: tuple[int, ...], tile_shape: tuple[int, ...]
) -> int:
    """The table row of the tile at the start of a block."""
    grid = tuple(math.ceil(s / t) for s, t in zip(shape, tile_shape, strict=True))
    tile = tuple(start // t for start, t in zip(starts, tile_shape, strict=True))
    return int(np.ravel_multi_index(tile, grid)) if grid else 0


def _compress_block_to_file(
    block: NDArray[np.generic],
    settings: _CompressionSettings,
    columns: tuple[_TableColumn, ...],
    first_row: int,
    path: str,
) -> _TileRun:
    """Compress a block of whole tiles, writing its heap bytes to `path`."""
    seeded = settings._replace(
        dither_seed=_choose_seed_for_row(settings.dither_seed, first_row)
    )
    header, data = _compress_with_astropy(block, fits.Header(), seeded)
    found = _read_table_columns(header)
    if [c.name for c in found] != [c.name for c in columns]:
        msg = f"A block compressed to columns {found}, not {columns}"
        raise RuntimeError(msg)
    heap, fixed = _split_compressed_table(header, data, found)
    heap_names = [c.name for c in columns if c.heap]
    with Path(path).open("wb") as file:
        for row in range(header["NAXIS2"]):
            file.writelines(heap[name][row] for name in heap_names)
    lengths = {name: [len(cell) for cell in heap[name]] for name in heap_names}
    return _TileRun(path, first_row, lengths, fixed)


def _build_table_header(
    template: _TableTemplate, nrows: int, max_counts: Mapping[str, int], heap_size: int
) -> fits.Header:
    """The whole image's table header, once its tiles are known.

    Heap columns take 64-bit descriptors, so the heap may pass 2 GiB.
    """
    header = template.header.copy()
    header["NAXIS2"] = nrows
    header["PCOUNT"] = heap_size
    header.remove("THEAP", ignore_missing=True)
    for index, column in enumerate(template.columns, start=1):
        if column.heap:
            header[f"TFORM{index}"] = f"1Q{column.code}({max_counts[column.name]})"
    header["NAXIS1"] = sum(
        16 if c.heap else np.dtype(c.code).itemsize for c in template.columns
    )
    quantized = any(column.name == "ZSCALE" for column in template.columns)
    if quantized and "ZBLANK" not in header:
        # Astropy marks NaNs in quantized tiles with this value, and only says
        # so in the header of a table that holds some. Any block might.
        header["ZBLANK"] = np.iinfo(np.int32).min
    return header


def _build_table_rows(
    template: _TableTemplate, runs: Sequence[_TileRun]
) -> tuple[NDArray[np.void], dict[str, int], int]:
    """The table rows of runs in row order, the largest count per heap column, and the heap size.

    The heap holds each tile's cells in turn, columns in TTYPE order, so a
    cell's offset is the sum of the lengths before it in that order.
    """
    heap = [c for c in template.columns if c.heap]
    lengths = np.column_stack(
        [np.concatenate([run.lengths[c.name] for run in runs]) for c in heap]
    ).astype(np.int64)
    flat = lengths.reshape(-1)
    offsets = (np.cumsum(flat) - flat).reshape(lengths.shape)
    counts = lengths // np.array([_element_bytes(c.code) for c in heap])
    row_dtype = [
        (c.name, ">i8", (2,)) if c.heap else (c.name, c.code) for c in template.columns
    ]
    rows = np.zeros(len(lengths), dtype=np.dtype(row_dtype))
    for i, column in enumerate(heap):
        rows[column.name] = np.column_stack([counts[:, i], offsets[:, i]])
    for column in template.columns:
        if not column.heap:
            rows[column.name] = np.concatenate([run.fixed[column.name] for run in runs])
    max_counts = dict(
        zip([c.name for c in heap], counts.max(axis=0).tolist(), strict=True)
    )
    return rows, max_counts, int(flat.sum())


def _check_runs_in_order(runs: Sequence[_TileRun], first_heap: str) -> None:
    """Raise unless runs, in order, cover every table row once."""
    row = 0
    for run in runs:
        if run.first_row != row:
            msg = f"Tiles from row {run.first_row} follow row {row - 1}"
            raise RuntimeError(msg)
        row += len(run.lengths[first_heap])


def _write_compressed_hdu(
    file: IO[bytes], template: _TableTemplate, runs: Sequence[_TileRun]
) -> int:
    """Write a compressed image HDU at the file's position, from its spilled tiles.

    Each run's spill file is deleted once copied. Returns the bytes written, a
    whole number of FITS blocks.
    """
    first_heap = next((c.name for c in template.columns if c.heap), None)
    if first_heap is None:
        msg = "A compressed image table has no heap column"
        raise ValueError(msg)
    ordered = sorted(runs, key=lambda run: run.first_row)
    _check_runs_in_order(ordered, first_heap)
    rows, max_counts, heap_size = _build_table_rows(template, ordered)
    header = _build_table_header(template, len(rows), max_counts, heap_size)
    start = file.tell()
    file.write(header.tostring().encode("ascii"))
    file.write(rows.tobytes())
    for run in ordered:
        with Path(run.path).open("rb") as spilled:
            shutil.copyfileobj(spilled, file, 8 << 20)
        Path(run.path).unlink()
    file.write(bytes(-(file.tell() - start) % 2880))
    return file.tell() - start


# Planning and laying out HDUs


class _ImagePlan(NamedTuple):
    """An uncompressed image to write"""

    header: fits.Header
    """Header as it will be written"""
    shape: tuple[int, ...]
    """Shape of the data"""
    dtype: np.dtype[np.generic]
    """Dtype of the values"""
    values: NDArray[np.generic] | None
    """Values to write with the header, or None for dask data or none"""


class _CompressedPlan(NamedTuple):
    """A tile-compressed image with dask data to write"""

    template: _TableTemplate
    """Its table header and columns"""


class _SerializedPlan(NamedTuple):
    """An HDU astropy serialized, such as a table"""

    data: bytes
    """Header and data"""


class _HDUPlans(NamedTuple):
    """What writing a run of HDUs takes"""

    plans: list[_ImagePlan | _CompressedPlan | _SerializedPlan]
    """One per HDU, in order"""
    images: list[tuple[int, da.Array]]
    """Each uncompressed dask image, with the index of its plan"""
    runs: list[da.Array | None]
    """Per HDU, a dask array of the _TileRun of each block, for compressed dask images"""

    @property
    def compressing(self) -> bool:
        """Whether any HDU is a compressed dask image."""
        return any(runs is not None for runs in self.runs)


def _serialize_with_astropy(hdu: HDU, primary: bool, output_verify: str) -> bytes:
    """Serialize an HDU dafits does not write itself, such as a table, with astropy.

    An extension is written after an empty primary HDU, whose bytes are then
    dropped, so astropy gives it the header of an extension.
    """
    buffer = io.BytesIO()
    if primary:
        fits.HDUList([hdu]).writeto(buffer, output_verify=output_verify)
        return buffer.getvalue()
    lead = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU()]).writeto(lead)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(buffer, output_verify=output_verify)
    return buffer.getvalue()[len(lead.getvalue()) :]


def _check_known_shape(array: da.Array) -> da.Array:
    """Raise unless a dask array's shape is known, as writing needs."""
    if any(math.isnan(size) for size in array.shape):
        msg = "Dask arrays of unknown shape cannot be written: call compute_chunk_sizes() first"
        raise ValueError(msg)
    return array


def _compress_block_in_task(
    block: NDArray[np.generic],
    shape: tuple[int, ...],
    settings: _CompressionSettings,
    columns: tuple[_TableColumn, ...],
    spill_dir: str,
    index: int,
    block_info: Mapping[object, Mapping[str, object]] | None = None,
) -> NDArray[np.object_]:
    """Compress one block of a dask image, as a map_blocks task.

    Returns an object array holding the block's _TileRun.
    """
    if block_info is None:
        msg = "_compress_block_in_task needs the block_info map_blocks passes"
        raise ValueError(msg)
    bounds = cast("list[tuple[int, int]]", block_info[0]["array-location"])
    number = "-".join(
        str(n) for n in cast("tuple[int, ...]", block_info[0]["chunk-location"])
    )
    run = _compress_block_to_file(
        block,
        settings,
        columns,
        _find_first_row([start for start, _ in bounds], shape, settings.tile_shape),
        str(Path(spill_dir) / f"{index}-{number}.tiles"),
    )
    out = np.empty((1,) * block.ndim, dtype=object)
    out[(0,) * block.ndim] = run
    return out


def _rechunk_to_tiles(array: da.Array, settings: _CompressionSettings) -> da.Array:
    """Rechunk an array so each block is a run of whole tiles, warning if it must."""
    shape, dtype = tuple(array.shape), np.dtype(array.dtype)
    chunks = _choose_tile_chunks(array.chunks, shape, dtype, settings.tile_shape)
    if chunks == array.chunks:
        return array
    before = tuple(max(axis) for axis in array.chunks)
    after = tuple(max(axis) for axis in da.core.normalize_chunks(chunks, shape))
    msg = (
        f"Rechunking from blocks of {before} to {after} so each is a run of whole "
        f"{settings.tile_shape} tiles. Chunk the array that way to avoid it."
    )
    warnings.warn(msg, stacklevel=5)
    return da.rechunk(array, chunks)


def _plan_compressed_hdu(
    hdu: fits.CompImageHDU, spill_dir: Path, index: int
) -> tuple[_CompressedPlan, da.Array]:
    """Plan a CompImageHDU with dask data, and the tasks compressing its blocks.

    Returns the plan, and an object array of the _TileRun each block
    compresses to.
    """
    array = _check_known_shape(hdu.data)
    shape, dtype = tuple(array.shape), np.dtype(array.dtype)
    settings = _read_compression_settings(hdu, shape, tokenize(array))
    template = _build_table_template(hdu.header, shape, dtype, settings)
    array = _rechunk_to_tiles(array, settings)
    spill_dir.mkdir(exist_ok=True)
    runs = da.map_blocks(
        _compress_block_in_task,
        array,
        shape=shape,
        settings=settings,
        columns=template.columns,
        spill_dir=str(spill_dir),
        index=index,
        chunks=(1,) * array.ndim,
        dtype=object,
        meta=np.empty((0,) * array.ndim, dtype=object),
    )
    return _CompressedPlan(template), runs


def _plan_image(hdu: ImageHDUType, primary: bool) -> _ImagePlan:
    """Plan an uncompressed image, its values held back if they are dask's."""
    data = hdu.data
    if data is None:
        header = build_image_header(hdu.header, (), "uint8", primary=primary)
        return _ImagePlan(header, (), np.dtype("uint8"), None)
    shape, dtype = tuple(data.shape), np.dtype(data.dtype)
    header = build_image_header(hdu.header, shape, dtype, primary=primary)
    values = None if isinstance(data, da.Array) else np.asarray(data)
    return _ImagePlan(header, shape, dtype, values)


def _plan_hdus(
    hdus: Sequence[HDU], first_ext: int, output_verify: str, spill_dir: Path
) -> _HDUPlans:
    """Plan how to write HDUs, serializing those dafits leaves to astropy.

    The HDU written first is HDU `first_ext` of the file, the primary when 0.
    """
    planned = _HDUPlans([], [], [])
    for index, hdu in enumerate(hdus):
        primary = first_ext + index == 0
        runs = None
        plan: _ImagePlan | _CompressedPlan | _SerializedPlan
        if isinstance(hdu, fits.CompImageHDU) and isinstance(hdu.data, da.Array):
            plan, runs = _plan_compressed_hdu(hdu, spill_dir, index)
        elif isinstance(hdu, ImageHDUType) and not isinstance(
            hdu, (fits.CompImageHDU, fits.GroupsHDU)
        ):
            plan = _plan_image(hdu, primary)
            if isinstance(hdu.data, da.Array) and math.prod(
                _check_known_shape(hdu.data).shape
            ):
                planned.images.append((index, hdu.data))
        else:
            plan = _SerializedPlan(_serialize_with_astropy(hdu, primary, output_verify))
        planned.plans.append(plan)
        planned.runs.append(runs)
    return planned


def _write_bytes_at(path: Path, offset: int, data: bytes) -> int:
    """Write bytes at an offset of a file, returning the offset after them."""
    with path.open("r+b") as file:
        file.seek(offset)
        file.write(data)
    return offset + len(data)


def _write_compressed_at(
    path: Path, offset: int, template: _TableTemplate, runs: Sequence[_TileRun]
) -> int:
    """Write a compressed image at an offset of a file, returning the offset after it."""
    with path.open("r+b") as file:
        file.seek(offset)
        return offset + _write_compressed_hdu(file, template, list(runs))


def _lay_out_image(
    path: Path, offset: int, ext: int, plan: _ImagePlan
) -> tuple[DataLocation | None, int]:
    """Write an image's header and any numpy data, leaving room for dask data.

    Returns where its data go (None if it has none), and the offset after it.
    """
    nbytes = math.prod(plan.shape) * plan.dtype.itemsize if plan.shape else 0
    data_offset = _reserve_hdu(path, offset, plan.header, nbytes)
    end = data_offset + _pad_to_blocks(nbytes)
    if not nbytes:
        return None, end
    location = _make_location(path, ext, data_offset, plan.shape, plan.dtype)
    if plan.values is not None:
        write_region(location, ..., plan.values)
    return location, end


def _lay_out_hdus(
    *runs: NDArray[np.object_],
    path: Path,
    offset: int,
    first_ext: int,
    plans: Sequence[_ImagePlan | _CompressedPlan | _SerializedPlan],
) -> list[DataLocation | None]:
    """Write HDUs one after another from `offset`, leaving room for dask data.

    `runs` holds, for each compressed plan in order, the _TileRun of each of
    its blocks. The file must end at `offset`, as it did when the write was
    planned. Returns where each image's data go, None for other HDUs.
    """
    path.touch()
    if path.stat().st_size != offset:
        msg = f"{path} no longer ends at byte {offset}, where its new HDUs go"
        raise RuntimeError(msg)
    pending = iter(runs)
    locations: list[DataLocation | None] = []
    for index, plan in enumerate(plans):
        location = None
        match plan:
            case _SerializedPlan(data):
                offset = _write_bytes_at(path, offset, data)
            case _CompressedPlan(template):
                tile_runs = list(next(pending).ravel())
                offset = _write_compressed_at(path, offset, template, tile_runs)
            case _ImagePlan():
                location, offset = _lay_out_image(path, offset, first_ext + index, plan)
        locations.append(location)
    return locations


def _pick_target(locations: Sequence[DataLocation | None], index: int) -> FitsTarget:
    """The target of an image whose place was decided in the same graph."""
    location = locations[index]
    if location is None:
        msg = f"HDU {index} was given no place for its data"
        raise RuntimeError(msg)
    return FitsTarget(location)


def _gather(
    func: Callable[..., object],
    arrays: Sequence[da.Array],
    name: str | None = None,
    **kwargs: object,
) -> da.Array:
    """A 0-d object array of one task calling `func` with each array whole.

    The arrays stay in one array graph and are optimized with it. Handing
    them to a `Delayed` instead would optimize them on their own, renaming
    their tasks, so work they share with the rest would be done twice.
    """
    pairs: list[object] = []
    start = 0
    for array in arrays:
        pairs += [array, tuple(range(start, start + array.ndim))]
        start += array.ndim
    return da.blockwise(
        func,
        (),
        *pairs,
        concatenate=True,
        name=name,
        dtype=object,
        meta=np.empty((), dtype=object),
        **kwargs,
    )


def _store_block(
    block: NDArray[np.generic],
    target: object,
    block_info: Mapping[object, Mapping[str, object]] | None = None,
) -> NDArray[np.bool_]:
    """Write one block into its region of a target, as a map_blocks task."""
    if block_info is None:
        msg = "_store_block needs the block_info map_blocks passes"
        raise ValueError(msg)
    bounds = cast("list[tuple[int, int]]", block_info[0]["array-location"])
    region = tuple(slice(start, stop) for start, stop in bounds)
    # FitsTarget and zarr arrays both take numpy-style assignment
    cast("NDArray[np.generic]", target)[region] = block
    return np.ones((1,) * block.ndim, dtype=bool)


def _write_blocks(source: da.Array, target: object) -> da.Array:
    """An array whose tasks each write a block of `source` into `target`.

    `target` may be a 0-d dask array holding it, decided in the same graph.
    """
    return da.map_blocks(
        _store_block,
        source,
        target,
        chunks=(1,) * source.ndim,
        dtype=bool,
        meta=np.empty((0,) * source.ndim, dtype=bool),
    )


def _finish(*_done: object, spill_dir: str | None = None) -> None:
    """Stand for a set of writes as one task, removing any spill directory."""
    if spill_dir is not None:
        shutil.rmtree(spill_dir, ignore_errors=True)


def _store_blocks(
    sources: Sequence[da.Array], targets: Sequence[object], compute: bool
) -> Delayed | None:
    """Store dask arrays into targets in one computation, without a lock.

    Each target takes `target[region] = block` from many tasks at once, so it
    must be safe to write to in parallel. Returns None once written, or a
    single `Delayed` for the stores when `compute` is False. Unlike
    `dask.array.store`, the sources are not optimized apart from the rest.
    """
    if not sources:
        return None
    written = [
        _write_blocks(source, target)
        for source, target in zip(sources, targets, strict=True)
    ]
    done = _gather(_finish, written)
    if compute:
        compute_all(done)
        return None
    # One array, converted whole, so nothing is optimized apart
    return delayed(done)


def _write_planned_now(
    path: Path, offset: int, first_ext: int, planned: _HDUPlans
) -> None:
    """Lay out the file now, then store dask data in one computation."""
    locations = _lay_out_hdus(
        path=path, offset=offset, first_ext=first_ext, plans=planned.plans
    )
    targets = [_pick_target(locations, index) for index, _ in planned.images]
    sources = [array for _, array in planned.images]
    _store_blocks(sources, targets, compute=True)


def _write_planned_later(
    path: Path, offset: int, first_ext: int, planned: _HDUPlans, spill_dir: Path
) -> Delayed:
    """A `Delayed` that compresses, lays out the file, then stores dask data."""
    compressed = [runs for runs in planned.runs if runs is not None]
    layout = _gather(
        _lay_out_hdus,
        compressed,
        name=f"lay-out-fits-{uuid.uuid4().hex}",
        path=path,
        offset=offset,
        first_ext=first_ext,
        plans=planned.plans,
    )
    written = [
        _write_blocks(array, _gather(_pick_target, [layout], index=index))
        for index, array in planned.images
    ]
    return delayed(_gather(_finish, [layout, *written], spill_dir=str(spill_dir)))


def _write_hdus(
    path: Path,
    hdus: Sequence[HDU],
    offset: int,
    first_ext: int = 0,
    output_verify: str = "exception",
    compute: bool = True,
) -> Delayed | None:
    """Write HDUs one after another from `offset`, dask data in parallel.

    Compressed dask images are compressed block by block to spill files
    beside `path`. One task then lays out the file, which needs their sizes,
    copying their tiles into place, and uncompressed dask data are stored
    into their places. It is all one computation, so work the HDUs share is
    done once. With `compute` False, nothing is written until it runs.
    """
    spill_dir = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tiles")
    try:
        planned = _plan_hdus(hdus, first_ext, output_verify, spill_dir)
        if compute and not planned.compressing:
            _write_planned_now(path, offset, first_ext, planned)
            return None
        written = _write_planned_later(path, offset, first_ext, planned, spill_dir)
        if not compute:
            return written
        compute_all(written)
        return None
    except BaseException:
        shutil.rmtree(spill_dir, ignore_errors=True)
        raise
    finally:
        if compute:
            shutil.rmtree(spill_dir, ignore_errors=True)


def _rename_into_place(_stored: object, partial: str, final: str) -> None:
    """Move a finished file into place, after the writes it depends on."""
    Path(partial).replace(final)


def _local_path(path: str | os.PathLike[str]) -> Path:
    """A path dafits can write to, refusing URLs."""
    if _is_remote(os.fspath(path)):
        msg = f"Writing to remote files is not supported: {path}"
        raise NotImplementedError(msg)
    return Path(_strip_file_scheme(os.fspath(path)))


def _write_new_file(
    path: str | os.PathLike[str],
    hdus: Sequence[HDU],
    overwrite: bool = False,
    output_verify: str = "exception",
    compute: bool = True,
) -> Delayed | None:
    """Write HDUs to a new file, safely under dask's distributed scheduler.

    The file is written beside its final name and renamed into place once
    every block is written. Every task writes its own block where it belongs
    in the file, so uncompressed data never pass through this process.
    """
    final = _local_path(path)
    if final.exists() and not overwrite:
        msg = (
            f"File {str(final)!r} already exists. If you mean to replace it then "
            'use the argument "overwrite=True".'
        )
        raise OSError(msg)
    checked = fits.HDUList(list(hdus))
    checked.verify(option=output_verify)
    partial = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}.partial")
    try:
        stored = _write_hdus(partial, list(checked), 0, 0, output_verify, compute)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if compute:
        partial.replace(final)
        return None
    return delayed(_rename_into_place)(stored, str(partial), str(final))


def _append_to_file(
    path: str | os.PathLike[str],
    hdus: Sequence[HDU],
    output_verify: str = "exception",
    compute: bool = True,
) -> Delayed | None:
    """Append HDUs as extensions to the end of an existing FITS file, in place.

    If writing fails while `compute` is True, the file is cut back to its old
    length.
    """
    target = _local_path(path)
    end, existing = _check_appendable(target)
    try:
        return _write_hdus(target, list(hdus), end, existing, output_verify, compute)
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
        fileobj: str | os.PathLike[str] | IO[bytes],
        output_verify: str = "exception",
        overwrite: bool = False,
        checksum: bool = False,
        compute: bool = True,
    ) -> Delayed | None:
        """Write the HDUs to a file, as `astropy.io.fits.HDUList.writeto` does.

        The file is written beside its final name and renamed into place once
        every block is written. A compressed dask image is compressed block
        by block into spill files beside it, which one task then copies into
        place.

        Unlike astropy, image data are written as they are: scaled integers
        that `dafits.open` read as floats are written as floats, BITPIX -32
        or -64, not as the integers and BSCALE they were stored as.

        Args:
            fileobj (str | os.PathLike[str] | IO[bytes]): Path to write. File
                objects are written by astropy, and only if no HDU holds dask
                data.
            output_verify (str, optional): See astropy. Defaults to "exception".
            overwrite (bool, optional): Replace an existing file. Defaults to
                False.
            checksum (bool, optional): Not supported yet with a path. Defaults
                to False.
            compute (bool, optional): Write now, removing what was written
                if it fails. If False, nothing is written until the returned
                `Delayed` is computed, and if that fails, the partial file
                and spill directory beside the final name are left as they
                are. Defaults to True.

        Returns:
            Delayed | None: The delayed write when `compute` is False.

        Raises:
            TypeError: Raised for a file object when an HDU holds dask data.
            NotImplementedError: Raised for `checksum=True` with a path.
            OSError: Raised if the file exists and `overwrite` is False.
        """
        if isinstance(fileobj, (str, os.PathLike)):
            if checksum:
                msg = "checksum=True is not supported yet"
                raise NotImplementedError(msg)
            return _write_new_file(
                fileobj, list(self), overwrite, output_verify, compute
            )
        if any(isinstance(getattr(hdu, "data", None), da.Array) for hdu in self):
            msg = (
                "Dask data are written by path, so that workers can open the file; "
                f"got {type(fileobj).__name__}"
            )
            raise TypeError(msg)
        super().writeto(fileobj, output_verify, overwrite, checksum)
        return None
