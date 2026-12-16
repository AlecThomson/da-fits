"""Tile-compressing dask images in parallel, as astropy's CompImageHDU does.

Each dask block holds a run of whole tiles, consecutive in the order FITS
stores them. A task compresses its block with astropy and spills the
compressed bytes to a file of its own, returning only their lengths. Once
every block is done, the table is assembled and the spilled bytes are
copied into its heap in tile order, so the output does not depend on which
task finished first.
"""

from __future__ import annotations

import io
import math
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

import numpy as np
from astropy.io import fits

from dafits.chunks import choose_chunks
from dafits.core.codecs import lock_codec


class CompressionSettings(NamedTuple):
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


class TableColumn(NamedTuple):
    """A column of a compressed image's table"""

    name: str
    """TTYPE"""
    heap: bool
    """Whether cells live in the heap, behind a descriptor"""
    code: str
    """Element code of a heap column (such as "B"), or numpy dtype of a fixed one"""


class TableTemplate(NamedTuple):
    """The table header and columns of a compressed image, before its tiles are known"""

    header: fits.Header
    """Header from compressing one tile with the image's header and settings"""
    columns: tuple[TableColumn, ...]
    """Columns in TTYPE order"""


class CompressedTiles(NamedTuple):
    """The cells of a compressed table, one per tile"""

    heap: dict[str, list[bytes]]
    """Bytes of each heap column's cell for each tile"""
    fixed: dict[str, list[Any]]
    """Value of each fixed column for each tile, such as ZSCALE"""


class TileRun(NamedTuple):
    """A block's compressed tiles, spilled to a file"""

    path: str
    """File holding the heap bytes, tile after tile, columns in TTYPE order"""
    first_row: int
    """Table row of the block's first tile"""
    lengths: dict[str, list[int]]
    """Bytes of each heap column's cell for each tile"""
    fixed: dict[str, list[Any]]
    """Value of each fixed column for each tile"""


def element_bytes(code: str) -> int:
    """Look up the bytes per element of a FITS binary table type code."""
    match code:
        case "B" | "L" | "A" | "X":
            return 1
        case "I":
            return 2
        case "J" | "E":
            return 4
        case "K" | "D" | "C":
            return 8
        case "M":
            return 16
    msg = f"Unknown FITS column type {code!r}"
    raise ValueError(msg)


def lookup_fixed_dtype(code: str) -> str:
    """Look up the big-endian numpy dtype of a fixed-width column type."""
    match code:
        case "B":
            return "u1"
        case "I":
            return ">i2"
        case "J":
            return ">i4"
        case "K":
            return ">i8"
        case "E":
            return ">f4"
        case "D":
            return ">f8"
    msg = f"Unexpected column type {code!r} in a compressed image table"
    raise ValueError(msg)


def read_table_columns(header: fits.Header) -> tuple[TableColumn, ...]:
    """Read the columns of a compressed image's table from its header."""
    columns = []
    for index in range(1, header["TFIELDS"] + 1):
        name = header[f"TTYPE{index}"]
        form = str(header[f"TFORM{index}"]).strip()
        heap = re.match(r"^1?([PQ])([A-Z])", form)
        if heap:
            columns.append(TableColumn(name, heap=True, code=heap.group(2)))
            continue
        fixed = re.match(r"^1?([A-Z])$", form)
        if not fixed:
            msg = f"Unexpected TFORM{index} {form!r} in a compressed image table"
            raise ValueError(msg)
        columns.append(
            TableColumn(name, heap=False, code=lookup_fixed_dtype(fixed.group(1)))
        )
    return tuple(columns)


def read_compression_settings(
    hdu: Any, shape: tuple[int, ...], token: str
) -> CompressionSettings:
    """Read a CompImageHDU's compression settings, with a fixed dither seed.

    A dither seed below 1 asks astropy to pick one from the clock or the
    data. Here it is taken from `token`, the dask array's token, so the
    same array always compresses to the same bytes.
    """
    tile = tuple(hdu.tile_shape) or (1,) * (len(shape) - 1) + shape[-1:]
    seed = int(hdu.dither_seed)
    if seed < 1:
        seed = int(token, 16) % 10000 + 1
    return CompressionSettings(
        compression_type=str(hdu.compression_type),
        tile_shape=tuple(min(t, s) for t, s in zip(tile, shape, strict=True)),
        quantize_level=float(hdu.quantize_level),
        quantize_method=int(hdu.quantize_method),
        dither_seed=seed,
        hcomp_scale=float(hdu.hcomp_scale),
        hcomp_smooth=int(hdu.hcomp_smooth),
    )


def choose_seed_for_row(dither_seed: int, row: int) -> int:
    """Choose the seed that dithers a block's first tile as table row `row` would be.

    Astropy dithers row `row` with the random sequence of `row + ZDITHER0`.
    """
    return (dither_seed - 1 + row) % 10000 + 1


def strip_gzip_mtime(data: bytes) -> bytes:
    """Zero the timestamp in a gzip stream, so the same tile gives the same bytes."""
    if data[:2] == b"\x1f\x8b":
        return data[:4] + bytes(4) + data[8:]
    return data


def is_gzip_cell(name: str, compression_type: str) -> bool:
    """Check whether a heap column holds gzip streams."""
    return name == "GZIP_COMPRESSED_DATA" or compression_type.startswith("GZIP")


def split_compressed_table(
    header: fits.Header, data: bytes, columns: Sequence[TableColumn]
) -> CompressedTiles:
    """Split the raw bytes of a compressed table into the cells of each tile."""
    nrows, width = header["NAXIS2"], header["NAXIS1"]
    row_dtype: list[tuple[Any, ...]] = []
    for column in columns:
        if column.heap:
            form = str(header[f"TFORM{columns.index(column) + 1}"]).lstrip("1")
            descriptor = ">i4" if form.startswith("P") else ">i8"
            row_dtype.append((column.name, descriptor, (2,)))
        else:
            row_dtype.append((column.name, column.code))
    rows = np.frombuffer(data, dtype=np.dtype(row_dtype), count=nrows)
    heap_start = int(header.get("THEAP", nrows * width))
    compression_type = str(header["ZCMPTYPE"])
    tiles = CompressedTiles(heap={}, fixed={})
    for column in columns:
        if not column.heap:
            tiles.fixed[column.name] = rows[column.name].tolist()
            continue
        size = element_bytes(column.code)
        cells = []
        for count, offset in rows[column.name].tolist():
            start = heap_start + offset
            cell = data[start : start + count * size]
            if is_gzip_cell(column.name, compression_type):
                cell = strip_gzip_mtime(cell)
            cells.append(cell)
        tiles.heap[column.name] = cells
    return tiles


def compress_with_astropy(
    values: np.ndarray[Any, Any], header: fits.Header, settings: CompressionSettings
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


def prepare_image_header(header: fits.Header) -> fits.Header:
    """Copy an image header without the cards astropy sets from the data."""
    prepared = header.copy()
    for keyword in ("BSCALE", "BZERO", "CHECKSUM", "DATASUM"):
        prepared.remove(keyword, ignore_missing=True, remove_all=True)
    return prepared


def build_table_template(
    header: fits.Header,
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
    settings: CompressionSettings,
) -> TableTemplate:
    """Build a compressed image's table header by compressing one tile of zeros."""
    tile = np.zeros(settings.tile_shape, dtype=dtype)
    table_header, _ = compress_with_astropy(
        tile, prepare_image_header(header), settings
    )
    for axis, size in enumerate(reversed(shape), start=1):
        table_header[f"ZNAXIS{axis}"] = size
    return TableTemplate(table_header, read_table_columns(table_header))


def is_tile_ordered(
    chunks: tuple[tuple[int, ...], ...], tile_shape: tuple[int, ...]
) -> bool:
    """Check whether every block is a run of whole tiles, consecutive in FITS order.

    That holds when the axes after some axis are whole, that axis is split
    on tile boundaries, and the axes before it are one tile thick.
    """
    split = max((a for a, c in enumerate(chunks) if len(c) > 1), default=-1)
    for axis in range(split + 1):
        sizes = chunks[axis][:-1]
        if any(size % tile_shape[axis] for size in sizes):
            return False
        if axis < split and any(size != tile_shape[axis] for size in sizes):
            return False
        if axis < split and chunks[axis][-1] > tile_shape[axis]:
            return False
    return True


def choose_tile_chunks(
    chunks: tuple[tuple[int, ...], ...],
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
    tile_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], ...] | tuple[int, ...]:
    """Keep chunks that are runs of whole tiles, or choose ones close to them.

    The leading axes are cut to one tile and the last split axis rounded to
    whole tiles. If that would shrink blocks to less than half their size, as
    for chunks holding whole spectra, chunks are chosen afresh instead, so a
    cube is never cut into far more blocks than it came in.
    """
    if is_tile_ordered(chunks, tile_shape):
        return chunks
    blocks = [max(axis) for axis in chunks]
    split = max((a for a, size in enumerate(blocks) if size < shape[a]), default=-1)
    sizes = list(shape)
    for axis in range(split):
        sizes[axis] = tile_shape[axis]
    if split >= 0:
        tile = tile_shape[split]
        sizes[split] = min(shape[split], max(1, round(blocks[split] / tile)) * tile)
    if 2 * math.prod(sizes) < math.prod(blocks):
        return choose_chunks(shape, dtype, tile_shape=tile_shape)
    return tuple(sizes)


def find_first_row(
    starts: Sequence[int], shape: tuple[int, ...], tile_shape: tuple[int, ...]
) -> int:
    """Find the table row of the tile at the start of a block."""
    grid = tuple(math.ceil(s / t) for s, t in zip(shape, tile_shape, strict=True))
    tile = tuple(start // t for start, t in zip(starts, tile_shape, strict=True))
    return int(np.ravel_multi_index(tile, grid)) if grid else 0


def compress_block_to_file(
    block: np.ndarray[Any, Any],
    settings: CompressionSettings,
    columns: tuple[TableColumn, ...],
    first_row: int,
    path: str,
) -> TileRun:
    """Compress a block of whole tiles, writing its heap bytes to `path`.

    Args:
        block (np.ndarray[Any, Any]): Values of a run of whole tiles.
        settings (CompressionSettings): Settings of the whole image.
        columns (tuple[TableColumn, ...]): Columns of the whole image's table.
        first_row (int): Table row of the block's first tile.
        path (str): File to write the heap bytes to.

    Returns:
        TileRun: Where the bytes are, and the length and fixed values of each tile.
    """
    seeded = settings._replace(
        dither_seed=choose_seed_for_row(settings.dither_seed, first_row)
    )
    header, data = compress_with_astropy(np.asarray(block), fits.Header(), seeded)
    found = read_table_columns(header)
    if [c.name for c in found] != [c.name for c in columns]:
        msg = f"A block compressed to columns {found}, not {columns}"
        raise RuntimeError(msg)
    tiles = split_compressed_table(header, data, found)
    heap_names = [c.name for c in columns if c.heap]
    with Path(path).open("wb") as file:
        for row in range(header["NAXIS2"]):
            file.writelines(tiles.heap[name][row] for name in heap_names)
    lengths = {name: [len(cell) for cell in tiles.heap[name]] for name in heap_names}
    return TileRun(path, first_row, lengths, tiles.fixed)


def build_table_header(
    template: TableTemplate,
    nrows: int,
    max_counts: dict[str, int],
    heap_size: int,
) -> fits.Header:
    """Build the whole image's table header once its tiles are known.

    Heap columns take 64-bit descriptors, so the heap may pass 2 GiB.
    """
    header = template.header.copy()
    header["NAXIS2"] = nrows
    header["PCOUNT"] = heap_size
    header.remove("THEAP", ignore_missing=True)
    width = 0
    for index, column in enumerate(template.columns, start=1):
        if column.heap:
            header[f"TFORM{index}"] = f"1Q{column.code}({max_counts[column.name]})"
            width += 16
        else:
            width += np.dtype(column.code).itemsize
    header["NAXIS1"] = width
    quantized = any(column.name == "ZSCALE" for column in template.columns)
    if quantized and "ZBLANK" not in header:
        # Astropy marks NaNs in quantized tiles with this value, and only says
        # so in the header of a table that holds some. Any block might.
        header["ZBLANK"] = np.iinfo(np.int32).min
    return header


def write_compressed_hdu(
    file: BinaryIO, template: TableTemplate, runs: Sequence[TileRun]
) -> int:
    """Write a compressed image HDU at the file's position, from its spilled tiles.

    Each run's spill file is deleted once copied.

    Returns:
        int: Bytes written, a whole number of FITS blocks.
    """
    if not template.columns or not any(c.heap for c in template.columns):
        msg = "A compressed image table has no heap column"
        raise ValueError(msg)
    first_heap = next(c.name for c in template.columns if c.heap)
    nrows = sum(len(run.lengths[first_heap]) for run in runs)
    row_dtype = np.dtype(
        [
            (c.name, ">i8", (2,)) if c.heap else (c.name, c.code)
            for c in template.columns
        ]
    )
    rows = np.zeros(nrows, dtype=row_dtype)
    max_counts = {c.name: 0 for c in template.columns if c.heap}
    heap_size = 0
    row = 0
    for run in sorted(runs, key=lambda run: run.first_row):
        if run.first_row != row:
            msg = f"Tiles from row {run.first_row} follow row {row - 1}"
            raise RuntimeError(msg)
        for tile in range(len(run.lengths[first_heap])):
            for column in template.columns:
                if not column.heap:
                    rows[column.name][row] = run.fixed[column.name][tile]
                    continue
                nbytes = run.lengths[column.name][tile]
                count = nbytes // element_bytes(column.code)
                rows[column.name][row] = (count, heap_size)
                max_counts[column.name] = max(max_counts[column.name], count)
                heap_size += nbytes
            row += 1
    header = build_table_header(template, nrows, max_counts, heap_size)
    start = file.tell()
    file.write(header.tostring().encode("ascii"))
    file.write(rows.tobytes())
    for run in sorted(runs, key=lambda run: run.first_row):
        with Path(run.path).open("rb") as spilled:
            shutil.copyfileobj(spilled, file, 8 << 20)
        Path(run.path).unlink()
    file.write(bytes(-(file.tell() - start) % 2880))
    return file.tell() - start
