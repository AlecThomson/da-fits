"""FITS binary tables as dask DataFrames, read and written a partition per task.

Each partition reads its rows by byte offset, and only the stretch of the
heap its variable-length cells point to, then has astropy decode them, so
scaled, logical, string and unsigned columns read as astropy reads them.
Columns of several values per row become Arrow fixed-size lists, and
variable-length columns Arrow lists.

Writing takes two passes over the DataFrame: one to count rows and measure
strings and variable-length cells, then one to write each partition's rows
and heap where the first pass placed them. Persist the DataFrame first if
it is costly to compute.
"""

from __future__ import annotations

import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
from astropy.io import fits
from astropy.table import Table
from dask.delayed import delayed

from dafits.chunks import read_chunk_target
from dafits.core.create import is_structural, pad_to_blocks
from dafits.core.files import (
    is_remote,
    open_file,
    read_into,
    strip_file_scheme,
    write_all,
)


class TableSource(NamedTuple):
    """Where a binary table lies in a file, and how to decode its rows"""

    path: str
    """Local path or URL"""
    offset: int
    """Byte offset of the first row"""
    header: str
    """The table's header"""
    row_bytes: int
    """NAXIS1"""
    nrows: int
    """NAXIS2"""
    heap_offset: int
    """Byte offset of the heap from the first row"""
    storage_options: tuple[tuple[str, Any], ...]
    """fsspec options for a URL"""


def read_bytes(source: TableSource, start: int, nbytes: int) -> bytes:
    """Read bytes of a table's data, counted from its first row."""
    out = bytearray(nbytes)
    if nbytes:
        with open_file(source.path, "rb", dict(source.storage_options)) as file:
            read_into(file, memoryview(out), source.offset + start)
    return bytes(out)


class Descriptor(NamedTuple):
    """A variable-length column's place in a row"""

    start: int
    """Byte offset of its descriptor in a row"""
    dtype: str
    """">i4" for P descriptors, ">i8" for Q"""
    element_bytes: int
    """Bytes of one element in the heap"""


def measure_tform(tform: str) -> int:
    """Measure the bytes a column takes in a row from its TFORM."""
    match = re.match(r"^\s*(\d*)\s*([A-Z])", tform.upper())
    if not match:
        msg = f"Cannot read TFORM {tform!r}"
        raise ValueError(msg)
    repeat = int(match.group(1) or 1)
    sizes = {"L": 1, "B": 1, "A": 1, "I": 2, "J": 4, "E": 4, "K": 8, "D": 8}
    sizes |= {"C": 8, "M": 16, "P": 8, "Q": 16}
    match match.group(2):
        case "X":
            return math.ceil(repeat / 8)
        case "P" | "Q" as code:
            return sizes[code] * min(repeat, 1)
        case code:
            return repeat * sizes[code]


def find_descriptors(header: fits.Header) -> list[Descriptor]:
    """Find where each variable-length column's descriptor lies in a row."""
    found = []
    start = 0
    for index in range(1, header["TFIELDS"] + 1):
        tform = str(header[f"TFORM{index}"])
        variable = re.match(r"^\s*\d*\s*([PQ])([A-Z])", tform.upper())
        if variable:
            code, element = variable.groups()
            kind = ">i4" if code == "P" else ">i8"
            found.append(Descriptor(start, kind, measure_tform(element)))
        start += measure_tform(tform)
    return found


def rebase_heap(rows: bytearray, header: fits.Header, nrows: int) -> tuple[int, int]:
    """Point the descriptors of some rows at a heap starting where theirs does.

    Returns:
        tuple[int, int]: The start and length of the stretch of heap the rows use.
    """
    width = header["NAXIS1"]
    views = []
    lo, hi = None, 0
    for descriptor in find_descriptors(header):
        kind = np.dtype(descriptor.dtype)
        view = np.ndarray(
            (nrows, 2),
            dtype=kind,
            buffer=rows,
            offset=descriptor.start,
            strides=(width, kind.itemsize),
        )
        used = view[:, 0] > 0
        if used.any():
            first = int(view[used, 1].min())
            lo = first if lo is None else min(lo, first)
            ends = view[used, 1] + view[used, 0] * descriptor.element_bytes
            hi = max(hi, int(ends.max()))
        views.append(view)
    if lo is None:
        return 0, 0
    for view in views:
        view[:, 1] = np.where(view[:, 0] > 0, view[:, 1] - lo, 0)
    return lo, hi - lo


def to_series(values: Any, index: pd.Index) -> pd.Series:
    """Turn a column astropy decoded into a pandas Series."""
    if values.dtype == object:
        cells = list(values)
        if cells and isinstance(cells[0], str):
            return pd.Series(cells, index=index, dtype=object)
        native = [np.asarray(cell) for cell in cells]
        native = [cell.astype(cell.dtype.newbyteorder("=")) for cell in native]
        kind = pa.from_numpy_dtype(native[0].dtype) if native else pa.float64()
        lists = pa.array(native, type=pa.list_(kind))
        return pd.Series(pd.arrays.ArrowExtensionArray(lists), index=index)
    array = np.asarray(values)
    if array.dtype.kind in {"U", "S"}:
        return pd.Series(array.astype(str).astype(object), index=index)
    array = array.astype(array.dtype.newbyteorder("="), copy=False)
    if array.ndim > 1:
        size = math.prod(array.shape[1:])
        flat = pa.array(array.reshape(len(array), size).ravel())
        lists = pa.FixedSizeListArray.from_arrays(flat, size)
        return pd.Series(pd.arrays.ArrowExtensionArray(lists), index=index)
    return pd.Series(array, index=index)


def read_partition(
    rows: tuple[int, int], source: TableSource, columns: Sequence[str] | None
) -> pd.DataFrame:
    """Read rows `rows[0]` to `rows[1]` of a table into a pandas DataFrame."""
    first, stop = rows
    nrows = stop - first
    header = fits.Header.fromstring(source.header)
    raw = bytearray(
        read_bytes(source, first * source.row_bytes, nrows * source.row_bytes)
    )
    heap_start, heap_bytes = rebase_heap(raw, header, nrows)
    heap = read_bytes(source, source.heap_offset + heap_start, heap_bytes)
    header["NAXIS2"] = nrows
    header["PCOUNT"] = heap_bytes
    header.remove("THEAP", ignore_missing=True)
    data = bytes(raw) + heap
    padded = data + bytes(pad_to_blocks(len(data)) - len(data))
    hdu = fits.BinTableHDU.fromstring(
        header.tostring().encode("ascii") + padded, uint=True
    )
    index = pd.RangeIndex(first, stop)
    names = list(columns) if columns is not None else list(hdu.columns.names)
    table = hdu.data
    return pd.DataFrame(
        {name: to_series(table[name], index) for name in names}, index=index
    )


def read_table(
    path: str | os.PathLike[str],
    ext: int | str | tuple[str, int] = 1,
    *,
    columns: Sequence[str] | None = None,
    rows_per_partition: int | None = None,
    storage_options: Mapping[str, Any] | None = None,
) -> dd.DataFrame:
    """Read a FITS binary table as a dask DataFrame, a run of rows per partition.

    The index is the row number, so the divisions are known.

    Args:
        path (str | os.PathLike[str]): File, a path or URL.
        ext (int | str | tuple[str, int], optional): HDU of the table.
            Defaults to 1.
        columns (Sequence[str] | None, optional): Columns to keep. Defaults to
            all of them.
        rows_per_partition (int | None, optional): Rows per partition.
            Defaults to as many as fill dask's `array.chunk-size`.
        storage_options (Mapping[str, Any] | None, optional): fsspec options
            for a URL. Defaults to None.

    Returns:
        dd.DataFrame: The table.

    Raises:
        TypeError: Raised if the HDU is not a binary table.
    """
    name = os.fspath(path)
    options = {} if storage_options is None else dict(storage_options)
    remote = is_remote(name)
    with fits.open(
        name if remote else strip_file_scheme(name),
        memmap=False,
        lazy_load_hdus=True,
        use_fsspec=remote or None,
        fsspec_kwargs=options if remote else None,
    ) as hdul:
        hdu = hdul[ext]
        if not isinstance(hdu, fits.BinTableHDU):
            msg = f"HDU {ext!r} is a {type(hdu).__name__}, not a binary table"
            raise TypeError(msg)
        header = hdu.header.copy()
        offset = hdul.fileinfo(hdul.index_of(ext))["datLoc"]
    row_bytes, nrows = header["NAXIS1"], header["NAXIS2"]
    source = TableSource(
        path=name,
        offset=offset,
        header=header.tostring(),
        row_bytes=row_bytes,
        nrows=nrows,
        heap_offset=int(header.get("THEAP", row_bytes * nrows)),
        storage_options=tuple(sorted(options.items())),
    )
    step = rows_per_partition or max(1, read_chunk_target() // max(1, row_bytes))
    bounds = [(start, min(start + step, nrows)) for start in range(0, nrows, step)]
    meta = read_partition((0, min(1, nrows)), source, columns).iloc[:0]
    if not bounds:
        return dd.from_pandas(meta, npartitions=1)
    divisions = [start for start, _ in bounds] + [nrows - 1]
    return dd.from_map(
        read_partition,
        bounds,
        source=source,
        columns=None if columns is None else tuple(columns),
        meta=meta,
        divisions=divisions,
        enforce_metadata=False,
    )


class ColumnLayout(NamedTuple):
    """How a DataFrame column is written as a FITS column"""

    name: str
    """TTYPE"""
    tform: str
    """TFORM"""
    stored: str
    """Big-endian numpy dtype of one stored element"""
    repeat: int
    """Elements per row, 0 for variable-length"""
    tzero: int | None
    """TZERO of an offset integer, else None"""
    kind: str
    """"value", "logical", "string", "list" or "varlist\""""


class PartitionStats(NamedTuple):
    """What the first pass learns of a partition"""

    nrows: int
    """Rows"""
    widths: dict[str, int]
    """Longest string, in bytes, of each string column"""
    counts: dict[str, int]
    """Elements in all cells of each variable-length column"""
    longest: dict[str, int]
    """Elements in the longest cell of each variable-length column"""


def choose_element_format(dtype: np.dtype[Any]) -> tuple[str, int | None, str]:
    """Choose the TFORM code, TZERO and stored dtype for values of a dtype."""
    if dtype == np.int8:
        return "B", -128, "u1"
    if dtype == np.bool_:
        return "L", None, "u1"
    hdu = fits.table_to_hdu(Table({"a": np.zeros(0, dtype)}))
    code = str(hdu.header["TFORM1"])
    tzero = hdu.header.get("TZERO1")
    stored = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4"}
    stored |= {"D": ">f8", "C": ">c8", "M": ">c16"}
    return code, None if tzero is None else int(tzero), stored[code]


def arrow_type_of(series_dtype: Any) -> pa.DataType | None:
    """Get the Arrow type behind a pandas dtype, if it has one."""
    return getattr(series_dtype, "pyarrow_dtype", None)


def plan_column(name: str, dtype: Any, stats: Sequence[PartitionStats]) -> ColumnLayout:
    """Plan how a column is written, from its dtype and the first pass."""
    arrow = arrow_type_of(dtype)
    if arrow is not None and pa.types.is_fixed_size_list(arrow):
        element = np.dtype(arrow.value_type.to_pandas_dtype())
        code, tzero, stored = choose_element_format(element)
        size = arrow.list_size
        return ColumnLayout(name, f"{size}{code}", stored, size, tzero, "list")
    if arrow is not None and (pa.types.is_list(arrow) or pa.types.is_large_list(arrow)):
        element = np.dtype(arrow.value_type.to_pandas_dtype())
        code, tzero, stored = choose_element_format(element)
        longest = max((part.longest[name] for part in stats), default=0)
        return ColumnLayout(name, f"1Q{code}({longest})", stored, 0, tzero, "varlist")
    if is_string_dtype(dtype):
        width = max(1, max((part.widths[name] for part in stats), default=1))
        return ColumnLayout(name, f"{width}A", f"S{width}", width, None, "string")
    numpy_dtype = np.dtype(getattr(dtype, "numpy_dtype", dtype))
    code, tzero, stored = choose_element_format(numpy_dtype)
    kind = "logical" if code == "L" else "value"
    return ColumnLayout(name, code, stored, 1, tzero, kind)


def is_string_dtype(dtype: Any) -> bool:
    """Check whether a pandas dtype holds strings."""
    return bool(pd.api.types.is_string_dtype(dtype))


def measure_partition(frame: pd.DataFrame) -> PartitionStats:
    """Measure what laying out a partition needs: rows, string widths, cell sizes."""
    widths, counts, longest = {}, {}, {}
    for name in frame.columns:
        series = frame[name]
        arrow = arrow_type_of(series.dtype)
        if arrow is not None and (
            pa.types.is_list(arrow) or pa.types.is_large_list(arrow)
        ):
            lengths = measure_cells(series)
            counts[name] = int(lengths.sum())
            longest[name] = int(lengths.max(initial=0))
        elif is_string_dtype(series.dtype):
            encoded = encode_strings(series)
            widths[name] = max((len(value) for value in encoded), default=0)
    return PartitionStats(len(frame), widths, counts, longest)


def read_arrow(series: pd.Series) -> Any:
    """Get the Arrow array behind an Arrow-backed Series, in one chunk."""
    array = pa.array(series.array)
    return array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array


def measure_cells(series: pd.Series) -> np.ndarray[Any, Any]:
    """Count the elements in each cell of a list column, 0 for a missing one."""
    lengths = read_arrow(series).value_lengths().fill_null(0)
    return np.asarray(lengths.to_numpy(zero_copy_only=False), dtype=np.int64)


def encode_strings(series: pd.Series) -> list[bytes]:
    """Encode a string column as ASCII, a missing value as empty."""
    return [str(value).encode("ascii") for value in series.fillna("").tolist()]


def encode_values(
    values: np.ndarray[Any, Any], layout: ColumnLayout
) -> np.ndarray[Any, Any]:
    """Encode values to how FITS stores them: offset, big-endian."""
    if layout.kind == "logical":
        return np.where(values.astype(bool), ord("T"), ord("F")).astype("u1")
    if layout.tzero is not None:
        if values.dtype == np.int8:
            return (values.view("u1") ^ 0x80).astype("u1")
        bits = 8 * values.dtype.itemsize
        signed = np.dtype(f"i{values.dtype.itemsize}")
        return (
            (values ^ values.dtype.type(1 << (bits - 1)))
            .view(signed)
            .astype(layout.stored)
        )
    return values.astype(layout.stored)


def encode_partition(
    frame: pd.DataFrame, layouts: Sequence[ColumnLayout], heap_start: int
) -> tuple[bytes, bytes]:
    """Encode a partition's rows and heap as FITS stores them.

    Returns:
        tuple[bytes, bytes]: The rows, and the heap they point into, which
        starts `heap_start` bytes into the table's heap.
    """
    row_dtype: list[tuple[Any, ...]] = []
    for layout in layouts:
        if layout.kind == "varlist":
            row_dtype.append((layout.name, ">i8", (2,)))
        elif layout.kind == "list":
            row_dtype.append((layout.name, layout.stored, (layout.repeat,)))
        else:
            row_dtype.append((layout.name, layout.stored))
    rows = np.zeros(len(frame), dtype=np.dtype(row_dtype))
    heap = bytearray()
    for layout in layouts:
        series = frame[layout.name]
        if layout.kind == "string":
            rows[layout.name] = np.array(encode_strings(series), dtype=layout.stored)
        elif layout.kind == "list":
            values = read_arrow(series).flatten().to_numpy(zero_copy_only=False)
            rows[layout.name] = encode_values(values, layout).reshape(len(frame), -1)
        elif layout.kind == "varlist":
            lengths = measure_cells(series)
            values = read_arrow(series).flatten().to_numpy(zero_copy_only=False)
            size = np.dtype(layout.stored).itemsize
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            rows[layout.name][:, 0] = lengths
            rows[layout.name][:, 1] = heap_start + len(heap) + starts * size
            heap += encode_values(values, layout).tobytes()
        else:
            if series.dtype.kind not in "fc" and series.isna().any():
                msg = f"Column {layout.name!r} has missing values, which FITS integers cannot hold"
                raise ValueError(msg)
            rows[layout.name] = encode_values(series.to_numpy(), layout)
    return rows.tobytes(), bytes(heap)


def build_table_header(
    layouts: Sequence[ColumnLayout],
    nrows: int,
    heap_bytes: int,
    header: fits.Header | None,
) -> fits.Header:
    """Build a binary table header, keeping any non-structural cards of `header`."""
    width = sum(
        16 if layout.kind == "varlist" else measure_tform(layout.tform)
        for layout in layouts
    )
    built = fits.Header()
    built["XTENSION"] = ("BINTABLE", "binary table extension")
    built["BITPIX"] = 8
    built["NAXIS"] = 2
    built["NAXIS1"] = width
    built["NAXIS2"] = nrows
    built["PCOUNT"] = heap_bytes
    built["GCOUNT"] = 1
    built["TFIELDS"] = len(layouts)
    for index, layout in enumerate(layouts, start=1):
        built[f"TTYPE{index}"] = layout.name
        built[f"TFORM{index}"] = layout.tform
        if layout.tzero is not None:
            built[f"TZERO{index}"] = layout.tzero
    column_card = re.compile(r"^T(TYPE|FORM|ZERO|SCAL|DIM|NULL|DISP|UNIT)\d+$")
    for card in (header or fits.Header()).cards:
        if is_structural(card.keyword) or column_card.match(card.keyword):
            continue
        if card.keyword in {"TFIELDS", "THEAP", "XTENSION"}:
            continue
        built.append(card)
    return built


def write_partition(
    frame: pd.DataFrame,
    path: str,
    layouts: Sequence[ColumnLayout],
    rows_offset: int,
    heap_offset: int,
    heap_start: int,
) -> None:
    """Write a partition's rows and heap at their places in the file."""
    rows, heap = encode_partition(frame, layouts, heap_start)
    with open_file(path, "r+b", None) as file:
        write_all(file, memoryview(rows), rows_offset)
        if heap:
            write_all(file, memoryview(heap), heap_offset + heap_start)


class TablePlan(NamedTuple):
    """Where each partition of a table goes in the file"""

    path: str
    """File being written"""
    layouts: tuple[ColumnLayout, ...]
    """How each column is written"""
    rows_offsets: tuple[int, ...]
    """Byte offset of each partition's first row"""
    heap_offset: int
    """Byte offset of the heap"""
    heap_starts: tuple[int, ...]
    """Where each partition's cells start in the heap"""


def measure_partition_row(
    frame: pd.DataFrame, partition_info: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Measure a partition as a one-row frame, numbered as the partition.

    Columns are "rows", and "width", "count" and "longest" followed by a
    column name, so the measurements stay numbers dask can concatenate.
    """
    stats = measure_partition(frame)
    row: dict[str, int] = {"rows": stats.nrows}
    row |= {f"width {name}": value for name, value in stats.widths.items()}
    row |= {f"count {name}": value for name, value in stats.counts.items()}
    row |= {f"longest {name}": value for name, value in stats.longest.items()}
    number = 0 if partition_info is None else int(partition_info["number"])
    return pd.DataFrame({key: [value] for key, value in row.items()}, index=[number])


def read_partition_rows(measured: pd.DataFrame) -> list[PartitionStats]:
    """Turn the rows of `measure_partition_row` back into PartitionStats."""
    stats = []
    for _, row in measured.iterrows():
        found: dict[str, dict[str, int]] = {"width": {}, "count": {}, "longest": {}}
        for key, value in row.items():
            kind, _, name = str(key).partition(" ")
            if kind in found:
                found[kind][name] = int(value)
        stats.append(
            PartitionStats(
                int(row["rows"]), found["width"], found["count"], found["longest"]
            )
        )
    return stats


def write_numbered_partition(
    frame: pd.DataFrame,
    plan: TablePlan,
    partition_info: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Write a partition where the plan puts it, as a map_partitions task."""
    if partition_info is None:
        msg = "write_numbered_partition needs the partition_info map_partitions passes"
        raise ValueError(msg)
    number = int(partition_info["number"])
    write_partition(
        frame,
        plan.path,
        plan.layouts,
        plan.rows_offsets[number],
        plan.heap_offset,
        plan.heap_starts[number],
    )
    return pd.DataFrame({"rows": [len(frame)]}, index=[number])


def write_table(
    frame: dd.DataFrame,
    path: str | os.PathLike[str],
    *,
    header: fits.Header | None = None,
    overwrite: bool = False,
    append: bool = False,
) -> None:
    """Write a dask DataFrame as a FITS binary table, a partition per task.

    The index is not written. Strings must be ASCII. Integer columns may not
    hold missing values.

    Args:
        frame (dd.DataFrame): Table to write.
        path (str | os.PathLike[str]): File to write. Must be visible to every
            worker at the same path.
        header (fits.Header | None, optional): Cards to keep in the table's
            header, such as EXTNAME. Defaults to None.
        overwrite (bool, optional): Replace an existing file. Defaults to False.
        append (bool, optional): Append the table to an existing file.
            Defaults to False.

    Raises:
        OSError: Raised if the file exists and neither `overwrite` nor
            `append` is set.
    """
    final = Path(strip_file_scheme(os.fspath(path)))
    if is_remote(os.fspath(path)):
        msg = f"Writing to remote files is not supported: {path}"
        raise NotImplementedError(msg)
    if final.exists() and not (overwrite or append):
        msg = (
            f"File {str(final)!r} already exists. If you mean to replace it then "
            'use the argument "overwrite=True".'
        )
        raise OSError(msg)
    empty = pd.DataFrame(
        {name: pd.Series(dtype=dtype) for name, dtype in frame.dtypes.items()}
    )
    meta = measure_partition_row(empty).iloc[:0]
    measured = frame.map_partitions(
        measure_partition_row, meta=meta, clear_divisions=True, enforce_metadata=False
    )
    stats = read_partition_rows(measured.compute().sort_index())
    layouts = [
        plan_column(str(name), dtype, stats) for name, dtype in frame.dtypes.items()
    ]
    nrows = sum(part.nrows for part in stats)
    heap_starts, heap_bytes = [], 0
    for part in stats:
        heap_starts.append(heap_bytes)
        heap_bytes += sum(
            part.counts[layout.name] * np.dtype(layout.stored).itemsize
            for layout in layouts
            if layout.kind == "varlist"
        )
    table_header = build_table_header(layouts, nrows, heap_bytes, header)
    if append and final.exists():
        target, start = final, final.stat().st_size
    else:
        target = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}.partial")
        target.write_bytes(fits.PrimaryHDU().header.tostring().encode("ascii"))
        start = 2880
    header_bytes = table_header.tostring().encode("ascii")
    data_offset = start + len(header_bytes)
    width = table_header["NAXIS1"]
    total = width * nrows + heap_bytes
    try:
        with target.open("r+b") as file:
            file.seek(start)
            file.write(header_bytes)
            file.truncate(data_offset + total + (-total % 2880))
        row_starts = np.cumsum([0] + [part.nrows for part in stats])
        plan = TablePlan(
            path=str(target),
            layouts=tuple(layouts),
            rows_offsets=tuple(
                data_offset + int(start) * width for start in row_starts[:-1]
            ),
            heap_offset=data_offset + width * nrows,
            heap_starts=tuple(heap_starts),
        )
        # One shared key for the plan: as a keyword it would be copied into
        # every task, each carrying the offsets of every partition
        written = frame.map_partitions(
            write_numbered_partition,
            delayed(plan, pure=True),
            meta=pd.DataFrame({"rows": pd.Series(dtype="int64")}),
            clear_divisions=True,
            enforce_metadata=False,
        )
        written.compute()
    except BaseException:
        if target == final:
            with final.open("r+b") as file:
                file.truncate(start)
        else:
            target.unlink(missing_ok=True)
        raise
    if target != final:
        target.replace(final)
