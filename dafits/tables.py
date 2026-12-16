"""FITS binary tables as dask DataFrames, read and written a partition per task.

Each partition reads its rows by byte offset, and only the stretch of the
heap its variable-length cells point to, then has astropy decode them, so
scaled, logical, string and unsigned columns read as astropy reads them.
dask says which columns a computation uses, and only those are kept in memory.
Columns of several values per row become Arrow fixed-size lists, and
variable-length columns Arrow lists.

Writing takes two passes over the DataFrame: one to count rows and measure
strings and variable-length cells, then one to write each partition's rows
and heap where the first pass placed them. Both passes must see the same
partitions, so persist a DataFrame that would come out differently a second
time (random values, `sample`, a source still being written), or one that is
costly to compute. A partition that has changed raises rather than writes.
"""

from __future__ import annotations

import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
from astropy.io import fits
from astropy.table import Table
from dask.delayed import delayed
from numpy.typing import NDArray

from dafits.chunks import _read_chunk_target
from dafits.core import (
    Ext,
    FrozenOptions,
    _check_appendable,
    _is_remote,
    _is_structural,
    _open_file,
    _pad_to_blocks,
    _read_into,
    _strip_file_scheme,
    _write_all,
)


class _TableSource(NamedTuple):
    """Where a binary table lies in a file, and how to decode its rows"""

    path: str
    """Local path or URL"""
    offset: int
    """Byte offset of the first row"""
    header: str
    """The table's header"""
    names: tuple[str, ...]
    """Names of its columns"""
    row_bytes: int
    """NAXIS1"""
    nrows: int
    """NAXIS2"""
    heap_offset: int
    """Byte offset of the heap from the first row"""
    storage_options: FrozenOptions
    """fsspec options for a URL"""


class _Descriptor(NamedTuple):
    """A variable-length column's place in a row"""

    start: int
    """Byte offset of its descriptor in a row"""
    dtype: str
    """">i4" for P descriptors, ">i8" for Q"""
    element_bytes: int
    """Bytes of one element in the heap"""


def _read_bytes(source: _TableSource, start: int, nbytes: int) -> bytes:
    """Read bytes of a table's data, counted from its first row."""
    out = bytearray(nbytes)
    if nbytes:
        with _open_file(source.path, "rb", dict(source.storage_options)) as file:
            _read_into(file, memoryview(out), source.offset + start)
    return bytes(out)


def _measure_tform(tform: str) -> int:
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


def _find_descriptors(header: fits.Header) -> list[_Descriptor]:
    """Find where each variable-length column's descriptor lies in a row."""
    found = []
    start = 0
    for index in range(1, header["TFIELDS"] + 1):
        tform = str(header[f"TFORM{index}"])
        variable = re.match(r"^\s*\d*\s*([PQ])([A-Z])", tform.upper())
        if variable:
            code, element = variable.groups()
            kind = ">i4" if code == "P" else ">i8"
            found.append(_Descriptor(start, kind, _measure_tform(element)))
        start += _measure_tform(tform)
    return found


def _view_descriptors(
    rows: bytearray, descriptor: _Descriptor, row_bytes: int, nrows: int
) -> NDArray[np.signedinteger]:
    """A writable (nrows, 2) view of one column's (count, offset) descriptors."""
    kind = np.dtype(descriptor.dtype)
    return np.ndarray(
        (nrows, 2),
        dtype=kind,
        buffer=rows,
        offset=descriptor.start,
        strides=(row_bytes, kind.itemsize),
    )


def _rebase_heap(rows: bytearray, header: fits.Header, nrows: int) -> tuple[int, int]:
    """Point the descriptors of some rows at a heap starting where theirs does.

    Returns:
        tuple[int, int]: The start and length of the stretch of heap the rows use.
    """
    descriptors = _find_descriptors(header)
    views = [
        _view_descriptors(rows, descriptor, header["NAXIS1"], nrows)
        for descriptor in descriptors
    ]
    used = [view[view[:, 0] > 0].astype(np.int64) for view in views]
    none = np.zeros(0, np.int64)
    starts = np.concatenate([cells[:, 1] for cells in used] + [none])
    ends = np.concatenate(
        [
            cells[:, 1] + cells[:, 0] * descriptor.element_bytes
            for cells, descriptor in zip(used, descriptors, strict=True)
        ]
        + [none]
    )
    if not starts.size:
        return 0, 0
    low, high = int(starts.min()), int(ends.max())
    for view in views:
        view[:, 1] = np.where(view[:, 0] > 0, view[:, 1] - low, 0)
    return low, high - low


def _to_list_series(cells: Sequence[object], index: pd.Index) -> pd.Series:
    """Turn the cells of a variable-length column into an Arrow list Series."""
    native = [np.asarray(cell) for cell in cells]
    native = [cell.astype(cell.dtype.newbyteorder("=")) for cell in native]
    kind = pa.from_numpy_dtype(native[0].dtype) if native else pa.float64()
    lists = pa.array(native, type=pa.list_(kind))
    return pd.Series(pd.arrays.ArrowExtensionArray(lists), index=index)


def _to_string_series(values: NDArray[np.bytes_], index: pd.Index) -> pd.Series:
    """Turn the bytes of a string column into an Arrow string Series.

    Straight to Arrow, as making a Python string of each value takes longer than
    everything else a read does.
    """
    strings = pa.array(np.char.rstrip(values)).cast(pa.string())
    return pd.Series(pd.array(strings, dtype=pd.StringDtype("pyarrow")), index=index)


def _to_series(values: NDArray[np.generic], index: pd.Index) -> pd.Series:
    """Turn a column astropy decoded into a pandas Series."""
    if values.dtype == object:
        return _to_list_series(list(values), index)
    array = np.asarray(values)
    array = array.astype(array.dtype.newbyteorder("="), copy=False)
    if array.ndim == 1:
        return pd.Series(array, index=index)
    size = math.prod(array.shape[1:])
    flat = pa.array(array.reshape(len(array), size).ravel())
    lists = pa.FixedSizeListArray.from_arrays(flat, size)
    return pd.Series(pd.arrays.ArrowExtensionArray(lists), index=index)


def _select_columns(
    header: fits.Header, names: Sequence[str], columns: Sequence[str]
) -> tuple[fits.Header, NDArray[np.bool_]]:
    """Cut a table's header down to some columns, in the order the file has them.

    Returns:
        tuple[fits.Header, NDArray[np.bool_]]: The header, and whether each byte
        of a row belongs to those columns.
    """
    widths = [
        _measure_tform(str(header[f"TFORM{index}"]))
        for index in range(1, header["TFIELDS"] + 1)
    ]
    # FITS column names are case-insensitive
    wanted = {name.lower() for name in columns}
    chosen = [
        index for index, name in enumerate(names, start=1) if name.lower() in wanted
    ]
    selected = fits.Header()
    for card in header.cards:
        numbered = re.fullmatch(r"(T[A-Z]+)(\d+)", card.keyword)
        if not numbered:
            selected.append(card)
        elif int(numbered[2]) in chosen:
            position = chosen.index(int(numbered[2])) + 1
            selected.append((f"{numbered[1]}{position}", card.value))
    keep = np.repeat(np.isin(np.arange(1, len(widths) + 1), chosen), widths)
    selected["TFIELDS"] = len(chosen)
    selected["NAXIS1"] = int(keep.sum())
    return selected, keep


def _read_rows(
    source: _TableSource,
    first: int,
    nrows: int,
    keep: NDArray[np.bool_],
    max_read: int = 8 * 1024**2,
) -> bytearray:
    """Read the kept bytes of some rows, holding at most `max_read` bytes of the rest."""
    row_kept = int(keep.sum())
    kept = bytearray(nrows * row_kept)
    out = np.frombuffer(kept, np.uint8).reshape(nrows, row_kept)
    step = max(1, max_read // source.row_bytes)
    buffer = np.empty((min(step, nrows), source.row_bytes), np.uint8)
    with _open_file(source.path, "rb", dict(source.storage_options)) as file:
        for start in range(0, nrows, step):
            rows = buffer[: min(step, nrows - start)]
            offset = source.offset + (first + start) * source.row_bytes
            _read_into(file, memoryview(rows).cast("B"), offset)
            out[start : start + len(rows)] = rows[:, keep]
    return kept


def _read_partition(
    rows: tuple[int, int], source: _TableSource, columns: Sequence[str]
) -> pd.DataFrame:
    """Read some columns of rows `rows[0]` to `rows[1]` of a table."""
    first, stop = rows
    nrows = stop - first
    index = pd.RangeIndex(first, stop)
    if not columns:
        return pd.DataFrame(index=index)
    header, keep = _select_columns(
        fits.Header.fromstring(source.header), source.names, columns
    )
    kept = _read_rows(source, first, nrows, keep)
    heap_start, heap_bytes = _rebase_heap(kept, header, nrows)
    heap = _read_bytes(source, source.heap_offset + heap_start, heap_bytes)
    header["NAXIS2"] = nrows
    header["PCOUNT"] = heap_bytes
    header.remove("THEAP", ignore_missing=True)
    size = len(kept) + heap_bytes
    padding = bytes(_pad_to_blocks(size) - size)
    data = b"".join([header.tostring().encode("ascii"), kept, heap, padding])
    del kept, heap  # each thread would hold its partition twice
    hdu = fits.BinTableHDU.fromstring(data, uint=True)
    undecoded = np.asarray(hdu.data)
    series = {}
    for name in columns:
        stored = undecoded[hdu.columns[name].name]
        if stored.dtype.kind == "S":
            series[name] = _to_string_series(stored, index)
        else:
            series[name] = _to_series(hdu.data[name], index)
    return pd.DataFrame(series, index=index, copy=False)


def _locate_table(
    name: str, ext: Ext, options: dict[str, object]
) -> tuple[fits.Header, tuple[str, ...], int]:
    """Read a binary table's header, column names, and the byte offset of its first row."""
    remote = _is_remote(name)
    with fits.open(
        name if remote else _strip_file_scheme(name),
        memmap=False,
        lazy_load_hdus=True,
        use_fsspec=remote or None,
        fsspec_kwargs=options if remote else None,
    ) as hdul:
        hdu = hdul[ext]
        if not isinstance(hdu, fits.BinTableHDU):
            msg = f"HDU {ext!r} is a {type(hdu).__name__}, not a binary table"
            raise TypeError(msg)
        offset = int(hdul.fileinfo(hdul.index_of(ext))["datLoc"])
        return hdu.header.copy(), tuple(hdu.columns.names), offset


def read_table(
    path: str | os.PathLike[str],
    ext: Ext = 1,
    columns: Sequence[str] | None = None,
    rows_per_partition: int | None = None,
    storage_options: Mapping[str, object] | None = None,
) -> dd.DataFrame:
    """Read a FITS binary table as a dask DataFrame, a run of rows per partition.

    The index is the row number, so the divisions are known. Only the columns a
    computation uses are kept in memory, whether or not `columns` names them.

    Args:
        path (str | os.PathLike[str]): File, a path or URL.
        ext (Ext, optional): HDU of the table. Defaults to 1.
        columns (Sequence[str] | None, optional): Columns to keep. Defaults to
            all of them.
        rows_per_partition (int | None, optional): Rows per partition.
            Defaults to as many as fill dask's `array.chunk-size`.
        storage_options (Mapping[str, object] | None, optional): fsspec options
            for a URL. Defaults to None.

    Returns:
        dd.DataFrame: The table.

    Raises:
        TypeError: Raised if the HDU is not a binary table.
        KeyError: Raised if `columns` names one the table does not have.
    """
    name = os.fspath(path)
    options = dict(storage_options or {})
    header, names, offset = _locate_table(name, ext, options)
    columns = names if columns is None else tuple(columns)
    known = {name.lower() for name in names}
    if unknown := [column for column in columns if column.lower() not in known]:
        msg = f"The table has no columns {unknown}"
        raise KeyError(msg)
    row_bytes, nrows = header["NAXIS1"], header["NAXIS2"]
    source = _TableSource(
        path=name,
        offset=offset,
        header=header.tostring(),
        names=names,
        row_bytes=row_bytes,
        nrows=nrows,
        heap_offset=int(header.get("THEAP", row_bytes * nrows)),
        storage_options=tuple(sorted(options.items())),
    )
    step = rows_per_partition or max(1, _read_chunk_target() // max(1, row_bytes))
    bounds = [(start, min(start + step, nrows)) for start in range(0, nrows, step)]
    meta = _read_partition((0, min(1, nrows)), source, columns).iloc[:0]
    if not bounds:
        return dd.from_pandas(meta, npartitions=1)
    divisions = [start for start, _ in bounds] + [nrows - 1]
    return dd.from_map(
        _read_partition,
        bounds,
        source=source,
        columns=columns,
        meta=meta,
        divisions=divisions,
        enforce_metadata=False,
    )


class _ColumnLayout(NamedTuple):
    """How a DataFrame column is written as a FITS column"""

    name: str
    """TTYPE"""
    tform: str
    """TFORM"""
    stored: str
    """Big-endian numpy dtype of one stored element"""
    repeat: int
    """Elements per row: the most in any row for variable-length, characters for strings"""
    tzero: int | None
    """TZERO of an offset integer, else None"""
    kind: str
    """"value", "logical", "string", "list" or "varlist\""""


class _PartitionStats(NamedTuple):
    """What the first pass learns of a partition"""

    nrows: int
    """Rows"""
    widths: dict[str, int]
    """Longest string, in bytes, of each string column"""
    counts: dict[str, int]
    """Elements in all cells of each variable-length column"""
    longest: dict[str, int]
    """Elements in the longest cell of each variable-length column"""


class _TablePlan(NamedTuple):
    """Where each partition of a table goes in the file"""

    path: str
    """File being written"""
    layouts: tuple[_ColumnLayout, ...]
    """How each column is written"""
    rows_offsets: tuple[int, ...]
    """Byte offset of each partition's first row"""
    heap_offset: int
    """Byte offset of the heap"""
    heap_starts: tuple[int, ...]
    """Where each partition's cells start in the heap"""
    nrows: tuple[int, ...]
    """Rows the first pass found in each partition"""
    heap_bytes: tuple[int, ...]
    """Heap bytes the first pass found in each partition"""


def _choose_element_format(
    dtype: np.dtype[np.generic],
) -> tuple[str, int | None, str]:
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


def _is_list_type(dtype: object) -> bool:
    """Whether a pandas dtype holds Arrow lists of any length."""
    arrow = getattr(dtype, "pyarrow_dtype", None)
    return isinstance(arrow, (pa.ListType, pa.LargeListType))


def _plan_column(
    name: str, dtype: object, stats: Sequence[_PartitionStats]
) -> _ColumnLayout:
    """Plan how a column is written, from its dtype and the first pass."""
    arrow = getattr(dtype, "pyarrow_dtype", None)
    if isinstance(arrow, pa.FixedSizeListType):
        element = np.dtype(arrow.value_type.to_pandas_dtype())
        code, tzero, stored = _choose_element_format(element)
        size = arrow.list_size
        return _ColumnLayout(name, f"{size}{code}", stored, size, tzero, "list")
    if isinstance(arrow, (pa.ListType, pa.LargeListType)):
        element = np.dtype(arrow.value_type.to_pandas_dtype())
        code, tzero, stored = _choose_element_format(element)
        longest = max((part.longest[name] for part in stats), default=0)
        return _ColumnLayout(
            name, f"1Q{code}({longest})", stored, longest, tzero, "varlist"
        )
    if pd.api.types.is_string_dtype(dtype):
        width = max(1, max((part.widths[name] for part in stats), default=1))
        return _ColumnLayout(name, f"{width}A", f"S{width}", width, None, "string")
    # pandas' nullable and Arrow dtypes name the numpy dtype they hold
    numpy_dtype = getattr(dtype, "numpy_dtype", dtype)
    if not isinstance(numpy_dtype, np.dtype):
        msg = f"Cannot write column {name!r} of dtype {dtype} to FITS"
        raise TypeError(msg)
    code, tzero, stored = _choose_element_format(numpy_dtype)
    kind = "logical" if code == "L" else "value"
    return _ColumnLayout(name, code, stored, 1, tzero, kind)


def _read_arrow(series: pd.Series) -> pa.Array:
    """Get the Arrow array behind an Arrow-backed Series, in one chunk."""
    array = pa.array(series.array)
    return array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array


def _measure_cells(series: pd.Series) -> NDArray[np.int64]:
    """Count the elements in each cell of a list column, 0 for a missing one."""
    lengths = _read_arrow(series).value_lengths().fill_null(0)
    return np.asarray(lengths.to_numpy(zero_copy_only=False), dtype=np.int64)


def _encode_string(value: object, column: str) -> bytes:
    """Encode one cell of a string column as ASCII, a missing value as empty."""
    if isinstance(value, str):
        return value.encode("ascii")
    if isinstance(value, bytes):
        value.decode("ascii")
        return value
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return b""
    msg = f"Column {column!r} holds {type(value).__name__}, not str or bytes"
    raise TypeError(msg)


def _encode_strings(series: pd.Series) -> list[bytes]:
    """Encode a string column as ASCII, a missing value as empty."""
    return [_encode_string(value, str(series.name)) for value in series.tolist()]


def _measure_partition(frame: pd.DataFrame) -> _PartitionStats:
    """Measure what laying out a partition needs: rows, string widths, cell sizes."""
    lists = [name for name in frame.columns if _is_list_type(frame[name].dtype)]
    strings = [
        name
        for name in frame.columns
        if name not in lists and pd.api.types.is_string_dtype(frame[name].dtype)
    ]
    lengths = {name: _measure_cells(frame[name]) for name in lists}
    return _PartitionStats(
        len(frame),
        {
            name: max(map(len, _encode_strings(frame[name])), default=0)
            for name in strings
        },
        {name: int(cells.sum()) for name, cells in lengths.items()},
        {name: int(np.max(cells, initial=0)) for name, cells in lengths.items()},
    )


def _encode_values(
    values: NDArray[np.generic], layout: _ColumnLayout
) -> NDArray[np.generic]:
    """Encode values to how FITS stores them: offset, big-endian."""
    if layout.kind == "logical":
        return np.where(values.astype(bool), ord("T"), ord("F")).astype("u1")
    if layout.tzero is None:
        return values.astype(layout.stored)
    if values.dtype == np.int8:
        return (values.view("u1") ^ 0x80).astype("u1")
    itemsize = values.dtype.itemsize
    flipped = np.bitwise_xor(values, values.dtype.type(1 << (8 * itemsize - 1)))
    return flipped.view(f"i{itemsize}").astype(layout.stored)


def _row_field(layout: _ColumnLayout) -> tuple[str, str, tuple[int, ...]]:
    """The numpy record field that holds a column in a row."""
    match layout.kind:
        case "varlist":
            return layout.name, ">i8", (2,)
        case "list":
            return layout.name, layout.stored, (layout.repeat,)
        case _:
            return layout.name, layout.stored, ()


def _check_fits(layout: _ColumnLayout, found: int, what: str) -> None:
    """Raise if a partition holds more than the first pass planned room for."""
    if found > layout.repeat:
        msg = (
            f"Column {layout.name!r} now has {found} {what}, but the first pass "
            f"found at most {layout.repeat}: the DataFrame changed between passes"
        )
        raise ValueError(msg)


def _encode_column(
    series: pd.Series, layout: _ColumnLayout, heap_at: int
) -> tuple[NDArray[np.generic], bytes]:
    """Encode a column's cells as FITS stores them in its rows.

    Returns:
        tuple[NDArray[np.generic], bytes]: The cells, and the heap bytes of a
        variable-length column, whose descriptors point from `heap_at`.
    """
    match layout.kind:
        case "string":
            encoded = _encode_strings(series)
            _check_fits(layout, max(map(len, encoded), default=0), "characters")
            return np.array(encoded, dtype=layout.stored), b""
        case "list":
            values = _read_arrow(series).flatten().to_numpy(zero_copy_only=False)
            return _encode_values(values, layout).reshape(len(series), -1), b""
        case "varlist":
            lengths = _measure_cells(series)
            _check_fits(layout, int(np.max(lengths, initial=0)), "elements in a cell")
            values = _read_arrow(series).flatten().to_numpy(zero_copy_only=False)
            starts = np.cumsum(lengths) - lengths
            offsets = heap_at + starts * np.dtype(layout.stored).itemsize
            heap = _encode_values(values, layout).tobytes()
            return np.column_stack([lengths, offsets]), heap
    if series.dtype.kind not in "fc" and series.isna().any():
        msg = f"Column {layout.name!r} has missing values, which FITS integers cannot hold"
        raise ValueError(msg)
    return _encode_values(series.to_numpy(), layout), b""


def _encode_partition(
    frame: pd.DataFrame, layouts: Sequence[_ColumnLayout], heap_start: int
) -> tuple[bytes, bytes]:
    """Encode a partition's rows and heap as FITS stores them.

    Returns:
        tuple[bytes, bytes]: The rows, and the heap they point into, which
        starts `heap_start` bytes into the table's heap.
    """
    rows = np.zeros(len(frame), dtype=np.dtype([_row_field(each) for each in layouts]))
    heap = bytearray()
    for layout in layouts:
        cells, cell_heap = _encode_column(
            frame[layout.name], layout, heap_start + len(heap)
        )
        rows[layout.name] = cells
        heap += cell_heap
    return rows.tobytes(), bytes(heap)


def _build_table_header(
    layouts: Sequence[_ColumnLayout],
    nrows: int,
    heap_bytes: int,
    header: fits.Header | None,
) -> fits.Header:
    """Build a binary table header, keeping any non-structural cards of `header`."""
    width = sum(
        16 if layout.kind == "varlist" else _measure_tform(layout.tform)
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
    skipped = {"TFIELDS", "THEAP", "XTENSION"}
    for card in (header or fits.Header()).cards:
        keyword = card.keyword
        if not (
            _is_structural(keyword) or column_card.match(keyword) or keyword in skipped
        ):
            built.append(card)
    return built


def _partition_number(partition_info: Mapping[str, object] | None) -> int:
    """The partition number dask's `map_partitions` passes in `partition_info`."""
    number = None if partition_info is None else partition_info.get("number")
    if not isinstance(number, int):
        msg = f"Expected map_partitions' partition_info, got {partition_info!r}"
        raise TypeError(msg)
    return number


def _measure_partition_row(
    frame: pd.DataFrame, partition_info: Mapping[str, object] | None = None
) -> pd.DataFrame:
    """Measure a partition as a one-row frame, numbered as the partition.

    Columns are "rows", and "width", "count" and "longest" followed by a
    column name, so the measurements stay numbers dask can concatenate.
    """
    stats = _measure_partition(frame)
    row: dict[str, int] = {"rows": stats.nrows}
    row |= {f"width {name}": value for name, value in stats.widths.items()}
    row |= {f"count {name}": value for name, value in stats.counts.items()}
    row |= {f"longest {name}": value for name, value in stats.longest.items()}
    number = 0 if partition_info is None else _partition_number(partition_info)
    return pd.DataFrame({key: [value] for key, value in row.items()}, index=[number])


def _pick_measures(row: pd.Series, kind: str) -> dict[str, int]:
    """The measures of one kind in a `_measure_partition_row` row, by column name."""
    prefix = f"{kind} "
    return {
        str(key).removeprefix(prefix): int(value)
        for key, value in row.items()
        if str(key).startswith(prefix)
    }


def _measure_partitions(frame: dd.DataFrame) -> list[_PartitionStats]:
    """The first pass: measure every partition of a DataFrame, in order."""
    empty = pd.DataFrame(
        {name: pd.Series(dtype=dtype) for name, dtype in frame.dtypes.items()}
    )
    measured = frame.map_partitions(
        _measure_partition_row,
        meta=_measure_partition_row(empty).iloc[:0],
        clear_divisions=True,
        enforce_metadata=False,
    )
    return [
        _PartitionStats(
            int(row["rows"]),
            _pick_measures(row, "width"),
            _pick_measures(row, "count"),
            _pick_measures(row, "longest"),
        )
        for _, row in measured.compute().sort_index().iterrows()
    ]


def _write_partition(
    frame: pd.DataFrame,
    plan: _TablePlan,
    partition_info: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Write a partition's rows and heap where the plan puts them, as a task."""
    number = _partition_number(partition_info)
    rows, heap = _encode_partition(frame, plan.layouts, plan.heap_starts[number])
    found = (len(frame), len(heap))
    planned = (plan.nrows[number], plan.heap_bytes[number])
    if found != planned:
        msg = (
            f"Partition {number} has {found[0]} rows and {found[1]} heap bytes, "
            f"but the first pass found {planned[0]} and {planned[1]}: the "
            "DataFrame changed between passes. Persist it first."
        )
        raise ValueError(msg)
    with _open_file(plan.path, "r+b", None) as file:
        _write_all(file, memoryview(rows), plan.rows_offsets[number])
        if heap:
            _write_all(
                file, memoryview(heap), plan.heap_offset + plan.heap_starts[number]
            )
    return pd.DataFrame({"rows": [len(frame)]}, index=[number])


def _check_can_write(path: str, overwrite: bool, append: bool) -> Path:
    """The local file a table is written to, refusing what cannot be written."""
    if _is_remote(path):
        msg = f"Writing to remote files is not supported: {path}"
        raise NotImplementedError(msg)
    final = Path(_strip_file_scheme(path))
    if final.exists() and not (overwrite or append):
        msg = (
            f"File {str(final)!r} already exists. If you mean to replace it then "
            'use the argument "overwrite=True".'
        )
        raise OSError(msg)
    return final


def _measure_heaps(
    stats: Sequence[_PartitionStats], layouts: Sequence[_ColumnLayout]
) -> list[int]:
    """Bytes of heap each partition's variable-length cells take."""
    return [
        sum(
            part.counts[layout.name] * np.dtype(layout.stored).itemsize
            for layout in layouts
            if layout.kind == "varlist"
        )
        for part in stats
    ]


def _plan_table(
    path: Path,
    layouts: Sequence[_ColumnLayout],
    nrows: Sequence[int],
    heap_bytes: Sequence[int],
    data_offset: int,
    row_bytes: int,
) -> _TablePlan:
    """Place each partition's rows and heap cells in the file."""
    row_starts = np.cumsum([0, *nrows])
    heap_starts = np.cumsum([0, *heap_bytes])
    return _TablePlan(
        path=str(path),
        layouts=tuple(layouts),
        rows_offsets=tuple(data_offset + int(at) * row_bytes for at in row_starts[:-1]),
        heap_offset=data_offset + int(row_starts[-1]) * row_bytes,
        heap_starts=tuple(int(at) for at in heap_starts[:-1]),
        nrows=tuple(nrows),
        heap_bytes=tuple(heap_bytes),
    )


def _start_table_file(final: Path, append: bool) -> tuple[Path, int]:
    """The file to write a table into, and where its header starts.

    Appending writes to the end of the file itself; anything else writes a
    hidden file beside it, with an empty primary HDU, to rename into place.
    """
    if append and final.exists():
        return final, _check_appendable(final)[0]
    target = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}.partial")
    target.write_bytes(fits.PrimaryHDU().header.tostring().encode("ascii"))
    return target, 2880


def write_table(
    frame: dd.DataFrame,
    path: str | os.PathLike[str],
    header: fits.Header | None = None,
    overwrite: bool = False,
    append: bool = False,
) -> None:
    """Write a dask DataFrame as a FITS binary table, a partition per task.

    The index is not written. Strings must be str or bytes, in ASCII, and a
    missing string is written as an empty one. Integer columns may not hold
    missing values. The DataFrame is computed twice (see the module's
    docstring), and a partition that differs the second time raises.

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
        NotImplementedError: Raised for a remote path.
        OSError: Raised if the file exists and neither `overwrite` nor
            `append` is set.
        ValueError: Raised if a file to append to is not FITS, or a
            partition changed between the passes.
        TypeError: Raised for a string column holding other objects.
    """
    final = _check_can_write(os.fspath(path), overwrite, append)
    stats = _measure_partitions(frame)
    layouts = [
        _plan_column(str(name), dtype, stats) for name, dtype in frame.dtypes.items()
    ]
    nrows = [part.nrows for part in stats]
    heap_bytes = _measure_heaps(stats, layouts)
    table_header = _build_table_header(layouts, sum(nrows), sum(heap_bytes), header)
    header_bytes = table_header.tostring().encode("ascii")
    row_bytes = table_header["NAXIS1"]
    target, start = _start_table_file(final, append)
    data_offset = start + len(header_bytes)
    plan = _plan_table(target, layouts, nrows, heap_bytes, data_offset, row_bytes)
    try:
        with target.open("r+b") as file:
            file.seek(start)
            file.write(header_bytes)
            file.truncate(
                _pad_to_blocks(data_offset + row_bytes * sum(nrows) + sum(heap_bytes))
            )
        # One shared key for the plan: as a keyword it would be copied into
        # every task, each carrying the offsets of every partition
        frame.map_partitions(
            _write_partition,
            delayed(plan, pure=True),
            meta=pd.DataFrame({"rows": pd.Series(dtype="int64")}),
            clear_divisions=True,
            enforce_metadata=False,
        ).compute()
    except BaseException:
        if target == final:
            with final.open("r+b") as file:
                file.truncate(start)
        else:
            target.unlink(missing_ok=True)
        raise
    if target != final:
        target.replace(final)
