"""astropy.io.fits' convenience functions, with dask arrays for image data."""

from __future__ import annotations

import dataclasses
import operator
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Literal, SupportsIndex, TypeAlias, cast, overload

import dask.array as da
import numpy as np
from astropy.io import fits
from dask.base import tokenize
from dask.delayed import Delayed
from numpy.typing import NDArray

from dafits.chunks import AxisName, ChunkSpec, _normalize_chunk_spec
from dafits.core import (
    DataLocation,
    Ext,
    ImageHDUType,
    Index,
    _choose_storage,
    _fingerprint_file,
    _is_remote,
    _measure_file_size,
    _strip_file_scheme,
    locate_in_hdulist,
    read_region,
)
from dafits.hdulist import HDUList, _append_to_file

HDUData: TypeAlias = da.Array | NDArray[np.generic]
"""Data of an HDU: a dask array for an image, astropy's own for a table"""


def _fancy_axis(
    item: object, size: int
) -> tuple[slice, int | slice | NDArray[np.intp]]:
    """The bounding slice an index item reads, and its index within that slice."""
    if isinstance(item, slice):
        return item, slice(None)
    if isinstance(item, (list, np.ndarray)):
        values = np.asarray(item)
        positions = (
            np.flatnonzero(values) if values.dtype == np.bool_ else values % size
        )
        if not positions.size:
            return slice(0, 0), positions
        low, high = int(np.min(positions)), int(np.max(positions)) + 1
        return slice(low, high), positions - low
    if isinstance(item, SupportsIndex):
        position = operator.index(item) % size
        return slice(position, position + 1), 0
    msg = f"Cannot index a FITS image with {item!r}"
    raise TypeError(msg)


def _read_fancy_region(
    location: DataLocation, key: tuple[object, ...]
) -> NDArray[np.generic]:
    """Read a region whose index holds integer or boolean arrays.

    The bounding box of the index is read, then indexed in memory, so a mix
    of arrays and ints follows numpy's rules, as dask expects of its reader.
    """
    if Ellipsis in key:
        at = key.index(Ellipsis)
        key = key[:at] + (slice(None),) * (location.ndim - len(key) + 1) + key[at + 1 :]
    key = key + (slice(None),) * (location.ndim - len(key))
    axes = [
        _fancy_axis(item, size) for item, size in zip(key, location.shape, strict=True)
    ]
    box = tuple(bounds for bounds, _ in axes)
    return read_region(location, box)[tuple(within for _, within in axes)]


@dataclasses.dataclass(frozen=True)
class _RegionReader:
    """An image on disk that dask slices like an array, reading only what is asked.

    Dask fuses slices taken from a block into the read of that block, so
    `data[k].compute()` reads plane k and not the block around it. Each read
    first checks the file is the one located, since offsets into a rewritten
    file would read other bytes.
    """

    location: DataLocation
    """Where the image lies"""
    identity: tuple[int | str, ...]
    """The file's fingerprint when it was located"""

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the image."""
        return self.location.shape

    @property
    def dtype(self) -> np.dtype[np.generic]:
        """Dtype of its values."""
        return np.dtype(self.location.dtype)

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return self.location.ndim

    def __getitem__(self, index: object) -> NDArray[np.generic]:
        """Read a region, for any index dask passes: ints, slices and arrays."""
        found = _fingerprint_file(
            self.location.path, dict(self.location.storage_options)
        )
        if found != self.identity:
            msg = (
                f"{self.location.path} has changed since it was opened, so its "
                "data may have moved: open it again"
            )
            raise OSError(msg)
        key = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, (list, np.ndarray)) for item in key):
            return _read_fancy_region(self.location, key)
        # Without arrays, dask passes only ints, slices and Ellipsis
        return read_region(self.location, cast("Index", index))


def _build_dask_array(
    location: DataLocation, chunks: tuple[tuple[int, ...], ...]
) -> da.Array:
    """A dask array whose tasks each read one block of an image.

    Each task carries only the location and its bounds, never data, so the
    graph is small to build, pickle and send to a cluster. Task names come
    from the file's identity (inode, size and modification time, or the
    remote equivalents), so two reads of an unchanged file share their tasks,
    and a rewritten file gets new ones.
    """
    identity = _fingerprint_file(location.path, dict(location.storage_options))
    # fancy=False would stop dask fusing slices into the read: its slice
    # fusion skips getter_nofancy tasks unless the index is fancy
    return da.from_array(
        _RegionReader(location, identity),
        chunks=chunks,
        name=f"read-fits-{tokenize(location, identity, chunks)}",
        asarray=False,
        inline_array=True,
        meta=np.empty((0,) * location.ndim, dtype=location.dtype),
    )


def _has_image_data(hdu: fits.PrimaryHDU | fits.hdu.base.ExtensionHDU) -> bool:
    """Whether an HDU is an image holding at least one value."""
    if not isinstance(hdu, ImageHDUType):
        return False
    shape = tuple(hdu.shape)
    return bool(shape) and 0 not in shape


def _match_header_to_read(
    header: fits.Header, values: np.dtype[np.generic], do_not_scale_image_data: bool
) -> None:
    """Change a header as astropy does when it reads scaled data, in place.

    astropy drops BSCALE, BZERO and BLANK once it has applied them, leaving
    blank cards so the header keeps its size, unless the values are unsigned
    integers, whose BZERO it keeps. Assigning data does not do this, so a
    header is matched to what reading the data would have left.
    """
    scaled = (header.get("BSCALE", 1), header.get("BZERO", 0)) != (1, 0)
    if do_not_scale_image_data or not scaled or values.kind == "u":
        return
    for keyword in ("BSCALE", "BZERO"):
        if keyword in header:
            del header[keyword]
            header.append()
    header["BITPIX"] = _choose_storage(values)[1]
    header.remove("BLANK", ignore_missing=True)


def _attach_dask_data(
    hdul: fits.HDUList,
    index: int,
    path: str,
    chunks: ChunkSpec,
    whole_axes: Sequence[AxisName],
    open_kwargs: Mapping[str, object],
    storage_options: Mapping[str, object] | None,
    file_bytes: int,
) -> None:
    """Replace an image HDU's data with a dask array that reads it lazily."""
    hdu = hdul[index]
    do_not_scale = bool(open_kwargs.get("do_not_scale_image_data", False))
    uint = bool(open_kwargs.get("uint", True))
    location = locate_in_hdulist(
        hdul, path, index, do_not_scale, uint, storage_options, file_bytes
    )
    tile_shape = tuple(hdu.tile_shape) if isinstance(hdu, fits.CompImageHDU) else None
    explicit = _normalize_chunk_spec(
        chunks, location.shape, location.dtype, hdu.header, whole_axes, tile_shape
    )
    hdu.data = _build_dask_array(location, explicit)
    _match_header_to_read(hdu.header, np.dtype(location.dtype), do_not_scale)


def _open_readonly(
    name: str | os.PathLike[str] | IO[bytes],
    mode: str,
    use_fsspec: bool | None,
    fsspec_kwargs: Mapping[str, object] | None,
    open_kwargs: Mapping[str, object],
) -> tuple[str, fits.HDUList]:
    """Open a file's headers with astropy, refusing what dafits cannot read lazily."""
    if mode not in {"readonly", "denywrite"}:
        msg = (
            f"dafits opens files read-only, not in {mode!r} mode: dask data cannot "
            "be changed in place. Write regions with dafits.core.write_region."
        )
        raise NotImplementedError(msg)
    if not isinstance(name, (str, os.PathLike)):
        msg = (
            "dafits reads by path or URL, so that each task can open the file; "
            f"got {type(name).__name__}"
        )
        raise TypeError(msg)
    path = os.fspath(name)
    hdul = fits.open(
        path,
        mode="readonly",
        memmap=False,
        lazy_load_hdus=False,
        use_fsspec=True if use_fsspec is None and _is_remote(path) else use_fsspec,
        fsspec_kwargs=dict(fsspec_kwargs or {}),
        **open_kwargs,
    )
    return path, hdul


def open(
    name: str | os.PathLike[str],
    mode: str = "readonly",
    memmap: bool | None = None,  # noqa: ARG001
    save_backup: bool = False,  # noqa: ARG001
    cache: bool = True,
    lazy_load_hdus: bool | None = None,  # noqa: ARG001
    ignore_missing_simple: bool = False,
    *,
    use_fsspec: bool | None = None,
    fsspec_kwargs: Mapping[str, object] | None = None,
    decompress_in_memory: bool = False,  # noqa: ARG001
    chunks: ChunkSpec = "auto",
    whole_axes: Sequence[AxisName] = (),
    **kwargs: object,
) -> HDUList:
    """Open a FITS file as `astropy.io.fits.open` does, with lazy dask image data.

    Each image HDU's `.data` is a dask array whose tasks read their own block
    of the file, so nothing is read until it is computed. Tables and headers
    are astropy's own. URLs are read through fsspec.

    `memmap`, `save_backup`, `lazy_load_hdus` and `decompress_in_memory` are
    accepted for compatibility and ignored: blocks are read on demand.

    Args:
        name (str | os.PathLike[str]): Local path or URL.
        mode (str, optional): "readonly" or "denywrite". Defaults to "readonly".
        memmap (bool | None, optional): Ignored.
        save_backup (bool, optional): Ignored.
        cache (bool, optional): See astropy. Defaults to True.
        lazy_load_hdus (bool | None, optional): Ignored.
        ignore_missing_simple (bool, optional): See astropy. Defaults to False.
        use_fsspec (bool | None, optional): See astropy. Defaults to True for a URL.
        fsspec_kwargs (Mapping[str, object] | None, optional): fsspec options
            for a URL. Defaults to None.
        decompress_in_memory (bool, optional): Ignored.
        chunks (ChunkSpec, optional): Chunks of every image: "auto" (see
            `dafits.chunks.choose_chunks`), or anything dask accepts, with
            dict keys as axis indices or CTYPE names. Defaults to "auto".
        whole_axes (Sequence[AxisName], optional): Axes no chunk splits, by
            index or CTYPE name. Defaults to ().
        **kwargs (object): Passed to `astropy.io.fits.open`, such as
            `do_not_scale_image_data` and `uint`.

    Returns:
        HDUList: The HDUs, image data as dask arrays.

    Raises:
        NotImplementedError: Raised for a mode other than "readonly" or
            "denywrite".
        TypeError: Raised for a file object rather than a path or URL.
    """
    open_kwargs = {
        **kwargs,
        "cache": cache,
        "ignore_missing_simple": ignore_missing_simple,
    }
    path, hdul = _open_readonly(name, mode, use_fsspec, fsspec_kwargs, open_kwargs)
    try:
        file_bytes = _measure_file_size(path, fsspec_kwargs)
        for index, hdu in enumerate(hdul):
            if _has_image_data(hdu):
                _attach_dask_data(
                    hdul,
                    index,
                    path,
                    chunks,
                    whole_axes,
                    kwargs,
                    fsspec_kwargs,
                    file_bytes,
                )
    except BaseException:
        hdul.close()
        raise
    return HDUList(list(hdul), file=hdul._file)


fitsopen = open


def _find_ext(
    args: tuple[int | str, ...],
    ext: Ext | None,
    extname: str | None,
    extver: int | None,
) -> Ext | None:
    """The HDU getdata's arguments name, as astropy works it out, or None."""
    if len(args) > 2:
        msg = f"Too many positional arguments: {args}"
        raise TypeError(msg)
    if len(args) == 1:
        return args[0]
    if len(args) == 2:
        extname, extver = str(args[0]), int(args[1])
    if ext is not None or extname is None:
        return ext
    return extname if extver is None else (extname, extver)


def _choose_hdu(hdul: fits.HDUList, ext: Ext | None) -> int:
    """The index of the HDU getdata reads: `ext`, else the primary or first extension."""
    if ext is not None:
        return int(hdul.index_of(ext))
    if _has_image_data(hdul[0]):
        return 0
    if len(hdul) == 1:
        msg = "No data in Primary HDU and no extension HDU found."
        raise IndexError(msg)
    return 1


def _rename_columns(
    data: fits.FITS_rec, lower: bool | None, upper: bool | None
) -> fits.FITS_rec:
    """Change the case of table column names in place, as astropy's getdata does.

    astropy returns None when asked to rename the fields of data that have
    none; this leaves such data as they are.
    """
    names = data.dtype.names
    if not names or not (lower or upper):
        return data
    for name in names:
        data.columns.change_name(name, name.lower() if lower else name.upper())
    return data


@overload
def getdata(
    filename: str | os.PathLike[str],
    *args: int | str,
    header: Literal[False] | None = None,
    lower: bool | None = None,
    upper: bool | None = None,
    view: type[np.ndarray] | None = None,
    chunks: ChunkSpec = "auto",
    whole_axes: Sequence[AxisName] = (),
    ext: Ext | None = None,
    extname: str | None = None,
    extver: int | None = None,
    mode: str = "readonly",
    use_fsspec: bool | None = None,
    fsspec_kwargs: Mapping[str, object] | None = None,
    **kwargs: object,
) -> HDUData: ...


@overload
def getdata(
    filename: str | os.PathLike[str],
    *args: int | str,
    header: Literal[True],
    lower: bool | None = None,
    upper: bool | None = None,
    view: type[np.ndarray] | None = None,
    chunks: ChunkSpec = "auto",
    whole_axes: Sequence[AxisName] = (),
    ext: Ext | None = None,
    extname: str | None = None,
    extver: int | None = None,
    mode: str = "readonly",
    use_fsspec: bool | None = None,
    fsspec_kwargs: Mapping[str, object] | None = None,
    **kwargs: object,
) -> tuple[HDUData, fits.Header]: ...


def getdata(
    filename: str | os.PathLike[str],
    *args: int | str,
    header: bool | None = None,
    lower: bool | None = None,
    upper: bool | None = None,
    view: type[np.ndarray] | None = None,
    chunks: ChunkSpec = "auto",
    whole_axes: Sequence[AxisName] = (),
    ext: Ext | None = None,
    extname: str | None = None,
    extver: int | None = None,
    mode: str = "readonly",
    use_fsspec: bool | None = None,
    fsspec_kwargs: Mapping[str, object] | None = None,
    **kwargs: object,
) -> HDUData | tuple[HDUData, fits.Header]:
    """Get an HDU's data, as `astropy.io.fits.getdata` does, lazily for images.

    With no extension given, the primary HDU's data, or the first extension's
    if the primary holds none. Image data come back as a dask array; table
    data as astropy reads them.

    Args:
        filename (str | os.PathLike[str]): Local path or URL.
        *args (int | str): Extension index, EXTNAME, or EXTNAME and EXTVER.
        header (bool | None, optional): Also return the header. Defaults to None.
        lower (bool | None, optional): Lower-case table column names.
        upper (bool | None, optional): Upper-case table column names.
        view (type[np.ndarray] | None, optional): ndarray subclass to view
            table data as. Defaults to None.
        chunks (ChunkSpec, optional): See `open`. Defaults to "auto".
        whole_axes (Sequence[AxisName], optional): See `open`. Defaults to ().
        ext (Ext | None, optional): The HDU, instead of `args`. Defaults to None.
        extname (str | None, optional): EXTNAME of the HDU. Defaults to None.
        extver (int | None, optional): EXTVER of the HDU. Defaults to None.
        mode (str, optional): See `open`. Defaults to "readonly".
        use_fsspec (bool | None, optional): See `open`. Defaults to None.
        fsspec_kwargs (Mapping[str, object] | None, optional): See `open`.
            Defaults to None.
        **kwargs (object): Passed to `astropy.io.fits.open`.

    Returns:
        HDUData | tuple[HDUData, fits.Header]:
        The data, or (data, header) if `header` is true.

    Raises:
        IndexError: Raised if the HDU holds no data.
        TypeError: Raised for more than two positional extension arguments.
    """
    ext = _find_ext(args, ext, extname, extver)
    path, hdul = _open_readonly(filename, mode, use_fsspec, fsspec_kwargs, kwargs)
    with hdul:
        index = _choose_hdu(hdul, ext)
        if _has_image_data(hdul[index]):
            file_bytes = _measure_file_size(path, fsspec_kwargs)
            _attach_dask_data(
                hdul, index, path, chunks, whole_axes, kwargs, fsspec_kwargs, file_bytes
            )
        # Read inside the open file: table data load here, before it closes
        data, found = hdul[index].data, hdul[index].header
    if data is None:
        where = (
            f"HDU #{index}"
            if ext is not None
            else "either Primary or first extension HDUs"
        )
        msg = f"No data in {where}."
        raise IndexError(msg)
    if not isinstance(data, da.Array):
        data = _rename_columns(data, lower, upper)
        data = data if view is None else data.view(view)
    return (data, found) if header else data


def _make_hdu(
    data: HDUData, header: fits.Header | None, primary: bool
) -> fits.PrimaryHDU | fits.ImageHDU | fits.BinTableHDU:
    """Wrap data in the HDU astropy would make for it: an image, or a binary table."""
    if isinstance(data, da.Array) or data.dtype.names is None:
        image = fits.PrimaryHDU if primary else fits.ImageHDU
        return image(data=data, header=header)
    return fits.BinTableHDU(data=data, header=header)


def writeto(
    filename: str | os.PathLike[str],
    data: HDUData,
    header: fits.Header | None = None,
    output_verify: str = "exception",
    overwrite: bool = False,
    checksum: bool = False,
    compute: bool = True,
) -> Delayed | None:
    """Write data to a new FITS file, as `astropy.io.fits.writeto` does.

    Dask data are written block by block by the tasks that compute them, so
    this works under the distributed scheduler too.

    Args:
        filename (str | os.PathLike[str]): File to write.
        data (HDUData): numpy or dask array, or table data.
        header (fits.Header | None, optional): Header cards. Defaults to None.
        output_verify (str, optional): See astropy. Defaults to "exception".
        overwrite (bool, optional): Replace an existing file. Defaults to False.
        checksum (bool, optional): Not supported yet. Defaults to False.
        compute (bool, optional): See `HDUList.writeto`. Defaults to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    hdu = _make_hdu(data, header, primary=True)
    return HDUList([hdu]).writeto(filename, output_verify, overwrite, checksum, compute)


def append(
    filename: str | os.PathLike[str],
    data: HDUData,
    header: fits.Header | None = None,
    checksum: bool = False,
    verify: bool = True,  # noqa: ARG001
    compute: bool = True,
    **kwargs: object,  # noqa: ARG001
) -> Delayed | None:
    """Append data as a new extension, as `astropy.io.fits.append` does.

    A missing or empty file is created with the data as its primary HDU.
    An existing file is written in place: if the write fails, it is cut back
    to its old length, except when a `Delayed` from `compute=False` fails,
    which leaves the HDU it started.

    Args:
        filename (str | os.PathLike[str]): File to append to.
        data (HDUData): numpy or dask array, or table data.
        header (fits.Header | None, optional): Header cards. Defaults to None.
        checksum (bool, optional): Not supported yet. Defaults to False.
        verify (bool, optional): Accepted for compatibility; the file is
            always opened to count its HDUs.
        compute (bool, optional): Write now. If False, nothing is written
            until the returned `Delayed` is computed, which refuses to write
            if the file has changed size since. Defaults to True.
        **kwargs (object): Accepted for compatibility.

    Returns:
        Delayed | None: The delayed write when `compute` is False.

    Raises:
        NotImplementedError: Raised for `checksum=True` on an existing file.
        ValueError: Raised if the file is not a whole number of FITS blocks.
    """
    path = Path(_strip_file_scheme(os.fspath(filename)))
    if not path.exists() or path.stat().st_size == 0:
        return writeto(
            path, data, header, overwrite=True, checksum=checksum, compute=compute
        )
    if checksum:
        msg = "checksum=True is not supported yet"
        raise NotImplementedError(msg)
    return _append_to_file(
        path, [_make_hdu(data, header, primary=False)], compute=compute
    )
