"""astropy.io.fits' convenience functions, with dask arrays for image data."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from dask.delayed import Delayed

from dafits.chunks import AxisName, ChunkSpec, normalize_chunk_spec
from dafits.core import locate_in_hdulist
from dafits.core.files import is_remote, measure_file_size, strip_file_scheme
from dafits.core.location import choose_storage
from dafits.graph import build_dask_array
from dafits.hdulist import HDUList, append_to_file, is_dask


def has_image_data(hdu: Any) -> bool:
    """Check whether an HDU is an image holding at least one value."""
    if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
        return False
    shape = tuple(hdu.shape)
    return bool(shape) and 0 not in shape


def match_header_to_read(
    header: fits.Header,
    values: np.dtype[Any],
    scale: tuple[float, float],
    *,
    do_not_scale_image_data: bool,
) -> None:
    """Change a header as astropy does when it reads scaled data, in place.

    astropy drops BSCALE, BZERO and BLANK once it has applied them, leaving
    blank cards so the header keeps its size, unless the values are unsigned
    integers, whose BZERO it keeps. Assigning data does not do this, so a
    header is matched to what reading the data would have left.
    """
    unscaled = scale == (1, 0)
    if do_not_scale_image_data or unscaled or values.kind == "u":
        return
    for keyword in ("BSCALE", "BZERO"):
        if keyword in header:
            del header[keyword]
            header.append()
    header["BITPIX"] = choose_storage(values)[1]
    header.remove("BLANK", ignore_missing=True)


def attach_dask_data(
    hdul: fits.HDUList,
    index: int,
    path: str,
    *,
    chunks: ChunkSpec,
    whole_axes: Sequence[AxisName],
    do_not_scale_image_data: bool,
    uint: bool,
    storage_options: dict[str, Any] | None,
    file_bytes: int,
) -> None:
    """Replace an image HDU's data with a dask array that reads it lazily."""
    hdu = hdul[index]
    location = locate_in_hdulist(
        hdul,
        path,
        index,
        do_not_scale_image_data=do_not_scale_image_data,
        uint=uint,
        storage_options=storage_options,
        file_bytes=file_bytes,
    )
    tile_shape = tuple(hdu.tile_shape) if isinstance(hdu, fits.CompImageHDU) else None
    explicit = normalize_chunk_spec(
        chunks,
        location.shape,
        location.dtype,
        header=hdu.header,
        whole_axes=whole_axes,
        tile_shape=tile_shape,
    )
    scale = (hdu.header.get("BSCALE", 1), hdu.header.get("BZERO", 0))
    hdu.data = build_dask_array(location, explicit)
    match_header_to_read(
        hdu.header,
        np.dtype(location.dtype),
        scale,
        do_not_scale_image_data=do_not_scale_image_data,
    )


def open_readonly(
    name: Any,
    mode: str,
    use_fsspec: bool | None,
    fsspec_kwargs: dict[str, Any] | None,
    kwargs: dict[str, Any],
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
    if is_remote(path) and use_fsspec is None:
        use_fsspec = True
    hdul = fits.open(
        path,
        mode="readonly",
        memmap=False,
        lazy_load_hdus=False,
        use_fsspec=use_fsspec,
        fsspec_kwargs=fsspec_kwargs,
        **kwargs,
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
    fsspec_kwargs: dict[str, Any] | None = None,
    decompress_in_memory: bool = False,  # noqa: ARG001
    chunks: ChunkSpec = "auto",
    whole_axes: Sequence[AxisName] = (),
    **kwargs: Any,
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
        fsspec_kwargs (dict[str, Any] | None, optional): fsspec options for a URL.
            Defaults to None.
        decompress_in_memory (bool, optional): Ignored.
        chunks (ChunkSpec, optional): Chunks of every image: "auto" (see
            `dafits.chunks.choose_chunks`), or anything dask accepts, with
            dict keys as axis indices or CTYPE names. Defaults to "auto".
        whole_axes (Sequence[AxisName], optional): Axes no chunk splits, by
            index or CTYPE name. Defaults to ().
        **kwargs (Any): Passed to `astropy.io.fits.open`, such as
            `do_not_scale_image_data` and `uint`.

    Returns:
        HDUList: The HDUs, image data as dask arrays.
    """
    path, hdul = open_readonly(
        name,
        mode,
        use_fsspec,
        fsspec_kwargs,
        {**kwargs, "cache": cache, "ignore_missing_simple": ignore_missing_simple},
    )
    try:
        file_bytes = measure_file_size(path, fsspec_kwargs)
        for index, hdu in enumerate(hdul):
            if has_image_data(hdu):
                attach_dask_data(
                    hdul,
                    index,
                    path,
                    chunks=chunks,
                    whole_axes=whole_axes,
                    do_not_scale_image_data=kwargs.get(
                        "do_not_scale_image_data", False
                    ),
                    uint=kwargs.get("uint", True),
                    storage_options=fsspec_kwargs,
                    file_bytes=file_bytes,
                )
    except BaseException:
        hdul.close()
        raise
    return HDUList(list(hdul), file=hdul._file)


fitsopen = open


def find_ext(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Work out which HDU getdata's arguments name, as astropy does, or None."""
    ext = kwargs.pop("ext", None)
    extname = kwargs.pop("extname", None)
    extver = kwargs.pop("extver", None)
    if len(args) == 1:
        ext = args[0]
    elif len(args) == 2:
        extname, extver = args
    elif len(args) > 2:
        msg = f"Too many positional arguments: {args}"
        raise TypeError(msg)
    if ext is not None:
        return ext
    if extname is not None:
        return extname if extver is None else (extname, extver)
    return None


def getdata(
    filename: str | os.PathLike[str],
    *args: Any,
    header: bool | None = None,
    lower: bool | None = None,
    upper: bool | None = None,
    view: Any = None,
    chunks: ChunkSpec = "auto",
    whole_axes: Sequence[AxisName] = (),
    **kwargs: Any,
) -> Any:
    """Get an HDU's data, as `astropy.io.fits.getdata` does, lazily for images.

    With no extension given, the primary HDU's data, or the first
    extension's if the primary holds none. Image data come back as a dask
    array; table data as astropy reads them.

    Args:
        filename (str | os.PathLike[str]): Local path or URL.
        *args (Any): Extension index, EXTNAME, or EXTNAME and EXTVER.
        header (bool | None, optional): Also return the header. Defaults to None.
        lower (bool | None, optional): Lower-case table column names.
        upper (bool | None, optional): Upper-case table column names.
        view (Any, optional): ndarray subclass to view table data as.
        chunks (ChunkSpec, optional): See `open`. Defaults to "auto".
        whole_axes (Sequence[AxisName], optional): See `open`. Defaults to ().
        **kwargs (Any): `ext`, `extname`, `extver`, or arguments to `open`.

    Returns:
        Any: The data, or (data, header) if `header` is true.

    Raises:
        IndexError: Raised if no HDU holds data.
    """
    ext = find_ext(args, kwargs)
    mode = kwargs.pop("mode", "readonly")
    use_fsspec = kwargs.pop("use_fsspec", None)
    fsspec_kwargs = kwargs.pop("fsspec_kwargs", None)
    path, hdul = open_readonly(filename, mode, use_fsspec, fsspec_kwargs, kwargs)

    def data_of(index: int) -> Any:
        if has_image_data(hdul[index]):
            attach_dask_data(
                hdul,
                index,
                path,
                chunks=chunks,
                whole_axes=whole_axes,
                do_not_scale_image_data=kwargs.get("do_not_scale_image_data", False),
                uint=kwargs.get("uint", True),
                storage_options=fsspec_kwargs,
                file_bytes=measure_file_size(path, fsspec_kwargs),
            )
        # Read inside the open file: table data load here, before it closes.
        return hdul[index].data

    with hdul:
        if ext is None:
            index = 0
            data = data_of(index)
            if data is None:
                if len(hdul) == 1:
                    msg = "No data in Primary HDU and no extension HDU found."
                    raise IndexError(msg)
                index = 1
                data = data_of(index)
                if data is None:
                    msg = "No data in either Primary or first extension HDUs."
                    raise IndexError(msg)
        else:
            index = hdul.index_of(ext)
            data = data_of(index)
            if data is None:
                msg = f"No data in HDU #{index}."
                raise IndexError(msg)
        found = hdul[index].header
    if not is_dask(data):
        data = rename_columns(data, lower=lower, upper=upper)
        if isinstance(view, type) and issubclass(view, np.ndarray):
            data = data.view(view)
    return (data, found) if header else data


def rename_columns(data: Any, *, lower: bool | None, upper: bool | None) -> Any:
    """Change the case of table column names in place, as astropy's getdata does.

    astropy returns None when asked to rename the fields of data that have
    none; this leaves such data as they are.
    """
    names = getattr(getattr(data, "dtype", None), "names", None)
    if not names or not (lower or upper):
        return data
    for name in names:
        data.columns.change_name(name, name.lower() if lower else name.upper())
    return data


def make_hdu(data: Any, header: fits.Header | None, *, primary: bool) -> Any:
    """Wrap data in the HDU astropy would make for it: an image, or a binary table."""
    if is_dask(data) or (isinstance(data, np.ndarray) and data.dtype.names is None):
        return (fits.PrimaryHDU if primary else fits.ImageHDU)(data=data, header=header)
    return fits.BinTableHDU(data=data, header=header)


def writeto(
    filename: str | os.PathLike[str],
    data: Any,
    header: fits.Header | None = None,
    output_verify: str = "exception",
    overwrite: bool = False,
    checksum: bool = False,
    *,
    compute: bool = True,
) -> Delayed | None:
    """Write data to a new FITS file, as `astropy.io.fits.writeto` does.

    Dask data are written block by block by the tasks that compute them, so
    this works under the distributed scheduler too.

    Args:
        filename (str | os.PathLike[str]): File to write.
        data (Any): numpy or dask array, or table data.
        header (fits.Header | None, optional): Header cards. Defaults to None.
        output_verify (str, optional): Defaults to "exception".
        overwrite (bool, optional): Defaults to False.
        checksum (bool, optional): Not supported yet. Defaults to False.
        compute (bool, optional): See `dafits.hdulist.write_new_file`.
            Defaults to True.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    hdu = make_hdu(data, header, primary=True)
    return HDUList([hdu]).writeto(
        filename, output_verify, overwrite, checksum, compute=compute
    )


def append(
    filename: str | os.PathLike[str],
    data: Any,
    header: fits.Header | None = None,
    checksum: bool = False,
    verify: bool = True,  # noqa: ARG001
    *,
    compute: bool = True,
    **kwargs: Any,  # noqa: ARG001
) -> Delayed | None:
    """Append data as a new extension, as `astropy.io.fits.append` does.

    A missing or empty file is created with the data as its primary HDU.

    Args:
        filename (str | os.PathLike[str]): File to append to.
        data (Any): numpy or dask array, or table data.
        header (fits.Header | None, optional): Header cards. Defaults to None.
        checksum (bool, optional): Not supported yet. Defaults to False.
        verify (bool, optional): Accepted for compatibility; the file is
            always opened to count its HDUs.
        compute (bool, optional): See `writeto`. Defaults to True.
        **kwargs (Any): Accepted for compatibility.

    Returns:
        Delayed | None: The delayed write when `compute` is False.
    """
    path = Path(strip_file_scheme(os.fspath(filename)))
    if not path.exists() or path.stat().st_size == 0:
        return writeto(
            path, data, header, checksum=checksum, overwrite=True, compute=compute
        )
    if checksum:
        msg = "checksum=True is not supported yet"
        raise NotImplementedError(msg)
    return append_to_file(
        path, [make_hdu(data, header, primary=False)], compute=compute
    )


__all__ = ["append", "fitsopen", "getdata", "open", "writeto"]
