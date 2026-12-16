"""Opening files by path or URL, and positional reads and writes on them."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any


def is_remote(path: str) -> bool:
    """Whether a path is a URL that needs fsspec, rather than a local file."""
    return "://" in path and not path.startswith("file://")


def default_max_gap(path: str) -> int:
    """Largest gap in bytes between two runs worth reading as one.

    A remote request costs far more than the bytes it carries, so remote
    reads merge across much wider gaps than local ones.
    """
    return 4 * 1024**2 if is_remote(path) else 64 * 1024


def local_path(path: str) -> str:
    """A local path with any file:// prefix removed."""
    return path.removeprefix("file://")


@contextmanager
def open_file(
    path: str, mode: str, storage_options: Mapping[str, Any] | None = None
) -> Iterator[IO[bytes]]:
    """Open a file unbuffered for positional reads or writes, through fsspec for a URL.

    Args:
        path (str): Local path or URL.
        mode (str): "rb" or "r+b".
        storage_options (Mapping[str, Any] | None, optional): fsspec options for a URL.
            Defaults to None.

    Yields:
        IO[bytes]: The open file.
    """
    if not is_remote(path):
        with Path(local_path(path)).open(mode, buffering=0) as file:
            yield file
        return
    if mode != "rb":
        msg = f"Writing to remote files is not supported: {path}"
        raise NotImplementedError(msg)
    try:
        import fsspec  # noqa: PLC0415
    except ImportError as error:
        msg = "Reading remote files needs fsspec: pip install 'dafits[remote]'"
        raise ImportError(msg) from error
    # No read-ahead cache: reads are already planned and merged, and a cache
    # would fetch bytes no one asked for.
    with fsspec.open(path, mode, cache_type="none", **(storage_options or {})) as file:
        yield file


def read_into(file: IO[bytes], buffer: memoryview, offset: int) -> None:
    """Fill a buffer from a file starting at an offset, however many reads it takes.

    Raises:
        EOFError: Raised if the file ends before the buffer is full.
    """
    file.seek(offset)
    got = 0
    while got < len(buffer):
        count = file.readinto(buffer[got:])  # type: ignore[attr-defined]
        if not count:
            msg = f"File ends {len(buffer) - got} bytes short of byte {offset + len(buffer)}"
            raise EOFError(msg)
        got += count


def write_all(file: IO[bytes], data: memoryview, offset: int) -> None:
    """Write all of a buffer at an offset, however many writes it takes."""
    file.seek(offset)
    written = 0
    while written < len(data):
        count = file.write(data[written:])
        if not count:
            msg = f"Could not write to {file.name} at byte {offset + written}"
            raise OSError(msg)
        written += count


def file_signature(
    path: str, storage_options: Mapping[str, Any] | None = None
) -> tuple[Any, ...]:
    """What identifies a file's current contents, to name the tasks that read it.

    A rewritten file gets new task names, so a graph never reuses blocks of
    the old one.
    """
    if not is_remote(path):
        stat = Path(local_path(path)).stat()
        return (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    import fsspec  # noqa: PLC0415

    fs, fs_path = fsspec.core.url_to_fs(path, **(storage_options or {}))
    info = fs.info(fs_path)
    keys = ("size", "mtime", "LastModified", "ETag", "etag", "generation", "md5Hash")
    return tuple(str(info[key]) for key in keys if key in info)


def file_size(path: str, storage_options: Mapping[str, Any] | None = None) -> int:
    """Size of a file in bytes."""
    if not is_remote(path):
        return os.stat(local_path(path)).st_size  # noqa: PTH116
    import fsspec  # noqa: PLC0415

    fs, fs_path = fsspec.core.url_to_fs(path, **(storage_options or {}))
    return int(fs.size(fs_path))
