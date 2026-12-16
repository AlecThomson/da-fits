"""Time dafits against astropy on a cube, and measure the memory each holds.

Run with `uv run python benchmarks/compare_astropy.py --size-mib 512`.
"""

from __future__ import annotations

import argparse
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import dafits
import dask
import dask.array as da
import numpy as np
from astropy.io import fits


class Measurement(NamedTuple):
    """How long a run took and the most memory it held"""

    seconds: float
    """Wall time"""
    peak_mib: float
    """Peak traced memory in MiB"""


def measure(function: Callable[[], Any]) -> Measurement:
    """Run a function once, timing it and tracing its memory."""
    tracemalloc.start()
    start = time.perf_counter()
    try:
        function()
        seconds = time.perf_counter() - start
        return Measurement(seconds, tracemalloc.get_traced_memory()[1] / 2**20)
    finally:
        tracemalloc.stop()


def make_cube(path: Path, size_mib: int) -> tuple[int, int, int]:
    """Write a float32 cube of about `size_mib` MiB, plane by plane."""
    planes = max(1, size_mib // 4)
    shape = (planes, 1024, 1024)
    noise = da.random.default_rng(0).standard_normal(shape, chunks=(1, 1024, 1024))
    dafits.writeto(path, noise.astype("float32"), overwrite=True)
    return shape


def compare(
    path: Path, shape: tuple[int, int, int], out: Path
) -> list[tuple[str, Measurement, Measurement]]:
    """Run each case with astropy and with dafits."""
    middle = shape[0] // 2
    box = (slice(None), slice(480, 544), slice(480, 544))

    def sum_with_astropy() -> float:
        return float(fits.getdata(path, memmap=False).sum(dtype="f8"))

    def sum_with_dafits() -> float:
        return float(dafits.getdata(path).sum(dtype="f8").compute())

    def plane_with_astropy() -> np.ndarray[Any, Any]:
        with fits.open(path) as hdul:
            return np.array(hdul[0].section[middle])

    def plane_with_dafits() -> np.ndarray[Any, Any]:
        return np.asarray(dafits.getdata(path)[middle].compute())

    def box_with_astropy() -> np.ndarray[Any, Any]:
        with fits.open(path) as hdul:
            return np.array(hdul[0].section[box])

    def box_with_dafits() -> np.ndarray[Any, Any]:
        return np.asarray(dafits.getdata(path)[box].compute())

    def write_with_astropy() -> None:
        fits.writeto(out, fits.getdata(path) * 2, overwrite=True)

    def write_with_dafits() -> None:
        dafits.writeto(out, dafits.getdata(path) * 2, overwrite=True)

    cases = [
        ("sum of the cube", sum_with_astropy, sum_with_dafits),
        ("one plane", plane_with_astropy, plane_with_dafits),
        ("spectra of a 64 x 64 box", box_with_astropy, box_with_dafits),
        ("write twice the cube", write_with_astropy, write_with_dafits),
    ]
    return [(name, measure(old), measure(new)) for name, old, new in cases]


def main() -> None:
    """Build the cube, run the cases and print a table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-mib", type=int, default=512, help="cube size")
    parser.add_argument("--workers", type=int, default=4, help="dask threads")
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as folder,
        dask.config.set(scheduler="threads", num_workers=args.workers),
    ):
        path = Path(folder) / "cube.fits"
        shape = make_cube(path, args.size_mib)
        print(f"cube {shape} float32, {path.stat().st_size / 2**20:.0f} MiB")
        print(f"{'case':<26}{'astropy s':>11}{'MiB':>8}{'dafits s':>11}{'MiB':>8}")
        for name, old, new in compare(path, shape, Path(folder) / "out.fits"):
            print(
                f"{name:<26}{old.seconds:>11.3f}{old.peak_mib:>8.0f}"
                f"{new.seconds:>11.3f}{new.peak_mib:>8.0f}"
            )


if __name__ == "__main__":
    main()
