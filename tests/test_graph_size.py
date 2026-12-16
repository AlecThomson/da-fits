"""Task graphs grow with the number of blocks, never faster.

The cube is a sparse file, so building graphs over it costs nothing; nothing
here is computed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cloudpickle
import dafits
import dafits.zarr
import dask.array as da
import pytest
from astropy.io import fits
from dafits.core import create

from .conftest import read_image

Writer = Callable[[da.Array, Path], Any]


def measure_graph(collection: Any) -> tuple[int, int, int]:
    """Layers, tasks and pickled bytes of a dask collection's graph."""
    graph = collection.__dask_graph__()
    tasks = dict(graph)
    return len(graph.layers), len(tasks), len(cloudpickle.dumps(tasks))


def write_fits(array: da.Array, folder: Path) -> Any:
    return dafits.writeto(folder / "out.fits", array * 2, overwrite=True, compute=False)


def write_zarr(array: da.Array, folder: Path) -> Any:
    return dafits.zarr.to_zarr(
        array, folder / "out.zarr", overwrite=True, compute=False
    )


def write_zarr_misaligned(array: da.Array, folder: Path) -> Any:
    return dafits.zarr.to_zarr(
        array, folder / "out.zarr", chunks=(1, 150, 150), overwrite=True, compute=False
    )


def write_compressed(tile_rows: int) -> Writer:
    def write(array: da.Array, folder: Path) -> Any:
        hdu = fits.CompImageHDU(
            array,
            compression_type="GZIP_2",
            quantize_level=0,
            tile_shape=(1, tile_rows, array.shape[2]),
        )
        hdul = dafits.HDUList([fits.PrimaryHDU(), hdu])
        return hdul.writeto(folder / "out.fits", compute=False)

    return write


@pytest.fixture(scope="module")
def cube(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("graph") / "cube.fits"
    create(path, shape=(100, 400, 400), dtype="float32")
    return path


@pytest.mark.parametrize("planes", [10, 1])
def test_read_is_one_lazy_layer(cube: Path, planes: int) -> None:
    array = read_image(cube, chunks=(planes, 200, 400))
    graph = array.dask
    assert len(graph.layers) == 1
    assert not any(layer.is_materialized() for layer in graph.layers.values())
    assert len(dict(graph)) == math.prod(array.numblocks)


@pytest.mark.filterwarnings("ignore:Rechunking")
@pytest.mark.parametrize(
    "write",
    [
        write_fits,
        write_zarr,
        write_zarr_misaligned,
        write_compressed(tile_rows=40),
        write_compressed(tile_rows=30),
    ],
    ids=["fits", "zarr", "zarr-misaligned", "compressed", "compressed-misaligned"],
)
def test_write_graph_grows_with_blocks(
    cube: Path, tmp_path: Path, write: Writer
) -> None:
    for planes in (10, 1):
        array = read_image(cube, chunks=(planes, 200, 400))
        layers, tasks, size = measure_graph(write(array, tmp_path))
        # A layer per block would give 10 and then 100 layers
        assert layers <= 8
        assert tasks <= 12 * math.prod(array.numblocks) + 10
        assert size <= 600 * tasks
