"""Opening FITS images in xarray, and writing DataArrays back."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from dafits.chunks import choose_chunks

from .conftest import values_of, wcs_header

xr = pytest.importorskip("xarray")
dxr = pytest.importorskip("dafits.xarray")


@pytest.fixture
def cube(write_fits: Callable[..., Path]) -> tuple[Path, np.ndarray]:
    values = values_of("float32", (6, 10, 12))
    return write_fits(values, "cube.fits", header=wcs_header(3)), values


def test_engine_is_registered() -> None:
    assert "dafits" in xr.backends.list_engines()


def test_open_dataset_names_axes_and_adds_linear_coordinates(
    cube: tuple[Path, np.ndarray],
) -> None:
    path, values = cube
    with xr.open_dataset(path, engine="dafits") as dataset:
        data = dataset["data"]
        assert data.dims == ("freq", "dec", "ra")
        assert data.attrs["units"] == "Jy/beam"
        assert set(dataset.coords) == {"freq"}
        np.testing.assert_allclose(dataset["freq"], 3.0 + 0.5 * np.arange(6))
        np.testing.assert_array_equal(data.values, values)
        np.testing.assert_array_equal(
            data.isel(freq=slice(1, 5, 2), ra=3).values, values[1:5:2, :, 3]
        )
        header = fits.Header.fromstring(data.attrs["fits_header"])
        assert header["CTYPE1"] == "RA---SIN"


def test_open_dataset_is_lazy(
    cube: tuple[Path, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[object] = []
    real = dxr.read_region

    def counted(*args: Any) -> Any:
        reads.append(args)
        return real(*args)

    monkeypatch.setattr(dxr, "read_region", counted)
    path, values = cube
    with xr.open_dataarray(path, engine="dafits") as data:
        assert not reads
        np.testing.assert_array_equal(data[2, 3:5].values, values[2, 3:5])
        assert len(reads) == 1


def test_preferred_chunks(cube: tuple[Path, np.ndarray]) -> None:
    path, values = cube
    with xr.open_dataarray(path, engine="dafits", chunks={}) as data:
        assert isinstance(data.data, da.Array)
        assert data.data.chunksize == choose_chunks(values.shape, values.dtype)
        np.testing.assert_array_equal(data.values, values)


def test_open_extension_scaled(write_fits: Callable[..., Path]) -> None:
    values = values_of("uint16", (4, 5))
    path = write_fits(values, as_extension=True)
    with xr.open_dataarray(path, engine="dafits", ext="SCI") as data:
        assert data.dtype == np.uint16
        assert data.dims == ("axis2", "axis1")
        np.testing.assert_array_equal(data.values, values)


def test_guess_can_open() -> None:
    entry = dxr.DafitsBackendEntrypoint()
    assert entry.guess_can_open("a/cube.fits")
    assert entry.guess_can_open(Path("cube.FITS.fz"))
    assert not entry.guess_can_open("cube.zarr")
    assert not entry.guess_can_open(object())


def test_to_fits_keeps_the_wcs_of_a_slice(
    tmp_path: Path, cube: tuple[Path, np.ndarray]
) -> None:
    """World coordinates of the written slice match those of the original."""
    path, values = cube
    with xr.open_dataarray(path, engine="dafits", chunks={}) as data:
        data.isel(freq=slice(2, 6, 2)).dafits.to_fits(tmp_path / "slice.fits")
    with fits.open(tmp_path / "slice.fits") as hdul, fits.open(path) as source:
        np.testing.assert_array_equal(hdul[0].data, values[2:6:2])
        sliced, original = WCS(hdul[0].header), WCS(source[0].header)
        for pixel in range(2):
            np.testing.assert_allclose(
                sliced.pixel_to_world_values(4, 5, pixel),
                original.pixel_to_world_values(4, 5, 2 + 2 * pixel),
            )
        assert list(hdul[0].header["HISTORY"]) == ["made for a test", "a second line"]


def test_to_fits_restores_axis_order(
    tmp_path: Path, cube: tuple[Path, np.ndarray]
) -> None:
    path, values = cube
    with xr.open_dataarray(path, engine="dafits") as data:
        data.transpose("ra", "freq", "dec").dafits.to_fits(tmp_path / "t.fits")
    np.testing.assert_array_equal(fits.getdata(tmp_path / "t.fits"), values)


def test_to_fits_refuses_a_dropped_axis(
    tmp_path: Path, cube: tuple[Path, np.ndarray]
) -> None:
    path, _ = cube
    with (
        xr.open_dataarray(path, engine="dafits") as data,
        pytest.raises(ValueError, match="do not match"),
    ):
        data.isel(freq=0).dafits.to_fits(tmp_path / "x.fits")


def test_to_fits_warns_when_a_pixel_axis_is_cut(
    tmp_path: Path, cube: tuple[Path, np.ndarray]
) -> None:
    path, values = cube
    with (
        xr.open_dataarray(path, engine="dafits") as data,
        pytest.warns(UserWarning, match="CRPIX1 may no longer match"),
    ):
        data.isel(ra=slice(2, None)).dafits.to_fits(tmp_path / "x.fits")
    np.testing.assert_array_equal(fits.getdata(tmp_path / "x.fits"), values[..., 2:])


def test_to_fits_without_a_header(tmp_path: Path) -> None:
    array = xr.DataArray(values_of("int16", (3, 4)), dims=("y", "x"))
    array.dafits.to_fits(tmp_path / "plain.fits")
    np.testing.assert_array_equal(fits.getdata(tmp_path / "plain.fits"), array.values)
