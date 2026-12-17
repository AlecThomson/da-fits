"""Opening FITS images in xarray, and writing DataArrays back."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pytest
from astropy.io import fits
from astropy.utils.exceptions import AstropyWarning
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
        assert set(dataset.coords) == {"freq", "freq_pixel", "dec_pixel", "ra_pixel"}
        np.testing.assert_array_equal(dataset["ra_pixel"], np.arange(12))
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


SKY = [("RA---SIN", 7.0, 150.1, -0.01, "deg"), ("DEC--SIN", 4.0, -30.2, 0.01, "deg")]
FREQ = ("FREQ", 1.0, 1420405751.7667, 18518.5, "Hz")


def make_header(*axes: tuple[str, float, float, float, str], **cards: Any) -> Any:
    """A header with the WCS of some axes, and any other cards."""
    header = fits.Header()
    for axis, values in enumerate(axes, start=1):
        for name, value in zip(
            ("CTYPE", "CRPIX", "CRVAL", "CDELT", "CUNIT"), values, strict=True
        ):
            header[f"{name}{axis}"] = value
    header.update(cards)
    return header


def rotate(header: fits.Header, matrix: str) -> Any:
    """A header with its first two axes rotated by a PC or CD matrix, or CROTA."""
    header = header.copy()
    if matrix == "CROTA":
        header["CROTA2"] = 25.0
        return header
    cos, sin = np.cos(0.4), np.sin(0.4)
    steps = header["CDELT1"], header["CDELT2"]
    if matrix == "CD":
        del header["CDELT1"], header["CDELT2"]
    else:
        steps = 1.0, 1.0
    for row, step in enumerate(steps, start=1):
        for column, value in enumerate(((cos, -sin), (sin, cos))[row - 1], start=1):
            header[f"{matrix}{row}_{column}"] = step * value
    return header


HEADERS = {
    "cube": make_header(*SKY, FREQ),
    "pc": rotate(make_header(*SKY, FREQ), "PC"),
    "cd": rotate(make_header(*SKY), "CD"),
    "crota": rotate(make_header(*SKY), "CROTA"),
    "lonpole": make_header(*SKY, LONPOLE=150.0),
    "sky-freq-mixed": make_header(*SKY, FREQ, PC3_2=0.1),
    "stokes": make_header(*SKY, FREQ, ("STOKES", 1.0, 1.0, 1.0, "")),
    "galactic": make_header(
        ("GLON-CAR", 5.0, 0.0, -0.1, "deg"), ("GLAT-CAR", 5.0, 0.0, 0.1, "deg")
    ),
    "healpix": make_header(
        ("RA---HPX", 5.0, 0.0, -0.5, "deg"), ("DEC--HPX", 5.0, 0.0, 0.5, "deg")
    ),
    "zpn": make_header(
        ("RA---ZPN", 5.0, 10.0, -0.01, "deg"),
        ("DEC--ZPN", 5.0, 5.0, 0.01, "deg"),
        PV2_1=1.0,
        PV2_3=42.0,
    ),
    "solar": make_header(
        ("HPLN-TAN", 5.0, 0.0, 2.4, "arcsec"), ("HPLT-TAN", 5.0, 0.0, 2.4, "arcsec")
    ),
    "ghz": make_header(("FREQ", 3.0, 1.4, 0.001, "GHz")),
    "log": make_header(("FREQ-LOG", 1.0, 1e9, 1e7, "Hz")),
    "wave": make_header(("WAVE-F2W", 1.0, 0.21, 1e-4, "m"), RESTFRQ=1.42e9),
    "velo-lsr": make_header(("VELO-LSR", 5.0, 1e4, -200.0, "m/s")),
    "faraday": make_header(("FDEP", 1.0, -100.0, 5.0, "rad/m2")),
    "time": make_header(("TIME", 1.0, 0.0, 10.0, "s"), MJDREF=59000.0),
    "swapped": make_header(
        ("FREQ", 1.0, 1.4e9, 1e6, "Hz"),
        ("TIME", 1.0, 0.0, 10.0, "s"),
        PC1_1=0.0,
        PC1_2=1.0,
        PC2_1=1.0,
        PC2_2=0.0,
    ),
    "more-wcs-axes": make_header(*SKY, FREQ, WCSAXES=3),
    "alternate": make_header(
        *SKY,
        CTYPE1A="LINEAR",
        CRPIX1A=2.0,
        CRVAL1A=5.0,
        CDELT1A=3.0,
        CTYPE2A="LINEAR",
        CRPIX2A=1.0,
        CRVAL2A=6.0,
        CDELT2A=2.0,
    ),
    "sip": make_header(
        ("RA---TAN-SIP", 7.0, 150.0, -0.01, "deg"),
        ("DEC--TAN-SIP", 4.0, -30.0, 0.01, "deg"),
        A_ORDER=2,
        B_ORDER=2,
        A_2_0=1e-3,
        B_1_1=2e-3,
    ),
}
NDIM = {"more-wcs-axes": 2}

SELECTIONS: dict[str, Callable[[Any], Any]] = {
    "crop": lambda data: data.isel({dim: slice(3, 10) for dim in data.dims}),
    "tail": lambda data: data.isel({dim: slice(None, 5) for dim in data.dims}),
    "stride": lambda data: data.isel({dim: slice(None, None, 3) for dim in data.dims}),
    "flip": lambda data: data.isel({dim: slice(9, 2, -2) for dim in data.dims}),
    "bin": lambda data: data.coarsen(dict.fromkeys(data.dims, 4)).mean(),
    "bin-cropped": lambda data: (
        data.isel({dim: slice(3, None) for dim in data.dims})
        .coarsen(dict.fromkeys(data.dims, 3))
        .mean()
    ),
    "pixel": lambda data: data.isel({data.dims[-1]: 5}),
    "untouched": lambda data: data,
}


def world_of(header: fits.Header, pixels: list[np.ndarray], key: str) -> Any:
    """World values at 0-based pixels given per FITS axis, distortion included."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AstropyWarning)
        wcs = WCS(header, key=key, preserve_units=True)
    pixels = pixels + [np.zeros(1)] * (wcs.naxis - len(pixels))
    points = np.stack([p.ravel() for p in np.meshgrid(*pixels)], axis=-1)
    return wcs.all_pix2world(points, 0)


@pytest.mark.filterwarnings("ignore::astropy.utils.exceptions.AstropyWarning")
@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("kind", HEADERS)
def test_to_fits_keeps_every_pixel_at_its_world_coordinate(
    write_fits: Callable[..., Path], tmp_path: Path, kind: str, selection: str
) -> None:
    """The written WCS gives each pixel the world values the original gave it."""
    header = HEADERS[kind]
    ndim = NDIM.get(kind, len(header["CTYPE*"]))
    ndim = 2 if kind == "alternate" else ndim
    path = write_fits(values_of("float32", (12,) * ndim), header=header)
    with xr.open_dataarray(path, engine="dafits", chunks={}) as data:
        picked = SELECTIONS[selection](data)
        if kind == "sip" and selection == "flip":
            with pytest.raises(NotImplementedError, match="SIP"):
                picked.dafits.to_fits(tmp_path / "x.fits")
            return
        picked.dafits.to_fits(tmp_path / "x.fits")
        # FITS order, with the original pixels the selection kept on each axis
        kept = [
            np.atleast_1d(picked.coords[f"{dim}_pixel"].values).astype(float)
            for dim in reversed(data.dims)
        ]
        expected = np.asarray(picked.values).ravel()
    written = fits.getheader(tmp_path / "x.fits")
    np.testing.assert_array_equal(fits.getdata(tmp_path / "x.fits").ravel(), expected)
    assert [written[f"NAXIS{axis}"] for axis in range(1, ndim + 1)] == [
        len(pixels) for pixels in kept
    ]
    new = [np.arange(len(pixels), dtype=float) for pixels in kept]
    for key in (" ", "A") if kind == "alternate" else (" ",):
        np.testing.assert_allclose(
            world_of(written, new, key),
            world_of(header, kept, key),
            rtol=1e-11,
            atol=1e-11,
        )


def test_flip_keeps_an_unrotated_header_simple(
    write_fits: Callable[..., Path], tmp_path: Path
) -> None:
    path = write_fits(values_of("float32", (8, 12)), header=make_header(*SKY))
    with xr.open_dataarray(path, engine="dafits") as data:
        data.isel(ra=slice(None, None, -1)).dafits.to_fits(tmp_path / "x.fits")
    written = fits.getheader(tmp_path / "x.fits")
    assert written["CDELT1"] == 0.01
    assert written.get("PC1_1", 1.0) == 1.0


def test_world_coordinates_come_from_astropy(write_fits: Callable[..., Path]) -> None:
    """Values keep the header's units, and nonlinear axes have them too."""
    for kind, expected in {
        "ghz": 1.4 + 1e-3 * (np.arange(12) - 2),
        "log": 1e9 * np.exp(1e7 * np.arange(12) / 1e9),
        "velo-lsr": 1e4 - 200 * (np.arange(12) - 4.0),
    }.items():
        path = write_fits(values_of("float32", (12,)), header=HEADERS[kind])
        with xr.open_dataarray(path, engine="dafits") as data:
            (dim,) = data.dims
            np.testing.assert_allclose(data[dim], expected)


def test_open_reads_images_whose_wcs_astropy_refuses(
    write_fits: Callable[..., Path], tmp_path: Path
) -> None:
    values = values_of("float32", (5,))
    path = write_fits(values, header=make_header(("WAVE-TAB", 1.0, 1.0, 1.0, "m")))
    with xr.open_dataarray(path, engine="dafits") as data:
        np.testing.assert_array_equal(data.values, values)
        assert set(data.coords) == {"wave_pixel"}
        with pytest.raises(NotImplementedError, match="another HDU"):
            data.dafits.to_fits(tmp_path / "x.fits")


@pytest.mark.parametrize("matrix", ["", "PC", "CD"])
def test_to_fits_follows_a_changed_coordinate(
    write_fits: Callable[..., Path], tmp_path: Path, matrix: str
) -> None:
    header = make_header(*SKY, FREQ)
    if matrix:
        header = rotate(header, matrix)
        header[f"{matrix}3_3"] = 18518.5 if matrix == "CD" else 2.0
    path = write_fits(values_of("float32", (12, 8, 8)), header=header)
    with xr.open_dataarray(path, engine="dafits") as data:
        shifted = data.assign_coords(freq=("freq", data["freq"].values * 1.01))
        shifted = shifted.isel(freq=slice(2, None, 3), ra=slice(4, None))
        shifted.dafits.to_fits(tmp_path / "x.fits")
        with xr.open_dataarray(tmp_path / "x.fits", engine="dafits") as back:
            np.testing.assert_allclose(back["freq"], shifted["freq"], rtol=1e-12)
        uneven = data.assign_coords(freq=("freq", np.arange(12.0) ** 2))
        with pytest.raises(ValueError, match="evenly spaced"):
            uneven.dafits.to_fits(tmp_path / "y.fits")


def test_to_fits_refuses_what_a_header_cannot_describe(
    tmp_path: Path, cube: tuple[Path, np.ndarray]
) -> None:
    path, _ = cube
    out = tmp_path / "x.fits"
    with xr.open_dataarray(path, engine="dafits") as data:
        with pytest.raises(ValueError, match="do not match"):
            data.mean("freq", keep_attrs=True).dafits.to_fits(out)
        with pytest.raises(ValueError, match="not evenly spaced"):
            data.isel(ra=[1, 5, 6]).dafits.to_fits(out)
        with pytest.raises(ValueError, match="not evenly spaced"):
            data.isel(ra=[3, 3]).dafits.to_fits(out)
        with pytest.raises(ValueError, match="changed size"):
            data.drop_vars("ra_pixel").isel(ra=slice(2, None)).dafits.to_fits(out)
        mean = data.mean("freq", keep_attrs=True)
        mean.assign_coords(freq_pixel=2.5).dafits.to_fits(out)
    assert not list(tmp_path.glob("x.fits.*"))
    assert fits.getheader(out)["NAXIS3"] == 1


def test_to_fits_updates_the_cards_about_values(
    write_fits: Callable[..., Path], tmp_path: Path
) -> None:
    header = make_header(*SKY, BUNIT="Jy/beam", DATAMAX=1.0, DATAMIN=0.0, CASAMBM=True)
    path = write_fits(values_of("float32", (8, 12)), header=header)
    with xr.open_dataarray(path, engine="dafits") as data:
        data.attrs["units"] = "K"
        with pytest.warns(UserWarning, match="BEAMS table"):
            data.dafits.to_fits(tmp_path / "x.fits")
    written = fits.getheader(tmp_path / "x.fits")
    assert written["BUNIT"] == "K"
    assert "DATAMAX" not in written
    assert "DATAMIN" not in written


def test_to_fits_without_a_header(tmp_path: Path) -> None:
    array = xr.DataArray(values_of("int16", (3, 4)), dims=("y", "x"))
    array.dafits.to_fits(tmp_path / "plain.fits")
    np.testing.assert_array_equal(fits.getdata(tmp_path / "plain.fits"), array.values)
