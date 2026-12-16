"""Binary tables as dask DataFrames, against astropy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import dask
import numpy as np
import pytest
from astropy.io import fits

dd = pytest.importorskip("dask.dataframe")
pd = pytest.importorskip("pandas")
pa = pytest.importorskip("pyarrow")
tables = pytest.importorskip("dafits.tables")

NROWS = 23


def make_columns() -> list[fits.Column]:
    """A column of every kind FITS tables hold."""
    rng = np.random.default_rng(0)
    lengths = rng.integers(0, 5, NROWS)
    lengths[3:9] = 0
    return [
        fits.Column("f4", "E", array=rng.normal(size=NROWS).astype("f4")),
        fits.Column("f8", "D", array=rng.normal(size=NROWS)),
        fits.Column("i2", "I", array=rng.integers(-1000, 1000, NROWS)),
        fits.Column("i8", "K", array=rng.integers(-(2**60), 2**60, NROWS)),
        fits.Column("u1", "B", array=rng.integers(0, 255, NROWS)),
        fits.Column("u2", "I", bzero=32768, array=rng.integers(0, 65535, NROWS, "u2")),
        fits.Column(
            "u4", "J", bzero=2**31, array=rng.integers(0, 2**32 - 1, NROWS, "u4")
        ),
        fits.Column("flag", "L", array=rng.integers(0, 2, NROWS).astype(bool)),
        fits.Column("name", "8A", array=[f"src{i}" for i in range(NROWS)]),
        fits.Column("scaled", "J", array=np.arange(NROWS)),
        fits.Column("vec", "3D", array=rng.normal(size=(NROWS, 3))),
        fits.Column(
            "spec",
            "PE()",
            array=np.array(
                [rng.normal(size=n).astype("f4") for n in lengths], dtype=object
            ),
        ),
        fits.Column(
            "ids",
            "QJ()",
            array=np.array(
                [np.arange(n, dtype="i4") * 7 for n in lengths[::-1]], dtype=object
            ),
        ),
    ]


@pytest.fixture
def table_file(tmp_path: Path) -> Path:
    path = tmp_path / "table.fits"
    hdu = fits.BinTableHDU.from_columns(make_columns(), name="CAT")
    fits.HDUList([fits.PrimaryHDU(np.zeros((2, 2))), hdu]).writeto(path)
    # Scaled after writing: astropy cannot write a scaled integer column itself
    index = hdu.columns.names.index("scaled") + 1
    fits.setval(path, f"TSCAL{index}", value=0.5, ext=1)
    fits.setval(path, f"TZERO{index}", value=10.0, ext=1)
    return path


def assert_matches_astropy(frame: Any, reference: Any) -> None:
    """Compare a pandas frame to astropy's FITS_rec, column by column."""
    for name in reference.columns.names:
        got, expected = frame[name], reference[name]
        if expected.dtype == object:
            assert [list(cell) for cell in got] == [list(cell) for cell in expected]
        elif expected.ndim > 1:
            np.testing.assert_array_equal(np.stack(got.to_numpy()), expected)
        elif expected.dtype.kind in "US":
            assert list(got) == list(expected)
        else:
            assert got.dtype == expected.dtype.newbyteorder("="), name
            np.testing.assert_array_equal(got.to_numpy(), expected)


@pytest.mark.parametrize("rows", [None, 1, 4, 7, 100])
def test_read_table_matches_astropy(table_file: Path, rows: int | None) -> None:
    frame = tables.read_table(table_file, "CAT", rows_per_partition=rows)
    if rows:
        assert frame.npartitions == -(-NROWS // rows)
    assert frame.known_divisions
    computed = frame.compute()
    assert list(computed.index) == list(range(NROWS))
    with fits.open(table_file) as hdul:
        assert_matches_astropy(computed, hdul["CAT"].data)


def test_read_table_selects_rows_and_columns(table_file: Path) -> None:
    frame = tables.read_table(table_file, columns=["spec", "u4"], rows_per_partition=5)
    assert list(frame.columns) == ["spec", "u4"]
    part = frame.loc[11:13].compute()
    with fits.open(table_file) as hdul:
        np.testing.assert_array_equal(part["u4"], hdul[1].data["u4"][11:14])
        assert [list(c) for c in part["spec"]] == [
            list(c) for c in hdul[1].data["spec"][11:14]
        ]


@pytest.mark.parametrize("name", [column.name for column in make_columns()])
def test_read_table_reads_each_column_alone(table_file: Path, name: str) -> None:
    """A column decodes the same without its neighbours, whose cards are renumbered."""
    frame = tables.read_table(table_file, rows_per_partition=7)
    whole = frame.compute()
    pd.testing.assert_series_equal(frame[name].compute(), whole[name])


def test_read_table_keeps_only_the_columns_used(
    table_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = []
    read = tables._read_rows

    def record(*args: Any) -> bytearray:
        rows = read(*args)
        kept.append(len(rows))
        return bytearray(rows)

    frame = tables.read_table(table_file)
    monkeypatch.setattr(tables, "_read_rows", record)
    frame[frame["flag"]].groupby("u1")["f8"].mean().compute(scheduler="sync")
    # flag is 1 byte, u1 is 1 and f8 is 8
    assert kept == [NROWS * 10]


def test_read_rows_in_pieces(table_file: Path) -> None:
    """Rows read a few at a time match rows read at once."""
    header, names, offset = tables._locate_table(str(table_file), 1, {})
    width = header["NAXIS1"]
    source = tables._TableSource(
        str(table_file), offset, header.tostring(), names, width, NROWS, 0, ()
    )
    _, keep = tables._select_columns(header, names, ["vec", "i2", "name"])
    whole = tables._read_rows(source, 2, 19, keep)
    assert len(whole) == 19 * (24 + 2 + 8)
    assert tables._read_rows(source, 2, 19, keep, max_read=3 * width) == whole


def test_read_table_takes_names_in_any_case(table_file: Path) -> None:
    frame = tables.read_table(table_file, columns=["NAME", "F8"]).compute()
    assert list(frame.columns) == ["NAME", "F8"]
    with fits.open(table_file) as hdul:
        np.testing.assert_array_equal(frame["F8"], hdul[1].data["f8"])
        assert list(frame["NAME"]) == list(hdul[1].data["name"])


def test_read_table_strips_padded_strings(tmp_path: Path) -> None:
    """Strings padded with spaces or nulls, or blank, read as astropy reads them."""
    path = tmp_path / "strings.fits"
    column = fits.Column("s", "6A", array=["a", "b  ", "", " c", "abcdef"])
    fits.BinTableHDU.from_columns([column]).writeto(path)
    frame = tables.read_table(path).compute()
    assert list(frame["s"]) == list(fits.getdata(path, 1)["s"])


def test_read_table_refuses_unknown_columns(table_file: Path) -> None:
    with pytest.raises(KeyError, match="nope"):
        tables.read_table(table_file, columns=["f8", "nope"])


def test_read_table_refuses_images(table_file: Path) -> None:
    with pytest.raises(TypeError, match="not a binary table"):
        tables.read_table(table_file, 0)


@pytest.mark.parametrize("partitions", [1, 3])
def test_write_table_round_trips(
    tmp_path: Path, table_file: Path, partitions: int
) -> None:
    frame = tables.read_table(table_file, rows_per_partition=NROWS // partitions + 1)
    header = fits.Header({"EXTNAME": "OUT", "TELESCOP": "test"})
    out = tmp_path / "out.fits"
    tables.write_table(frame, out, header=header)
    with fits.open(out) as hdul, fits.open(table_file) as source:
        assert hdul[1].header["EXTNAME"] == "OUT"
        assert hdul[1].header["TELESCOP"] == "test"
        written = hdul[1].data
        for name in source[1].columns.names:
            expected = source[1].data[name]
            if expected.dtype == object:
                assert [list(c) for c in written[name]] == [list(c) for c in expected]
            else:
                np.testing.assert_array_equal(written[name], expected)
                # Strings are as wide as the longest, scaled values are floats
                if name != "scaled" and expected.dtype.kind != "U":
                    assert written[name].dtype == expected.dtype, name
    again = tables.read_table(out).compute()
    assert_matches_astropy(again, fits.getdata(table_file, 1))
    assert not list(tmp_path.glob(".*"))


def test_write_table_from_pandas(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "a": np.arange(10, dtype="int8"),
            "b": np.linspace(0, 1, 10),
            "c": [f"x{i}" * (i % 3) for i in range(10)],
            "d": np.arange(10, dtype="uint64") + 2**63,
        }
    )
    tables.write_table(dd.from_pandas(frame, npartitions=3), tmp_path / "p.fits")
    with fits.open(tmp_path / "p.fits") as hdul:
        data = hdul[1].data
        np.testing.assert_array_equal(data["a"], frame["a"])
        np.testing.assert_array_equal(data["b"], frame["b"])
        assert list(data["c"]) == list(frame["c"])
        np.testing.assert_array_equal(data["d"], frame["d"])


def test_write_table_appends(tmp_path: Path) -> None:
    path = tmp_path / "grow.fits"
    fits.writeto(path, np.ones((3, 3), "float32"))
    frame = dd.from_pandas(pd.DataFrame({"x": np.arange(5.0)}), npartitions=2)
    tables.write_table(frame, path, append=True)
    with fits.open(path) as hdul:
        np.testing.assert_array_equal(hdul[0].data, np.ones((3, 3)))
        np.testing.assert_array_equal(hdul[1].data["x"], np.arange(5.0))
    with pytest.raises(OSError, match="already exists"):
        tables.write_table(frame, path)


def test_write_table_refuses_missing_integers(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": pd.array([1, None, 3], dtype="Int64")})
    with pytest.raises(ValueError, match="missing values"):
        tables.write_table(dd.from_pandas(frame, npartitions=1), tmp_path / "m.fits")
    assert not list(tmp_path.iterdir())


def changing_frame(first: Any, then: Any) -> Any:
    """A one-partition DataFrame that gives `first` once, then `then` ever after."""
    seen: list[int] = []

    def make(_part: int) -> Any:
        seen.append(1)
        return first if len(seen) == 1 else then

    return dd.from_map(make, [0], meta=first.iloc[:0])


@pytest.mark.parametrize(
    ("first", "then", "match"),
    [
        ({"x": [1.0, 2.0]}, {"x": [1.0, 2.0, 3.0]}, "rows and"),
        ({"s": ["ab", "c"]}, {"s": ["abcdef", "c"]}, "characters"),
    ],
)
def test_write_table_refuses_a_changed_frame(
    tmp_path: Path, first: dict[str, Any], then: dict[str, Any], match: str
) -> None:
    """A partition that differs from what the first pass measured raises, writing nothing."""
    frame = changing_frame(pd.DataFrame(first), pd.DataFrame(then))
    with pytest.raises(ValueError, match=match):
        tables.write_table(frame, tmp_path / "c.fits")
    assert not list(tmp_path.iterdir())


def test_write_table_refuses_longer_cells(tmp_path: Path) -> None:
    """A variable-length cell longer than the first pass found raises."""
    kind = pd.ArrowDtype(pa.list_(pa.float64()))
    first = pd.DataFrame({"v": pd.Series([[1.0], [2.0, 3.0]], dtype=kind)})
    then = pd.DataFrame({"v": pd.Series([[1.0, 2.0, 3.0], []], dtype=kind)})
    with pytest.raises(ValueError, match="elements in a cell"):
        tables.write_table(changing_frame(first, then), tmp_path / "v.fits")


def test_write_table_strings(tmp_path: Path) -> None:
    """str and bytes are written as text, missing as empty; other objects raise."""
    frame = pd.DataFrame({"s": pd.Series(["ab", b"cd", None], dtype=object)})
    path = tmp_path / "s.fits"
    tables.write_table(dd.from_pandas(frame, npartitions=1), path)
    assert list(fits.getdata(path, 1)["s"]) == ["ab", "cd", ""]
    lists = pd.DataFrame({"s": pd.Series([[1, 2], "x"], dtype=object)})
    # dask would otherwise turn the objects into strings before dafits sees them
    with (
        dask.config.set({"dataframe.convert-string": False}),
        pytest.raises(TypeError, match="holds list"),
    ):
        tables.write_table(dd.from_pandas(lists, npartitions=1), tmp_path / "l.fits")


def test_write_table_appends_only_to_fits(tmp_path: Path) -> None:
    """Appending checks the file is FITS, as dafits.append does."""
    path = tmp_path / "notes.txt"
    path.write_text("not FITS")
    frame = dd.from_pandas(pd.DataFrame({"x": [1.0]}), npartitions=1)
    with pytest.raises(ValueError, match="2880-byte"):
        tables.write_table(frame, path, append=True)
    assert path.read_text() == "not FITS"


def test_empty_table(tmp_path: Path) -> None:
    path = tmp_path / "empty.fits"
    hdu = fits.BinTableHDU.from_columns([fits.Column("x", "D", array=np.zeros(0))])
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    frame = tables.read_table(path)
    assert len(frame.compute()) == 0
    assert list(frame.columns) == ["x"]
