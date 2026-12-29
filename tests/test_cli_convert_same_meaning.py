"""``torchfits convert`` with several tables joins only what means the same."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import torchfits
from torchfits.cli.main import main

FORMATS = ["fits", "parquet", "csv", "votable"]
EVENTS = {"MJDREFI": 51910, "MJDREFF": 7.428703703703703e-4, "TIMESYS": "TT"}


def table(
    path: Path, header: dict[str, Any], *, unit: str | None = "Jy", **columns: Any
) -> str:
    columns = columns or {"FLUX": np.arange(3.0), "TIME": np.arange(3.0)}
    cards = dict(header)
    if unit is not None:
        cards["TUNIT1"] = unit
    torchfits.table.write(str(path), columns, header=cards, overwrite=True)
    return str(path)


def join(tmp_path: Path, form: str, *more: str) -> int:
    paths = [str(tmp_path / name) for name in ("a.fits", "b.fits")]
    out = tmp_path / "out"
    code = main(["convert", *paths, str(out), "--to", form, *more])
    assert out.exists() == (code == 0)
    return code


@pytest.mark.parametrize("form", FORMATS)
def test_other_units(tmp_path, capsys, form):
    """1000 mJy behind 2 Jy became 1000 Jy."""
    first = table(tmp_path / "a.fits", {}, unit="Jy")
    second = table(tmp_path / "b.fits", {}, unit="mJy")
    assert join(tmp_path, form) == 2
    said = capsys.readouterr().err
    assert f"{second}: column FLUX is in mJy, but in Jy in {first}" in said
    # Without the column, there is nothing to mix up.
    assert join(tmp_path, form, "-c", "TIME") == 0


@pytest.mark.parametrize("form", FORMATS)
@pytest.mark.parametrize(
    "header, said",
    [
        (EVENTS | {"MJDREFI": 50814}, "TT times in s from MJD 50814.00074287037"),
        (EVENTS | {"TIMESYS": "TDB"}, "TDB times in s from MJD 51910.00074287037"),
        (EVENTS | {"TIMEZERO": 100.0}, "TT times in s from MJD 51910.0019002"),
        ({}, "UTC times in s from MJD 0.0"),
        (EVENTS | {"TUNIT2": "d"}, "TT times in d from"),
        (EVENTS | {"TIMEUNIT": "min"}, "TT times in min from"),
    ],
)
def test_other_times(tmp_path, capsys, form, header, said):
    """Seconds since 1998 and since 2001 became one column."""
    table(tmp_path / "a.fits", EVENTS)
    table(tmp_path / "b.fits", header)
    assert join(tmp_path, form) == 2
    error = capsys.readouterr().err
    assert f"column TIME holds {said}" in error
    assert "but TT times in s from MJD 51910.00074287037" in error


@pytest.mark.parametrize(
    "header",
    [
        EVENTS,
        {"MJDREF": 51910 + 7.428703703703703e-4, "TIMESYS": "tt"},
        {"MJDREFI": 51909, "MJDREFF": 1.0007428703703703, "TIMESYS": "TDT"},
        EVENTS | {"TUNIT2": "s", "TIMEUNIT": "d"},
        {"JDREFI": 2451910, "JDREFF": 0.5007428703703703, "TIMESYS": "TT"},
        EVENTS | {"MJDREFI": 51909, "TIMEZERO": 86400.0},
    ],
)
def test_the_same_time_in_other_words(tmp_path, header):
    table(tmp_path / "a.fits", EVENTS)
    table(tmp_path / "b.fits", header)
    assert join(tmp_path, "fits") == 0
    joined = torchfits.table.read(str(tmp_path / "out"))
    assert joined["TIME"].to_pylist() == [0.0, 1.0, 2.0] * 2


def test_times_at_the_sun_and_at_the_earth(tmp_path, capsys):
    table(tmp_path / "a.fits", EVENTS | {"TREFPOS": "TOPOCENTER"})
    table(tmp_path / "b.fits", EVENTS | {"TREFPOS": "BARYCENTER"})
    assert join(tmp_path, "fits") == 2
    assert "at BARYCENTER, but" in capsys.readouterr().err
    # FITS looks at eight characters, and a place that is not given is unknown.
    for same in ("TOPOCENT", None):
        header = EVENTS if same is None else EVENTS | {"TREFPOS": same}
        table(tmp_path / "b.fits", header)
        assert join(tmp_path, "fits") == 0
        (tmp_path / "out").unlink()


def test_good_time_intervals_and_other_starts(tmp_path, capsys):
    """START is a time where its unit says so, and a pixel elsewhere."""
    rows = {"START": np.arange(2.0), "STOP": np.arange(2.0) + 1}
    table(tmp_path / "a.fits", EVENTS, unit="s", **rows)
    table(tmp_path / "b.fits", EVENTS | {"MJDREFI": 1}, unit="s", **rows)
    assert join(tmp_path, "fits") == 2
    assert "column START holds TT times in s from MJD 1.0007" in capsys.readouterr().err
    table(tmp_path / "a.fits", EVENTS, unit="pixel", STOPS=rows["STOP"], **rows)
    table(tmp_path / "b.fits", {}, unit="pixel", STOPS=rows["STOP"], **rows)
    assert join(tmp_path, "fits", "-c", "STOPS") == 0


def test_julian_dates_need_no_reference(tmp_path, capsys):
    rows = {"FLUX": np.arange(2.0), "MJD": np.arange(2.0) + 6e4}
    table(tmp_path / "a.fits", EVENTS, **rows)
    table(tmp_path / "b.fits", EVENTS | {"MJDREFI": 5}, **rows)
    assert join(tmp_path, "fits") == 0
    (tmp_path / "out").unlink()
    table(tmp_path / "b.fits", {}, **rows)
    assert join(tmp_path, "fits") == 2
    assert "column MJD holds UTC times in d, but TT times in d" in (
        capsys.readouterr().err
    )


def test_positions_of_other_pointings(tmp_path, capsys):
    """The X and Y of an event list are pixels of a plane that the header places."""
    sky = {"TCTYP1": "RA---TAN", "TCRPX1": 100.5, "TCRVL1": 83.6, "TCDLT1": -0.001}
    rows = {"X": np.arange(3.0), "PI": np.arange(3)}
    table(tmp_path / "a.fits", sky, unit="pixel", **rows)
    table(tmp_path / "b.fits", sky, unit="pixel", **rows)
    assert join(tmp_path, "fits") == 0
    (tmp_path / "out").unlink()
    table(tmp_path / "b.fits", sky | {"TCRVL1": 83.7}, unit="pixel", **rows)
    assert join(tmp_path, "fits") == 2
    assert "column X has TCRVL1 = 83.7, but TCRVL1 = 83.6 in" in capsys.readouterr().err
    assert join(tmp_path, "fits", "-c", "PI") == 0


def test_units_that_only_one_table_names(tmp_path):
    table(tmp_path / "a.fits", {}, unit=None)
    table(tmp_path / "b.fits", {}, unit="mJy")
    assert join(tmp_path, "csv") == 0


@pytest.mark.parametrize("day, code", [(2457000, 0), (2454833, 2)])
def test_times_in_a_unit_of_their_own(tmp_path, capsys, day, code):
    """The light curves of TESS and Kepler have a day in their unit."""
    rows = {"TIME": np.arange(3.0), "FLUX": np.arange(3.0)}
    cards = {"TIMESYS": "TDB", "BJDREFI": 2457000}
    table(tmp_path / "a.fits", cards, unit="BJD - 2457000, days", **rows)
    table(tmp_path / "b.fits", cards, unit=f"BJD - {day}, days", **rows)
    assert join(tmp_path, "fits") == code
    assert bool(capsys.readouterr().err) == bool(code)
    table(tmp_path / "b.fits", {"BJDREFI": 5}, unit="BJD - 2457000, days", **rows)
    (tmp_path / "out").unlink(missing_ok=True)
    assert join(tmp_path, "fits") == 2
    assert "TIME has BJDREFI = 5, but BJDREFI = 2457000" in capsys.readouterr().err


@pytest.mark.parametrize(
    "one, other", [("erg/s/cm2", "erg s-1 cm**-2"), ("10**-16 erg/s", "10-16 erg.s-1")]
)
def test_one_unit_in_two_ways(tmp_path, one, other):
    table(tmp_path / "a.fits", {}, unit=one)
    table(tmp_path / "b.fits", {}, unit=other)
    assert join(tmp_path, "fits") == 0


def test_a_primary_hdu_without_data_is_no_table(tmp_path, capsys):
    """It became a table without rows."""
    table(tmp_path / "a.fits", {})
    for form in FORMATS:
        out = tmp_path / "out"
        assert (
            main(
                ["convert", str(tmp_path / "a.fits"), str(out), "-e", "0", "--to", form]
            )
            == 3
        )
        assert "HDU 0 is not a table" in capsys.readouterr().err
        assert not out.exists()
