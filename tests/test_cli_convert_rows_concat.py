"""``torchfits convert --row-slice`` and several input tables (CLI parity).

``--row-slice START:STOP`` is the CLI form of ``table.read(row_slice=...)``:
fitscopy ``[#row ...]`` / STILTS ``head`` / ``rowrange``. Several table
inputs append their rows into one output (``ftmerge`` / STILTS ``tcat``).
"""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
import pytest

import torchfits
from torchfits.cli import cmds_convert
from torchfits.cli.main import main

N = 100
_MAG = np.linspace(10, 20, N).astype(np.float32)


def _write(path, offset=0, *, mag_format="E", vla=False):
    data = {
        "ID": np.arange(offset, offset + N, dtype=np.int32),
        "MAG": _MAG,
        "NAME": [f"s{i}" for i in range(offset, offset + N)],
    }
    schema = {"MAG": {"format": mag_format, "unit": "mag"}, "NAME": {"format": "8A"}}
    if vla:
        data["V"] = [np.arange(i % 3, dtype=np.int32) for i in range(N)]
        schema["V"] = {"format": "PJ()"}
    torchfits.table.write(
        str(path), data, schema=schema, header={"EXTNAME": "CAT"}, overwrite=True
    )
    return path


@pytest.fixture
def cat(tmp_path):
    return _write(tmp_path / "a.fits")


def _ids(path, fmt):
    if fmt == "fits":
        return torchfits.table.read(str(path), hdu=1).column("ID").to_pylist()
    if fmt == "parquet":
        return pq.read_table(str(path)).column("ID").to_pylist()
    lines = path.read_text().splitlines()[1:]
    return [int(line.split(",")[0]) for line in lines]


@pytest.mark.parametrize("fmt", ["fits", "parquet", "csv"])
def test_row_slice_then_where(cat, tmp_path, fmt, monkeypatch):
    # Force several chunks in the streamed FITS copy.
    monkeypatch.setattr(cmds_convert, "_RAW_CHUNK_BYTES", 64)
    out = tmp_path / f"out.{fmt}"
    code = main(
        ["convert", str(cat), str(out), "--row-slice", "10:40", "-w", "MAG > 12.5"]
    )
    assert code == 0
    want = [i for i in range(10, 40) if _MAG[i] > 12.5]
    assert 0 < len(want) < 30
    assert _ids(out, fmt) == want


@pytest.mark.parametrize("raw,want", [(":5", range(0, 5)), ("95:", range(95, 100))])
def test_row_slice_open_ends(cat, tmp_path, raw, want):
    out = tmp_path / "out.fits"
    assert main(["convert", str(cat), str(out), f"--row-slice={raw}"]) == 0
    assert _ids(out, "fits") == list(want)
    hdr = torchfits.read_header(str(out), 1)
    assert hdr["EXTNAME"] == "CAT" and hdr["TUNIT2"] == "mag"


def test_row_slice_past_end_is_clamped(cat, tmp_path):
    out = tmp_path / "out.fits"
    assert main(["convert", str(cat), str(out), "--row-slice", "90:1000"]) == 0
    assert _ids(out, "fits") == list(range(90, 100))


def test_row_slice_on_variable_length_columns(tmp_path):
    src = _write(tmp_path / "v.fits", vla=True)
    out = tmp_path / "out.fits"
    assert main(["convert", str(src), str(out), "--row-slice", "3:7"]) == 0
    got = torchfits.table.read(str(out), hdu=1).to_pydict()
    assert got["ID"] == [3, 4, 5, 6]
    assert got["V"] == [list(range(i % 3)) for i in range(3, 7)]


@pytest.mark.parametrize("raw", ["5", "a:b", "-1:4", "4:4", "9:3"])
def test_bad_row_slice_is_usage_error(cat, tmp_path, raw, capsys):
    out = tmp_path / "out.fits"
    assert main(["convert", str(cat), str(out), f"--row-slice={raw}"]) == 2
    assert "--row-slice" in capsys.readouterr().err
    assert not out.exists()


def test_row_slice_rejected_for_png(cat, tmp_path):
    assert (
        main(["convert", str(cat), str(tmp_path / "o.png"), "--row-slice", ":3"]) == 2
    )


@pytest.mark.parametrize("fmt", ["fits", "parquet", "csv", "arrow"])
def test_several_inputs_append_rows(tmp_path, fmt, monkeypatch):
    monkeypatch.setattr(cmds_convert, "_RAW_CHUNK_BYTES", 64)
    a = _write(tmp_path / "a.fits")
    b = _write(tmp_path / "b.fits", offset=1000)
    out = tmp_path / f"out.{fmt}"
    code = main(["convert", str(a), str(b), str(out), "-w", "MAG < 12"])
    assert code == 0
    one = [i for i in range(N) if _MAG[i] < 12]
    want = one + [1000 + i for i in one]
    if fmt == "arrow":
        import pyarrow as pa

        with pa.ipc.open_file(str(out)) as reader:
            got = reader.read_all().column("ID").to_pylist()
    else:
        got = _ids(out, fmt)
    assert got == want


def test_several_inputs_fits_keeps_first_header(tmp_path):
    a = _write(tmp_path / "a.fits")
    b = _write(tmp_path / "b.fits", offset=1000)
    out = tmp_path / "out.fits"
    assert main(["convert", str(a), str(b), "-o", str(out), "-c", "NAME,ID"]) == 0
    hdr = torchfits.read_header(str(out), 1)
    assert hdr["NAXIS2"] == 2 * N and hdr["TTYPE1"] == "NAME"
    assert hdr["EXTNAME"] == "CAT"
    names = torchfits.table.read(str(out), hdu=1).column("NAME").to_pylist()
    assert names[N - 1 : N + 1] == [f"s{N - 1}", "s1000"]


def test_several_inputs_need_identical_formats(tmp_path, capsys):
    a = _write(tmp_path / "a.fits")
    b = _write(tmp_path / "b.fits", mag_format="D")
    for out in ("out.fits", "out.parquet"):
        assert main(["convert", str(a), str(b), str(tmp_path / out)]) == 2
        assert "MAG" in capsys.readouterr().err
        assert not (tmp_path / out).exists()
    # A common projection works.
    assert main(["convert", str(a), str(b), str(tmp_path / "ok.fits"), "-c", "ID"]) == 0


def test_several_inputs_refuse_row_slice_and_vla(tmp_path, capsys):
    a = _write(tmp_path / "a.fits", vla=True)
    b = _write(tmp_path / "b.fits", vla=True)
    out = tmp_path / "out.fits"
    assert main(["convert", str(a), str(b), str(out), "--row-slice", ":3"]) == 2
    assert main(["convert", str(a), str(b), str(out)]) == 2
    assert "variable-length" in capsys.readouterr().err
    assert main(["convert", str(a), str(b), str(tmp_path / "o.parquet")]) == 0
    assert pq.read_table(str(tmp_path / "o.parquet")).num_rows == 2 * N
