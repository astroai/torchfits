"""``--progress`` inside one long native operation (compress tiles, verify bytes).

The native tile encoder and the chunked checksum verification count their
work in process-wide counters; with ``--progress`` the CLI prints a
``  INPUT: P% (DONE/PLANNED UNIT)`` line on stderr while one input runs.
"""

from __future__ import annotations

import re

import pytest
import torch

import torchfits
from torchfits import _core
from torchfits.cli import common
from torchfits.cli.main import main


@pytest.fixture
def chatty(monkeypatch):
    monkeypatch.setattr(common, "NATIVE_PROGRESS_INTERVAL", 0.001)
    min_pixels = _core.tile_parallel_min_pixels()
    _core.set_tile_parallel_min_pixels(1)  # small images take the parallel path
    yield
    _core.set_tile_parallel_min_pixels(min_pixels)


def _lines(text: str, unit: str) -> list[tuple[int, int, int]]:
    found = re.findall(rf"(\d+)% \((\d+)/(\d+) {unit}\)", text)
    return [(int(p), int(d), int(t)) for p, d, t in found]


def test_compress_reports_tiles_while_it_runs(tmp_path, capfd, chatty):
    src = tmp_path / "big.fits"
    torchfits.write(str(src), torch.randn(3000, 512))
    assert (
        main(
            [
                "compress",
                "--progress",
                "--algorithm",
                "RICE_1",
                str(src),
                str(tmp_path / "big.fits.fz"),
            ]
        )
        == 0
    )
    err = capfd.readouterr().err
    lines = _lines(err, "tiles")
    assert lines, err
    assert all(0 <= p <= 100 and d <= t == 3000 for p, d, t in lines)
    assert "[1/1]" in err


def test_verify_reports_bytes_while_it_runs(tmp_path, capfd, chatty):
    src = tmp_path / "sum.fits"
    torchfits.write(str(src), torch.randn(4096, 4096), checksum=True)
    assert main(["verify", "--progress", str(src)]) == 0
    err = capfd.readouterr().err
    lines = _lines(err, "bytes")
    assert lines, err
    assert all(0 <= done <= total for _p, done, total in lines)
    assert "[1/1]" in err


def test_no_progress_lines_without_the_flag(tmp_path, capfd, chatty):
    src = tmp_path / "q.fits"
    torchfits.write(str(src), torch.randn(3000, 512), checksum=True)
    assert (
        main(["compress", "--algorithm", "RICE_1", str(src), str(tmp_path / "q.fz")])
        == 0
    )
    assert main(["verify", str(src)]) == 0
    assert "%" not in capfd.readouterr().err


def test_chunked_checksums_match_cfitsio(tmp_path):
    """The chunked verification reports what CFITSIO's ffvcks would."""
    good = tmp_path / "good.fits"
    torchfits.write(str(good), torch.randn(700, 700), checksum=True)
    assert torchfits.verify_checksums(str(good), hdu=0)["ok"]
    raw = bytearray(good.read_bytes())
    raw[-3000] ^= 0xFF  # flip a data byte
    bad = tmp_path / "bad.fits"
    bad.write_bytes(bytes(raw))
    result = torchfits.verify_checksums(str(bad), hdu=0)
    assert not result["ok"]


def test_progress_of_a_multi_hdu_file_never_goes_backwards(tmp_path, capfd, chatty):
    import re as _re

    src = tmp_path / "mef.fits"
    torchfits.write(str(src), [torch.randn(1500, 512) for _ in range(3)])
    out = tmp_path / "mef.fits.fz"
    assert (
        main(["compress", "--progress", "--algorithm", "RICE_1", str(src), str(out)])
        == 0
    )
    err = capfd.readouterr().err
    by_label: dict[str, list[int]] = {}
    for label, pct in _re.findall(r"^  (.*?): (\d+)% \(", err, _re.M):
        by_label.setdefault(label, []).append(int(pct))
    assert by_label
    assert all(series == sorted(series) for series in by_label.values()), by_label


def test_a_zero_argument_build_parser_substitute_still_works(monkeypatch, tmp_path):
    from torchfits.cli import main as cli_main

    real = cli_main.build_parser
    monkeypatch.setattr(cli_main, "build_parser", lambda: real())
    path = tmp_path / "x.fits"
    torchfits.write(str(path), torch.zeros(2, 2))
    assert cli_main.main(["info", str(path)]) == 0
