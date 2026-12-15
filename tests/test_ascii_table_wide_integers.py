"""An ASCII integer field of 10 or more digits reads exactly as int64.

CFITSIO's ASCII converter sums a field's digits in a double, so torchfits,
which reads an ``I10`` and wider field as int64, returned values past 2**53
rounded (1234567890123456789 as 1234567890123456768) and the int64 maximum
wrapped to the minimum. Such a field is now parsed exactly; a decimal or
exponent form still goes through CFITSIO's converter, and a value past int64
still raises.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

import torchfits
import torchfits.table as table


def _card(key, value):
    return f"{key:<8}= {value:>20}".ljust(80).encode()


def _ascii_table(path, tform, fields, tnull=None):
    """A one-column (``a``) ASCII table holding *fields* as they are."""
    width = len(fields[0])
    assert all(len(f) == width for f in fields)
    primary = b"".join(
        [_card("SIMPLE", "T"), _card("BITPIX", "8"), _card("NAXIS", "0")]
    )
    cards = [
        _card("XTENSION", "'TABLE   '"),
        _card("BITPIX", "8"),
        _card("NAXIS", "2"),
        _card("NAXIS1", str(width)),
        _card("NAXIS2", str(len(fields))),
        _card("PCOUNT", "0"),
        _card("GCOUNT", "1"),
        _card("TFIELDS", "1"),
        _card("TTYPE1", "'a       '"),
        _card("TBCOL1", "1"),
        _card("TFORM1", f"'{tform}'"),
    ]
    if tnull is not None:
        cards.append(_card("TNULL1", tnull))
    header = b"".join(cards) + b"END".ljust(80)
    data = b"".join(field.encode() for field in fields)
    with open(path, "wb") as f:
        f.write((primary + b"END".ljust(80)).ljust(2880, b" "))
        f.write(header.ljust(2880, b" "))
        f.write(data.ljust(2880, b" "))
    return str(path)


def _reads(path):
    """The column as table.read, read_torch, torchfits.read and scan give it."""
    torch_values = table.read_torch(path, hdu=1)["a"]
    assert str(torch_values.dtype) == "torch.int64"
    scanned = [
        v
        for batch in table.scan(path, hdu=1, batch_size=2)
        for v in batch["a"].to_pylist()
    ]
    return (
        table.read(path, hdu=1)["a"].to_pylist(),
        torch_values.tolist(),
        torchfits.read(path, hdu=1)["a"].tolist(),
        scanned,
    )


VALUES = [
    1234567890123456789,
    -9223372036854775807,
    9223372036854775807,
    -9223372036854775808,
    12,
    -(2**53) - 1,
]


def test_a_wide_ascii_integer_is_read_exactly(tmp_path):
    path = _ascii_table(tmp_path / "t.fits", "I20", [str(v).rjust(20) for v in VALUES])
    assert _reads(path) == (VALUES, VALUES, VALUES, VALUES)
    assert table.read(path, hdu=1, where="a > 1234567890123456788")[
        "a"
    ].to_pylist() == [1234567890123456789, 9223372036854775807]


def test_a_wide_ascii_integer_keeps_cfitsios_other_forms(tmp_path):
    # Blanks inside the number, a sign, and a decimal or exponent form, which
    # CFITSIO's own converter reads.
    fields = [f.rjust(18) for f in ("1 234 567 890", "+42", "12.0", "1E3", "")]
    path = _ascii_table(tmp_path / "t.fits", "I18", fields)
    want = [1234567890, 42, 12, 1000, 0]
    assert _reads(path) == (want, want, want, want)


def test_an_ascii_integer_past_int64_raises(tmp_path):
    for text in ("9223372036854775808", "-9223372036854775809"):
        path = _ascii_table(tmp_path / "t.fits", "I20", [text.rjust(20)])
        with pytest.raises(RuntimeError, match="datatype conversion overflow"):
            table.read_torch(path, hdu=1)


def test_a_20_digit_tnull_matches_only_its_own_value(tmp_path):
    # Through a double, -1234567890123456789 and -1234567890123456700 are one
    # value; CFITSIO also cut the TNULLn to 17 characters, so both were null.
    fields = ["-1234567890123456789", "-1234567890123456700", "12".rjust(20)]
    path = _ascii_table(tmp_path / "t.fits", "I20", fields, "'-1234567890123456789'")
    assert table.read(path, hdu=1)["a"].to_pylist() == [
        None,
        -1234567890123456700,
        12,
    ]
    assert table.read_torch(path, hdu=1)["a"].tolist() == [
        -1234567890123456789,
        -1234567890123456700,
        12,
    ]


_READ = """
import sys, torch, torchfits.table as table
torch.save(table.read_torch(sys.argv[1], hdu=1), sys.argv[2])
"""


def test_wide_integers_are_exact_with_buffered_reads_off(tmp_path):
    import torch

    path = _ascii_table(tmp_path / "t.fits", "I20", [str(v).rjust(20) for v in VALUES])
    dest = tmp_path / "out.pt"
    env = dict(os.environ, TORCHFITS_TABLE_BUFFERED="0")
    subprocess.run(
        [sys.executable, "-c", _READ, path, str(dest)],
        check=True,
        env=env,
        timeout=120,
    )
    assert torch.load(dest)["a"].tolist() == VALUES
