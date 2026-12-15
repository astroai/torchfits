"""A ``where=`` column the table lacks, or one no predicate can test, raises
the same error from every table read path."""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
from torchfits import table

READERS = {
    "read": lambda path, where, **kw: table.read(path, where=where, **kw),
    "scan": lambda path, where, **kw: list(table.scan(path, where=where, **kw)),
    "read_torch": lambda path, where, **kw: table.read_torch(path, where=where, **kw),
    "scan_torch": lambda path, where, **kw: list(
        table.scan_torch(path, where=where, **kw)
    ),
}


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalog.fits"
    table.write(
        str(path),
        {
            "A": np.arange(5, dtype=np.int32),
            "V": [np.arange(i + 1, dtype=np.int32) for i in range(5)],
        },
    )
    return str(path)


@pytest.mark.parametrize("columns", [None, ["A"]])
@pytest.mark.parametrize("reader", READERS)
def test_an_unknown_where_column_is_named_with_the_tables_columns(
    catalog, reader, columns
):
    """read_torch raised a bare KeyError('FOO'), or "Failed to apply where"
    RuntimeError with columns=; scan_torch said the table had no columns."""
    with pytest.raises(torchfits.UnknownColumnError) as info:
        READERS[reader](catalog, "FOO < 20", columns=columns)
    message = str(info.value)
    assert "'FOO' not found" in message
    assert message.endswith("the table has 2 columns: A, V")


@pytest.mark.parametrize("reader", READERS)
def test_a_where_on_a_variable_length_column_is_a_value_error(catalog, reader):
    """read_torch raised TypeError ("only integer tensors of a single element
    can be converted to an index") where the other readers raise ValueError."""
    with pytest.raises(ValueError, match="list/VLA column 'V'"):
        READERS[reader](catalog, "V > 1 AND A > 0")
