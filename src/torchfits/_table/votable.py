"""A streaming VOTable 1.4 writer (``TABLEDATA`` serialization).

Arrow record batches become ``<TR>`` rows one batch at a time, so a table
larger than memory converts in bounded memory. Each Arrow type maps to the
VOTable ``datatype`` that holds it exactly; FITS units (``TUNITn``, carried as
``fits_tunit`` field metadata) become ``unit=`` attributes and ``TDIMn`` cell
shapes become ``arraysize``. Nulls are empty cells, as VOTable 1.3+ defines
them for every datatype; float NaN is written ``NaN``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Optional, TextIO
from xml.sax.saxutils import escape, quoteattr

VOTABLE_NS = "http://www.ivoa.net/xml/VOTable/v1.3"

# XML 1.0 cannot carry these characters at all, escaped or not.
_XML_INVALID = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _xml_text(value: str) -> str:
    return escape(_XML_INVALID.sub("\ufffd", value))


def _xml_attr(value: str) -> str:
    """*value* as a quoted XML attribute (quotes included)."""
    return quoteattr(_XML_INVALID.sub("\ufffd", value))


def _scalar_datatype(pa: Any, typ: Any, name: str) -> str:
    """The VOTable datatype holding Arrow scalar type *typ* exactly."""
    t = pa.types
    if t.is_boolean(typ):
        return "boolean"
    if t.is_uint8(typ):
        return "unsignedByte"
    if t.is_int8(typ) or t.is_int16(typ):
        return "short"
    if t.is_uint16(typ) or t.is_int32(typ):
        return "int"
    if t.is_uint32(typ) or t.is_int64(typ):
        return "long"
    if t.is_uint64(typ):
        # VOTable has no unsigned 64-bit type; values past 2**63 - 1 are
        # refused when they occur (see _cell).
        return "long"
    if t.is_float16(typ) or t.is_float32(typ):
        return "float"
    if t.is_float64(typ):
        return "double"
    if t.is_string(typ) or t.is_large_string(typ):
        return "char"
    if t.is_timestamp(typ) or t.is_date(typ):
        return "char"  # ISO 8601 text, xtype="timestamp"
    raise TypeError(
        f"column {name!r}: Arrow type {typ} has no VOTable datatype; select "
        "other columns or convert to parquet or arrow"
    )


class _Field:
    """How one column is declared and how its cells are written."""

    def __init__(self, pa: Any, field: Any) -> None:
        self.name = str(field.name)
        typ = field.type
        dims: list[str] = []
        while True:
            if pa.types.is_fixed_size_list(typ):
                dims.append(str(typ.list_size))
            elif pa.types.is_list(typ) or pa.types.is_large_list(typ):
                dims.append("*")
            else:
                break
            typ = typ.value_type
        self.array = bool(dims)
        self.datatype = _scalar_datatype(pa, typ, self.name)
        self.time = pa.types.is_timestamp(typ) or pa.types.is_date(typ)
        self.text = self.datatype == "char"
        self.uint64 = pa.types.is_uint64(typ)
        # Arrow nests the outermost axis first; VOTable lists the fastest
        # (innermost) axis first, as FITS TDIM does.
        sizes = list(reversed(dims))
        if self.text:  # strings and ISO 8601 times: one char array per cell
            if self.array:
                what = "times" if self.time else "strings"
                raise TypeError(
                    f"column {self.name!r}: arrays of {what} have no VOTable "
                    "TABLEDATA form; select other columns or convert to "
                    "parquet or arrow"
                )
            sizes = ["*"]
        # Only the last (slowest) axis of a VOTable array may be variable.
        if "*" in sizes[:-1]:
            raise TypeError(
                f"column {self.name!r}: a variable-length axis must be the "
                "outermost one in VOTable"
            )
        meta = field.metadata or {}
        if len(sizes) == 1 and sizes[0] != "*":
            # A flat FITS vector whose TDIMn gives its cell shape (VOTable,
            # like TDIM, lists the fastest axis first).
            from ._cell_shape import cell_shape_from_tdim

            tdim = meta.get(b"fits_tdim")
            shape = cell_shape_from_tdim(
                tdim.decode("ascii", "replace") if tdim else None, int(sizes[0])
            )
            if shape is not None:
                sizes = [str(n) for n in reversed(shape)]
        self.arraysize = "x".join(sizes) if sizes else None
        unit = meta.get(b"fits_tunit") or meta.get(b"unit")
        self.unit = unit.decode("utf-8", "replace").strip() if unit else None
        # An empty cell is a null scalar, but an array element has no empty
        # form: integer arrays declare a sentinel in <VALUES null=...> -- the
        # column's FITS TNULL, when the values are its stored integers (no
        # TSCAL/TZERO) -- and booleans use VOTable's '?'.
        self.null: Optional[str] = None
        if self.array and self.datatype in ("unsignedByte", "short", "int", "long"):
            from ..fits_schema import decoded_tnull

            def text(key: bytes) -> Optional[str]:
                raw = meta.get(key)
                return raw.decode("ascii", "replace") if raw is not None else None

            null = decoded_tnull(
                text(b"fits_tnull"),
                text(b"fits_tform"),
                text(b"fits_tscal"),
                text(b"fits_tzero"),
            )
            if isinstance(null, int):  # NaN: a scaled column, no integer null
                self.null = str(null)

    def declaration(self) -> str:
        attrs = [f"name={_xml_attr(self.name)}", f'datatype="{self.datatype}"']
        if self.arraysize:
            attrs.append(f'arraysize="{self.arraysize}"')
        if self.time:
            attrs.append('xtype="timestamp"')
        if self.unit:
            attrs.append(f"unit={_xml_attr(self.unit)}")
        if self.null is not None:
            return f'<FIELD {" ".join(attrs)}><VALUES null="{self.null}"/></FIELD>'
        return f"<FIELD {' '.join(attrs)}/>"

    def number(self, value: Any) -> str:
        if value is None:
            if self.datatype in ("float", "double"):
                return "NaN"
            if self.datatype == "boolean":
                return "?"
            if self.null is not None:
                return self.null
            raise ValueError(
                f"column {self.name!r}: a null array element of an integer "
                "column has no VOTable form without a TNULL sentinel; fill it "
                "or select other columns"
            )
        if isinstance(value, bool):
            return "T" if value else "F"
        if isinstance(value, float):
            if math.isnan(value):
                return "NaN"
            if math.isinf(value):
                return "+Inf" if value > 0 else "-Inf"
            # float32 cells print their shortest float32 form, not the
            # 17 digits of the double they arrive as.
            if self.datatype == "float":
                import numpy as np

                return str(np.float32(value))
            return repr(value)
        if self.uint64 and value > 2**63 - 1:
            raise ValueError(
                f"column {self.name!r}: {value} does not fit VOTable's 64-bit "
                "signed 'long'"
            )
        return str(value)

    def cell(self, value: Any) -> str:
        if value is None:
            return "<TD/>"
        if self.time:
            text = value.isoformat() if hasattr(value, "isoformat") else str(value)
            return f"<TD>{_xml_text(text)}</TD>"
        if self.text:
            return f"<TD>{_xml_text(str(value))}</TD>"
        if self.array:
            flat: list[Any] = []
            stack = [value]
            while stack:
                item = stack.pop()
                if isinstance(item, list):
                    stack.extend(reversed(item))
                else:
                    flat.append(item)
            return f"<TD>{' '.join(self.number(v) for v in flat)}</TD>"
        return f"<TD>{self.number(value)}</TD>"

    # -- whole-column formatting ------------------------------------------

    def column_cells(self, pa: Any, column: Any) -> list[str]:
        """The ``<TD>`` cells of one Arrow column, one string per row.

        Numeric and boolean columns -- scalar or fixed-size vectors -- are
        formatted by numpy in one pass per column; strings, times and
        variable-length cells go through :meth:`cell` value by value.
        """
        import numpy as np

        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        if self.text or self.arraysize and "*" in self.arraysize:
            return [self.cell(v) for v in column.to_pylist()]
        rows = len(column)

        def nulls(array: Any) -> Any:
            return np.asarray(array.is_null().to_numpy(zero_copy_only=False))

        cell_null = nulls(column)
        values = column
        level_nulls = []
        while pa.types.is_fixed_size_list(values.type):
            # The child slots of this slice, null cells included (flatten()
            # drops a null cell's slots, which shifts every later row).
            size = int(values.type.list_size)
            level_nulls.append(nulls(values))
            values = values.values.slice(values.offset * size, len(values) * size)
        width = len(values) // rows if rows else 1
        # A null cell's slots are unspecified: they become nulls too.
        elem_null = nulls(values)
        for mask in level_nulls:
            if mask.any():
                elem_null = elem_null | np.repeat(mask, len(values) // len(mask))
        if pa.types.is_boolean(values.type):
            raw = np.asarray(values.fill_null(False).to_numpy(zero_copy_only=False))
            text = np.where(raw, "T", "F").astype(object)
        else:
            text = self._numbers(pa, values.fill_null(0))
        if elem_null.any():
            text[elem_null] = self._null_text()
        text = text.reshape(rows, width)
        cells = ["<TD>" + " ".join(row) + "</TD>" for row in text.tolist()]
        if width == 1 and cell_null.any():
            for i in np.flatnonzero(cell_null):
                cells[i] = "<TD/>"
        return cells

    def _numbers(self, pa: Any, values: Any) -> Any:
        """Arrow numbers *values* as an object array of VOTable number text.

        Arrow prints each value's shortest form at its own precision (float32
        cells are not padded to 17 digits), several times faster than numpy.
        """
        import numpy as np
        import pyarrow.compute as pc

        if self.uint64 and len(values):
            top = pc.max(values).as_py()
            if top is not None and top > 2**63 - 1:
                raise ValueError(
                    f"column {self.name!r}: {top} does not fit VOTable's 64-bit "
                    "signed 'long'"
                )
        text = np.asarray(
            pc.cast(values, pa.string()).to_numpy(zero_copy_only=False), dtype=object
        )
        if pa.types.is_floating(values.type):
            raw = np.asarray(values.to_numpy(zero_copy_only=False))
            text[np.isnan(raw)] = "NaN"
            text[np.isposinf(raw)] = "+Inf"
            text[np.isneginf(raw)] = "-Inf"
        return text

    def _null_text(self) -> str:
        """How a null array element (or null scalar number) is written."""
        if self.datatype in ("float", "double"):
            return "NaN"
        if self.datatype == "boolean":
            return "?"
        if self.null is not None:
            return self.null
        if not self.array:
            return ""  # a scalar null: the cell is emptied by column_cells
        raise ValueError(
            f"column {self.name!r}: a null array element of an integer "
            "column has no VOTable form without a TNULL sentinel; fill it "
            "or select other columns"
        )


def write_batches(
    out: TextIO,
    schema: Any,
    batches: Iterable[Any],
    *,
    name: Optional[str] = None,
) -> None:
    """Write a VOTable of *schema* holding *batches* to *out*.

    Every column is checked (a type VOTable cannot hold raises) before the
    first byte is written.
    """
    import pyarrow as pa

    fields = [_Field(pa, field) for field in schema]
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write(f'<VOTABLE version="1.4" xmlns="{VOTABLE_NS}">\n')
    out.write('<RESOURCE type="results">\n')
    table_attr = f" name={_xml_attr(name)}" if name else ""
    out.write(f"<TABLE{table_attr}>\n")
    for field in fields:
        out.write(field.declaration() + "\n")
    out.write("<DATA><TABLEDATA>\n")
    for batch in batches:
        columns = [
            field.column_cells(pa, batch.column(i)) for i, field in enumerate(fields)
        ]
        out.write("".join(f"<TR>{''.join(row)}</TR>\n" for row in zip(*columns)))
    out.write("</TABLEDATA></DATA>\n</TABLE>\n</RESOURCE>\n</VOTABLE>\n")
