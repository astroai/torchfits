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

VOTABLE_NS = "http://www.ivoa.net/xml/VOTable/v1.3"

# XML 1.0 cannot carry these characters at all, escaped or not.
_XML_INVALID = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


def _xml_text(value: str) -> str:
    value = _XML_INVALID.sub("�", value)
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _xml_attr(value: str) -> str:
    return _xml_text(value).replace('"', "&quot;")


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


def _identity_scale(meta: Any) -> bool:
    """True when a column's stored integers are its values (no TSCAL/TZERO,
    or the identity 1 / 0)."""
    try:
        scale = float(meta.get(b"fits_tscal", b"1"))
        zero = float(meta.get(b"fits_tzero", b"0"))
    except ValueError:
        return False
    return scale == 1.0 and zero == 0.0


class _Field:
    """How one column is declared and how its cells are written."""

    def __init__(self, pa: Any, field: Any) -> None:
        self.name = str(field.name)
        typ = field.type
        dims: list[str] = []
        while (
            pa.types.is_fixed_size_list(typ)
            or pa.types.is_list(typ)
            or (pa.types.is_large_list(typ))
        ):
            if pa.types.is_fixed_size_list(typ):
                dims.append(str(typ.list_size))
            else:
                dims.append("*")
            typ = typ.value_type
        self.array = bool(dims)
        self.datatype = _scalar_datatype(pa, typ, self.name)
        self.time = pa.types.is_timestamp(typ) or pa.types.is_date(typ)
        self.text = self.datatype == "char"
        self.uint64 = pa.types.is_uint64(typ)
        # Arrow nests the outermost axis first; VOTable lists the fastest
        # (innermost) axis first, as FITS TDIM does.
        sizes = list(reversed(dims))
        if self.text and not self.time:
            if self.array:
                raise TypeError(
                    f"column {self.name!r}: arrays of strings have no VOTable "
                    "TABLEDATA form here; select other columns or convert to "
                    "parquet or arrow"
                )
            sizes = ["*"]
        elif self.time:
            if self.array:
                raise TypeError(
                    f"column {self.name!r}: arrays of times have no VOTable form"
                )
            sizes = ["*"]
        # Only the last (slowest) axis of a VOTable array may be variable.
        if "*" in sizes[:-1]:
            raise TypeError(
                f"column {self.name!r}: a variable-length axis must be the "
                "outermost one in VOTable"
            )
        meta = field.metadata or {}
        tdim = meta.get(b"fits_tdim")
        if tdim and len(sizes) == 1 and sizes[0] != "*":
            # A flat FITS vector whose TDIMn gives its cell shape: declare the
            # shape (both list the fastest axis first) when it accounts for
            # every element.
            axes = [
                a.strip()
                for a in tdim.decode("ascii", "replace").strip("() ").split(",")
            ]
            if all(a.isdigit() for a in axes) and math.prod(map(int, axes)) == int(
                sizes[0]
            ):
                sizes = axes
        self.arraysize = "x".join(sizes) if sizes else None
        unit = meta.get(b"fits_tunit") or meta.get(b"unit")
        self.unit = unit.decode("utf-8", "replace").strip() if unit else None
        # An empty cell is a null scalar, but an array element has no empty
        # form: integer arrays declare a sentinel in <VALUES null=...> -- the
        # column's FITS TNULL, when the values are its stored integers (no
        # TSCAL/TZERO) -- and booleans use VOTable's '?'.
        self.null: Optional[str] = None
        tnull = meta.get(b"fits_tnull")
        if (
            self.array
            and self.datatype in ("unsignedByte", "short", "int", "long")
            and tnull is not None
            and _identity_scale(meta)
        ):
            text = tnull.decode("ascii", "replace").strip()
            if re.fullmatch(r"[+-]?[0-9]+", text):
                self.null = str(int(text))

    def declaration(self) -> str:
        attrs = [f'name="{_xml_attr(self.name)}"', f'datatype="{self.datatype}"']
        if self.arraysize:
            attrs.append(f'arraysize="{self.arraysize}"')
        if self.time:
            attrs.append('xtype="timestamp"')
        if self.unit:
            attrs.append(f'unit="{_xml_attr(self.unit)}"')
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


def write_batches(
    out: TextIO,
    schema: Any,
    batches: Iterable[Any],
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> int:
    """Write a VOTable of *schema* holding *batches* to *out*; return the rows."""
    import pyarrow as pa

    fields = [_Field(pa, field) for field in schema]
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write(f'<VOTABLE version="1.4" xmlns="{VOTABLE_NS}">\n')
    out.write('<RESOURCE type="results">\n')
    table_attr = f' name="{_xml_attr(name)}"' if name else ""
    out.write(f"<TABLE{table_attr}>\n")
    if description:
        out.write(f"<DESCRIPTION>{_xml_text(description)}</DESCRIPTION>\n")
    for field in fields:
        out.write(field.declaration() + "\n")
    out.write("<DATA><TABLEDATA>\n")
    rows = 0
    for batch in batches:
        columns = [batch.column(i).to_pylist() for i in range(batch.num_columns)]
        lines = []
        for row in zip(*columns):
            cells = "".join(f.cell(v) for f, v in zip(fields, row))
            lines.append(f"<TR>{cells}</TR>\n")
        out.write("".join(lines))
        rows += batch.num_rows
    out.write("</TABLEDATA></DATA>\n</TABLE>\n</RESOURCE>\n</VOTABLE>\n")
    return rows
