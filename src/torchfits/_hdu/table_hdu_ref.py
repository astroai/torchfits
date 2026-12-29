"""Lazy file-backed table handle: metadata-only view with out-of-core streaming."""

from __future__ import annotations

from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Union

from .._errors import HDUNotFoundError, UnknownColumnError
from ._repr import render_html_table
from .header import Header, naxis2_row_count

if TYPE_CHECKING:
    from torch import Tensor

    from .hdu_list import _LazyFileHandle
    from .table_hdu import TableHDU


class _TableHDURefDataWrapper:
    def __init__(self, parent: "TableHDURef"):
        self._parent = parent

    def __getitem__(self, key: str) -> Any:
        return self._parent[key]

    def __contains__(self, key: str) -> bool:
        return key in self._parent.columns

    def keys(self) -> list[str]:
        return self._parent.columns


_FORWARDED_KWARGS = ("hdu", "columns", "row_slice")


def _reject_forwarded_kwargs(method: str, kwargs: Dict[str, Any]) -> None:
    for name in _FORWARDED_KWARGS:
        if name in kwargs:
            raise TypeError(
                f"{method}() got a duplicate argument {name!r}: {name} is "
                f"forwarded from this TableHDURef's projection; use select()/"
                f"head() to change the projection instead"
            )


class TableHDURef:
    def __init__(
        self,
        *,
        header: Optional[Header] = None,
        source_path: Optional[str] = None,
        source_hdu: Optional[int] = None,
        columns: Optional[List[str]] = None,
        row_slice: Optional[slice | tuple[int, int]] = None,
    ):
        # A ref built from its source alone reads the header on first use, so
        # len()/columns describe the same table read() returns.
        self._header: Optional[Header] = header
        self._source_path = source_path
        self._first_hdu = source_hdu
        # ``columns=[]`` is a request for *no* columns, not for every column:
        # the read path treats an empty projection as unset
        # (_read_schema._validate_projection_columns), so accepting one here
        # made select([]) silently return the unprojected table while
        # ``columns`` reported all of them.
        selected = tuple(columns) if columns is not None else None
        if selected is not None and not selected:
            raise ValueError(
                "columns must name at least one column; an empty list reads "
                "every column, so it cannot express the requested projection"
            )
        self._columns: Optional[tuple[str, ...]] = selected
        self._row_slice = row_slice
        # The file of the HDUList that has this HDU.
        self._opened: Optional[_LazyFileHandle] = None

    def __getstate__(self) -> dict[str, Any]:
        # Another process has no such list.
        return {**self.__dict__, "_opened": None, "_first_hdu": self._source_hdu}

    @property
    def _source_hdu(self) -> Optional[int]:
        """The number that this HDU has in its file now."""
        opened, first = self._opened, self._first_hdu
        return first if opened is None or first is None else opened.place(first)

    def _place_in(self) -> Optional[tuple[Any, int]]:
        """The file of the list, and the number of this HDU when it was opened."""
        if self._opened is None or self._first_hdu is None:
            return None
        return self._opened, self._first_hdu

    def _of_the_opened_file(self, read: Callable[[str, int], Any]) -> Any:
        """The result of *read* with the path and the number of the HDU, for the file
        that this header came from."""

        def work() -> Any:
            return read(*self._require_source())

        if self._opened is None or self._first_hdu is None:
            return work()
        return self._opened.read(self._first_hdu, work)

    def _batches(self, scan: Callable[[str, int], Iterator[Any]]) -> Iterator[Any]:
        """The batches of *scan*, for the file that this header came from.

        A scan looks after its file itself, but only from its first batch on.
        """
        begun = [self._of_the_opened_file(scan)]

        def first_batch(path: str, hdu: int) -> tuple[list[Any], Iterator[Any]]:
            batches = begun.pop() if begun else scan(path, hdu)
            return list(islice(batches, 1)), batches

        def all_batches() -> Iterator[Any]:
            first, rest = self._of_the_opened_file(first_batch)
            while first:
                yield first.pop()
            yield from rest

        return all_batches()

    def _projected(
        self,
        columns: Optional[List[str]],
        row_slice: Optional[slice | tuple[int, int]],
    ) -> "TableHDURef":
        ref = TableHDURef(
            header=self.header,
            source_path=self._source_path,
            source_hdu=self._first_hdu,
            columns=columns,
            row_slice=row_slice,
        )
        ref._opened = self._opened
        return ref

    @property
    def header(self) -> Header:
        if self._header is None:
            if self._source_path and self._source_hdu is not None:
                from .._table import ztable

                # A tile-compressed HDU: the table it stores (see HDUList).
                self._header = ztable.stored_table_header(
                    self._source_path, int(self._source_hdu)
                )
            else:
                self._header = Header()
        return self._header

    @header.setter
    def header(self, value: Header) -> None:
        self._header = value

    def _require_source(self) -> tuple[str, int]:
        if not self._source_path or self._source_hdu is None:
            raise RuntimeError("This TableHDURef is not associated with a FITS file")
        return self._source_path, int(self._source_hdu)

    @property
    def num_rows(self) -> int:
        # A header that cannot be read (file gone, HDU missing, I/O error)
        # propagates: a 0-row answer would hide it. Only a missing NAXIS2
        # means zero rows; a malformed one is a corrupt header.
        total = naxis2_row_count(self.header, self._source_path)
        if self._row_slice is None:
            return max(0, total)
        # One definition of the row window, shared with read()/iter_rows()
        # (r5c-15 dedupe). This property used to re-derive it with weaker rules:
        # a negative start became 0, a negative stop became 0 rows, step was
        # ignored and a non-2-tuple raised a raw unpacking error -- so len(ref)
        # reported 10 rows for a window read() refused, 0 for another, and 3 for
        # slice(0, 3, 2) which read() also refuses. The lazy import keeps the
        # un-windowed metadata path (which never needed _table.utils) free of
        # it; it costs ~15 ms on first use.
        from .._table.utils import _normalize_row_slice

        start_row, count = _normalize_row_slice(self._row_slice)
        start = max(0, start_row - 1)
        if total <= 0 or start >= total:
            return 0
        if count == -1:
            return total - start
        return max(0, min(int(count), total - start))

    def __len__(self) -> int:
        return self.num_rows

    @property
    def columns(self) -> list[str]:
        if self._columns is not None:
            return list(self._columns)
        return self._file_columns()

    def _file_columns(self) -> list[str]:
        """Every column of the HDU in file order, ignoring the projection."""
        # Deliberately uncached: this is a metadata walk, and the old
        # id()-keyed cache aliased stale names whenever a fresh Header landed
        # on a replaced header's id (fresh Headers share _version == 0) (r6b).
        try:
            n = int(self.header.get("TFIELDS", 0))
        except HDUNotFoundError:
            raise
        except (TypeError, ValueError):
            n = 0
        from ..fits_schema import _reader_column_name

        seen: set[str] = set()
        return [
            _reader_column_name(self.header.get(f"TTYPE{i}"), i, seen)
            for i in range(1, n + 1)
        ]

    @property
    def string_columns(self) -> List[str]:
        from ..fits_schema import string_column_names

        selected = set(self._columns) if self._columns is not None else None
        return string_column_names(self.header, selected=selected)

    @property
    def schema(self) -> Dict[str, Any]:
        from ..fits_schema import build_table_schema_dict

        return build_table_schema_dict(
            self.header,
            selected_columns=(
                list(self._columns) if self._columns is not None else None
            ),
        )

    def select(self, cols: List[str]) -> "TableHDURef":
        if not isinstance(cols, list) or not all(isinstance(c, str) for c in cols):
            raise TypeError("cols must be a list[str]")
        if not cols:
            # Refused by __init__ (an empty projection reads every column);
            # said here so the error names the call that made it.
            raise ValueError(
                "select() requires at least one column; an empty list reads "
                "every column, so it cannot express the requested projection"
            )
        return self._projected(cols, self._row_slice)

    def head(self, n: int) -> "TableHDURef":
        current_rows = self.num_rows
        keep = current_rows + n if n < 0 else min(current_rows, n)
        keep = max(0, keep)

        existing = self._row_slice
        if existing is None:
            new_slice: slice | tuple[int, int] = slice(0, keep)
        elif isinstance(existing, tuple):
            start = int(existing[0])
            new_slice = (start, start + keep)
        else:
            start = 0 if existing.start is None else int(existing.start)
            new_slice = slice(start, start + keep)

        return self._projected(
            list(self._columns) if self._columns is not None else None, new_slice
        )

    def filter(self, condition: str) -> "TableHDU":
        return self.materialize().filter(condition)

    def _is_ascii_table(self) -> bool:
        try:
            return str(self.header.get("XTENSION", "")).strip().upper() == "TABLE"
        except (AttributeError, TypeError):
            # A header object without a usable .get(); a header that cannot
            # be read raises here as it would from the read itself.
            return False

    def read(
        self,
        *,
        columns: Optional[List[str]] = None,
        row_slice: Optional[slice | tuple[int, int]] = None,
        mmap: bool = True,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        import torchfits

        if columns is None:
            columns = list(self._columns) if self._columns is not None else None
        if row_slice is None:
            row_slice = self._row_slice
        # Shared row-window normalization (r5c-15 dedupe); lazy import —
        # _table.utils pulls in the table I/O package at module import time.
        from .._table.utils import _normalize_row_slice

        start_row, num_rows = _normalize_row_slice(row_slice)
        effective_mmap = bool(mmap)
        if effective_mmap and self._is_ascii_table():
            effective_mmap = False
        read = partial(
            torchfits.read,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            mmap=effective_mmap,
            device=device,
            cache_capacity=0,
        )
        return self._of_the_opened_file(read)  # type: ignore[no-any-return]

    def materialize(self, *, mmap: bool = True, device: str = "cpu") -> "TableHDU":
        from .table_hdu import TableHDU

        data = self.read(mmap=mmap, device=device)
        return TableHDU(
            data,
            # A copy: editing the materialized table's header (NAXIS2 = 0)
            # changed this ref's num_rows too.
            header=Header(self.header),
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def iter_rows(
        self, batch_size: int = 65536, *, mmap: bool = True
    ) -> Iterator[dict[str, Any]]:
        import torchfits

        # Shared row-window normalization (r5c-15 dedupe); lazy import as in
        # read() (see note there).
        from .._table.utils import _normalize_row_slice

        start_row, num_rows = _normalize_row_slice(self._row_slice)
        effective_mmap = bool(mmap)
        if effective_mmap and self._is_ascii_table():
            effective_mmap = False

        # Lazy import: table_streaming → hdu is cyclic at module import time.
        from .._io_engine.table_streaming import stream_table as _engine_stream_table

        stream = partial(
            _engine_stream_table,
            torchfits.read_header,
            columns=list(self._columns) if self._columns is not None else None,
            start_row=start_row,
            num_rows=num_rows,
            chunk_rows=batch_size,
            mmap=effective_mmap,
        )
        yield from self._batches(stream)

    def __getitem__(self, col_name: str) -> Any:
        known = self._file_columns()
        if known and col_name not in known:
            raise UnknownColumnError.for_names(
                [col_name], known, path=self._source_path, hdu=self._source_hdu
            )
        data = self.read(columns=[col_name])
        if col_name not in data:
            raise UnknownColumnError.for_names(
                [col_name], known or None, path=self._source_path, hdu=self._source_hdu
            )
        return data[col_name]

    def get_string_column(
        self,
        name: str,
        encoding: str = "ascii",
        strip: bool = True,
        *,
        decode_errors: str = "strict",
    ) -> List[str]:
        """Decode string column *name*; see ``decode_errors`` in ``table.read``."""
        import torch

        value = self[name]
        if not isinstance(value, torch.Tensor):
            raise KeyError(f"Column '{name}' is not a tensor string column")
        if value.dtype != torch.uint8 or value.dim() != 2:
            raise TypeError(
                f"Column '{name}' is not a uint8 (rows,width) encoded string column"
            )
        from .._string_decode import DecodeSpec, decode_byte_tensor
        from ..fits_schema import text_widths

        return decode_byte_tensor(
            value,
            encoding=DecodeSpec(encoding, decode_errors),
            strip=strip,
            column=name,
            width_of_texts=text_widths(self.header, {name}).get(name),
        )

    def get_vla_column(self, name: str) -> List[Tensor]:
        value = self[name]
        if isinstance(value, list):
            return value
        raise KeyError(f"Column '{name}' is not a VLA list")

    def get_vla_lengths(self, name: str) -> List[int]:
        import torch

        values = self.get_vla_column(name)
        lengths: List[int] = []
        for item in values:
            if isinstance(item, torch.Tensor):
                lengths.append(int(item.numel()))
            elif hasattr(item, "__len__"):
                lengths.append(len(item))
            else:
                lengths.append(1)
        return lengths

    @property
    def vla_lengths(self) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for col in self.schema.get("vla_columns", []):
            try:
                out[col] = self.get_vla_lengths(col)
            except KeyError:
                # schema/data disagreement skips the column; IO errors from
                # the column read must propagate (r6b).
                continue
        return out

    @property
    def data(self) -> _TableHDURefDataWrapper:
        return _TableHDURefDataWrapper(self)

    def to_arrow(self, **kwargs: Any) -> Any:
        """Return this projection as a pyarrow Table via ``torchfits.table.read``.

        ``hdu``, ``columns``, and ``row_slice`` are forwarded from this
        TableHDURef and MUST NOT be passed here — a duplicate raises
        ``TypeError`` naming it. Narrow the projection with :meth:`select` or
        :meth:`head`; every other keyword is forwarded verbatim.
        """
        _reject_forwarded_kwargs("to_arrow", kwargs)
        import torchfits

        read = partial(
            torchfits.table.read,
            columns=list(self._columns) if self._columns is not None else None,
            row_slice=self._row_slice,
            **kwargs,
        )
        return self._of_the_opened_file(read)

    def scan_arrow(self, **kwargs: Any) -> Any:
        """Yield this projection as Arrow batches via ``torchfits.table.scan``.

        ``hdu``, ``columns``, and ``row_slice`` are forwarded from this
        TableHDURef and MUST NOT be passed here — a duplicate raises
        ``TypeError`` naming it. Narrow the projection with :meth:`select` or
        :meth:`head`; every other keyword is forwarded verbatim.
        """
        _reject_forwarded_kwargs("scan_arrow", kwargs)
        import torchfits

        scan = partial(
            torchfits.table.scan,
            columns=list(self._columns) if self._columns is not None else None,
            row_slice=self._row_slice,
            **kwargs,
        )
        return self._batches(scan)

    def reader_arrow(self, **kwargs: Any) -> Any:
        """Return this projection as a batch reader via ``torchfits.table.reader``.

        ``hdu``, ``columns``, and ``row_slice`` are forwarded from this
        TableHDURef and MUST NOT be passed here — a duplicate raises
        ``TypeError`` naming it. Narrow the projection with :meth:`select` or
        :meth:`head`; every other keyword is forwarded verbatim.
        """
        _reject_forwarded_kwargs("reader_arrow", kwargs)
        import torchfits

        reader = partial(
            torchfits.table.reader,
            columns=list(self._columns) if self._columns is not None else None,
            row_slice=self._row_slice,
            **kwargs,
        )
        return self._of_the_opened_file(reader)

    def _refresh_file_view(self, columns: Optional[List[str]] = None) -> "TableHDURef":
        import torchfits
        import torchfits._C as cpp
        from .._io_engine.caches import invalidate_path_caches
        from .._io_engine.paths import guard_fits_path

        path, hdu = self._require_source()
        guard_fits_path(path)
        # Fresh open after mutation/os.replace: drop Python LRUs and SharedReadMeta
        # (C++ handle-pool invalidate is a no-op after Option A).
        invalidate_path_caches(path)
        cpp.clear_shared_read_meta_cache()
        # Typed cards with LONGSTRN chains reassembled; cpp.read_header gives
        # raw value strings (TFIELDS = '4').
        header = torchfits.read_header(path, hdu)
        ref = TableHDURef(
            header=header, source_path=path, source_hdu=self._first_hdu, columns=columns
        )
        ref._opened = self._opened
        return ref

    def append_rows_file(self, rows: Dict[str, Any]) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.append_rows(path, rows, hdu=hdu)
        return self._refresh_file_view()

    def insert_column_file(
        self,
        name: str,
        values: Any,
        *,
        index: Optional[int] = None,
        format: Optional[str] = None,
        unit: Optional[str] = None,
        dim: Optional[str] = None,
        tnull: Optional[Any] = None,
        tscal: Optional[float] = None,
        tzero: Optional[float] = None,
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        view = self.columns
        if index is not None and (
            not isinstance(index, int) or index < 0 or index > len(view)
        ):
            raise ValueError(f"index must be in [0, {len(view)}]")
        # ``index`` is a position in this view; the file may hold more
        # columns than a select()ed view, so resolve it to a file position.
        file_columns = self._file_columns()
        if index is None:
            file_index = len(file_columns)
        elif index < len(view):
            file_index = file_columns.index(view[index])
        else:
            file_index = file_columns.index(view[-1]) + 1 if view else 0

        torchfits.table.insert_column(
            path,
            name,
            values,
            hdu=hdu,
            index=file_index,
            format=format,
            unit=unit,
            dim=dim,
            tnull=tnull,
            tscal=tscal,
            tzero=tzero,
        )
        new_view = list(view)
        new_view.insert(len(view) if index is None else index, name)
        return self._refresh_file_view(new_view if self._columns is not None else None)

    def replace_column_file(
        self,
        name: str,
        values: Any,
        *,
        format: Optional[str] = None,
        unit: Optional[str] = None,
        dim: Optional[str] = None,
        tnull: Optional[Any] = None,
        tscal: Optional[float] = None,
        tzero: Optional[float] = None,
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.replace_column(
            path,
            name,
            values,
            hdu=hdu,
            format=format,
            unit=unit,
            dim=dim,
            tnull=tnull,
            tscal=tscal,
            tzero=tzero,
        )
        return self._refresh_file_view(
            list(self._columns) if self._columns is not None else None
        )

    def insert_rows_file(self, rows: Dict[str, Any], *, row: int) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.insert_rows(path, rows, row=row, hdu=hdu)
        return self._refresh_file_view()

    def delete_rows_file(
        self, row_slice: Union[int, slice, tuple[int, int]]
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.delete_rows(path, row_slice, hdu=hdu)
        return self._refresh_file_view()

    def update_rows_file(
        self,
        rows: Dict[str, Any],
        row_slice: Union[slice, tuple[int, int]],
        *,
        mmap: Union[bool, str] = "auto",
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.update_rows(path, rows, row_slice=row_slice, hdu=hdu, mmap=mmap)
        return self._refresh_file_view()

    def rename_columns_file(self, mapping: Dict[str, str]) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.rename_columns(path, mapping, hdu=hdu)
        return self._refresh_file_view()

    def drop_columns_file(self, columns: List[str]) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.drop_columns(path, columns, hdu=hdu)
        return self._refresh_file_view()

    def __repr__(self) -> str:
        name = self.header.get("EXTNAME", "TABLE")
        return f"TableHDURef(name='{name}', rows={self.num_rows}, cols={len(self.columns)})"

    def _repr_html_(self) -> str:
        return render_html_table(
            "TableHDURef",
            ["Name", "Rows", "Columns"],
            [[self.header.get("EXTNAME", "TABLE"), self.num_rows, len(self.columns)]],
        )
