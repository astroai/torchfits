"""HDU container: ordered list of HDUs with file-level operations."""

from __future__ import annotations

import operator
import os
import threading
from dataclasses import dataclass
from collections.abc import Callable, Iterator
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING, Any, List, Optional, Type, TypeVar, Union, cast

from torchfits._io_engine.paths import (
    guard_fits_path,
    is_cfitsio_network_url,
    local_read_path,
)

from .._errors import FITSFileNotFoundError, HDUNotFoundError
from .._fits_structure import BINARY_TABLE_XTENSIONS
from .._io_engine.one_version import File, file_of, one_version
from ._repr import render_html_table
from .header import Header, merge_inherited

if TYPE_CHECKING:
    from .table_hdu import TableHDU
    from .table_hdu_ref import TableHDURef
    from .tensor_hdu import TensorHDU

T = TypeVar("T")

# The tensor-backed HDU classes are resolved on first use: ``TableHDU`` imports
# torch, and ``torchfits.open`` on a header must not.  ``TensorHDU``/``TableHDURef``
# are lazy by design and cheap to import, but they live behind the same door so
# the dispatch here stays uniform.
_HDU_MODULES: dict[str, tuple[str, str]] = {
    "TableHDU": (".table_hdu", "TableHDU"),
    "TableHDURef": (".table_hdu_ref", "TableHDURef"),
    "TensorHDU": (".tensor_hdu", "TensorHDU"),
}
_HDU_CLASSES: dict[str, Any] = {}


def _hdu_class(name: str) -> Any:
    """Return an HDU class, importing its module only when first needed."""
    cached = _HDU_CLASSES.get(name)
    if cached is None:
        module_name, attr = _HDU_MODULES[name]
        cached = getattr(import_module(module_name, __package__), attr)
        _HDU_CLASSES[name] = cached
    return cached


def _table_hdu_types() -> tuple[Any, Any]:
    """``(TableHDU, TableHDURef)`` for isinstance dispatch."""
    return _hdu_class("TableHDU"), _hdu_class("TableHDURef")


@dataclass(frozen=True)
class _HDUInfo:
    index: int
    type: str
    header: Any


class _LazyFileHandle:
    """Open the tensor-backed reader on first data access.

    ``torchfits.open`` reads headers through ``torchfits._core``, so a
    header-only open never imports the data extension ``torchfits._C``.  The
    first HDU that touches its data opens
    the extension once and every file-backed HDU in the list shares it; closing
    the HDUList closes it if it was ever opened.

    *file* is the one that the headers of the list, *headers*, came from.
    """

    def __init__(self, path: str, file: Optional[File], headers: list[tuple[str, str]]):
        self._path = path
        self._handle: Any = None
        self._lock = threading.Lock()
        # None for a URL, and once this process has changed the file.
        self.file = file
        self._headers = [hash(header) for header in headers]

    def get(self) -> Any:
        with self._lock:
            if self._handle is None:
                import torchfits._C as cpp

                self._handle = self.read(
                    None, partial(cpp.open_fits_file, self._path, "r")
                )
            return self._handle

    def read(self, hdu: Optional[int], work: Callable[[], T]) -> T:
        """The result of *work*, which reads *hdu* (None: any HDU) by the path.

        Another program can have replaced the file since the list was opened.
        The data of the new one belong to the header in the list only if they
        still have the same header.
        """
        if self.file is None:
            return work()

        def checked() -> T:
            self._check(hdu)
            return work()

        return one_version(self._path, checked)

    def _check(self, hdu: Optional[int]) -> None:
        opened, now = self.file, file_of(self._path)
        if opened is None or now is None or now[:2] == opened[:2]:
            return  # the same file, perhaps changed in place, or no file
        from torchfits import _core_api as core

        headers = [hash(header) for header in core.read_hdu_listing(self._path)]
        if headers == self._headers:
            self.file = now
        elif hdu is None or headers[hdu : hdu + 1] != self._headers[hdu : hdu + 1]:
            raise RuntimeError(
                f"{self._path}: the file was replaced on disk after it was opened, "
                "and the new one has other headers; open it again"
            )

    def close(self) -> None:
        with self._lock:
            handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()


def _image_format(hdu: Any) -> str:
    """dtype, plus the codec of a tile-compressed image: ``float32 (RICE_1)``."""
    dtype = str(hdu._get_dtype_str())
    compression = getattr(hdu, "_compression", None)
    codec = compression() if callable(compression) else None
    return f"{dtype} ({codec})" if codec else dtype


def _display_name(idx: int, hdu: Any) -> str:
    """The ``info()`` name: ``EXTNAME``, else ``PRIMARY`` for HDU 0 and blank
    for an unnamed extension (as astropy's ``info()``)."""
    name = hdu.header.get("EXTNAME")
    if name is not None:
        return str(name)
    return "PRIMARY" if idx == 0 else ""


class HDUList:
    def __init__(
        self, hdus: Optional[List[Union[TensorHDU, TableHDU, TableHDURef]]] = None
    ):
        self._hdus: List[Union[TensorHDU, TableHDU, TableHDURef]] = hdus or []
        self._file_handle: Any = None
        self._lazy_handle: Any = None
        self._source_path: Optional[str] = None
        self._registry_key: Optional[str] = None

    @classmethod
    def fromfile(
        cls, path: str, mode: str = "r", *, inherit: bool = False
    ) -> "HDUList":
        if not path or not isinstance(path, str):
            raise ValueError("Path must be a non-empty string")

        if mode != "r":
            raise ValueError(
                f"HDUList supports mode='r' only; got {mode!r}. Edit header "
                "keywords in place with torchfits.update_header(path, "
                "{'KEY': value}, hdu=...); change HDUs with "
                "torchfits.insert_hdu / replace_hdu / delete_hdu, or write "
                "modified HDUs with hdul.write(path, overwrite=True)."
            )

        path = guard_fits_path(path)
        # Network URLs are opened by CFITSIO; only local paths need exists().
        if (
            mode == "r"
            and not is_cfitsio_network_url(path)
            and not os.path.exists(local_read_path(path))
        ):
            raise FITSFileNotFoundError(f"FITS file not found: {path}")

        hdul = cls()
        hdul._source_path = path

        try:
            # Headers come from the torch-free core. Importing ``torchfits._C``
            # here would preload PyTorch (~1 s) just to list HDUs; the handle
            # is opened lazily by the first HDU that touches its data.
            from torchfits import _core_api as core
            from torchfits.header_parser import fast_parse_header_cards

            from torchfits._table.ztable import uncompressed_header_text

            file, listing = one_version(
                path, lambda: (file_of(path), core.read_hdu_listing(path))
            )
            lazy = _LazyFileHandle(path, file, listing)
            hdul._lazy_handle = lazy

            hdu_infos = [
                _HDUInfo(
                    index=i,
                    type=hdu_type,
                    # Parse the header string so keyword values keep their FITS
                    # types (NAXIS is an int, not "2"), matching read_header.
                    # A tile-compressed table (ZTABLE) is described by the
                    # header of the table it stores, as funpack restores it.
                    header=fast_parse_header_cards(
                        uncompressed_header_text(header_text)
                        if hdu_type == "BINARY_TABLE" and "ZTABLE  =" in header_text
                        else header_text
                    ),
                )
                for i, (hdu_type, header_text) in enumerate(listing)
            ]

            from .._io_engine.caches import _register_open_hdulist

            _register_open_hdulist(path, lazy, hdul)

            primary_header: Header | None = None
            for info in hdu_infos:
                i = info.index
                # fast_parse_header_cards has joined the LONGSTRN chains, as
                # for read_header: another pass would fuse a malformed orphan
                # CONTINUE card into the card before it.
                header = Header(info.header)
                if inherit and i > 0:
                    if primary_header is None:
                        primary_header = Header(hdu_infos[0].header)
                    header = merge_inherited(primary_header, header)

                hdu_type = info.type

                if hdu_type == "IMAGE":
                    hdu: Any = _hdu_class("TensorHDU")(
                        header=header,
                        hdu_index=i,
                        source_path=path,
                        lazy_handle=lazy,
                    )
                elif hdu_type == "RANDOM_GROUPS":
                    from .groups import GroupsHDU

                    hdu = GroupsHDU(header=header, source_path=path)
                    hdu._opened = lazy
                elif hdu_type in ["ASCII_TABLE", "BINARY_TABLE"]:
                    hdu = _hdu_class("TableHDURef")(
                        header=header, source_path=path, source_hdu=i
                    )
                    hdu._opened = lazy
                else:
                    hdu = _hdu_class("TensorHDU")(header=header)

                hdul._hdus.append(hdu)

            return hdul

        except Exception as e:
            # Translation boundary: every open failure is reported as the
            # documented RuntimeError naming the file.
            from .._io_engine._hdu_lookup import format_error

            problem = format_error(path)
            if problem is not None:
                raise problem from e
            raise RuntimeError(f"Failed to open FITS file '{path}': {str(e)}") from e

    def __len__(self) -> int:
        return len(self._hdus)

    def __iter__(self) -> Iterator[TensorHDU | TableHDU | TableHDURef]:
        # Explicit so type checkers see an iterable (the sequence protocol
        # through __getitem__ worked at runtime only).
        return iter(list(self._hdus))

    def _index_of_name(self, name: str) -> Optional[int]:
        """First HDU whose EXTNAME (else HDUNAME) matches *name*, like CFITSIO.

        Same rule as ``read(path, hdu=name)`` (``fits_movnam_hdu``): the match
        is case-insensitive and surrounding blanks are ignored. Scanned
        live (a few header.get calls per lookup): a cached name index went
        stale as soon as a caller renamed EXTNAME on a live header, and HDU
        counts are tiny.
        """
        wanted = name.strip().upper()
        for i, hdu in enumerate(self._hdus):
            for keyword in ("EXTNAME", "HDUNAME"):
                value = hdu.header.get(keyword)
                if isinstance(value, str) and value.strip().upper() == wanted:
                    return i
        return None

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return self._index_of_name(key) is not None
        return any(key is hdu for hdu in self._hdus)

    def __getitem__(
        self, key: Union[int, str]
    ) -> Union[TensorHDU, TableHDU, TableHDURef]:
        if isinstance(key, str):
            index = self._index_of_name(key)
            if index is None:
                raise self._not_found(key)
            return self._hdus[index]

        try:
            position = operator.index(key)
        except TypeError:
            raise TypeError(
                f"HDUList indices must be int or EXTNAME str; got {type(key).__name__}"
            ) from None
        try:
            # Negative indices count from the end, as for any Python sequence.
            return self._hdus[position]
        except IndexError:
            raise self._not_found(position) from None

    def _not_found(self, key: Union[int, str]) -> HDUNotFoundError:
        where = self._source_path if self._source_path else "this HDUList"
        return HDUNotFoundError.for_request(
            where, key, len(self._hdus), negative_ok=True
        )

    def __enter__(self) -> HDUList:
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Any,
    ) -> None:
        self.close()

    def close(self) -> None:
        target = self._file_handle or self._lazy_handle
        if target:
            # Unregister before closing so the registry doesn't hold a stale
            # entry. The removal itself runs under the registry lock:
            # an unlocked read-modify-write here lost concurrent registrations.
            try:
                from .._io_engine.caches import _unregister_open_hdulist

                _unregister_open_hdulist(self._registry_key, target)
                self._registry_key = None
            except Exception:
                pass  # cleanup only: the handle must still be closed below
            try:
                target.close()
            finally:
                self._file_handle = None
                self._lazy_handle = None
        for hdu in self._hdus:
            if isinstance(hdu, _hdu_class("TensorHDU")):
                hdu.mark_closed()

    def write(self, path: str, overwrite: bool = False) -> None:
        """Write every HDU to *path*; same contract as ``torchfits.write``.

        Raises FileExistsError when *path* exists and ``overwrite`` is False;
        the file is written to a temporary name and published atomically.
        """
        from .._io_engine.write_api import write

        write(path, self, overwrite=overwrite)

    def append(self, hdu: Union[TensorHDU, TableHDU]) -> None:
        self._hdus.append(hdu)

    def validate(self) -> bool:
        """Whether every HDU in this list can still be read.

        A file-backed HDU is checked by actually reaching its data: one whose
        handle has been detached (``close()`` / ``TensorHDU.mark_closed()``),
        or whose source file has gone away, is not valid. An HDU holding its
        data in memory, or one with nothing to read, is checked on its header
        alone.
        """
        tensor_hdu_type = _hdu_class("TensorHDU")
        table_hdu_type, table_ref_type = _table_hdu_types()
        try:
            for hdu in self._hdus:
                if not hdu.header:
                    return False

                if isinstance(hdu, tensor_hdu_type):
                    if hdu._data is not None:
                        _ = hdu._data.shape
                        _ = hdu._data.dtype
                    elif hdu._file_handle is not None or hdu._lazy_handle is not None:
                        # A lazy handle opens here; a detached one raises.
                        _ = hdu.data.shape
                        _ = hdu.data.dtype
                    elif hdu._source_path:
                        # File-backed with no handle left: mark_closed() ran.
                        return False
                elif isinstance(hdu, (table_hdu_type, table_ref_type)):
                    _ = hdu.columns
                    _ = hdu.num_rows
                    if isinstance(hdu, table_ref_type) and hdu._source_path:
                        # One row: the cheapest read that still opens the file
                        # and parses the HDU. A file-backed table HDU is always
                        # a TableHDURef, which the TableHDU-only isinstance
                        # check skipped, so nothing about a table was ever
                        # validated.
                        hdu.read(row_slice=slice(0, 1))
                elif type(hdu).__name__ == "GroupsHDU":
                    from .groups import GroupsHDU

                    groups = cast(GroupsHDU, hdu)
                    if groups._data is not None or not groups._source_path:
                        continue
                    # Unread random groups: the data is decoded from the
                    # source file on first use, so the file must still open.
                    with open(local_read_path(groups._source_path), "rb"):
                        pass

            return True
        except Exception:
            # A validity predicate: any failure to read the file means "not
            # valid", which is the answer this method exists to give.
            return False

    @staticmethod
    def _is_table_hdu(hdu: Any) -> bool:
        """Table test that does not import the tensor-backed HDU classes.

        ``isinstance(hdu, TableHDU)`` loads ``table_hdu``, which imports
        torch; ``hdul.info()`` is a header-only operation and must stay
        torch-free. The class name covers in-memory tables, the header covers
        file-backed ones.
        """
        name = type(hdu).__name__
        if name in {"TableHDU", "TableHDURef"}:
            return True
        if name == "TensorHDU":
            # Compressed images live in a BINTABLE but are images to the user.
            return False
        xtension = str(hdu.header.get("XTENSION", "")).strip().upper()
        return xtension == "TABLE" or xtension in BINARY_TABLE_XTENSIONS

    def info(self, output: Any = None) -> None:
        summary = self._get_summary()
        if output is None:
            print(summary)
        else:
            output.write(summary + "\n")

    def _get_summary(self) -> str:
        lines = []
        filename = "(No file associated)"
        if self._file_handle and hasattr(self._file_handle, "name"):
            filename = self._file_handle.name
        elif self._source_path:
            filename = self._source_path

        lines.append(f"Filename: {filename}")
        lines.append("No.    Name         Type       Cards   Dimensions   Format")

        for idx, hdu in enumerate(self._hdus):
            name = _display_name(idx, hdu)

            if self._is_table_hdu(hdu):
                hdu_type = "TableHDU"
            elif type(hdu).__name__ == "GroupsHDU":
                hdu_type = "GroupsHDU"
            else:
                hdu_type = "PrimaryHDU" if idx == 0 else "ImageHDU"

            cards = (
                len(hdu.header._cards)
                if hasattr(hdu.header, "_cards")
                else len(hdu.header)
            )

            if self._is_table_hdu(hdu):
                dims = (
                    f"({getattr(hdu, 'num_rows')}R x {len(getattr(hdu, 'columns'))}C)"
                )
                fmt = "Table"
            elif hasattr(hdu, "_get_shape_str"):
                dims = getattr(hdu, "_get_shape_str")()
                fmt = _image_format(hdu)
            else:
                dims = ""
                fmt = ""

            lines.append(
                f"{idx:<6d} {name:<12s} {hdu_type:<10s} {cards:<7d} {dims:<12s} {fmt}"
            )

        return "\n".join(lines)

    def _repr_html_(self) -> str:
        rows = []
        for idx, hdu in enumerate(self._hdus):
            name = _display_name(idx, hdu)
            if self._is_table_hdu(hdu):
                hdu_type = "TableHDU"
                dims = (
                    f"({getattr(hdu, 'num_rows')}R x {len(getattr(hdu, 'columns'))}C)"
                )
                fmt = "Table"
            elif hasattr(hdu, "_get_shape_str"):
                hdu_type = (
                    "GroupsHDU"
                    if type(hdu).__name__ == "GroupsHDU"
                    else "PrimaryHDU"
                    if idx == 0
                    else "ImageHDU"
                )
                dims = getattr(hdu, "_get_shape_str")()
                fmt = _image_format(hdu)
            else:
                hdu_type, dims, fmt = "Unknown", "", ""

            cards = (
                len(hdu.header._cards)
                if hasattr(hdu.header, "_cards")
                else len(hdu.header)
            )
            rows.append((idx, name, hdu_type, cards, dims, fmt))

        return render_html_table(
            "FITS HDU List",
            ["No.", "Name", "Type", "Cards", "Dimensions", "Format"],
            rows,
            aligns=["left", "left", "left", "right", "left", "left"],
        )

    def __repr__(self) -> str:
        return self._get_summary()
