"""Reads that return one version of a file that another program replaces.

A read of an HDU by name, of several HDUs, or of data with their header looks
at its file more than once. When a new file gets the name in between, such a
read would mix the two. It is repeated here until the name stood for one file
from its start to its end. A scan cannot start again after its first batch: it
stops with an error.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import os
import stat
import time
from typing import Any, Callable, Iterator, NamedTuple, ParamSpec, TypeVar

from .. import _posix
from .caches import _stat_target

P = ParamSpec("P")
T = TypeVar("T")

# A file that is replaced all the time is read this often, and for this long.
_TRIES = 3
_SECONDS = 2.0


class File(NamedTuple):
    """What tells the file that a path names from any other."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int
    # A link that names another file and then this one again is a new link.
    link: tuple[int, ...]


def _link(found: os.stat_result) -> tuple[int, ...]:
    if stat.S_ISLNK(found.st_mode):
        return (found.st_ino, found.st_ctime_ns)
    return ()


def file_of(path: Any) -> File | None:
    """The file that *path* names now, or None (a URL, no file)."""
    if not isinstance(path, (str, os.PathLike)):
        return None
    target = _stat_target(os.fspath(path))
    if target is None:
        return None
    try:
        found = os.lstat(target)
        link = _link(found)
        if link:
            found = os.stat(target)
    except (OSError, ValueError):
        return None
    return File(
        found.st_dev,
        found.st_ino,
        found.st_size,
        found.st_mtime_ns,
        found.st_ctime_ns,
        link,
    )


def one_version(path: Any, read: Callable[[], T]) -> T:
    """The result of *read*, for which *path* named one file all the time."""
    from .. import _core_api

    start = time.monotonic()
    for tries in itertools.count(1):
        before = file_of(path)
        if before is None:
            return read()
        _core_api.forget_other_versions(os.fspath(path), before[:5])
        error: Exception | None = None
        try:
            result = read()
        except Exception as exc:
            error = exc
        after = file_of(path)
        if before == after:
            break
        # The same file with other contents is read once more, and not until a
        # program that appends to it is done.
        if tries > 1 and after is not None and before[:2] == after[:2]:
            if before.link == after.link:
                break
        if tries >= _TRIES and time.monotonic() - start > _SECONDS:
            raise RuntimeError(
                f"{os.fspath(path)}: the file was replaced on disk each time it "
                "was read"
            ) from error
    if error is not None:
        try:
            raise error
        finally:
            del error  # no exception -> traceback -> frame cycle
    return result


def of_one_version(read: Callable[P, T]) -> Callable[P, T]:
    """Decorate a function that reads the file named by its first argument."""

    @functools.wraps(read)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        path = args[0] if args else kwargs.get("path")
        return one_version(path, lambda: read(*args, **kwargs))

    return wrapper


def of_one_version_by_name(read: Callable[P, T]) -> Callable[P, T]:
    """:func:`of_one_version` for a function that looks at the file once when it
    gets the index of an HDU and is not asked for a header as well."""
    of_one = of_one_version(read)

    @functools.wraps(read)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        for arg in (*args[1:], *kwargs.values()):
            if arg is None or arg is True or isinstance(arg, str):
                return of_one(*args, **kwargs)
        return read(*args, **kwargs)

    return wrapper


@contextlib.contextmanager
def kept_file(path: str) -> Iterator[Callable[[], None]]:
    """Yield a check for reads that open *path* again for every batch.

    It raises when *path* names another file than at the start, or is another link:
    a batch between two links to the file can be of a third one. The file is held
    open, so that no new one gets its inode. Changes in place are allowed.
    """
    target = _stat_target(path)
    if target is None:
        yield lambda: None
        return
    descriptor = _posix.open(target, os.O_RDONLY)
    try:
        file = os.fstat(descriptor)
        link = _link(os.lstat(target))

        def check() -> None:
            if (
                not os.path.samestat(file, os.stat(target))
                or _link(os.lstat(target)) != link
            ):
                raise RuntimeError(
                    f"{path}: the file was replaced on disk after the scan "
                    "started; scan it again to read the current file"
                )

        yield check
    finally:
        os.close(descriptor)


def batches_of_one_version(scan: Callable[P, Iterator[T]]) -> Callable[P, Iterator[T]]:
    """Decorate a function that returns the batches of the file named by its
    first argument.

    The scan starts again when the file is replaced before its first batch. From
    then on it has to keep the file open, or to check it (:func:`kept_file`).
    """

    @functools.wraps(scan)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Iterator[T]:
        path = args[0] if args else kwargs.get("path")

        def start() -> tuple[Iterator[T], File | None]:
            file = file_of(path)
            return scan(*args, **kwargs), file

        def first_batch() -> tuple[list[T], Iterator[T]]:
            batches, file = begun.pop() if begun else start()
            if file_of(path) != file:
                batches, file = start()
            return list(itertools.islice(batches, 1)), batches

        def all_batches() -> Iterator[T]:
            first, rest = one_version(path, first_batch)
            while first:
                yield first.pop()
            yield from rest

        # Errors of the request are raised by this call and not by the first batch.
        begun = [one_version(path, start)]
        return all_batches()

    return wrapper
