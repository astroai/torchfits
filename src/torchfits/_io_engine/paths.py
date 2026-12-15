"""Path helpers for CFITSIO extended filenames."""

from __future__ import annotations

import os
import re
from typing import Any

from torchfits._errors import UnsupportedURLSchemeError

__all__ = [
    "cfitsio_base_path",
    "cfitsio_open_name",
    "coerce_fits_path",
    "edit_path",
    "file_url_local_path",
    "guard_edit_path",
    "guard_fits_path",
    "guard_write_path",
    "has_bz2_support",
    "has_curl_support",
    "has_cfitsio_filter",
    "is_cfitsio_network_url",
    "local_read_path",
    "refuse_clobber_prefix",
    "split_clobber_prefix",
]

# Every CFITSIO driver that dials a remote host (cfileio.c fits_init_cfitsio):
# the plain schemes and their file/mem/compress variants, which a caller can
# name directly (``httpmem://host/x.fits``), plus ROOT and GridFTP. Defined
# here rather than in ``http_util`` so that checking a local path does not
# import the HTTP stack (http.client, ssl, urllib.request: ~25 ms of every
# CLI start).
_CFITSIO_NETWORK_SCHEMES = tuple(
    f"{base}{variant}://"
    for base in ("http", "https", "ftp", "ftps")
    for variant in ("", "file", "mem", "compress")
) + ("root://", "gsiftp://")


def cfitsio_open_name(path: str) -> str:
    """The name CFITSIO opens for *path*: ``cfileio.c`` ``ffopen`` skips
    leading spaces (``' '`` only: a tab is part of the name). Only a create
    reads a ``!`` (:func:`split_clobber_prefix`): ``"!f.fits"`` opens a file
    of that name."""
    return path.lstrip(" ")


def split_clobber_prefix(path: str) -> tuple[bool, str]:
    """CFITSIO's prefix of a name it creates, as ``(clobber, name)``.

    ``cfileio.c`` ``ffinit`` skips leading spaces like ``ffopen``
    (:func:`cfitsio_open_name`), reads at most one ``!`` (replace an existing
    file), and ``ffourl`` skips the spaces after it: ``" ! f.fits"`` is
    ``(True, "f.fits")``, ``"!!f.fits"`` is ``(True, "!f.fits")`` and
    ``"\\t!f.fits"`` is ``(False, "\\t!f.fits")``.
    """
    name = cfitsio_open_name(path)
    if not name.startswith("!"):
        return False, name
    return True, cfitsio_open_name(name[1:])


def is_cfitsio_network_url(path: str) -> bool:
    """True when *path* names a CFITSIO network driver (``http``, ``httpmem``, ...)."""
    return split_clobber_prefix(path)[1].lower().startswith(_CFITSIO_NETWORK_SCHEMES)


# URLs torchfits reads through its own remote machinery: partial reads for
# http(s) and object stores, the remote cache for VOSpace.
_REMOTE_READ_PREFIXES = (
    "http://",
    "https://",
    "s3://",
    "s3a://",
    "gs://",
    "az://",
    "azure://",
    "abfs://",
    "abfss://",
    "vos:",
    "vault:",
)


# Every ``scheme://`` a read or write accepts: torchfits' own remote sources
# (above) and the drivers the vendored CFITSIO registers (``cfileio.c``). Any
# other scheme used to reach CFITSIO and fail with "could not find driver".
_URL_SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]+)://")
_SUPPORTED_URL_SCHEMES_SHOWN = (
    "http, https, s3, gs, az, abfs, abfss, vos, file, ftp, ftps, root, mem"
)
_KNOWN_URL_SCHEMES = frozenset(
    {
        # torchfits remote sources
        "http",
        "https",
        "s3",
        "s3a",
        "gs",
        "az",
        "azure",
        "abfs",
        "abfss",
        "vos",
        "vault",
        # CFITSIO drivers
        "file",
        "mem",
        "memkeep",
        "stdin",
        "stdinfile",
        "stdout",
        "irafmem",
        "rawfile",
        "compress",
        "compressmem",
        "compressfile",
        "compressoutfile",
        "root",
        "httpfile",
        "httpmem",
        "httpcompress",
        "httpsfile",
        "httpsmem",
        "httpscompress",
        "ftp",
        "ftpfile",
        "ftpmem",
        "ftpcompress",
        "ftps",
        "ftpsfile",
        "ftpsmem",
        "ftpscompress",
        "shmem",
        "gsiftp",
        "stream",
    }
)


def has_url_scheme(path: str) -> bool:
    """True when *path* starts with ``scheme://`` after CFITSIO's prefix
    (:func:`split_clobber_prefix`). A ``://`` elsewhere, as in
    ``/data/http://x.fits`` (a directory named ``http:``), is part of a local
    path."""
    return (
        "://" in path and _URL_SCHEME.match(split_clobber_prefix(path)[1]) is not None
    )


def reject_unknown_url_scheme(
    path: Any,
    known: frozenset[str] = _KNOWN_URL_SCHEMES,
    shown: str = _SUPPORTED_URL_SCHEMES_SHOWN,
) -> None:
    """Refuse a ``scheme://`` no torchfits route or CFITSIO driver handles."""
    if not isinstance(path, str):
        return
    match = _URL_SCHEME.match(split_clobber_prefix(path)[1])
    if match is None or match.group(1).lower() in known:
        return
    raise UnsupportedURLSchemeError(
        f"{path}: unsupported URL scheme {match.group(1)!r}; torchfits reads "
        f"{shown} URLs and local paths. Download the file first, or check "
        "the URL's spelling"
    )


def is_remote_read_url(path: Any) -> bool:
    """Cheap prefix test: is *path* a URL the remote read path handles
    (http(s), s3/gs/az object stores, VOSpace), after CFITSIO's open prefix
    (:func:`cfitsio_open_name`)? Local paths answer at once."""
    return isinstance(path, str) and path.lstrip(" ")[:8].lower().startswith(
        _REMOTE_READ_PREFIXES
    )


def has_bz2_support() -> bool:
    """True when this build can read bzip2-wrapped (``.bz2``) FITS files.

    CFITSIO decompresses whole-file ``.bz2`` transparently on open, but only
    when compiled with ``HAVE_BZIP2`` (libbz2 linked). The vendored build
    enables this whenever libbz2 is found; the flag mirrors the compiled-in
    capability so input guards can be honest instead of blanket-rejecting.
    """
    try:
        import torchfits._C as _C

        return bool(getattr(_C, "HAS_BZIP2", False))
    except ImportError:
        return False


def require_bz2_support(path: str) -> None:
    """Raise the actionable error for ``.bz2`` inputs on incapable builds."""
    if path.lower().endswith(".bz2") and not has_bz2_support():
        raise ValueError(
            "This torchfits build was compiled without bzip2 support, so "
            "'.bz2' FITS files cannot be opened. Decompress the file first, "
            "or install a bzip2-enabled wheel/build."
        )


def has_curl_support() -> bool:
    """True when this build's CFITSIO can open ``https://`` / ``ftps://`` URLs.

    CFITSIO reaches TLS URLs through libcurl and is compiled without them when
    libcurl is not found; ``_C.HAS_CURL`` mirrors that build-time result.
    """
    try:
        import torchfits._C as _C

        return bool(getattr(_C, "HAS_CURL", True))
    except ImportError:
        return True


_TLS_URL_PREFIXES = ("https", "ftps")


def require_curl_support(path: str) -> None:
    """Raise the actionable error for TLS URLs on builds without libcurl."""
    match = _URL_SCHEME.match(split_clobber_prefix(str(path))[1])
    if (
        match is not None
        and match.group(1).lower().startswith(_TLS_URL_PREFIXES)
        and not has_curl_support()
    ):
        raise ValueError(
            f"{path}: this torchfits build's CFITSIO was compiled without "
            "libcurl, so https:// and ftps:// URLs cannot be opened. Download "
            "the file first, use an http:// URL, or install a build with "
            "libcurl."
        )


def file_url_local_path(url: str) -> str:
    """The local path a ``file:`` URL names (RFC 8089), percent-decoded.

    ``file:///abs``, ``file://localhost/abs`` and ``file:/abs`` all name
    ``/abs``, in any letter case of the scheme, and ``%20`` decodes to a
    space (``Path.as_uri()`` spelling). A URL that names another host is not
    a local file and raises ``ValueError``; anything that is not a ``file:``
    URL is returned unchanged.
    """
    if not isinstance(url, str) or url[:5].lower() != "file:" or url[5:6] != "/":
        return url
    rest = url[5:]
    if rest.startswith("//"):
        host, slash, tail = rest[2:].partition("/")
        if host and host.lower() != "localhost":
            raise ValueError(
                f"{url}: a file URL for host {host!r} does not name a local "
                "file; use file:///path or file://localhost/path"
            )
        rest = slash + tail
    if os.name == "nt":  # /C:/x -> C:\x
        from urllib.request import url2pathname

        return url2pathname(rest)
    from urllib.parse import unquote

    return unquote(rest)


def coerce_fits_path(path: Any) -> Any:
    """Normalize an ``os.PathLike`` path to ``str`` at the read boundary.

    Writes have always called ``os.fspath`` (see ``write_api``), but the read
    side rejected ``pathlib.Path`` outright -- ``torchfits.read(Path(...))``
    raised ``ValueError`` while ``torchfits.write(Path(...))`` worked. That is a
    sharp edge for the common ``for p in root.glob("*.fits")`` loop.

    Strings (including CFITSIO network URLs and ``file.fits[1]`` filters) pass
    through untouched, except a URL the remote read path handles
    (:func:`is_remote_read_url`), which loses CFITSIO's open prefix: the remote
    readers take ``" s3://b/k.fits"`` as ``"s3://b/k.fits"``, the name CFITSIO
    reads. Non-path values are returned as-is so the existing argument
    validation still produces its own error.
    """
    if isinstance(path, str):
        if path[:1] == " " and is_remote_read_url(path):
            return cfitsio_open_name(path)
        return path
    if isinstance(path, os.PathLike):
        return os.fspath(path)
    if isinstance(path, (list, tuple)):
        return type(path)(coerce_fits_path(item) for item in path)
    return path


def guard_fits_path(path: str, *, cfitsio_opens: bool = True) -> str:
    """SSRF-check CFITSIO network URLs; return the path to open.

    That is *path* itself, or the local path a ``file:`` URL names (see
    :func:`file_url_local_path`), so Python-side readers and CFITSIO open the
    same file.

    ``cfitsio_opens=False`` is for callers that fetch ``http(s)`` URLs in
    Python (range cutouts, cached downloads): they need the SSRF check but not
    CFITSIO's libcurl driver.

    Guard-time validation only: CFITSIO-driver connections re-resolve the
    hostname after this check (residual TOCTOU / DNS rebinding); Python-side
    fetches pin instead — see ``http_util.guard_cfitsio_remote_path``.
    """
    reject_unknown_url_scheme(path)
    if is_cfitsio_network_url(str(path)):
        from torchfits.http_util import guard_cfitsio_remote_path

        guard_cfitsio_remote_path(path)
    if cfitsio_opens:
        require_curl_support(path)
    return file_url_local_path(path)


def refuse_clobber_prefix(path: str, hint: str = "") -> None:
    """Raise ``ValueError`` for a write path with a leading CFITSIO ``!``.

    CFITSIO deletes an existing file named after a leading ``!``. Called by
    ``atomic_write_target``, which every writer publishes through, and by
    ``guard_write_path``, which refuses it before any work is done (and for
    ``write_subset`` and table appends, which never publish through it);
    ``hint`` is appended to the message.
    """
    if split_clobber_prefix(str(path))[0]:
        raise ValueError(
            f"Write path {path!r} starts with '!': CFITSIO clobber syntax is not "
            f"supported{hint}"
        )


def _refuse_write_sections(path: str) -> None:
    name = os.path.basename(str(path).rstrip(" "))
    for open_, close in (("[", "]"), ("(", ")")):
        if name.endswith(close) and open_ in name:
            raise ValueError(
                f"Write path {path!r} ends with a CFITSIO extended-syntax "
                f"'{open_}...{close}' section, which writes do not support; "
                "pass compress= (e.g. compress='RICE') for tile compression "
                "and name the file plainly. A '[' in a directory name is fine."
            )


def guard_write_path(path: str) -> str:
    """``guard_fits_path`` plus a refusal of CFITSIO write-path syntax; return
    the name the write creates (:func:`split_clobber_prefix`: ``" x.fits"``
    creates ``x.fits``, as CFITSIO creates it and every read opens it).

    CFITSIO deletes an existing file named after a leading ``!``, which would
    bypass ``overwrite=False``; the prefix is not part of the torchfits API.
    A trailing ``[compress]`` / ``(template)`` section is refused too: the
    atomic writer takes the name literally, so ``c.fits[compress]`` became a
    file of that name rather than a compressed ``c.fits``.
    """
    refuse_clobber_prefix(path, "; pass overwrite=True instead.")
    _refuse_write_sections(path)
    guard_fits_path(path)
    return split_clobber_prefix(os.fspath(path))[1]


def edit_path(path: Any) -> Any:
    """The file an edit of the existing *path* changes: CFITSIO opens it as it
    opens a file to read (:func:`cfitsio_open_name`), so ``" x.fits"`` edits
    ``x.fits`` and ``"!x.fits"`` a file of that name (only a create reads the
    ``!``). ``os.PathLike`` becomes ``str``; other values pass through to the
    caller's own validation."""
    path = coerce_fits_path(path)
    return cfitsio_open_name(path) if isinstance(path, str) else path


def guard_edit_path(path: str) -> str:
    """:func:`edit_path` after the checks a write takes, without the refusal
    of a leading ``!`` that only a create needs."""
    _refuse_write_sections(path)
    guard_fits_path(path)
    return cfitsio_open_name(path)


def local_read_path(path: str) -> str:
    """The local file a read of *path* opens: CFITSIO's open prefix skipped
    (:func:`cfitsio_open_name`) and a trailing ``[...]`` section dropped
    (:func:`cfitsio_base_path`). Existence checks and Python-side opens use
    it, so they look at the file CFITSIO reads."""
    return cfitsio_base_path(cfitsio_open_name(path))


def _final_component_start(path: str) -> int:
    """Where the final path component of *path* starts, *path* ending in
    ``]`` (spaces after it ignored): after its last ``/`` before the trailing
    ``[...]`` sections, when a file name precedes them, since a ``/`` inside
    a section belongs to a filter (``f.fits[1][X/2 > 3]``); else after its
    last ``/``. The native readers' ``final_component_start`` (security.h)."""
    end = len(path.rstrip(" ")) - 1
    limit = end
    close, sections = end, -1
    while True:
        depth, i, opened = 0, close + 1, False
        while i > 0:
            i -= 1
            if path[i] == "]":
                depth += 1
            elif path[i] == "[":
                depth -= 1
                if depth == 0:
                    opened = True
                    break
        if not opened:
            break
        sections = i
        if i == 0 or path[i - 1] != "]":
            break
        close = i - 1
    if sections > 0 and path[sections - 1] != "/":
        limit = sections
    return path.rfind("/", 0, limit) + 1


def cfitsio_base_path(path: str) -> str:
    """Return the on-disk path, stripping a CFITSIO ``[...]`` filter if present.

    CFITSIO extended filenames look like ``image.fits[10:100,20:200]`` or
    ``file.fits[1]``. Existence checks must use the base file, not the filter.
    Brackets in a directory component (``/tmp/[data]/file.fits``) are not
    filters: only ``[`` after the last ``/`` that closes with a trailing ``]``
    (spaces after it are ignored, as CFITSIO ignores them; any other
    whitespace is part of the name). A ``/`` inside the trailing sections is
    part of a filter (``f.fits[1][X/2 > 3]`` reads ``f.fits``).
    """
    if not path.rstrip(" ").endswith("]"):
        return path
    bracket = path.find("[", _final_component_start(path))
    if bracket < 0:
        return path
    return path[:bracket]


def has_cfitsio_filter(path: str) -> bool:
    """True when the final path component has a CFITSIO ``[...]`` section
    (spaces after it are ignored, as CFITSIO ignores them)."""
    if not path.rstrip(" ").endswith("]"):
        return False
    return "[" in path[_final_component_start(path) :]
