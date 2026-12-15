"""Third-party code in the wheels, and the notices that must ship with it.

torchfits is MIT. Its wheels also carry other people's code, and each of those
licences asks for its notice to travel with binaries:

* CFITSIO, vendored and compiled into ``libtorchfits_core``: the NASA licence,
  plus the H-compress and ``iraffits.c`` notices (CFITSIO-NOTICES.txt);
* libbz2, which auditwheel bundles into Linux wheels;
* nanobind (BSD-3-Clause) and its robin-map (MIT), compiled statically into
  ``_C`` and ``_core``.

zlib, and libcurl on macOS, come from the system and are not shipped.

The one part of CFITSIO that is left out is its Fortran-77 wrappers. They
expand ``cfortran.h``, which is licensed LGPL-2+ or under its own cfortran
terms rather than CFITSIO's, and torchfits calls none of them.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_wheel_contents  # noqa: E402
import validate_release_sdist  # noqa: E402

# Every licence file the wheels ship, with a line its text must contain.
NOTICES = {
    "LICENSE": "MIT License",
    "extern/licenses/CFITSIO-LICENSE.txt": "National Aeronautics and Space",
    "extern/licenses/CFITSIO-NOTICES.txt": "Smithsonian Astrophysical Observatory",
    "extern/licenses/BZIP2-LICENSE.txt": "Julian R Seward",
    "extern/licenses/NANOBIND-LICENSE.txt": "Wenzel Jakob",
    "extern/licenses/ROBIN-MAP-LICENSE.txt": "Thibaut Goetghebuer-Planchon",
}


def test_every_bundled_component_ships_its_notice() -> None:
    """pyproject, the wheel and sdist checks, and conda name the same notices.

    nanobind's BSD licence and robin-map's MIT licence both require their
    notice in binary redistributions; the wheels used to ship neither.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert sorted(project["project"]["license-files"]) == sorted(NOTICES)
    for name, holder in NOTICES.items():
        text = (ROOT / name).read_text(encoding="utf-8")
        assert holder in text, f"{name} lost its notice ({holder!r})"

    wheel_required = check_wheel_contents.REQUIRED_LICENCE_SUFFIXES
    for name in NOTICES:
        assert Path(name).name in wheel_required, (
            f"check_wheel_contents.py does not require {name} in the wheel"
        )
    for name in NOTICES:
        if name != "LICENSE":
            assert name in validate_release_sdist.REQUIRED, (
                f"validate_release_sdist.py does not require {name} in the sdist"
            )

    # The conda build links conda-forge's libbz2 rather than bundling it; the
    # code it compiles in (CFITSIO, nanobind, robin-map) is the same.
    recipe = (ROOT / "packaging" / "conda" / "recipe.yaml").read_text(encoding="utf-8")
    listed = []
    for line in recipe.split("license_file:", 1)[1].splitlines()[1:]:
        item = re.match(r"^\s+- (\S+)$", line)
        if not item:
            break
        listed.append(item.group(1))
    assert sorted(listed) == sorted(
        n for n in NOTICES if n != "extern/licenses/BZIP2-LICENSE.txt"
    )


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def _dladdr() -> ctypes._CFuncPtr:
    for lib in (None, ctypes.util.find_library("dl")):
        try:
            fn = ctypes.CDLL(lib).dladdr
        except (AttributeError, OSError, TypeError):
            continue
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
        fn.restype = ctypes.c_int
        return fn
    pytest.skip("dladdr is not available")


def _defined_in(lib: ctypes.CDLL, symbol: str) -> str | None:
    """Real path of the object that defines ``symbol`` as ``lib`` sees it."""
    try:
        address = ctypes.cast(getattr(lib, symbol), ctypes.c_void_p).value
    except AttributeError:
        return None
    info = _DlInfo()
    if not _dladdr()(address, ctypes.byref(info)) or not info.dli_fname:
        return None
    return os.path.realpath(os.fsdecode(info.dli_fname))


def test_core_library_carries_no_cfortran_wrappers() -> None:
    """CFITSIO is built without f77_wrap*.c, so no ft*_ symbol is ours.

    The archive is linked with --whole-archive, so every wrapper used to land
    in libtorchfits_core and be exported from it.
    """
    if sys.platform == "darwin":
        name = "libtorchfits_core.dylib"
    elif sys.platform.startswith("linux"):
        name = "libtorchfits_core.so"
    else:
        pytest.skip(f"torchfits ships no wheels for {sys.platform!r}")
    core = pytest.importorskip("torchfits._core")
    path = Path(core.__file__).resolve().parent / name
    assert path.is_file(), f"{name} not found next to {core.__file__}"
    lib = ctypes.CDLL(str(path))
    ours = os.path.realpath(path)

    # The check below means something only when CFITSIO itself is in the core
    # (the vendored build every wheel uses), not in a system libcfitsio.
    if _defined_in(lib, "ffopen") != ours:
        pytest.skip("built against a system CFITSIO")

    wrappers = ["ftopen_", "ftclos_", "ftgiou_", "ftgkys_", "ftgpve_", "ftpcls_"]
    found = [sym for sym in wrappers if _defined_in(lib, sym) == ours]
    assert not found, (
        f"{name} still defines CFITSIO's Fortran wrappers {found}; they expand "
        "cfortran.h (LGPL-2+ or cfortran licence) and must not ship"
    )
