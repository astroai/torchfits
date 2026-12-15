"""CLI commands that only move bytes start without importing PyTorch.

``import torch`` costs about a second, several times the work of a typical
``compress``/``cutout``/``diff``; the classic tools (fpack, imcopy, fitsdiff)
pay nothing comparable. Each command below runs in a fresh interpreter with
``import torch`` blocked, so any import of it -- direct or through a helper
module -- fails the command.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import torchfits
from torchfits.cli.main import main as cli_main

_BLOCK_TORCH = """
import importlib.abc, sys


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch":
            raise ImportError("torch is blocked: " + fullname)
        return None


sys.meta_path.insert(0, _Block())
"""

_RUN_CLI = (
    _BLOCK_TORCH
    + """
from torchfits.cli.main import main

code = main(sys.argv[1:])
assert "torch" not in sys.modules
raise SystemExit(code)
"""
)


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("startup")
    rng = np.random.default_rng(0)
    paths = {name: str(root / name) for name in ("i16", "u16", "f32", "mef", "cat")}
    for key in paths:
        paths[key] += ".fits"
    torchfits.write(
        paths["i16"], rng.integers(0, 1000, (64, 80)).astype(np.int16), overwrite=True
    )
    torchfits.write(
        paths["u16"],
        rng.integers(0, 65535, (40, 50)).astype(np.uint16),
        header={"CRPIX1": 10.0, "CRPIX2": 20.0},
        overwrite=True,
    )
    torchfits.write(
        paths["f32"], rng.standard_normal((48, 48)).astype(np.float32), overwrite=True
    )
    torchfits.write(
        paths["mef"],
        [
            {"data": rng.standard_normal((20, 30)).astype(np.float32), "header": {}},
            {"data": rng.integers(0, 500, (25, 25)).astype(np.int32), "header": {}},
        ],
        overwrite=True,
    )
    torchfits.table.write(
        paths["cat"],
        {
            "ID": np.arange(200, dtype=np.int32),
            "MAG": np.linspace(10.0, 20.0, 200),
        },
        overwrite=True,
    )
    # An image with binary tables (one with a string column) around it.
    paths["mixed"] = str(root / "mixed.fits")
    table = {"ID": np.arange(50, dtype=np.int32), "NAME": np.array(["ab"] * 50)}
    torchfits.write(
        paths["mixed"],
        torchfits.HDUList(
            [
                torchfits.TensorHDU(rng.integers(0, 1000, (32, 40)).astype(np.int16)),
                torchfits.TableHDU(table, header=torchfits.Header({"EXTNAME": "A"})),
                torchfits.TensorHDU(rng.standard_normal((20, 30)).astype(np.float32)),
                torchfits.TableHDU(table, header=torchfits.Header({"EXTNAME": "B"})),
            ]
        ),
        overwrite=True,
    )
    out = root / "out"
    out.mkdir()
    paths["out"] = str(out)
    # Inputs for decompress and diff.
    torchfits.write(
        str(out / "i16.fits.fz"),
        torchfits.read(paths["i16"]),
        overwrite=True,
        compress="RICE_1",
    )
    cli_main(["compress", "--table-only", paths["cat"], str(out / "cat.fits.fz")])
    cli_main(["compress", paths["mixed"], str(out / "mixed.fits.fz")])
    cli_main(["compress", "--table", paths["mixed"], str(out / "mixedz.fits.fz")])
    # setkey edits a file of its own: under xdist the "copy" case that writes
    # out/cp.fits may run on another worker, after it or not at all.
    shutil.copyfile(paths["mef"], out / "setkey.fits")
    return paths


def _argv(case: list[str], files: dict[str, str]) -> list[str]:
    return [part.format(**files) for part in case]


_CASES = {
    "info": ["info", "{mef}"],
    "header": ["header", "{mef}"],
    "verify": ["verify", "{mef}"],
    "verify-strict": ["verify", "--strict", "{cat}"],
    "compress-image": ["compress", "{i16}", "{out}/c.fits.fz", "--algorithm", "RICE_1"],
    "compress-float": [
        "compress",
        "{f32}",
        "{out}/cf.fits.fz",
        "--quantize-level",
        "8",
        "--dither-seed",
        "3",
    ],
    "compress-mef": ["compress", "{mef}", "{out}/cm.fits.fz", "--algorithm", "GZIP_1"],
    "compress-unsigned-plio": [
        "compress",
        "{u16}",
        "{out}/cu.fits.fz",
        "--algorithm",
        "PLIO_1",
    ],
    "compress-split": ["compress", "{mef}", "--split", "hdu", "--out-dir", "{out}/s"],
    "compress-table-only": ["compress", "--table-only", "{cat}", "{out}/ct.fits.fz"],
    "compress-test-codecs": ["compress", "-T", "{i16}"],
    "compress-test-codecs-tables": ["compress", "-T", "{mixed}"],
    "compress-with-tables": ["compress", "{mixed}", "{out}/cmx.fits.fz"],
    "compress-tables-too": ["compress", "--table", "{mixed}", "{out}/cmz.fits.fz"],
    "decompress-with-tables": ["decompress", "{out}/mixed.fits.fz", "{out}/dmx.fits"],
    "decompress-tables-too": ["decompress", "{out}/mixedz.fits.fz", "{out}/dmz.fits"],
    "decompress-image": ["decompress", "{out}/i16.fits.fz", "{out}/d.fits"],
    "decompress-table": ["decompress", "{out}/cat.fits.fz", "{out}/dt.fits"],
    "copy": ["copy", "{mef}", "{out}/cp.fits", "-e", "1"],
    "cutout-section": ["cutout", "{u16}[3:20,5:25]", "{out}/cut.fits"],
    "cutout-box": ["cutout", "{u16}", "--box", "1,2,30,20", "-o", "{out}/cutb.fits"],
    "convert-rows": ["convert", "{cat}", "{out}/rows.fits", "--row-slice", ":50"],
    "convert-where": [
        "convert",
        "{cat}",
        "{out}/where.fits",
        "-w",
        "MAG < 14",
        "-c",
        "ID",
    ],
    "convert-parquet": ["convert", "{cat}", "{out}/cat.parquet"],
    "diff-image": ["diff", "{mef}", "{mef}"],
    "diff-table": ["diff", "{cat}", "{out}/cat.fits.fz"],
    "stats": ["stats", "{mef}", "-f", "json"],
    "table": ["table", "{cat}"],
    "setkey": ["setkey", "{out}/setkey.fits", "--key", "OBSERVER", "--value", "x"],
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_command_runs_without_torch(files: dict[str, str], name: str) -> None:
    argv = _argv(_CASES[name], files)
    result = subprocess.run(
        [sys.executable, "-c", _RUN_CLI, *argv],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_torch_free_outputs_match_tensor_reads(files: dict[str, str]) -> None:
    """The numpy route writes the pixels the tensor API reads back."""
    out = Path(files["out"])
    for name in ("compress-mef", "cutout-box", "compress-unsigned-plio"):
        argv = _argv(_CASES[name], files)
        assert cli_main(argv) == 0
    for index, hdu in ((1, 0), (2, 1)):
        np.testing.assert_array_equal(
            torchfits.read_tensor(str(out / "cm.fits.fz"), hdu=index).numpy(),
            torchfits.read_tensor(files["mef"], hdu=hdu).numpy(),
        )
    cut = torchfits.read_tensor(str(out / "cutb.fits"), hdu=0)
    assert cut.dtype == torchfits.read_tensor(files["u16"], hdu=0).dtype
    np.testing.assert_array_equal(
        cut.numpy(), torchfits.read_tensor(files["u16"], hdu=0).numpy()[2:20, 1:30]
    )
    header = torchfits.read_header(str(out / "cutb.fits"), 0)
    assert header["CRPIX1"] == 9.0 and header["CRPIX2"] == 18.0
    np.testing.assert_array_equal(
        torchfits.read_tensor(str(out / "cu.fits.fz"), hdu=1).numpy(),
        torchfits.read_tensor(files["u16"], hdu=0).numpy(),
    )


def test_library_rewrite_of_file_backed_images_skips_torch(
    files: dict[str, str], tmp_path: Path
) -> None:
    """``write`` of an HDU list opened from a file, and of numpy arrays, only
    moves bytes: neither imports torch."""
    script = (
        _BLOCK_TORCH
        + """
import numpy as np
import torchfits.io as tio
import torchfits

mef, out = sys.argv[1:3]
with torchfits.open(mef) as hdul:
    tio.write(out + "/a.fits.fz", hdul, overwrite=True, compress="GZIP_1")
with torchfits.open(out + "/a.fits.fz") as hdul:
    tio.write(out + "/b.fits", hdul, overwrite=True)
tio.write(out + "/c.fits", np.arange(12, dtype=np.uint16).reshape(3, 4))
assert "torch" not in sys.modules
print("ok")
"""
    )
    result = subprocess.run(
        [sys.executable, "-c", script, files["mef"], str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    # b.fits: the empty primary of the compressed file, then both images.
    for hdu in (0, 1):
        np.testing.assert_array_equal(
            torchfits.read_tensor(str(tmp_path / "b.fits"), hdu=hdu + 1).numpy(),
            torchfits.read_tensor(files["mef"], hdu=hdu).numpy(),
        )
    unsigned = torchfits.read_tensor(str(tmp_path / "c.fits"), hdu=0)
    assert str(unsigned.dtype) == "torch.uint16"
    assert unsigned.flatten().tolist() == list(range(12))


def test_numpy_export_is_scoped_to_the_thread(files: dict[str, str]) -> None:
    import threading

    import torch

    from torchfits._native_arrays import numpy_export

    seen: list[object] = []
    with numpy_export():
        inside = torchfits.io.read_tensor(files["i16"], hdu=0)
        worker = threading.Thread(
            target=lambda: seen.append(torchfits.io.read_tensor(files["i16"], hdu=0))
        )
        worker.start()
        worker.join()
    after = torchfits.io.read_tensor(files["i16"], hdu=0)
    assert isinstance(inside, np.ndarray)
    assert isinstance(seen[0], torch.Tensor)
    assert isinstance(after, torch.Tensor)
    np.testing.assert_array_equal(inside, after.numpy())
    assert inside.dtype == after.numpy().dtype


@pytest.mark.parametrize(
    ("array", "error"),
    [
        (np.zeros((2, 2), dtype=object), TypeError),
        pytest.param(
            np.zeros((2, 2), dtype=np.longdouble),
            TypeError,
            marks=pytest.mark.skipif(
                np.dtype(np.longdouble).itemsize == 8,
                reason="long double is float64 here (arm64 macOS, MSVC)",
            ),
        ),
    ],
)
def test_numpy_write_refuses_what_torch_refused(
    tmp_path: Path, array: np.ndarray, error: type[Exception]
) -> None:
    """Numpy images skip the torch conversion but keep its refusals."""
    with pytest.raises(error):
        torchfits.write(str(tmp_path / "x.fits"), array)


_NO_HTTP = """
import sys

from torchfits.cli.main import main

code = main(sys.argv[1:])
loaded = sorted(
    m for m in ("torchfits.http_util", "http.client", "ssl", "urllib.request")
    if m in sys.modules
)
assert not loaded, loaded
raise SystemExit(code)
"""


@pytest.mark.parametrize(
    "name", ["info", "header", "verify", "compress-image", "cutout-box", "diff-image"]
)
def test_local_commands_do_not_import_the_http_stack(
    files: dict[str, str], name: str
) -> None:
    # http.client, ssl, urllib.request and email cost every CLI start ~25 ms;
    # they load only when a command reaches a URL.
    argv = _argv(_CASES[name], files)
    result = subprocess.run(
        [sys.executable, "-c", _NO_HTTP, *argv],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cli_import_does_not_load_the_http_stack() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _NO_HTTP.replace("main(sys.argv[1:])", "0")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
