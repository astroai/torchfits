"""US-3: user code that calls the public API type-checks under ``mypy --strict``.

The package ships ``py.typed`` (``scripts/check_wheel_contents.py`` pins it
in the wheel). This test runs ``mypy --strict`` on a small user script: a
public function whose return type leaks ``Any`` where the value has a known
type, or an ``HDUList`` that is not iterable for the checker, fails it.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

mypy_api = pytest.importorskip("mypy.api")

USER_SCRIPT = textwrap.dedent(
    """
    from __future__ import annotations

    import numpy as np
    import torch

    import torchfits
    import torchfits.table as tt
    from torchfits import Header, HDUNotFoundError, Progress, UnknownColumnError


    def image(path: str) -> torch.Tensor:
        torchfits.write(path, torch.zeros(4, 4), overwrite=True)
        header: Header = torchfits.read_header(path)
        pair: tuple[torch.Tensor, Header] = torchfits.read_tensor(
            path, return_header=True
        )
        cut: torch.Tensor = torchfits.read_subset(path, 0, 0, 0, 2, 2)
        batch: list[torch.Tensor] = torchfits.read_batch([path, path])
        with torchfits.open_subset_reader(path) as reader:
            cut = reader.read_subset(0, 0, 2, 2)
        stats: dict[str, object] = torchfits.get_cache_performance()
        _ = (header, pair, batch, stats, cut)
        return torchfits.read_tensor(path)


    def hdus(path: str) -> list[str]:
        names: list[str] = []
        with torchfits.open(path) as hdul:
            for hdu in hdul:
                names.append(repr(hdu))
        try:
            torchfits.read(path, hdu="NOPE")
        except HDUNotFoundError as exc:
            names.append(str(exc.n_hdus))
        return names


    def table(path: str) -> int:
        def report(event: Progress) -> None:
            print(event.done, event.total, event.unit, event.path)

        tt.write(path, {"A": np.arange(3)}, overwrite=True, progress=report)
        try:
            tt.read(path, columns=["B"])
        except UnknownColumnError as exc:
            print(exc.columns, exc.path, exc.hdu)
        return torchfits.read_nrows(path) + len(torchfits.read_colnames(path))


    def stream(path: str) -> None:
        with torchfits.image.writer(path, (4, 4), torch.float32) as w:
            w.write(torch.zeros(4, 4))
        writer: tt.TableWriter = tt.writer(path, overwrite=True)
        with writer:
            writer.write({"A": np.arange(3)})


    def times(path: str) -> None:
        tt.read(path, time_columns=True)
        tt.read(path, time_columns="TIME")
        tt.read(path, time_columns=["TIME", "TSTART"])
        tt.schema(path, time_columns=("TIME",))
    """
)


def test_user_script_passes_mypy_strict(tmp_path: Path) -> None:
    script = tmp_path / "user_script.py"
    script.write_text(USER_SCRIPT)
    stdout, stderr, status = mypy_api.run(
        [
            "--strict",
            "--no-incremental",
            "--cache-dir",
            str(tmp_path / ".mypy_cache"),
            str(script),
        ]
    )
    assert status == 0, stdout + stderr


def test_mypy_rejects_a_wrongly_typed_time_columns(tmp_path: Path) -> None:
    script = tmp_path / "bad_script.py"
    script.write_text(
        "import torchfits.table as tt\n\ntt.read('x.fits', time_columns=3)\n"
    )
    stdout, stderr, status = mypy_api.run(
        [
            "--strict",
            "--no-incremental",
            "--cache-dir",
            str(tmp_path / ".mypy_cache"),
            str(script),
        ]
    )
    assert status == 1, stdout + stderr
    assert "time_columns" in stdout, stdout


def test_every_root_export_is_visible_to_type_checkers() -> None:
    """Root names resolve through a lazy ``__getattr__`` that returns ``Any``,
    so a name missing from the ``TYPE_CHECKING`` imports silently loses its
    signature for mypy instead of failing: list every ``__all__`` entry there."""
    import ast

    import torchfits

    tree = ast.parse(Path(torchfits.__file__).read_text())
    typed: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    typed.update(alias.asname or alias.name for alias in stmt.names)
    missing = sorted(set(torchfits.__all__) - typed)
    assert not missing, f"not imported under TYPE_CHECKING: {missing}"
