"""The CLI imports only the module of the command it runs.

``torchfits.cli.main`` used to import every ``cmds_*`` module (~70 ms) before
parsing; a command now pays only for its own module, while top-level help
and a missing or unknown command still list every command.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from torchfits.cli import main as cli_main


def _loaded_after(code: str) -> set[str]:
    script = (
        "import sys\n"
        f"{code}\n"
        "print('MODULES', *sorted(m for m in sys.modules "
        "if m.startswith('torchfits.cli.cmds_')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    line = out.stdout.strip().splitlines()[-1]
    return set(line.split()[1:])


def test_importing_the_entry_point_loads_no_command_module():
    assert _loaded_after("import torchfits.cli.main") == set()


def test_a_command_loads_only_its_own_module(tmp_path):
    path = tmp_path / "x.fits"
    loaded = _loaded_after(
        "import torch, torchfits\n"
        f"torchfits.write({str(path)!r}, torch.zeros(2, 2))\n"
        "from torchfits.cli.main import main\n"
        f"assert main(['info', {str(path)!r}]) == 0"
    )
    assert loaded == {"torchfits.cli.cmds_info"}


def test_help_and_unknown_commands_use_the_full_parser(capsys):
    commands = {name for name, *_ in cli_main._SUBCOMMANDS}
    choices = cli_main.build_parser()._subparsers._group_actions[0].choices
    assert set(choices) == commands
    for argv in (["--help"], ["nosuchcommand"]):
        with pytest.raises(SystemExit):
            cli_main.main(argv)
    err = capsys.readouterr()
    assert "setkey" in err.out and "invalid choice" in err.err
    assert cli_main._requested_command(["info", "x.fits"]) == "info"
    assert cli_main._requested_command(["--version"]) is None


def test_dispatch_table_keeps_its_shape(monkeypatch):
    """Downstream tools read ``_SUBCOMMANDS`` as (name, adder, help) triples
    and replace ``build_parser`` with a no-argument callable."""
    from unittest.mock import MagicMock

    from torchfits.cli.common import EXIT_INTERRUPT

    for name, add, help_text in cli_main._SUBCOMMANDS:
        assert isinstance(name, str) and callable(add) and isinstance(help_text, str)
    parser = MagicMock()
    parser.parse_args.side_effect = KeyboardInterrupt()
    monkeypatch.setattr(cli_main, "build_parser", lambda: parser)
    assert cli_main.main([]) == EXIT_INTERRUPT
