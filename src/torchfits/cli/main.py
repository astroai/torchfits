"""``torchfits`` argparse dispatch."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from importlib import import_module
from typing import Any

from torchfits import __version__

# (command, module, parser function, help). Command modules are imported
# only when their command runs (or the full parser is built for help and
# errors): importing all of them costs more than most commands do.
_SUBCOMMANDS: tuple[tuple[str, str, str, str], ...] = (
    ("info", "cmds_info", "add_parser", "HDU inventory"),
    ("header", "cmds_header", "add_parser", "dump headers (all HDUs)"),
    ("verify", "cmds_verify", "add_parser", "verify checksum keywords"),
    ("diff", "cmds_diff", "add_parser", "compare FITS files"),
    ("stats", "cmds_stats", "add_parser", "image statistics"),
    ("table", "cmds_table", "add_parser", "table schema/preview"),
    (
        "convert",
        "cmds_convert",
        "add_parser",
        "convert to parquet/csv/tsv/arrow or PNG",
    ),
    ("copy", "cmds_copy", "add_parser", "byte-copy FITS file(s)"),
    ("arith", "cmds_arith", "add_parser", "image ±×÷ scalar or image"),
    ("cutout", "cmds_cutout", "add_parser", "pixel cutout"),
    (
        "compress",
        "cmds_compress",
        "add_compress_parser",
        "tile-compress (--out-dir / --split hdu)",
    ),
    (
        "decompress",
        "cmds_compress",
        "add_decompress_parser",
        "decompress (--out-dir / --split hdu)",
    ),
    ("transform", "cmds_transform", "add_parser", "apply transforms"),
    ("probe", "cmds_probe", "add_parser", "probe files or URLs"),
    ("cache", "cmds_cache", "add_parser", "inspect and manage the remote-file cache"),
    ("setkey", "cmds_setkey", "add_parser", "set header keyword"),
)
_COMMANDS = frozenset(name for name, *_ in _SUBCOMMANDS)


def _add_command(subparsers: Any, module: str, function: str) -> None:
    getattr(import_module(f"{__package__}.{module}"), function)(subparsers)


def build_parser(command: str | None = None) -> argparse.ArgumentParser:
    """The CLI parser: every command, or only *command* (what ``main`` runs)."""
    parser = argparse.ArgumentParser(prog="torchfits", description="FITS I/O CLI")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, module, function, _help in _SUBCOMMANDS:
        if command is None or name == command:
            _add_command(subparsers, module, function)
    return parser


def _requested_command(argv: list[str]) -> str | None:
    """The command *argv* runs, when it names one before any top-level option.

    ``None`` (``-h``, ``--version``, no command, an unknown one) builds the
    full parser, so help and usage errors list every command.
    """
    for token in argv:
        if token.startswith("-"):
            return None
        return token if token in _COMMANDS else None
    return None


def _discard_stdout() -> None:
    """Point stdout at ``os.devnull`` so a later flush cannot fail again.

    ``torchfits info many.fits | head -1`` closes the read end while we are
    still writing. The standard remedy is to redirect the real file
    descriptor: the buffered bytes are lost either way, but the interpreter's
    exit-time flush then succeeds instead of reporting "Exception ignored on
    flushing sys.stdout" and exiting 120.
    """
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    except (OSError, ValueError):  # detached/closed stdout in embedders
        pass


def main(argv: list[str] | None = None) -> int:
    from .common import (
        PROGRESS,
        CliError,
        EXIT_INTERNAL,
        EXIT_INTERRUPT,
        EXIT_IO,
        EXIT_OK,
    )

    try:
        argv = sys.argv[1:] if argv is None else list(argv)
        parser = build_parser(_requested_command(argv))
        args = parser.parse_args(argv)
        PROGRESS.enabled = bool(getattr(args, "progress", False))
        code = int(args.func(args))
    except CliError as exc:
        print(exc, file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPT
    except BrokenPipeError:
        _discard_stdout()
        return EXIT_OK
    except OSError as exc:
        print(exc, file=sys.stderr)
        return EXIT_IO
    except Exception:
        traceback.print_exc()
        return EXIT_INTERNAL
    # Flush here rather than leaving it to interpreter shutdown: stdout is
    # block-buffered whenever it is not a TTY, so a closed downstream pipe
    # would otherwise be reported as exit 120 plus shutdown noise, neither of
    # which is in the documented exit-code table. A truncated pipe is not a
    # failure -- the consumer chose to stop reading -- so the command's own
    # exit code is preserved either way.
    try:
        sys.stdout.flush()
    except BrokenPipeError:
        _discard_stdout()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
