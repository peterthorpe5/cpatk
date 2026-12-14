"""Refresh the command reference and named software test catalogue for this checkout."""

from __future__ import annotations

import argparse
import ast
import csv
import importlib
import inspect
import logging
from pathlib import Path
from unittest.mock import patch

import tomllib

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "docs" / "manual"


class ParserCaptured(Exception):
    """Stop a CLI entry point immediately before it would parse arguments or read inputs."""


def parser_for(*, entry: str) -> argparse.ArgumentParser:
    """Obtain the configured parser, including defaults specific to wrappers.

    Args:
        entry: Python module and callable registered in project.scripts.

    Returns:
        Fully configured parser for the installed command.
    """
    module, name = entry.split(":")
    with patch.object(
        argparse.ArgumentParser, "parse_args", autospec=True, side_effect=ParserCaptured
    ) as boundary:
        try:
            getattr(importlib.import_module(module), name)()
        except ParserCaptured:
            return boundary.call_args.args[0]
    raise RuntimeError(f"No argparse parser found for {entry}")


def clean(*, value: object) -> str:
    """Escape a value for one Markdown table cell.

    Args:
        value: Text, numerical or boolean parser value.

    Returns:
        Single-line text with literal pipe characters escaped.
    """
    return " ".join(str(value).split()).replace("|", r"\|")


def command_page(*, command: str, parser: argparse.ArgumentParser, notes: dict) -> str:
    """Explain every public option and its effective parser default.

    Args:
        command: Installed console script name.
        parser: Registered parser including wrapper defaults.
        notes: Additional plain-English meanings for sparsely documented CLI options.

    Returns:
        Markdown page including accepted values and value cardinalities.
    """
    lines = [
        f"# {command}",
        "",
        clean(value=parser.description or command),
        "",
        f"Run `{command} --help` to see the invocation syntax in your own environment.",
        "The table uses the parser defaults before any input-dependent decisions.",
        "",
        "| Option | Value or default | Effect |",
        "|---|---|---|",
    ]
    for action in parser._actions:
        if action.help is argparse.SUPPRESS:
            continue
        if action.dest == "help":
            note, default = "Show the command help and exit.", "switch"
        else:
            note = action.help or notes[action.dest]
            note = note.replace("%(default)s", str(action.default)).replace("%%", "%")
            default = (
                "required"
                if action.required
                else ("unset" if action.default is None else f"`{clean(value=action.default)}`")
            )
        choices = (
            ""
            if action.choices is None
            else " Values: " + ", ".join(f"`{clean(value=v)}`" for v in action.choices) + "."
        )
        count = {"+": " Accepts one or more separate values.", "*": " Accepts zero or more values."}
        repeated = (
            " Repeat this option for each entry."
            if isinstance(action, argparse._AppendAction)
            else ""
        )
        flags = ", ".join(f"`{v}`" for v in action.option_strings)
        lines.append(
            f"| {flags} | {default} | {clean(value=note)}{choices}"
            f"{count.get(action.nargs, '')}{repeated} |"
        )
    return "\n".join(lines) + "\n"


def test_catalogue(*, root: Path) -> str:
    """List the purpose and source of every static pytest or unittest test definition.

    Args:
        root: Repository root containing core and benchmark tests.

    Returns:
        Markdown grouped by source module. Parametrised cases share a description.
    """
    paths = sorted((root / "tests").glob("test_*.py")) + sorted(
        (root / "benchmarks").glob("**/tests/test_*.py")
    )
    lines = [
        "# Software test catalogue",
        "",
        "Use this catalogue when a CI or local test fails. Each row gives the test name "
        "and the behaviour asserted. Parametrisation can produce several cases from one "
        "definition. The scientific endpoints are explained in [Interpreting results]"
        "(interpretation.md).",
        "",
        "From the checkout, run `python -m pytest -q tests` for the core suite. To isolate a "
        "failure, run `python -m pytest -q path/to/test_file.py -k test_name -vv`. The "
        "benchmark runbook gives each suite its required working directory and environment.",
        "",
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tests = sorted(
            (
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
            ),
            key=lambda n: n.lineno,
        )
        if not tests:
            continue
        lines.extend(
            [
                f"## {path.relative_to(root).as_posix()}",
                "",
                "| Named test | What it checks |",
                "|---|---|",
            ]
        )
        for case in tests:
            note = inspect.cleandoc(ast.get_docstring(case) or case.name[5:].replace("_", " "))
            lines.append(f"| `{case.name}` | {clean(value=note.splitlines()[0])} |")
        lines.append("")
    return "\n".join(lines)


def build(*, destination: Path, check: bool) -> None:
    """Write reproducible Markdown pages or check committed pages for drift.

    Args:
        destination: Manual source folder.
        check: Fail if a generated page differs from the checked-in document.

    Returns:
        None.
    """
    with (ROOT / "pyproject.toml").open("rb") as stream:
        scripts = tomllib.load(stream)["project"]["scripts"]
    with Path(__file__).with_name("option_notes.tsv").open() as stream:
        notes = {row["option"]: row["meaning"] for row in csv.DictReader(stream, delimiter="\t")}
    pages = {
        f"reference/{cmd}.md": command_page(
            command=cmd, parser=parser_for(entry=entry), notes=notes
        )
        for cmd, entry in sorted(scripts.items())
    }
    pages["software-tests.md"] = test_catalogue(root=ROOT)
    for relative, content in pages.items():
        path = destination / relative
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Generated manual page is stale: {relative}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(content, encoding="utf-8")
    logging.info("%d manual pages %s", len(pages), "checked" if check else "written")


def main(*, argv: list[str] | None = None) -> None:
    """Refresh or verify reference pages from the live checkout.

    Args:
        argv: Named arguments for tests, or None for command-line arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=MANUAL)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    build(destination=args.destination, check=args.check)


if __name__ == "__main__":
    main()
