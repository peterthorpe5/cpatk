"""Require a Google-style description of inputs and outputs throughout the repository."""

import ast
import re
from pathlib import Path

import pytest


@pytest.mark.parametrize("folder", ["cpatk", "scripts", "benchmarks", "tests"])
def test_function_documentation(folder):
    """Check actual function signatures against their documented inputs and return sections.

    Args:
        folder: Top-level Python source or test directory to inspect.

    Returns:
        None. An assertion identifies the file, line and missing documentation.
    """
    root = Path(__file__).resolve().parents[1]
    issues = []
    files = sorted((root / folder).rglob("*.py"))
    assert files
    for path in files:
        module = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(module):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            doc = ast.get_docstring(fn) or ""
            names = [
                value.arg
                for value in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
                if value.arg not in ("self", "cls")
            ]
            if fn.args.vararg:
                names.append("*" + fn.args.vararg.arg)
            if fn.args.kwarg:
                names.append("**" + fn.args.kwarg.arg)
            where = f"{path.relative_to(root)}:{fn.lineno} {fn.name}"
            if not doc or doc.startswith(("Args:", "Returns:")):
                issues.append(f"{where} needs a summary")
            arguments = doc.partition("\nArgs:\n")[2].split("\n\n")[0]
            for name in names:
                if not re.search(rf"^ +{re.escape(name)}(?: \([^)]+\))?:\s*\S", arguments, re.M):
                    issues.append(f"{where} needs an Args entry for {name}")
            if not re.search(r"^((Returns)|(Yields)):\n +\S", doc, re.M):
                issues.append(f"{where} needs an output description")
    assert not issues, "\n".join(issues)
