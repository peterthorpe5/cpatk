"""Export per-function execution evidence from Coverage.py's JSON report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def audit_functions(*, report: dict, output: Path) -> int:
    """List the tests that entered each package or release-script function.

    Args:
        report: Coverage.py JSON output with function regions and line-level contexts.
        output: Destination TSV for fully qualified names, test contexts and line counts.

    Returns:
        Number of functions without an executed body line in a named test context.

    Raises:
        ValueError: The report lacks package functions or context information.
    """
    rows = []
    for name, data in sorted(report["files"].items()):
        parts = Path(name).parts
        if not {"cpatk", "scripts"}.intersection(parts) or "functions" not in data:
            continue
        if "contexts" not in data:
            raise ValueError("Generate coverage JSON with --show-contexts.")
        for function, region in sorted(data["functions"].items()):
            if not function:
                continue
            contexts = sorted(
                {
                    ctx
                    for line in region["executed_lines"]
                    for ctx in data["contexts"].get(str(line), [])
                    if ctx and "test" in ctx
                }
            )
            rows.append(
                [
                    name,
                    function,
                    region["summary"]["covered_lines"],
                    region["summary"]["num_statements"],
                    "|".join(contexts),
                ]
            )
    if not rows:
        raise ValueError("No package functions found in the coverage report.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["module", "function", "executed_statements", "statements", "test_contexts"]
        )
        writer.writerows(rows)
    return sum(not row[-1] for row in rows)


def main() -> None:
    """Exit non-zero if a function lacks behavioural test execution evidence.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    missing = audit_functions(
        report=json.loads(args.coverage_json.read_text(encoding="utf-8")), output=args.output
    )
    print(f"Functions without test execution evidence: {missing}")
    raise SystemExit(int(missing > 0))


if __name__ == "__main__":
    main()
