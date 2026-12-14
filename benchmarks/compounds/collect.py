"""Build the overview of the two independent compound experiments from completed jobs."""

from __future__ import annotations

import argparse
import base64
import html
import json
import logging
import tempfile
from pathlib import Path

import pandas as pd

from benchmarks.compounds.report import NAMES, STYLE


def collect(*, root: Path, cell_health_dir: Path | None = None) -> Path:
    """Validate the stage receipts and summarise primary results without pooling experiments.

    Args:
        root: Benchmark directory containing bbbc021 and lincs runner outputs.
        cell_health_dir: Optional existing full Cell Health run with verified model tables.

    Returns:
        Offline overview with relative links to both standalone study reports.
    """
    bits = [
        '<!doctype html><html lang="en-GB"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width, initial-scale=1"><title>CPATK | Unseen compounds</title>'
        f'<style>{STYLE}</style><main><header><p class="mark">CPATK / Public studies 2 and 3</p>'
        "<h1>Mechanism recovery on unseen compounds</h1><p>All doses and replicate wells of "
        "the query compound are excluded from the reference set and model fit. Each study "
        "uses its own measurements and labels.</p></header>"
    ]
    if cell_health_dir is not None:
        model = cell_health_dir / "models"
        verification = pd.read_table(model / "public_verification.tsv")
        if (
            set(verification.representation) != {"Scaled features", "PCA", "CPATK encoder"}
            or not verification.status.eq("verified").all()
        ):
            raise ValueError("Cell Health verification records include an unsuccessful check.")
        line = pd.read_table(model / "by_line.tsv")
        run = json.loads((model / "run.json").read_text())
        line["expected_credit"] = line.expected * line.scored
        stats = line.groupby(["candidate_set", "method"], as_index=False).agg(
            correct_credit=("match_credit", "sum"),
            scored=("scored", "sum"),
            expected_credit=("expected_credit", "sum"),
        )
        stats["rate"] = stats.correct_credit / stats.scored
        stats["chance"] = stats.pop("expected_credit") / stats.scored
        bits.append(
            "<section><h2>Cell Health · guide recovery on unseen plates</h2>"
            f"<p>Existing verified run, {html.escape(str(run['device']))}, Slurm job "
            f"{html.escape(str(run.get('slurm_job_id') or 'unreported'))}. The query "
            "is a well and the target is guide identity. Compare address rules within "
            "this table. The two chemical studies below use a different target.</p>"
            f'<div class="scroll">{stats.to_html(index=False, border=0, float_format="%.4f")}'
            "</div></section>"
        )
    for study, name in NAMES.items():
        stage = root / study
        receipt = json.loads((stage / "benchmark_complete.json").read_text())
        settings = json.loads((stage / "settings.json").read_text())
        if receipt["settings"]["stage"] != study or settings["study"] != study:
            raise ValueError(f"Mismatched study identity in {stage}")
        for required in ("index.html", "queries.tsv.gz", "paired_differences.tsv", "inputs.tsv"):
            if not (stage / required).is_file() or not (stage / required).stat().st_size:
                raise ValueError(f"Missing evidence: {stage / required}")
        metrics = pd.read_table(stage / "metrics.tsv")
        primary = metrics.loc[
            metrics.rule.eq("other_compound") & metrics.seed.eq(settings["primary_seed"])
        ]
        if len(primary) != 3 or primary.method.nunique() != 3 or primary.scored.min() < 1:
            raise ValueError(f"Study lacks three scored primary representations: {study}")
        table = primary[
            [
                "method",
                "scored",
                "correct_credit",
                "treatment_accuracy",
                "treatment_chance",
                "compound_accuracy",
                "balanced_accuracy",
            ]
        ]
        clipped = pd.read_table(stage / "sensitivity_metrics.tsv")
        clipped = clipped.loc[
            clipped.rule.eq("other_compound") & clipped.seed.eq(settings["primary_seed"])
        ]
        if set(clipped.method) != set(primary.method):
            raise ValueError(f"Incomplete clipped comparison for {study}")
        table = table.merge(
            clipped[["method", "correct_credit", "treatment_accuracy"]].rename(
                columns={"correct_credit": "capped_credit", "treatment_accuracy": "capped_accuracy"}
            ),
            on="method",
            validate="one_to_one",
        )
        encoded = base64.b64encode((stage / "index.html").read_bytes()).decode("ascii")
        bits.append(
            f"<section><h2>{html.escape(name)}</h2><p>Primary seed "
            f"{settings['primary_seed']}. Accuracy and expectation are fractions. "
            "The last two columns give the post hoc ±10 IQR sensitivity.</p>"
            f'<div class="scroll">{table.to_html(index=False, border=0, float_format="%.3f")}'
            f'</div><p><a href="{study}/index.html">Open the full study report, other seeds, '
            "paired intervals and query evidence</a></p>"
        )
        bits.append(
            f'<p><a download="CPATK_{study}_report.html" '
            f'href="data:text/html;base64,{encoded}">Download the standalone '
            f"{html.escape(name)} report with all evidence</a></p></section>"
        )
    bits.append(
        "<section><h2>How this relates to Cell Health</h2><p>The first public study "
        "retrieves known guide identities on an unseen plate. These two studies predict "
        "a known mechanism for a chemically held-out compound. Each endpoint has its own "
        "denominator and random-candidate expectation.</p></section></main></html>"
    )
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as stream:
        stream.write("".join(bits))
    dest = root / "index.html"
    Path(stream.name).replace(dest)
    return dest


def main(*, argv: list[str] | None = None) -> None:
    """Write the two-study index after validating both completion receipts.

    Args:
        argv: Named command-line arguments or None.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cell-health-dir", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    logging.info("Wrote %s", collect(root=args.run_dir, cell_health_dir=args.cell_health_dir))


if __name__ == "__main__":
    main()
