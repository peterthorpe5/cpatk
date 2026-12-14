"""Write a portable study report with the exact denominators and downloadable evidence."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd

from benchmarks.compounds.evaluate import PRIMARY

NAMES = {"bbbc021": "BBBC021 · MCF-7", "lincs": "LINCS · U2OS, 24 hours"}
STYLE = """
body{font:16px/1.55 system-ui,sans-serif;color:#142e36;background:#f4f7f7;margin:0}
main{max-width:1100px;margin:auto;padding:24px}header,section{background:white;border:1px solid
#cee1de;padding:clamp(16px,3vw,32px);margin-bottom:16px;border-radius:8px}header{border-top:
7px solid #176b67}h1,h2{font-family:Georgia,serif;line-height:1.22}h1{font-size:2.6rem;margin:0}
h2{margin-top:0}p{max-width:80ch}a{color:#075e65}table{border-collapse:collapse;width:100%;
font-variant-numeric:tabular-nums}th,td{padding:7px;text-align:left;border-bottom:1px solid
#dae4e2}th{background:#e8f2f1}tr:nth-child(even){background:#f9fbfb}.scroll{overflow:auto}
.bar{background:#e4edeb;display:block;height:12px;max-width:48rem}.fill{height:100%;
background:#19756e;display:block}.mark{font-weight:650;color:#125f5b}summary{cursor:pointer}
@media print{body{background:white}section,header{border:0}}
"""


def write_report(*, directory: Path) -> Path:
    """Render the prespecified seed, sensitivity results and auditable tables into one HTML file.

    Args:
        directory: Completed numerical tables and settings for one study.

    Returns:
        Path to the offline, standalone HTML.
    """
    settings = json.loads((directory / "settings.json").read_text())
    metrics = pd.read_table(directory / "metrics.tsv")
    paired = pd.read_table(directory / "paired_differences.tsv")
    primary = metrics.loc[metrics.rule.eq(PRIMARY) & metrics.seed.eq(settings["primary_seed"])]
    heading = NAMES[settings["study"]]
    pieces = [
        f'<!doctype html><html lang="en-GB"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{heading} | CPATK</title>'
        f'<style>{STYLE}</style><main><header><p class="mark">CPATK / Public benchmarks</p>'
        f"<h1>{heading}</h1><p>Can a morphology profile recover the annotated mechanism of a "
        f"compound withheld from training at every dose?</p></header>"
    ]
    pieces.append(
        f"<section><h2>Top-one mechanism recovery</h2><p>Primary seed "
        f"{settings['primary_seed']} · {html.escape(settings['device'].upper())}. "
        "Each bar shows the percentage of eligible compound–dose queries assigned "
        "correctly by nearest-neighbour cosine distance. The axis runs from 0 to 100%.</p>"
    )
    for row in primary.itertuples(index=False):
        pct = 100 * row.treatment_accuracy
        pieces.append(
            f"<p><b>{html.escape(row.method)}</b> · {row.correct_credit:g}/{row.scored} "
            f'({pct:.2f}%)<span class="bar"><i class="fill" style="width:{pct:.3f}%">'
            "</i></span></p>"
        )
    row = primary.iloc[0]
    pieces.append(
        f"<p>{int(row.compounds)} compounds · {int(row.mechanisms)} mechanisms · "
        f"{int(row.attempted)} attempted doses. A uniformly sampled eligible reference "
        f"has a {100 * row.treatment_chance:.2f}% mean probability of sharing the answer."
        "</p></section><section><h2>Does the encoder improve on its comparators?</h2>"
        "<p>The paired difference gives each compound equal weight. Intervals resample "
        "compounds within mechanism and condition on these fitted predictions and these "
        "classes. They do not capture new model fits or chemical families.</p>"
    )
    subset = paired.loc[paired.rule.eq(PRIMARY) & paired.seed.eq(settings["primary_seed"])]
    for r in subset.itertuples(index=False):
        pieces.append(
            f"<p><b>Encoder minus {html.escape(r.baseline)}</b> · "
            f"{100 * r.difference:+.2f} percentage points (95% interval "
            f"{100 * r.lower95:+.2f} to {100 * r.upper95:+.2f}). "
            f"Improved for {r.improved}, tied for {r.tied}, lower for {r.worsened} "
            "compounds.</p>"
        )
    pieces.append(
        "</section><section><h2>All seeds and address sensitivity</h2><p>Rates below "
        "are fractions between 0 and 1. Treatment accuracy counts each dose once. "
        "Compound accuracy weights each compound equally. Balanced accuracy first "
        "averages doses within compound and then compounds within mechanism. The "
        "address sensitivity removes references sharing any constituent well address "
        "with the query. Compare denominators before comparing rates.</p>"
    )
    pieces.append(
        '<div class="scroll">'
        + metrics.to_html(index=False, float_format=lambda v: f"{v:.4f}", border=0, na_rep="—")
        + "</div></section>"
    )
    sensitivity = pd.read_table(directory / "sensitivity_metrics.tsv")
    clipped = sensitivity.loc[
        sensitivity.rule.eq(PRIMARY),
        [
            "method",
            "scored",
            "correct_credit",
            "treatment_accuracy",
            "compound_accuracy",
            "balanced_accuracy",
        ],
    ]
    pieces.append(
        "<section><h2>Sensitivity to extreme scaled features</h2><p>Some positive "
        "training IQRs were very small. In a post hoc sensitivity analysis, every "
        "method used the same scaled inputs capped at ±10 training IQRs and the "
        "primary seed. The outer folds and eligible candidates were preserved. "
        "A change in ordering makes a method recommendation dependent on preprocessing."
        "</p><div class='scroll'>"
        + clipped.to_html(index=False, border=0, float_format=lambda v: f"{v:.4f}")
        + "</div></section>"
    )
    pieces.append(
        "<section><h2>Trace a result</h2><p>Start with queries for candidate counts, "
        "ties and exclusions. Inspect treatments for well support and folds for training "
        "sizes. Feature fits contain the training-only medians, IQRs and retention for "
        "each held-out compound. All evidence downloads are embedded in this page.</p><ul>"
    )
    for path in sorted(directory.iterdir()):
        if path.suffix not in {".tsv", ".gz", ".json"}:
            continue
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        pieces.append(
            f'<li><a download="{path.name}" href="data:application/octet-stream;'
            f'base64,{data}">{path.name}</a></li>'
        )
    pieces.append("</ul></section></main></html>")
    dest = directory / "index.html"
    dest.write_text("".join(pieces), encoding="utf-8")
    return dest
