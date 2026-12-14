"""Build the HTML index and evidence tables for one complete benchmark directory."""

from __future__ import annotations

import base64
import html
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from runner import EXPECTED, STAGES, check_files

from cpatk.explorer import profile_explorer

CSS = """
:root{color-scheme:light;--ink:#172e35;--muted:#4c626a;--green:#12665b;--rule:#ceddd9}
*{box-sizing:border-box}body{margin:0;background:#f5f7f5;color:var(--ink);
font:16px/1.48 system-ui,-apple-system,sans-serif}main{max-width:1080px;margin:auto;padding:24px}
header,section{background:white;padding:clamp(18px,3vw,35px);margin-bottom:16px;
border:1px solid var(--rule);border-radius:7px}header{border-top:6px solid var(--green)}
h1,h2{font-family:Georgia,serif;line-height:1.2}h1{font-size:clamp(32px,5vw,52px);margin:0 0 12px}
h2{margin:0 0 10px;font-size:26px}p{max-width:80ch;margin:0 0 12px}
a{color:var(--green);text-underline-offset:3px}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.92rem}th{text-align:left;background:#e7f2ee}
th,td{padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
tbody tr:nth-child(even){background:#f7f9f8}nav{display:flex;gap:15px;flex-wrap:wrap}
nav{margin-top:12px}
.plotline{display:grid;grid-template-columns:minmax(8em,1fr) 2fr 4.8em;
align-items:center;gap:8px;margin:.3em 0}
.track{display:block;background:#e1e9e6;height:.65em;border-radius:3px}
.bar{display:block;background:#217b71;height:100%;border-radius:3px}
.bar.alt{background:#a45d2a}
.plotline strong{text-align:right;font-variant-numeric:tabular-nums}
small{color:var(--muted)}
@media print{body,main{background:white;padding:0}section,header{border:0}}
"""


def evidence_link(*, root: Path, url: str, label: str, portable: bool) -> str:
    """Build an archive link or embed a numerical/figure download in the portable summary.

    Args:
        root: Run directory containing the verified report artefacts.
        url: Relative evidence location or an external primary-source URL.
        label: Human-readable link text.
        portable: Embed local documents that can be used independently.

    Returns:
        Escaped HTML link or an archive-path label.
    """
    title = html.escape(label)
    if not portable or url.startswith("https://"):
        return f'<a href="{html.escape(url, quote=True)}">{title}</a>'
    if url.endswith(".html"):
        return f"<small>{title} in the full archive · <code>{html.escape(url)}</code></small>"
    path = root / url
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<a download="{html.escape(path.name, quote=True)}" '
        f'href="data:application/octet-stream;base64,{payload}">{title}</a>'
    )


def address_chart(*, public: pd.DataFrame) -> str:
    """Show the same public representations under both position policies on a common scale.

    Args:
        public: Per-line query counts and credits under both candidate rules.

    Returns:
        Accessible chart with explicit percentages and denominators.
    """
    rates = public.groupby(["candidate_set", "method"])[["scored", "match_credit"]].sum()
    rates["percent"] = 100 * rates.match_credit / rates.scored
    scale = max(5, 5 * int(rates.percent.max() // 5 + 1))
    parts = [
        "<section><h2>What changes when the well address changes?</h2>",
        "<p>Correct top-one guide matches among eligible wells, summed across cell lines. "
        "Both groups below use the same axis. Compare each representation under the rule "
        "that reflects your experimental design.</p>",
    ]
    for mode, label, colour in [
        ("other_plate", "Other plate, any address", ""),
        ("other_plate_different_well", "Other plate, different address", " alt"),
    ]:
        if mode not in rates.index.get_level_values("candidate_set"):
            continue
        parts.append(f"<h3>{label}</h3>")
        for method, row in rates.loc[mode].iterrows():
            parts.append(
                f'<div class="plotline"><span>{html.escape(method)}</span>'
                f'<span class="track" aria-hidden="true"><i class="bar{colour}" '
                f'style="width:{100 * row.percent / scale:.3f}%"></i></span>'
                f"<strong>{row.percent:.2f}%</strong></div>"
            )
        parts.append(
            f"<small>Axis 0–{scale}% · {int(rates.loc[mode].scored.iloc[0]):,} "
            "eligible query wells per representation</small>"
        )
    parts.append("</section>")
    return "".join(parts)


def score_panel(*, root: Path, public: pd.DataFrame) -> str:
    """Combine three matched public comparisons for the portable study selector.

    Args:
        root: Completed benchmark directory with the two chemical metric tables.
        public: Held-out guide scores for each line and address rule.

    Returns:
        Self-contained score controls and bars. Partial runs retain their static tables.
    """
    measures = ["retrieval", "expected", "match_credit", "scored"]
    methods = ["Scaled features", "PCA", "CPATK encoder"]
    if set(public.cell_line) != {"A549", "ES2", "HCC44"} or set(public.method) != set(methods):
        return ""
    keys = ["candidate_set", "method"]
    if (
        public.duplicated([*keys, "cell_line"]).any()
        or len(public) != 18
        or set(public.candidate_set) != {"other_plate", "other_plate_different_well"}
        or public[measures].isna().any().any()
        or public.scored.le(0).any()
    ):
        return ""
    frame = public[[*keys, "cell_line", *measures]].copy()
    total = (
        frame.assign(null_credit=frame.expected * frame.scored)
        .groupby(keys)[["match_credit", "scored", "null_credit"]]
        .sum()
        .reset_index()
    )
    total["cell_line"] = "All"
    total["retrieval"] = total.match_credit / total.scored
    total["expected"] = total.pop("null_credit") / total.scored
    health = pd.concat([frame, total], ignore_index=True).rename(
        columns={"scored": "queries", "match_credit": "matches", "expected": "chance"}
    )
    health["study"] = "health"
    rows = health.to_dict("records")
    columns = [
        "method",
        "seed",
        "scored",
        "compounds",
        "correct_credit",
        "treatment_accuracy",
        "treatment_chance",
        "compound_accuracy",
    ]
    for study in ("bbbc021", "lincs"):
        for source, scaling, seeds in [
            ("metrics.tsv", "primary", [42, 101, 202]),
            ("sensitivity_metrics.tsv", "capped_10_iqr", [42]),
        ]:
            path = root / study / source
            if not path.is_file() or not path.stat().st_size:
                return ""
            drug = pd.read_table(path)
            if set(columns + ["rule"]) - set(drug):
                return ""
            drug = drug.loc[drug.rule.eq("other_compound"), columns].copy()
            expected = {(method, seed) for method in methods for seed in seeds}
            if (
                len(drug) != len(expected)
                or set(zip(drug.method, drug.seed)) != expected
                or drug.isna().any().any()
                or drug.scored.le(0).any()
            ):
                return ""
            drug["study"] = study
            drug["scaling"] = scaling
            rows.extend(drug.to_dict("records"))
    template = Path(__file__).with_name("score_panel.html").read_text(encoding="utf-8")
    data = json.dumps(rows, allow_nan=False).replace("<", r"\u003c")
    return template.replace("PANELDATA", data)


def build_report(*, root: Path) -> Path:
    """Read completed stage outputs and atomically write a linked offline HTML report.

    Args:
        root: Run directory with the eight completed stage directories.

    Returns:
        Path to the report, with relative links to its supporting evidence.
    """
    for stage in STAGES:
        receipt = root / stage / "benchmark_complete.json"
        if not receipt.is_file():
            raise ValueError(f"Complete the {stage} stage before building a combined report.")
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if record["settings"]["stage"] != stage:
            raise ValueError(f"Mismatched completion record for {stage}")
        check_files(out=root / stage, stage=stage)
    raw = pd.read_table(root / "raw/assay_runs.tsv")
    designs = pd.read_table(root / "raw/assay_designs.tsv")
    raw_labels = {
        "design": "Design",
        "seeds": "Seeds",
        "scored": "Scored wells",
        "top1": "Mean retrieval (%)",
        "expected": "Chance (%)",
        "minimum": "Minimum (%)",
        "maximum": "Maximum (%)",
    }
    for col in ("top1", "expected", "minimum", "maximum"):
        if col in designs:
            designs[col] = 100 * designs[col]
    designs = designs.rename(columns=raw_labels)
    decisions = pd.read_table(root / "latent/synthetic_validation_decision_summary.tsv")
    public = pd.read_table(root / "public-full/models/by_line.tsv")
    names = ["cell_line", "method", "scored", "match_credit", "retrieval", "expected"]
    strict = public.loc[public.candidate_set.eq("other_plate_different_well"), names].copy()
    strict[["retrieval", "expected"]] *= 100
    strict.columns = [
        "Cell line",
        "Representation",
        "Scored wells",
        "Match credit",
        "Top-one (%)",
        "Chance (%)",
    ]
    way = pd.read_table(root / "way/way_reproduction.tsv")
    way["CPATK (%)"] = way.recomputed_fraction * 100
    way_table = way[["cell_line", "endpoint", "strong_groups", "tested_groups", "CPATK (%)"]].copy()
    way_table.columns = ["Cell line", "Replicate definition", "Above null", "Groups", "CPATK (%)"]
    kalinin = pd.read_table(root / "kalinin/kalinin_reproduction.tsv")
    kt = kalinin[
        [
            "normalisation",
            "cell_line",
            "rule",
            "tested_guides",
            "published_percent",
            "recomputed_percent",
        ]
    ].copy()
    kt.columns = [
        "Scaling",
        "Cell line",
        "Plate and address rule",
        "Guides",
        "Published (%)",
        "CPATK (%)",
    ]
    tests = []
    for file in EXPECTED["tests"]:
        tree = ET.parse(root / "tests" / file).getroot()
        suites = list(tree.iter("testsuite"))
        totals = [
            sum(int(row.get(col, 0)) for row in suites)
            for col in ("tests", "failures", "errors", "skipped")
        ]
        tests.append([Path(file).stem, *totals])
    panels = [
        (
            "Raw assays",
            f"{len(raw)} design–seed combinations, {int(raw.sites.sum()):,} image sites and "
            f"{int(raw.wells.sum()):,} physical wells. Queries without a repeat have no score.",
            designs,
            [("Raw assay report", "raw/index.html")],
        ),
        (
            "Synthetic representations",
            "Five seeds per scenario compare compound identity recovery in held-out profiles. "
            "Inspect source and batch agreement alongside retrieval rates. Values are fractions.",
            decisions.rename(
                columns={
                    "scenario": "Scenario",
                    "decision": "Decision",
                    "native_validation_top1_mean": "Encoder",
                    "pca_validation_top1_mean": "PCA",
                    "raw_validation_top1_mean": "Scaled features",
                    "native_batch_leakage_mean": "Same-batch neighbours",
                }
            )[
                [
                    "Scenario",
                    "Decision",
                    "Encoder",
                    "PCA",
                    "Scaled features",
                    "Same-batch neighbours",
                ]
            ],
            [("Latent report", "latent/index.html")],
        ),
        (
            "Held-out public profiles",
            "The query and its references come from different plates and well addresses. "
            "Rates and chance refer to guide-bearing wells, summarised within each cell line.",
            strict,
            [
                ("Public baseline", "public/index.html"),
                ("Full public analysis", "public-full/index.html"),
                ("Query evidence", "public-full/models/heldout_queries.tsv.gz"),
            ],
        ),
        (
            "Published replicate correlations",
            f"{int(way.matches_reference_precision.sum())}/{len(way)} "
            "notebook endpoints match the printed fractions and thresholds.",
            way_table,
            [
                ("Counts and null thresholds", "way/way_reproduction.tsv"),
                ("Way et al.", "https://doi.org/10.1091/mbc.E20-12-0784"),
            ],
        ),
        (
            "Published retrieval against controls",
            f"{int(kalinin.difference_pp.eq(0).sum())}/{len(kalinin)} "
            "cell-line percentages match Figure 3A. Each row covers 100 guides and ranks a "
            "replicate against cutting controls.",
            kt,
            [
                ("Full comparison", "kalinin/kalinin_reproduction.tsv"),
                ("Per-query AP", "kalinin/kalinin_query_ap.tsv.gz"),
                ("Archived figure", "kalinin/kalinin_figure3a_archive.pdf"),
                ("Guide-level agreement", "kalinin/kalinin_archive_guide_check.tsv.gz"),
                ("Kalinin et al.", "https://doi.org/10.1038/s41467-025-60306-2"),
            ],
        ),
        (
            "Software checks",
            "Counts come from the test reports written during this run. Optional integration "
            "or rendering tests record a skip when their local prerequisite is absent.",
            pd.DataFrame(tests, columns=["Suite", "Collected", "Failures", "Errors", "Skipped"]),
            [],
        ),
    ]
    for study, title in [("bbbc021", "BBBC021 · MCF-7"), ("lincs", "LINCS · U2OS, 24 hours")]:
        frame = pd.read_table(root / study / "metrics.tsv")
        panels.append(
            (
                title,
                "Independent held-compound mechanism retrieval. Rates are fractions. "
                "Each dose and replicate of the test compound was excluded from training.",
                frame.loc[frame.rule.eq("other_compound")],
                [
                    ("Study report", f"{study}/index.html"),
                    ("Per-query evidence", f"{study}/queries.tsv.gz"),
                    ("Paired differences", f"{study}/paired_differences.tsv"),
                ],
            )
        )
    page = [
        '<!doctype html><html lang="en-GB"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>CPATK benchmark results</title><style>{CSS}</style><main><header>",
        "<h1>CPATK benchmark results</h1><p>Profile construction, held-out retrieval "
        "and three public studies with two published Cell Health comparisons.</p>",
        '<nav><a href="#s0">Synthetic assays</a><a href="#s2">Public profiles</a>'
        '<a href="#s3">Published comparisons</a><a href="#figures">Figures</a></nav></header>',
    ]
    page.append(score_panel(root=root, public=public))
    page.append(address_chart(public=public))
    joint = root / "public-full/models/joint/coordinates.parquet"
    if joint.is_file():
        page.append(profile_explorer(table=pd.read_parquet(joint)))
    downloads = {}
    for i, (title, text, frame, links) in enumerate(panels):
        page.extend(
            [
                f'<section id="s{i}"><h2>{html.escape(title)}</h2><p>{html.escape(text)}</p>',
                '<div class="scroll">',
                frame.to_html(index=False, border=0, na_rep="—", float_format=lambda n: f"{n:.3f}"),
                "</div><nav>",
            ]
        )
        for label, url in links:
            key = f"CPATK_LINK_{len(downloads)}_END"
            downloads[key] = (url, label)
            page.append(key)
        page.append("</nav></section>")
    page.append('<section id="figures"><h2>Editable figures</h2><nav>')
    for file in EXPECTED["figures"]:
        key = f"CPATK_LINK_{len(downloads)}_END"
        downloads[key] = ("figures/" + file, Path(file).stem.replace("_", " "))
        page.append(key)
    page.append("</nav></section></main></html>")
    for portable, filename in [(False, "index.html"), (True, "benchmark_summary.html")]:
        dest = root / filename
        parts = [
            evidence_link(root=root, url=downloads[p][0], label=downloads[p][1], portable=portable)
            if p in downloads
            else p
            for p in page
        ]
        with tempfile.NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="utf-8") as out:
            out.write("".join(parts))
            tmp = Path(out.name)
        tmp.replace(dest)
    return root / "index.html"
