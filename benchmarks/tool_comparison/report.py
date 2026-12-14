"""Tabulate matched comparisons and render the portable Cell Health report."""

from __future__ import annotations

import html
from pathlib import Path
from string import Template

import pandas as pd

from .compare import RULES

METHODS = {
    "top1_credit": ("CPATK", "native"),
    "robustize_credit": ("Pycytominer + copairs · IQR", "robust"),
    "standardize_credit": ("Pycytominer + copairs · SD", "standard"),
}
TITLES = {
    RULES[0]: "Any address on another plate",
    RULES[1]: "A different address on another plate",
}


def summarise(*, queries: pd.DataFrame) -> pd.DataFrame:
    """Aggregate paired scores over identical eligible wells at three resolutions.

    Args:
        queries: Per-well evidence with excluded controls and both address rules.

    Returns:
        Overall, cell-line and plate estimates for each rule, without pooling rules.
    """
    records = []
    for rule in RULES:
        scored = queries[queries.rule.eq(rule) & queries.status.eq("scored")]
        if scored.empty:
            raise ValueError(f"Missing scored rule: {rule}")
        for level in ("overall", "cell_line", "plate"):
            groups = [("All", scored)] if level == "overall" else scored.groupby(level, sort=True)
            for item, g in groups:
                changes = g.standard_change
                records.append(
                    dict(
                        rule=rule,
                        level=level,
                        group=item,
                        n=len(g),
                        line="All" if level == "overall" else g.cell_line.iloc[0],
                        chance=g.expected.mean(),
                        top1_credit=g.top1_credit.sum(),
                        robustize_credit=g.robustize_credit.sum(),
                        standardize_credit=g.standardize_credit.sum(),
                        cpatk_accuracy=g.top1_credit.mean(),
                        robustize_accuracy=g.robustize_credit.mean(),
                        standardize_accuracy=g.standardize_credit.mean(),
                        same_nearest=int(g.same_nearest.sum()),
                        same_credit=int(g.same_credit.sum()),
                        mean_ap_audit=g.cpatk_ap.mean(),
                        mean_ap_copairs=g.robustize_ap.mean(),
                        mean_ap_standard=g.standardize_ap.mean(),
                        max_abs_ap_delta=g.ap_delta_abs.max(),
                        standard_gained=int((changes > 0).sum()),
                        standard_lost=int((changes < 0).sum()),
                        standard_unchanged=int((changes == 0).sum()),
                        standard_change_pp=100 * changes.mean(),
                    )
                )
    return pd.DataFrame(records)


def panel(*, summary: pd.DataFrame, rule: str) -> str:
    """Create an accessible results panel for one matching rule.

    Args:
        summary: Estimates produced by summarise.
        rule: Which eligibility restriction to display.

    Returns:
        Escaped HTML with quantitative bars and a table of paired changes.
    """
    part = summary[summary.rule.eq(rule)]
    total = part.loc[part.level.eq("overall")].iloc[0]
    sections = []
    for _, row in part.loc[part.level.ne("plate")].iterrows():
        name = html.escape(str(row.group))
        bars = []
        for metric, (label, style) in METHODS.items():
            pct = 100 * row[metric] / row.n
            width = min(100, pct / 0.30)
            bars.append(
                f'<div class="bar {style}"><span>{label}</span>'
                f'<div class="track"><i style="width:{width:.6f}%"></i></div>'
                f"<strong>{row[metric]:g} · {pct:.2f}%</strong></div>"
            )
        sections.append(
            f"<article><h3>{name} <small>{row.n:,} wells · "
            f"chance {100 * row.chance:.2f}%</small></h3>{''.join(bars)}</article>"
        )
    columns = [
        "group",
        "standard_gained",
        "standard_lost",
        "standard_unchanged",
        "standard_change_pp",
    ]
    pairs = part.loc[part.level.ne("plate"), columns].copy()
    pairs.columns = ["Group", "Gained", "Lost", "Unchanged", "Change (pp)"]
    table = pairs.to_html(index=False, border=0, float_format="{:+.2f}".format)
    plates = part.loc[part.level.eq("plate"), ["line", "group", "n", *METHODS]].copy()
    plates.columns = ["Cell line", "Plate", "Queries", "CPATK", "IQR", "SD"]
    by_plate = plates.to_html(index=False, border=0, float_format="{:g}".format)
    return (
        f"<h2>{TITLES[rule]}</h2><p>The matched analyses agreed on the first well in "
        f"<b>{total.same_nearest:,} of {total.n:,}</b> queries and on the top score in "
        f"<b>{total.same_credit:,} of {total.n:,}</b>. Mean average precision was "
        f"{total.mean_ap_audit:.5f} in the CPATK rank audit and "
        f"{total.mean_ap_copairs:.5f} with copairs.</p>"
        '<p class="sub">Correct guide matches · bars span 0–30% · exact values at right</p>'
        f"{''.join(sections)}<h3>What changed with standard deviation scaling?</h3>"
        "<p>Gains and losses count the same wells under both scalings. "
        "Change is in percentage points (pp), relative to CPATK.</p>"
        f'<div class="scroll">{table}</div><details><summary>Inspect all nine plates</summary>'
        f'<div class="scroll">{by_plate}</div></details>'
    )


def render(*, summary: pd.DataFrame, checks: pd.DataFrame, versions: dict[str, str]) -> str:
    """Fill a static local HTML template, including visible discrepancies.

    Args:
        summary: Matched estimates and diagnostics.
        checks: Test names, limits and Boolean results.
        versions: Software names and versions from the run.

    Returns:
        Complete report with no network assets or browser dependencies.
    """
    passed = checks.passed.all()
    template = Template(Path(__file__).with_name("template.html").read_text(encoding="utf-8"))
    return template.substitute(
        state="Agreement verified" if passed else "Discrepancy found",
        css="ok" if passed else "fail",
        packages=html.escape("   ·   ".join(f"{k} {v}" for k, v in versions.items())),
        any_address=panel(summary=summary, rule=RULES[0]),
        different=panel(summary=summary, rule=RULES[1]),
        checks=checks.to_html(index=False, border=0, float_format="{:.4g}".format),
    )
