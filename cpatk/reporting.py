"""HTML report generation for CPATK workflows."""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import os
import shutil
from importlib.resources import files
from pathlib import Path
from typing import Mapping, Optional, Sequence
from urllib.parse import quote

import pandas as pd
from jinja2 import Environment

from cpatk import __version__
from cpatk.explorer import profile_explorer
from cpatk.io import data_frame_to_html_table
from cpatk.method_guidance import ml_nn_method_guide_html

PLOT_SUFFIXES = {".svg", ".png", ".jpg", ".jpeg", ".pdf", ".html", ".htm"}
DEFAULT_MAX_INLINE_SVG_BYTES = 500_000


def _make_anchor(text: str) -> str:
    """Create a safe HTML anchor ID.

    Args:
        text: Text value to parse, format, or include in output.

    Returns:
        HTML-safe, lower-case anchor identifier derived from the supplied section title.
    """
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in text).strip("-")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"table-{slug}-{digest}"


def _normalise_relative_path(*, path: Path, base_dir: Path) -> str:
    """Return a readable relative path where possible.

    Args:
        path: Path to the input or output resource handled by the function.
        base_dir: Directory containing or receiving base resources.

    Returns:
        Readable path relative to the report directory when possible, otherwise the original path
        string.
    """
    return quote(os.path.relpath(path.resolve(), base_dir.resolve()).replace(os.sep, "/"), safe="/")


def _table_help_text(*, name: str, table: pd.DataFrame) -> str:
    """Return short plain-language guidance for recognised report tables.

    Args:
        name: Name identifying the requested option, component, or output.
        table: Input table used by the operation.

    Returns:
        Plain-language interpretation guidance for the recognised table name, or an empty string
        when no specific guidance is registered.
    """
    lowered = name.lower()
    if "metadata" in lowered and "validation" in lowered:
        return (
            "Checks that assay plate/well metadata are present, unique and not confused with"
            " source-transfer plate/well fields."
        )
    if "profile build" in lowered:
        return (
            "Summarises how raw CellProfiler image/object tables were merged into one"
            " image/profile-level table."
        )
    if "preprocessing summary" in lowered:
        return (
            "Records how many profiles/features were retained, how missing values were imputed, and"
            " how scaling/normalisation was applied."
        )
    if "matrix validation" in lowered:
        return (
            "Confirms the final numeric matrix is finite and safe for downstream PCA, neighbours,"
            " MOA and optional AI workflows."
        )
    if "control qc" in lowered or "reference" in lowered:
        return (
            "Checks whether the configured control/reference wells are present and usable before"
            " reference normalisation."
        )
    if "replicate" in lowered:
        return (
            "Shows whether replicate profiles for the same compound are more similar to each other"
            " after preprocessing."
        )
    if "batch" in lowered or "pc association" in lowered:
        return (
            "Reports how strongly metadata such as plate or compound explains the leading PCs; high"
            " plate association may indicate batch structure."
        )
    if "nearest" in lowered or "neighbour" in lowered:
        return (
            "Lists the closest profiles or compounds in feature space; useful for checking whether"
            " similar treatments group together."
        )
    if "clipn" in lowered and "preprocessing" in lowered:
        return (
            "Audits CLIPn-specific matrix preparation, especially missing, NaN and non-finite value"
            " handling before latent modelling. Literal zeros are audited but kept by default."
        )
    if "clipn" in lowered and "status" in lowered:
        return (
            "Reports whether the CLIPn backend ran, failed, or fell back to PCA diagnostic output."
        )
    if "pseudo-anchor" in lowered or "moa" in lowered:
        return (
            "Summarises pseudo-anchor or MOA-style labels. Treat these as hypotheses unless"
            " supported by controls and replicate consistency."
        )
    return (
        "Preview of the linked output table. Use the full TSV/Parquet file for downstream analysis."
    )


def _status_badge(*, name: str, table: pd.DataFrame) -> str:
    """Return a small status badge inferred from common validation columns.

    Args:
        name: Name identifying the requested option, component, or output.
        table: Input table used by the operation.

    Returns:
        HTML badge summarising pass, warning, failure, or informational status inferred from
        recognised validation columns.
    """
    if table.empty:
        return "<span class='badge muted'>empty</span>"
    status_cols = [
        column
        for column in table.columns
        if str(column).lower() in {"status", "backend_run", "decision", "passed"}
    ]
    text_values = []
    for column in status_cols:
        text_values.extend(table[column].dropna().astype(str).str.lower().tolist())
    if any(
        "fail" in value
        or "warn" in value
        or value
        in {
            "error",
            "invalid",
            "not_run",
            "unmatched",
            "duplicate_key",
            "review",
            "false",
            "unseen_label",
            "no_candidates",
            "no_usable_features",
            "no_query_measurements",
            "missing_label_or_block",
        }
        for value in text_values
    ):
        return "<span class='badge warn'>review</span>"
    if text_values and all(
        value in {"ok", "success", "tested", "pass", "passed", "scored", "true"}
        or value.startswith("ok_")
        for value in text_values
    ):
        return "<span class='badge ok'>ok</span>"
    return "<span class='badge muted'>table</span>"


def _make_table_block(
    *,
    name: str,
    table: pd.DataFrame,
    table_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    max_rows: int = 50,
    embed_table: bool = False,
) -> str:
    """Render an HTML section for a table.

    Args:
        name: Name identifying the requested option, component, or output.
        table: Input table used by the operation.
        table_path: Path to the input table displayed or linked in the report.
        output_dir: Directory where generated tables, plots, logs, and audit files are written.
        embed_table: Include the full supplied table as a downloadable gzip TSV.
        max_rows: Maximum number of rows retained or displayed.

    Returns:
        Complete HTML fragment containing the table heading, help text, preview, download link, and
        any status badge.
    """
    escaped = html.escape(name)
    anchor = _make_anchor(name)
    row_note = ""
    if table.shape[0] > max_rows:
        row_note = f"<p class='note'>Showing first {max_rows} of {table.shape[0]} rows.</p>"
    link_block = ""
    if embed_table:
        raw = table.to_csv(sep="\t", index=False).encode("utf-8")
        encoded = base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")
        link_block = (
            f"<p><a download='{anchor}.tsv.gz' href='data:application/gzip;base64,{encoded}'>"
            "Download full TSV.GZ</a></p>"
        )
    elif table_path is not None:
        href = _normalise_relative_path(path=Path(table_path), base_dir=output_dir or Path.cwd())
        link_block = f"<p class='note'><a href='{html.escape(href)}'>Open full table</a></p>"
    help_text = html.escape(_table_help_text(name=name, table=table))
    badge = _status_badge(name=name, table=table)
    return (
        f"<section id='{anchor}' class='table-section'>"
        f"<details><summary><strong>{escaped}</strong> "
        f"<span class='pill'>{table.shape[0]} rows × {table.shape[1]} columns</span>"
        f" {badge}</summary>"
        f"<p class='help'>{help_text}</p>"
        f"{row_note}{link_block}<div"
        f" class='scroll'>{data_frame_to_html_table(data_frame=table, max_rows=max_rows)}"
        "</div></details></section>"
    )


def _copy_asset_if_requested(path: Path, assets_dir: Optional[Path]) -> tuple[Path, str]:
    """Copy an asset and return both copied path and report-relative link.

    Args:
        path: Path to the input or output resource handled by the function.
        assets_dir: Directory containing or receiving assets resources.

    Returns:
        Tuple containing the copied or original asset path and the link text that should be
        embedded in the report.
    """
    if assets_dir is None or not path.is_file():
        return path, path.name
    base = assets_dir.parent.resolve()
    original = path.resolve()
    if path.suffix.lower() in {".html", ".htm"}:
        # A stage report owns links relative to its original directory.
        if original.parent != base and ("report" in path.stem.lower() or path.stem == "index"):
            return path, _normalise_relative_path(path=path, base_dir=base)
    try:
        relative = original.relative_to(base)
    except ValueError:
        folder = hashlib.sha256(str(original.parent).encode()).hexdigest()[:12]
        relative = Path(folder) / path.name
    target = assets_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if original != target.resolve():
        shutil.copy2(src=original, dst=target)
    return target, _normalise_relative_path(path=target, base_dir=base)


def _make_plot_block(
    *,
    path: Path,
    assets_dir: Optional[Path] = None,
    max_inline_svg_bytes: int = DEFAULT_MAX_INLINE_SVG_BYTES,
    output_dir: Optional[Path] = None,
) -> str:
    """Render an HTML section for a plot path.

    Args:
        path: Path to the input or output resource handled by the function.
        assets_dir: Directory containing or receiving assets resources.
        output_dir: Report directory used to resolve links when copying is disabled.
        max_inline_svg_bytes: Maximum SVG size that may be embedded directly in an HTML report.

    Returns:
        Complete HTML fragment embedding or linking the supplied plot asset.
    """
    path = Path(path)
    display_path, href = _copy_asset_if_requested(path=path, assets_dir=assets_dir)
    title = html.escape(path.stem.replace("_", " "))
    context = html.escape(path.parent.name.replace("_", " "))
    if path.stem == "index":
        title = context
        context = html.escape(path.parent.parent.name.replace("_", " "))
        if path.parent.name == "analysis" and path.parent.parent.name.startswith("seed_"):
            title = html.escape(path.parent.parent.parent.name.replace("_", " "))
    if assets_dir is None and output_dir is not None:
        href = _normalise_relative_path(path=path, base_dir=output_dir)
    url = html.escape(href, quote=True)
    preview = ""
    if path.is_file() and path.suffix.lower() in {".svg", ".png", ".jpg", ".jpeg"}:
        source = url
        if path.suffix.lower() == ".svg" and path.stat().st_size <= max_inline_svg_bytes:
            source = "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode(
                "ascii"
            )
        preview = f"<img loading='lazy' src='{source}' alt='{title}'>"
    label = (
        "Open interactive HTML output"
        if path.suffix.lower() in {".htm", ".html"}
        else "Open " + html.escape(display_path.name)
    )
    return (
        f"<article class='plot'><h3>{title}</h3><p class='note'>{context}</p>{preview}"
        f"<a href='{url}'>{label}</a></article>"
    )


def _summary_cards(summary_tables: Mapping[str, pd.DataFrame]) -> str:
    """Create compact cards from recognised summary tables.

    Args:
        summary_tables: Mapping of report section names to summary tables.

    Returns:
        HTML cards containing selected high-level counts and quality metrics extracted from
        recognised summary tables.
    """
    preferred = ["run summary", "profile build summary", "preprocessing summary"]
    ranked = sorted(
        summary_tables,
        key=lambda name: next(
            (i for i, key in enumerate(preferred) if key == name.lower().replace("_", " ")), 9
        ),
    )
    cards = []
    for name in ranked:
        table = summary_tables[name]
        if {"item", "value"}.issubset(table):
            for item, value in table[["item", "value"]].itertuples(index=False, name=None):
                if str(value) == "nan" or len(str(value)) > 35:
                    continue
                cards.append(
                    "<div class='card'><div"
                    f" class='card-label'>{html.escape(str(item).replace('_', ' '))}</div><div"
                    f" class='card-value'>{html.escape(str(value))}</div></div>"
                )
                if len(cards) == 8:
                    break
            if cards:
                break
    return "<div class='card-grid'>" + "".join(cards) + "</div>" if cards else ""


def _result_map(
    *,
    summary_tables: Mapping[str, pd.DataFrame],
    plot_paths: Sequence[Path],
    table_paths: Optional[Mapping[str, Path]],
    output_dir: Path,
) -> str:
    """Create a plain-language map of the report contents.

    Args:
        summary_tables: Mapping of report section names to summary tables.
        plot_paths: Paths of plots to include in the generated report.
        table_paths: Input table paths to load and include in the report.
        output_dir: Directory where generated tables, plots, logs, and audit files are written.

    Returns:
        HTML list mapping report sections to their principal outputs and intended interpretation.
    """
    rows = []
    for name, table in summary_tables.items():
        href = f"#{_make_anchor(name)}"
        source = ""
        if table_paths and name in table_paths:
            source = _normalise_relative_path(path=Path(table_paths[name]), base_dir=output_dir)
        rows.append(
            {
                "section": name,
                "type": "table",
                "size": f"{table.shape[0]} rows × {table.shape[1]} columns",
                "where": source,
                "link": href,
            }
        )
    for path in plot_paths:
        rows.append(
            {
                "section": Path(path).stem.replace("_", " "),
                "type": "plot/output",
                "size": Path(path).suffix.lower().lstrip(".") or "file",
                "where": _normalise_relative_path(path=Path(path), base_dir=output_dir),
                "link": "#plots-and-interactive-outputs",
            }
        )
    if not rows:
        return ""
    data_frame = pd.DataFrame.from_records(rows[:200])
    note = ""
    if len(rows) > 200:
        note = f"<p class='note'>Showing first 200 of {len(rows)} mapped outputs.</p>"
    return (
        "<section><h2>Result map</h2>"
        "<p>This section lists the main tables and plots included in this report, with links back"
        " to the full files where available.</p>"
        f"{note}{data_frame_to_html_table(data_frame=data_frame, max_rows=200)}</section>"
    )


def discover_plot_paths(
    *,
    root_dir: Path,
    output_html: Optional[Path] = None,
    max_plots: int = 200,
) -> list[Path]:
    """Discover plot and interactive-output files below a results directory.

    Args:
        root_dir: Directory containing or receiving root resources.
        output_html: Path of the HTML report to create.
        max_plots: Maximum number of plots included in the report.

    Returns:
        Paths of the written figures, in export order.
    """
    root_dir = Path(root_dir)
    output_html = Path(output_html) if output_html is not None else None
    if not root_dir.exists():
        return []
    candidates: list[Path] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith("._") or path.name.startswith("."):
            continue
        if output_html is not None and path.resolve() == output_html.resolve():
            continue
        if "report_assets" in path.parts:
            continue
        if path.suffix.lower() in PLOT_SUFFIXES:
            candidates.append(path)
        if len(candidates) >= max_plots:
            break
    return candidates


def _quick_reading_guide() -> str:
    """Return a short report-reading guide.

    Returns:
        HTML guidance describing a recommended order for reviewing QC, preprocessing, biological,
        and latent results.
    """
    items = [
        "Start with metadata validation and profile-build summary before trusting any biology.",
        "Use preprocessing summaries to check how much data was removed or imputed.",
        (
            "Compare replicate consistency and batch association before choosing a normalisation"
            " strategy."
        ),
        "Use PCA/UMAP/neighbour plots as the first biological sanity check.",
        "Treat ML, SHAP, CLIPn and MOA outputs as interpretation layers, not proof on their own.",
    ]
    bullets = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    return f"<section class='guide'><h2>How to read this report</h2><ul>{bullets}</ul></section>"


def make_html_report(
    *,
    title: str,
    output_path: Path,
    profile_map: str = "",
    summary_tables: Optional[Mapping[str, pd.DataFrame]] = None,
    plot_paths: Optional[Sequence[Path]] = None,
    table_paths: Optional[Mapping[str, Path]] = None,
    narrative: Optional[str] = None,
    methods_text: Optional[str] = None,
    warnings: Optional[Sequence[str]] = None,
    max_table_rows: int = 50,
    copy_assets: bool = True,
    embed_tables: bool = False,
    max_inline_svg_bytes: int = DEFAULT_MAX_INLINE_SVG_BYTES,
) -> Path:
    """Create an HTML analysis report.

    Args:
        profile_map: Trusted local explorer fragment from a single fitted representation.
        title: Human-readable title used in the generated plot or report.
        output_path: Path where the generated output is written.
        summary_tables: Mapping of report section names to summary tables.
        plot_paths: Paths of plots to include in the generated report.
        table_paths: Input table paths to load and include in the report.
        narrative: Narrative text included in the generated report.
        methods_text: Methods description included in the generated report.
        warnings: Warning messages included in the generated report.
        max_table_rows: Maximum number of rows displayed from each report table.
        embed_tables: Include full supplied tables as compressed downloads within the HTML file.
        copy_assets: Whether report image and stylesheet assets are copied beside the HTML file.
        max_inline_svg_bytes: Maximum SVG size that may be embedded directly in an HTML report.

    Returns:
        Resolved filesystem path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir = output_path.parent
    summary_tables = summary_tables or {}
    plot_paths = list(plot_paths or [])
    table_paths = table_paths or {}
    assets_dir = output_path.parent / "report_assets" if copy_assets else None
    if max_table_rows < 1:
        raise ValueError("max_table_rows must be positive.")
    table_toc = "".join(
        f"<li><a href='#{_make_anchor(name)}'>{html.escape(name)}</a></li>"
        for name in summary_tables
    )
    table_blocks = "".join(
        _make_table_block(
            name=name,
            table=table,
            table_path=table_paths.get(name),
            output_dir=output_dir,
            max_rows=max_table_rows,
            embed_table=embed_tables,
        )
        for name, table in summary_tables.items()
    )
    plot_blocks = "".join(
        _make_plot_block(
            path=Path(path),
            assets_dir=assets_dir,
            output_dir=output_dir,
            max_inline_svg_bytes=max_inline_svg_bytes,
        )
        for path in plot_paths
    )
    methods_block = ""
    if methods_text:
        paragraphs = "".join(
            f"<p>{html.escape(paragraph.strip())}</p>"
            for paragraph in methods_text.split("\n\n")
            if paragraph.strip()
        )
        methods_block = paragraphs
    cards = _summary_cards(summary_tables)
    result_map = _result_map(
        summary_tables=summary_tables,
        plot_paths=plot_paths,
        table_paths=table_paths,
        output_dir=output_dir,
    )
    evidence = []
    for name, table in summary_tables.items():
        if (
            {"top1", "expected"}.issubset(table)
            and len(table.columns) >= 3
            and 0 < len(table) <= 25
            and table.iloc[:, 0].is_unique
        ):
            bars = []
            for _, row in table.head(25).iterrows():
                obs, exp = pd.to_numeric(pd.Series([row["top1"], row["expected"]]), errors="coerce")
                if 0 <= obs <= 1 and 0 <= exp <= 1:
                    bars.append((str(row.iloc[0]), float(obs), float(exp)))
            if bars:
                evidence.append((name, _make_anchor(name), bars))
    comparisons = []
    metric_columns = [
        "raw_validation_top1_mean",
        "pca_validation_top1_mean",
        "native_validation_top1_mean",
    ]
    for name, table in summary_tables.items():
        if {"scenario", *metric_columns}.issubset(table):
            for _, row in table.head(30).iterrows():
                rates = pd.to_numeric(row[metric_columns], errors="coerce")
                if rates.between(0, 1).all():
                    comparisons.append((str(row["scenario"]).replace("_", " "), rates.tolist()))
            break
    resources = files("cpatk.resources")
    template = Environment(autoescape=True).from_string(
        resources.joinpath("report.html").read_text(encoding="utf-8")
    )
    flags = [
        (name, _make_anchor(name))
        for name, table in summary_tables.items()
        if "badge warn" in _status_badge(name=name, table=table)
    ]
    if not profile_map:
        for name, frame in summary_tables.items():
            if name.endswith("_latent") and isinstance(frame, pd.DataFrame):
                profile_map = profile_explorer(table=frame)
                if profile_map:
                    break
    document = template.render(
        profile_map=profile_map,
        title=title,
        version=__version__,
        narrative=narrative,
        css=resources.joinpath("report.css").read_text(encoding="utf-8"),
        js=resources.joinpath("report.js").read_text(encoding="utf-8"),
        cards=cards,
        flags=flags,
        warnings=list(warnings or []),
        evidence=evidence,
        comparisons=comparisons,
        toc=table_toc,
        tables=table_blocks,
        plots=plot_blocks,
        methods=methods_block,
        guide=_quick_reading_guide(),
        result_map=result_map,
        model_guide=ml_nn_method_guide_html(),
    )
    output_path.write_text(data=document, encoding="utf-8")
    return output_path


def default_methods_text() -> str:
    """Return default report text explaining CPATK analysis concepts.

    Returns:
        HTML methods narrative explaining the standard CPATK preprocessing, classical, validation,
        and optional latent analyses.
    """
    return (
        "CPATK separates metadata from numeric Cell Painting features using an auditable"
        " column-role table. By default, obvious provenance and QC columns such as image"
        " identifiers, file names, checksums, execution times, object counts and image dimensions"
        " are not treated as biological morphology features unless explicitly requested.\n\nThe"
        " report is a map into the results folder, not a replacement for the full outputs. Small"
        " previews are shown in the HTML. The full TSV or Parquet files should be used for"
        " downstream analysis and archiving.\n\nPreprocessing applies feature-level and"
        " profile-level QC before imputation. After all CellProfiler tables have been merged, rows"
        " whose observed retained feature values are all zero are removed by default, because these"
        " usually represent failed/empty profiles rather than valid morphology. For CLIPn,"
        " missing/NA/non-finite values are the problem; real zero values are audited but kept by"
        " default. Median imputation is the default because it is robust and avoids borrowing"
        " structure across treatments. Group-median, mean, zero and KNN imputation are available,"
        " but KNN imputation should be used cautiously because it can smooth real batch or"
        " perturbation structure.\n\nOptional control/reference normalisation can centre profiles"
        " against reference wells such as DMSO within each plate or batch. This is often useful in"
        " Cell Painting, but it is disabled by default because it depends on correctly annotated"
        " controls and an appropriate design.\n\nClassical analysis uses PCA, optional UMAP and"
        " t-SNE, pairwise distances, nearest neighbours and clustering. These methods provide a"
        " non-AI analysis route and are also important QC before any AI/CLIPn workflow. MOA"
        " analysis can be run on the classical preprocessed feature space and, optionally, on a"
        " CLIPn latent space; the latter is labelled separately because it answers a different"
        " question.\n\nReplicate reproducibility is assessed by within-group profile correlations."
        " Neighbour stability and cluster stability are assessed by bootstrap resampling. Cluster"
        " permutation testing compares the observed silhouette score with scores obtained after"
        " feature-wise permutation, which helps determine whether clustering is stronger than"
        " expected from marginal feature distributions alone.\n\nMOA classification can be"
        " performed using centroid similarity, KNN and supervised machine-learning models such as"
        " random forests, extra trees, gradient boosting, logistic regression and calibrated linear"
        " SVMs. Prediction confidence should be interpreted alongside class size, replicate"
        " consistency, cross-validation performance and possible batch effects.\n\nFeature"
        " attribution is provided by permutation importance and, when available, SHAP. Permutation"
        " importance asks how much held-out classifier performance drops when a feature is"
        " shuffled. SHAP provides model-specific local/global attribution, but it is still a model"
        " explanation rather than proof of biological causality."
    )
