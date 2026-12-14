"""Test the installed report renderer against the shipped validation summary tables."""

import importlib.util
import sys
from pathlib import Path

import pytest


def test_validation_report_entrypoint(tmp_path, monkeypatch) -> None:
    """Render the measured and simulated comparisons with portable embedded downloads.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "build_validation_report", root / "scripts" / "build_validation_report.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "index.html"
    monkeypatch.setattr(
        sys, "argv", ["report", "--evidence-dir", str(root / "validation"), "--output", str(output)]
    )
    module.main()
    document = output.read_text(encoding="utf-8")
    assert document.count('class="barrow"') == 15
    assert "A549" in document and "Native encoder" in document
    assert "Review flagged tables" in document and "badge warn" in document
    assert "data:application/gzip;base64," in document
    assert "plots-and-interactive-outputs" not in document
    with pytest.raises(FileNotFoundError):
        module.build_validation_report(evidence_dir=tmp_path / "absent", output=output)
