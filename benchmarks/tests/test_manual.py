"""Check that manual defaults, user-facing option meanings and test descriptions stay current."""

import argparse

import pytest

from benchmarks.manual import build


def test_parser_defaults_and_aliases():
    """Read the installed parser including its wrapper-specific backend and option descriptions.

    Returns:
        None. Assertions check the expected behaviour.
    """
    parser = build.parser_for(entry="cpatk.cli.aggregate:main")
    assert parser.get_default("statistic") == "median"
    custom = argparse.ArgumentParser(description="Example")
    custom.add_argument("--name", "-n", required=True, help="Label | name")
    custom.add_argument("--policy", choices=["yes", "no"], default="yes")
    page = build.command_page(
        command="test-command", parser=custom, notes={"policy": "Select the policy."}
    )
    assert "required" in page and r"Label \| name" in page and "`yes`" in page and "`-n`" in page
    assert build.clean(value="line 1\nline 2") == "line 1 line 2"


def test_generated_catalogue_indexes_each_test_definition(tmp_path):
    """Produce a readable catalogue from a tiny checkout with a known regression.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    folder = tmp_path / "tests"
    folder.mkdir()
    (folder / "test_identity.py").write_text(
        'def test_physical_well():\n    """Check the plate and well key."""\n'
    )
    result = build.test_catalogue(root=tmp_path)
    assert "Check the plate and well key" in result and "test_physical_well" in result


def test_full_manual_reference_and_drift_detection(tmp_path):
    """Generate every command page, compare it to the release, then detect a stale page.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    build.main(argv=["--destination", str(tmp_path)])
    assert len(list((tmp_path / "reference").glob("*.md"))) == 27
    build.build(destination=tmp_path, check=True)
    (tmp_path / "reference/cpatk-run.md").write_text("older flags")
    with pytest.raises(ValueError, match="stale"):
        build.build(destination=tmp_path, check=True)
    build.build(destination=build.MANUAL, check=True)


def test_portable_manual_rewrites_page_links_and_indexes_rows(tmp_path):
    """An offline reader can follow relative chapter links and search each option row.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    from benchmarks.manual import portable

    for stem in (*portable.ORDER, "software-tests"):
        (tmp_path / f"{stem}.html").write_text(
            '<div itemprop="articleBody"><h1 id="top">Section</h1><a href="inputs.html#top">'
            "Inputs</a><table><tbody><tr><td>--option</td></tr></tbody></table></div>"
        )
    out = tmp_path / "book.html"
    portable.main(argv=["--site-dir", str(tmp_path), "--output", str(out)])
    content = out.read_text()
    assert 'href="#inputs--top"' in content and 'id="inputs-row-1"' in content
    (tmp_path / "inputs.html").write_text(
        '<div itemprop="articleBody"><a href="absent.html">X</a></div>'
    )
    with pytest.raises(ValueError, match="Unresolved"):
        portable.portable(site=tmp_path, output=out)

    for path in ["../other.png", "https://example.org/example.png", "missing.png", "ok.png"]:
        (tmp_path / "inputs.html").write_text(
            f'<div itemprop="articleBody"><h1>Example</h1><img src="{path}"></div>'
        )
        if path == "ok.png":
            (tmp_path / path).write_bytes(b"embedded")
            portable.portable(site=tmp_path, output=out)
            assert "data:image/png;base64,ZW1iZWRkZWQ=" in out.read_text()
        else:
            with pytest.raises(ValueError, match="illustration"):
                portable.portable(site=tmp_path, output=out)
