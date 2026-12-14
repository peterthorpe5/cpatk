"""Combine the built manual into a searchable HTML file that opens without a server."""

from __future__ import annotations

import argparse
import base64
import html as escape
import logging
import posixpath
from pathlib import Path
from urllib.parse import urlsplit

from lxml import html

ORDER = (
    "index",
    "quick-start",
    "inputs",
    "experimental-design",
    "analyses",
    "interpretation",
    "validation",
    "public-studies",
    "dundee",
    "troubleshooting",
    "commands",
)


def portable(*, site: Path, output: Path) -> None:
    """Embed the built chapters, rewrite internal links and index individual option/test rows.

    Args:
        site: Directory built by MkDocs with file-style page URLs.
        output: Destination standalone HTML file.

    Returns:
        None.
    """
    files = [
        *(site / f"{stem}.html" for stem in ORDER),
        *sorted((site / "reference").glob("*.html")),
        site / "software-tests.html",
    ]
    ids = {
        f.relative_to(site).as_posix(): f.relative_to(site)
        .with_suffix("")
        .as_posix()
        .replace("/", "-")
        for f in files
    }
    chapters, navigation = [], []
    for path in files:
        name = path.relative_to(site).as_posix()
        key = ids[name]
        (body,) = html.parse(str(path)).xpath('//*[@itemprop="articleBody"]')
        title = body.xpath("string(.//h1[1])")
        for image in body.xpath(".//img[@src]"):
            address = urlsplit(image.get("src"))
            local = (path.parent / address.path).resolve()
            if (
                address.scheme
                or address.netloc
                or not local.is_relative_to(site.resolve())
                or local.suffix.lower() != ".png"
                or not local.is_file()
            ):
                raise ValueError(f"Unresolved manual illustration in {name}: {image.get('src')}")
            image.set(
                "src",
                "data:image/png;base64," + base64.b64encode(local.read_bytes()).decode("ascii"),
            )
        for element in body.xpath(".//*[@id]"):
            element.set("id", f"{key}--{element.get('id')}")
        for link in body.xpath(".//a[@href]"):
            url = urlsplit(link.get("href"))
            if url.scheme or url.netloc:
                continue
            target = (
                posixpath.normpath(posixpath.join(posixpath.dirname(name), url.path))
                if url.path
                else name
            )
            if target not in ids:
                raise ValueError(f"Unresolved local manual link in {name}: {link.get('href')}")
            link.set("href", "#" + ids[target] + ("--" + url.fragment if url.fragment else ""))
        for i, row in enumerate(body.xpath(".//tbody/tr")):
            row.set("id", f"{key}-row-{i + 1}")
        article = html.tostring(body, encoding="unicode", method="html")
        chapters.append(
            f'<article id="{key}" data-title="{escape.escape(title, quote=True)}">'
            + article
            + "</article>"
        )
        navigation.append(f'<li><a href="#{key}">{escape.escape(title)}</a></li>')
    template = Path(__file__).with_name("offline_template.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        template.replace("<!-- NAVIGATION -->", "".join(navigation)).replace(
            "<!-- CHAPTERS -->", "".join(chapters)
        ),
        encoding="utf-8",
    )
    logging.info("Wrote %s with %d chapters", output, len(files))


def main(*, argv: list[str] | None = None) -> None:
    """Create the one-file manual from named paths.

    Args:
        argv: Command-line options or None for process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    portable(site=args.site_dir, output=args.output)


if __name__ == "__main__":
    main()
