"""Stage immutable public benchmark inputs with SHA-256 verification."""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

KIT = Path(__file__).resolve().parent
STUDY = "30ea5de393eb9cfc10b575582aa9f0f857b44c59"
MAP = "a489e06670facc17346ea52e6f4c458c88e4f26d"
RAW = "https://raw.githubusercontent.com"
LOG = logging.getLogger(__name__)


def source_records(*, scope: str) -> list[dict[str, str]]:
    """Resolve the public file manifest for one benchmark scope.

    Args:
        scope: public, way, kalinin or all.

    Returns:
        Relative cache paths, immutable upstream URLs and expected SHA-256 digests.
    """
    if scope not in {"public", "way", "kalinin", "all", "bbbc021", "lincs", "compounds"}:
        raise ValueError(f"Unknown download scope {scope!r}")
    records = []
    if scope in {"public", "kalinin", "all"}:
        manifest = KIT.parent / "validation" / "public_inputs.tsv"
        with manifest.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                path = f"{row['plate']}/{row['input']}"
                url = f"{RAW}/broadinstitute/cell-health/{STUDY}/1.generate-profiles/data/profiles"
                records.append(
                    dict(path=f"plates/{path}", url=f"{url}/{path}", sha256=row["sha256"])
                )
    if scope in {"way", "all"}:
        names = {"profiles": "way_profiles.tsv.gz", "published_notebook": "way_reference.ipynb"}
        with (KIT / "published" / "way_inputs.tsv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                url = f"{RAW}/broadinstitute/cell-health/{row['revision']}/{row['path']}"
                records.append(dict(path=names[row["role"]], url=url, sha256=row["sha256"]))
    if scope in {"kalinin", "all"}:
        records.append(
            dict(
                path="kalinin_preprocess.py",
                url=f"{RAW}/carpenter-singh-lab/2025_Kalinin_mAP/{MAP}/experiments/2_cellhealth/1_preprocess_data.py",
                sha256="cc0a53f0ab3d6cd12bd43e143cb4f0f7085ec8bc437724efbfe46a5035c89f80",
            )
        )
        with (KIT / "published" / "kalinin_sources.tsv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                source = row["upstream_path"]
                records.append(
                    dict(
                        path=f"kalinin_source/{source}",
                        sha256=row["sha256"],
                        url=f"{RAW}/carpenter-singh-lab/2025_Kalinin_mAP/{MAP}/{source}",
                    )
                )
    if scope in {"bbbc021", "lincs", "compounds", "all"}:
        with (KIT / "compounds" / "inputs.tsv").open(encoding="utf-8") as handle:
            records.extend(
                {key: row[key] for key in ("path", "url", "sha256")}
                for row in csv.DictReader(handle, delimiter="\t")
                if scope in {"all", "compounds", row["study"]}
            )
    return records


def file_sha256(*, path: Path) -> str:
    """Return the SHA-256 digest of a file read in bounded chunks.

    Args:
        path: File to verify.

    Returns:
        Lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(*, data_dir: Path, scope: str, offline: bool) -> None:
    """Verify cached inputs and atomically replace a missing or corrupt file after download.

    Args:
        data_dir: Shared cache directory, also usable on an offline compute node.
        scope: The subset of the data manifest to verify.
        offline: Require every cached file to match without making any network request.

    Returns:
        None.
    """
    for row in source_records(scope=scope):
        path = data_dir / row["path"]
        if path.is_file() and file_sha256(path=path) == row["sha256"]:
            LOG.info("Verified %s", path)
            continue
        if offline:
            raise ValueError(f"Missing or corrupt cached input {path}. Run the fetch stage online.")
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                LOG.info("Downloading %s (attempt %d)", row["url"], attempt + 1)
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / "download"
                    with (
                        urllib.request.urlopen(row["url"], timeout=120) as src,
                        staged.open("wb") as dst,
                    ):
                        shutil.copyfileobj(src, dst)
                    if file_sha256(path=staged) != row["sha256"]:
                        raise ValueError(f"SHA-256 mismatch in download for {path}")
                    staged.replace(path)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


def main(*, argv: list[str] | None = None) -> None:
    """Download all or selected sources using named arguments.

    Args:
        argv: Optional command-line arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--scope",
        choices=["all", "public", "way", "kalinin", "bbbc021", "lincs", "compounds"],
        default="all",
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fetch(data_dir=args.data_dir, scope=args.scope, offline=args.offline)


if __name__ == "__main__":
    main()
