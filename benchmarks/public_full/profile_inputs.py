"""Locate, verify and load the nine published Cell Health profile tables."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
PIN = "30ea5de393eb9cfc10b575582aa9f0f857b44c59"
PROFILE_DIR = Path("1.generate-profiles/data/profiles")
MANIFEST = Path(__file__).resolve().parents[2] / "validation" / "public_inputs.tsv"
META = ["plate", "well", "guide", "target", "cell_line"]
RENAME = dict(
    zip(
        [
            "Image_Metadata_Plate",
            "Image_Metadata_Well",
            "Metadata_pert_name",
            "Metadata_gene_name",
            "Metadata_cell_line",
        ],
        META,
    )
)


def input_manifest() -> pd.DataFrame:
    """Read the versioned manifest and validate its file identities and checksums.

    Returns:
        The nine plate identifiers, original filenames, cell lines, well counts and SHA-256s.
    """
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != (
        "10eaa68a90979234f180441c7a40e5e188f34532da6550c70d6f5d6c7688afce"
    ):
        raise ValueError("The distributed nine-plate input manifest has changed.")
    return pd.read_table(MANIFEST)


def verify_inputs(*, profiles: Path, manifest: pd.DataFrame) -> None:
    """Check every compressed input against the pinned study revision.

    Args:
        profiles: Directory containing the individual plate subdirectories.
        manifest: Expected filenames and SHA-256 digests.

    Returns:
        None.

    Raises:
        ValueError: A plate is missing or its compressed bytes differ.
    """
    for row in manifest.itertuples(index=False):
        path = profiles / row.plate / row.input
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Missing or mismatched pinned input: {path}")


def stage_inputs(*, root: Path, source: Path | None, manifest: pd.DataFrame) -> Path:
    """Reuse verified source files or fetch the nine pinned files on the login node.

    Args:
        root: Shared validation directory visible on compute nodes.
        source: Explicit study checkout or profiles directory, if supplied.
        manifest: Immutable input manifest.

    Returns:
        Verified absolute profiles directory.
    """
    if source is not None:
        profiles = source / PROFILE_DIR if (source / PROFILE_DIR).is_dir() else source
        verify_inputs(profiles=profiles, manifest=manifest)
        return profiles.resolve()
    for location in ["cell-health", "cell-health-from-mac", f"public_inputs_{PIN}"]:
        profiles = root / location / PROFILE_DIR
        if profiles.is_dir():
            try:
                verify_inputs(profiles=profiles, manifest=manifest)
                return profiles.resolve()
            except ValueError as error:
                LOG.warning("%s", error)
    profiles = root / f"cell_health_full_{PIN}" / PROFILE_DIR
    for row in manifest.itertuples(index=False):
        final = profiles / row.plate / row.input
        if final.is_file() and hashlib.sha256(final.read_bytes()).hexdigest() == row.sha256:
            continue
        final.parent.mkdir(parents=True, exist_ok=True)
        url = (
            f"https://raw.githubusercontent.com/broadinstitute/cell-health/{PIN}/"
            f"{PROFILE_DIR}/{row.plate}/{row.input}"
        )
        LOG.info("Fetching pinned plate %s", row.plate)
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row.sha256:
            raise ValueError(f"Downloaded bytes failed verification for {row.plate}")
        with tempfile.NamedTemporaryFile(dir=final.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            temporary.write_bytes(data)
            os.replace(temporary, final)
        finally:
            temporary.unlink(missing_ok=True)
    verify_inputs(profiles=profiles, manifest=manifest)
    return profiles.resolve()


def load_plates(*, profiles: Path, manifest: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Read complete physical wells and select shared numeric morphology features.

    Args:
        profiles: Verified upstream profile directory.
        manifest: Expected plate identity, cell line and well counts.

    Returns:
        Physical-well metadata followed by shared morphology, and the ordered feature names.
    """
    verify_inputs(profiles=profiles, manifest=manifest)
    tables, feature_sets = [], []
    for row in manifest.itertuples(index=False):
        tab = pd.read_csv(profiles / row.plate / row.input, low_memory=False).rename(columns=RENAME)
        if (
            set(META) - set(tab)
            or tab[META].isna().any().any()
            or tab.well.duplicated().any()
            or len(tab) != row.wells
            or not tab.plate.eq(row.plate).all()
            or not tab.cell_line.eq(row.cell_line).all()
        ):
            raise ValueError(f"Invalid well identity or annotation in plate {row.plate}")
        features = [
            c
            for c in tab.select_dtypes("number")
            if c.startswith(("Cells_", "Cytoplasm_", "Nuclei_"))
            and not any(term in c for term in ("Center_", "_Location_", "_Parent_", "_Children_"))
        ]
        tables.append(tab[META + features])
        feature_sets.append(set(features))
    shared = sorted(set.intersection(*feature_sets))
    if not shared:
        raise ValueError("No shared numeric morphology features.")
    wells = pd.concat([table[META + shared] for table in tables], ignore_index=True)
    if wells.duplicated(["plate", "well"]).any():
        raise ValueError("Duplicate physical wells across inputs.")
    wells[shared] = wells[shared].replace([np.inf, -np.inf], np.nan)
    return wells, shared


def main(*, argv: list[str] | None = None) -> None:
    """Print the verified profiles path for shell submission.

    Args:
        argv: Optional named command-line options.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print(stage_inputs(root=args.run_root, source=args.source, manifest=input_manifest()))


if __name__ == "__main__":
    main()
