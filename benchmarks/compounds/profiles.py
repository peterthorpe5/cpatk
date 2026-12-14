"""Assemble public well profiles and their independent mechanism annotations."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["compound", "dose", "moa"]
ID_FEATURE = re.compile(
    r"_(Location_|Parent_|Children_|Number_|AreaShape_Center_|"
    r"Neighbors_.*(?:ObjectNumber|Closest[XY]_))"
)
BB_META = {
    "Image_Metadata_Plate_DAPI": "plate",
    "Image_Metadata_Well_DAPI": "well",
    "Image_Metadata_Compound": "compound",
    "Image_Metadata_Concentration": "dose",
}


def morphology(*, columns) -> list[str]:
    """Select compartment measurements and discard position and identifier variables.

    Args:
        columns: Input well-table header in its original order.

    Returns:
        Sorted Cell, Cytoplasm and Nuclei measurement names.
    """
    features = sorted(
        c
        for c in columns
        if c.startswith(("Cells_", "Cytoplasm_", "Nuclei_")) and not ID_FEATURE.search(c)
    )
    if not features or len(features) != len(set(features)):
        raise ValueError("Expected distinct named compartment features.")
    return features


def bbbc_wells(*, cache: Path) -> tuple[pd.DataFrame, list[str]]:
    """Match measured wells to BBBC021's dose-specific reference annotations.

    Args:
        cache: Directory containing the three verified BBBC021 files.

    Returns:
        Well records including vehicle controls and the morphology column names.
    """
    frame = pd.read_csv(cache / "ljosa_2013.csv").rename(
        columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"}
    )
    meta = (
        pd.read_csv(cache / "BBBC021_v1_image.csv", usecols=list(BB_META))
        .rename(columns=BB_META)
        .drop_duplicates()
    )
    truth = pd.read_csv(cache / "BBBC021_v1_moa.csv").rename(columns={"concentration": "dose"})
    frame = frame.merge(meta, how="left", on=["plate", "well"], validate="one_to_one")
    if frame[["compound", "dose"]].isna().any().any():
        raise ValueError("A measured BBBC021 well has no image annotation.")
    frame = frame.merge(truth, how="left", on=["compound", "dose"], validate="many_to_one")
    frame["control"] = frame.compound.eq("DMSO")
    frame["name"] = frame.compound
    observed = frame.loc[~frame.control & frame.moa.notna(), KEY].drop_duplicates()
    expected = truth.loc[truth.compound.ne("DMSO"), KEY].drop_duplicates()
    if set(observed.itertuples(index=False, name=None)) != set(
        expected.itertuples(index=False, name=None)
    ):
        raise ValueError("The measured BBBC021 rows do not cover the annotated treatments.")
    return frame, morphology(columns=frame.columns)


def lincs_wells(*, cache: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load the complete Batch 2 U2OS 24-hour stratum and its public annotations.

    Args:
        cache: Verified barcode map and all corresponding augmented well profiles.

    Returns:
        Unnormalised profile rows with parent-structure groups and recorded dose indices.
    """
    mapping = pd.read_csv(cache / "barcode_platemap.csv")
    plates = mapping.loc[mapping.Plate_Map_Name.str.endswith("_U2OS_24H")]
    if len(plates) != 15 or plates.Assay_Plate_Barcode.duplicated().any():
        raise ValueError("Expected fifteen distinct U2OS 24-hour plates in the pinned plate map.")
    frames, features = [], None
    names = {
        "Metadata_Plate": "plate",
        "Metadata_Well": "well",
        "Metadata_InChIKey14": "compound",
        "Metadata_pert_iname": "name",
        "Metadata_dose_recode": "dose",
        "Metadata_moa": "moa",
    }
    for row in plates.itertuples(index=False):
        frame = pd.read_csv(cache / f"{row.Assay_Plate_Barcode}_augmented.csv.gz", low_memory=False)
        checks = {
            "Metadata_Plate": row.Assay_Plate_Barcode,
            "Metadata_cell_line": "U2OS",
            "Metadata_time_point": "24H",
            "Metadata_plate_map_name": row.Plate_Map_Name,
        }
        if any(not frame[column].eq(value).all() for column, value in checks.items()):
            raise ValueError(f"Unexpected acquisition metadata on {row.Assay_Plate_Barcode}.")
        current = morphology(columns=frame.columns)
        if features is not None and current != features:
            raise ValueError("The LINCS plates have different measurement schemas.")
        features = current
        frame["control"] = frame.Metadata_broad_sample.eq("DMSO")
        frames.append(frame[[*names, "control", *features]].rename(columns=names))
    return pd.concat(frames, ignore_index=True), features


def prepare(*, wells: pd.DataFrame, features: list[str]) -> tuple:
    """Centre on plate vehicles and form consensus treatments with supported single MoAs.

    Args:
        wells: Unnormalised measured wells with dose, compound, address, control and MoA.
        features: Named numeric morphology columns, with technical identifiers removed.

    Returns:
        Aligned treatment metadata, consensus matrix, well-level inclusion audit and plate counts.
    """
    if wells[["plate", "well"]].isna().any().any() or wells.duplicated(["plate", "well"]).any():
        raise ValueError("Each physical plate and well must occur exactly once.")
    wells = wells.reset_index(drop=True)
    x = wells[features].astype(float).replace([np.inf, -np.inf], np.nan)
    meta = wells[["plate", "well", *KEY, "name", "control"]].copy()
    vehicles = meta.control
    plate_qc = meta.groupby("plate").control.agg(wells="size", vehicles="sum")
    if (plate_qc.vehicles < 2).any():
        raise ValueError("Each assay plate requires at least two independent vehicle wells.")
    centres = x.loc[vehicles].groupby(meta.loc[vehicles, "plate"]).median()
    x = x - centres.loc[meta.plate].set_axis(x.index)
    meta["status"] = "eligible"
    meta.loc[meta.compound.isna() | meta.dose.isna(), "status"] = "missing_identity_or_dose"
    conflict = meta.groupby("compound").moa.transform("nunique").gt(1)
    meta.loc[conflict, "status"] = "conflicting_parent_labels"
    meta.loc[meta.moa.isna() & meta.status.eq("eligible"), "status"] = "unannotated"
    meta.loc[meta.moa.fillna("").str.contains(r"[|;]") & meta.status.eq("eligible"), "status"] = (
        "multiple_mechanisms"
    )
    meta.loc[vehicles, "status"] = "vehicle"
    ok = meta.status.eq("eligible")
    supported = meta.loc[ok].groupby("moa").compound.nunique()
    meta.loc[ok & ~meta.moa.isin(supported.index[supported.ge(2)]), "status"] = (
        "singleton_mechanism"
    )
    keep = meta.status.eq("eligible")
    if meta.loc[keep, "moa"].nunique() < 2:
        raise ValueError("Fewer than two mechanisms have multiple independent annotated compounds.")
    grouped = meta.loc[keep].groupby(KEY, sort=True)
    units = grouped.agg(
        name=("name", "first"),
        n_wells=("well", "size"),
        n_plates=("plate", "nunique"),
        addresses=("well", "unique"),
    ).reset_index()
    units["addresses"] = units.addresses.map(lambda values: "|".join(sorted(values)))
    mean = x.loc[keep].groupby([meta.loc[keep, c] for c in KEY], sort=True).mean()
    if not pd.MultiIndex.from_frame(units[KEY]).equals(mean.index):
        raise RuntimeError("Treatment matrix and annotations differ in row order.")
    return units, mean.reset_index(drop=True), meta, plate_qc.reset_index()
