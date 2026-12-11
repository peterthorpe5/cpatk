"""Generate reproducible CellProfiler-style exports with independent plate maps and truth."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from cpatk.io import write_table

DESIGNS = {
    "dose_series": (
        "A compound screen with two non-zero doses, randomised wells and vehicle controls."
    ),
    "donor_response": "Two donors measured on two plates each, with donor-dependent responses.",
    "sparse_cells": (
        "A toxicity screen with few segmented cells and missing texture in sparse fields."
    ),
    "acquisition_null": (
        "A screen with plate shifts and acquisition drift, with no treatment effect."
    ),
    "time_course": "Early and late observations of the same treatments, with delayed responses.",
    "rare_phenotype": "A minority of segmented cells responds within otherwise vehicle-like wells.",
    "plate_confounded": (
        "Treatment identities are nested in plates, making cross-plate recovery untestable."
    ),
    "missing_sites": "Incomplete imaging coverage leaves some wells with a single observed field.",
    "control_plate": "One vehicle-only plate accompanies three balanced treatment plates.",
    "paired_exports": (
        "Two acquisition sources with restarted image numbers and an absent compartment."
    ),
}
FEATURES = (
    "AreaShape_Area",
    "AreaShape_Perimeter",
    "Intensity_MeanIntensity_DNA",
    "Intensity_StdIntensity_DNA",
    "Texture_Contrast_DNA",
    "Texture_Entropy_DNA",
    "Granularity_1_DNA",
    "RadialDistribution_FracAtD_DNA",
)
LOG = logging.getLogger(__name__)


def simulate_plate(
    *, design: str, plate_index: int, rng: np.random.Generator, signatures: np.ndarray
) -> tuple[dict, list, list]:
    """Simulate nested well, site and object measurements on a randomised plate.

    Args:
        design: Name of an assay in DESIGNS.
        plate_index: Zero-based index of one of four physical plates.
        rng: Stream used for layout, random effects, counts and measurement noise.
        signatures: Six treatment-by-eight-feature effect vectors, including vehicle.

    Returns:
        Compartment records, a well-level plate map and image-level validation records.
    """
    if design not in DESIGNS or plate_index not in range(4) or signatures.shape != (6, 8):
        raise ValueError("Expected a known design, plate index 0–3 and a 6 by 8 signature matrix.")
    source_index = int(design == "paired_exports" and plate_index >= 2)
    plate = f"P{plate_index + 1:02d}"
    source = f"source_{source_index + 1}"
    donor = plate_index // 2
    treatments = [(0, 0.0)] * 4 + [
        (t, d) for t in range(1, 6) for d in (0.3, 3.0) for _ in range(2)
    ]
    drift = design == "acquisition_null"
    plate_offset = rng.normal(0, 0.42 if drift else 0.09, size=8)
    records = {"Image": [], "Nuclei": [], "Cells": []}
    if design == "paired_exports" and source_index == 0:
        records["Cytoplasm"] = []
    metadata, truth = [], []
    for position, assignment in enumerate(rng.permutation(len(treatments))):
        treatment, dose = treatments[assignment]
        well = f"{'ABCD'[position // 6]}{position % 6 + 1:02d}"
        label = f"T{treatment:02d}" if treatment else "DMSO"
        if design == "control_plate" and plate_index == 3:
            treatment, dose, label = 0, 0.0, "DMSO"
        if design == "plate_confounded" and treatment:
            label = f"{label}_{plate}"
        metadata.append(
            {
                "Metadata_Plate": plate,
                "Metadata_Well": well,
                "cpd_id": label,
                "Metadata_Dose": dose,
                "Metadata_Dose_Unit": "uM",
                "Metadata_Control_Type": "treatment" if treatment else "vehicle",
                "Metadata_Batch": f"B{1 + plate_index // 2}",
                "Metadata_Biological_Replicate": plate,
                **({"Metadata_Donor": f"D{donor + 1}"} if design == "donor_response" else {}),
            }
        )
        hours = 6 if assignment % 2 == 0 else 24
        if design == "time_course":
            metadata[-1]["Metadata_Time_h"] = hours
        effect = signatures[treatment] * (0.45 if dose == 0.3 else 1.0)
        if design == "time_course" and hours == 6:
            effect = effect * 0.12
        rare_effect = effect.copy()
        if design == "rare_phenotype":
            effect = np.zeros(8)
        if drift:
            effect = np.linspace(-0.6, 0.8, 8) * position / 23
        if design == "donor_response":
            effect = effect * (0.4 if donor and treatment in {2, 4} else 1.0) + donor * 0.22
        if source_index:
            effect = effect * 0.8 + np.linspace(-0.25, 0.25, 8)
        well_value = effect + plate_offset + rng.normal(0, 0.13, size=8)
        for site in (1, 2):
            if design == "missing_sites" and site == 2 and position % 3 == (plate_index % 3):
                continue
            image = 48 * (plate_index - 2 * source_index) + 2 * position + site
            sparse = design == "sparse_cells" and dose == 3.0 and treatment in {2, 4}
            count = int(rng.integers(1, 4) if sparse else rng.integers(12, 26))
            records["Image"].append(
                {
                    "Metadata_Plate": plate,
                    "Metadata_Well": well,
                    "Metadata_Site": site,
                    "ImageNumber": image,
                    "Count_Nuclei": count,
                }
            )
            site_value = well_value + rng.normal(0, 0.08, size=8)
            cell_effect = rng.normal(0, 0.16, size=(count, 1))
            responders = (
                rng.random(count) < 0.12
                if design == "rare_phenotype" and treatment
                else np.zeros(count, dtype=bool)
            )
            for compartment_index, comp in enumerate(list(records)[1:]):
                log_values = site_value + cell_effect + rng.normal(0, 0.19, size=(count, 8))
                if design == "rare_phenotype":
                    log_values[responders] += 1.8 * rare_effect
                values = np.exp(log_values) * np.array([70, 32, 0.16, 0.05, 0.8, 2, 3, 0.24])
                values *= 1 + 0.28 * compartment_index
                if sparse:
                    values[:, 4] = np.nan
                for number, row in enumerate(values, start=1):
                    records[comp].append(
                        {"ImageNumber": image, "ObjectNumber": number, **dict(zip(FEATURES, row))}
                    )
                if comp == "Nuclei":
                    truth.append(
                        {
                            "source": source,
                            "Metadata_Plate": plate,
                            "Metadata_Well": well,
                            "ImageNumber": image,
                            "Metadata_Site": site,
                            "cpd_id": label,
                            "n_nuclei": count,
                            "median_nuclei_area": np.median(values[:, 0]),
                            "sparse": sparse,
                            "responding_nuclei": int(responders.sum()),
                        }
                    )
    return records, metadata, truth


def generate_dataset(*, output_dir: Path, design: str, seed: int) -> Path:
    """Write one complete raw experiment and a configuration for cpatk-run.

    Args:
        output_dir: New directory in which to publish the experiment.
        design: Key in DESIGNS selecting the biological or technical effects.
        seed: Non-negative integer for NumPy's random generator.

    Returns:
        Path to the generated project configuration.

    Raises:
        ValueError: The design or random seed is invalid.
        FileExistsError: The requested experiment already exists.
    """
    if design not in DESIGNS or type(seed) is not int or seed < 0:
        raise ValueError("Select a documented design and a non-negative integer seed.")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    signatures = rng.normal(0, 0.85, size=(6, 8))
    signatures[0] = 0.0
    collected, metadata, truth = {}, [], []
    for idx in range(4):
        records, plate_map, expected = simulate_plate(
            design=design, plate_index=idx, rng=rng, signatures=signatures
        )
        raw = collected.setdefault(expected[0]["source"], {})
        for name, rows in records.items():
            raw.setdefault(name, []).extend(rows)
        metadata.extend(plate_map)
        truth.extend(expected)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        stage = Path(temp) / "experiment"
        for source, tables in collected.items():
            for name, rows in tables.items():
                write_table(
                    data_frame=pd.DataFrame(rows), path=stage / "raw" / source / f"{name}.tsv"
                )
        write_table(data_frame=pd.DataFrame(metadata), path=stage / "metadata.tsv")
        write_table(data_frame=pd.DataFrame(truth), path=stage / "truth" / "images.tsv")
        config = {
            "title": design.replace("_", " ").capitalize(),
            "metadata": "metadata.tsv",
            "sources": {name: f"raw/{name}" for name in collected},
            "image_keys": ["Metadata_Plate", "ImageNumber"],
            "label": "cpd_id",
            "exclude_labels": ["DMSO"],
            "block": "Metadata_Plate",
        }
        (stage / "project.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (stage / "design.json").write_text(
            json.dumps({"design": design, "seed": seed, "description": DESIGNS[design]}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        stage.rename(output_dir)
    LOG.info("Wrote %s seed %s to %s", design, seed, output_dir)
    return output_dir / "project.json"


def main() -> None:
    """Generate one experiment from named command-line options.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, choices=DESIGNS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    generate_dataset(output_dir=args.output_dir, design=args.design, seed=args.seed)


if __name__ == "__main__":
    main()
