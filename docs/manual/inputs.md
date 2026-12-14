# Prepare your own data

## Raw exports and assay map

Keep each CellProfiler export in its own source directory with an Image table and the available Cells, Nuclei or Cytoplasm object tables. The project expects segmented measurements. Common inputs include delimited tables and Parquet. For each object the pipeline must be able to resolve the image it belongs to. For each image it must be able to resolve its assay plate, well and field. Keep original exports read-only.

Use one plate-map row per physical assay plate and well. For example the first line below is a TSV header. Here the donor, dose and time are annotations, and the compound identifies a positive match.

```text
Metadata_Plate	Metadata_Well	cpd_id	Metadata_Dose	Metadata_Donor	Metadata_Time
P01	A01	DMSO	0	D01	24h
P01	A02	compound_A	1	D01	24h
P02	C07	compound_A	1	D02	24h
```

The example describes three rows of a larger experiment. A screen requires independent treatments and references for its intended question. A source plate on a transfer robot and a destination assay plate may use the same well addresses. Keep separate columns for each. If image numbering restarts across plates, use a composite image key and ensure the object rows can resolve that key. Source names distinguish exports. They cannot repair an ambiguous image number within one export.

## Project JSON

Copy `examples/project.json`. The loader accepts exactly these seven keys. Relative paths resolve from the JSON file’s directory.

```json
{
  "title": "Pilot screen",
  "metadata": "metadata.tsv",
  "sources": {"run_A": "raw/run_A", "run_B": "raw/run_B"},
  "image_keys": ["Metadata_Plate", "ImageNumber"],
  "label": "cpd_id",
  "block": "Metadata_Plate",
  "exclude_labels": ["DMSO", "empty", "blank"]
}
```

| Key | How to choose it | Consequence of a poor choice |
|---|---|---|
| `title` | A human-readable assay name for the HTML and provenance. | Reports from different experiments become difficult to distinguish. |
| `metadata` | A verified map of the imaged assay wells. | An incorrect join can assign a real phenotype to the wrong treatment. |
| `sources` | One distinct name and directory per export. Use letters, numbers, underscores and hyphens, beginning with a letter or number. | Reused image numbers can join different sites or duplicate a physical well. |
| `image_keys` | Include `ImageNumber` and any identifying plate column needed within a source. | Ambiguous keys invalidate object-to-image assignment. |
| `label` | Compound for a cross-dose match, or create a verified compound–dose identifier if dose must match too. | The numerical rate answers a different scientific question. |
| `block` | Choose the independent plate, donor or acquisition relevant to deployment. Each tested label needs a positive in another block. | A plate-specific treatment cannot be evaluated across plates. |
| `exclude_labels` | List control and missing-value strings used in your screen. Keep vehicle rows in the input for auditing. | Control frequency can dominate the apparent success rate. |

```bash
cpatk-inspect --input_dir my_assay/raw/run_A --output_dir runs/inventory_A
cpatk-metadata --metadata_table my_assay/metadata.tsv --output_dir runs/map_qc \
  --plate_column Metadata_Plate --well_column Metadata_Well
bash START_HERE.sh --config "$PWD/my_assay/project.json" --output-dir runs/pilot
```

Inspect `source_counts.tsv` for contribution by export and `feature_presence.tsv` for measurement coverage. Source-specific compartments can identify an acquisition. The raw project uses shared morphology for the combined analysis. When switching to `cpatk-combine-profiles`, choose its feature join and duplicate policy explicitly. Inspect the output from each export before combining them.

## Starting with a well matrix

Supply one row per declared observational unit, numeric morphology columns and separate identifier columns including plate, address and treatment. Use the actual assay unit even if column names contain “sample”. An integer dose, plate barcode or guide code is still metadata. Use explicit `--metadata_columns` or `--feature_columns` for ambiguous files. If you have already collapsed every replicate into a single compound vector, you can explore neighbours, but you can no longer hold out replicate wells or diagnose plate effects from that matrix. [Worked paths for existing profiles](analyses.md)
