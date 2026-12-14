"""Evaluate CPATK representations on an entire unseen plate within each cell line."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from cpatk.contrastive import (
    NativeContrastiveConfig,
    encode_matrix,
    fit_native_contrastive_backend,
    resolve_torch_device,
)

if __package__:
    from .profile_inputs import META
else:
    from profile_inputs import META


LOG = logging.getLogger(__name__)
METHODS = ("Scaled features", "PCA", "CPATK encoder")
RULES = ("other_plate", "other_plate_different_well")


def fit_scale(*, reference: pd.DataFrame) -> pd.DataFrame:
    """Fit coverage, median and positive-IQR filters exclusively on reference wells.

    Args:
        reference: Numeric reference matrix before imputation.

    Returns:
        Per-input-feature coverage, median, IQR and inclusion.
    """
    if reference.empty or reference.columns.duplicated().any():
        raise ValueError("A non-empty reference matrix with distinct feature names is required.")
    finite = reference.replace([np.inf, -np.inf], np.nan)
    quartiles = finite.quantile([0.25, 0.5, 0.75])
    count = finite.count()
    iqr = quartiles.loc[0.75] - quartiles.loc[0.25]
    used = count.ge(max(2, (len(reference) + 1) // 2)) & iqr.gt(0)
    if not used.any():
        raise ValueError("Reference plate pool contains no usable features.")
    return pd.DataFrame(
        {"observed": count, "median": quartiles.loc[0.5], "iqr": iqr, "retained": used}
    ).rename_axis("feature")


def transform(*, matrix: pd.DataFrame, scale: pd.DataFrame) -> pd.DataFrame:
    """Apply stored reference statistics to a separate table of morphology.

    Args:
        matrix: Input feature matrix with the same named features.
        scale: Fitted reference scaling table.

    Returns:
        Scaled finite features. Missing entries take the reference median.
    """
    stats = scale.loc[scale.retained]
    observed = matrix.loc[:, stats.index].replace([np.inf, -np.inf], np.nan)
    if observed.isna().all(axis=1).any():
        raise ValueError("An input well has no observed retained features.")
    return ((observed - stats["median"]) / stats.iqr).fillna(0.0)


def fit_encoder(*, x: pd.DataFrame, meta: pd.DataFrame, settings: dict, directory: Path):
    """Train the installed native CPATK encoder and save its fit diagnostics.

    Args:
        x: Scaled reference wells in exactly the metadata row order.
        meta: Well annotations for reference wells only.
        settings: Device, model dimensions, epochs, patience, threads and seed.
        directory: Fresh directory for the fit, including its model weights.

    Returns:
        CPATK native fit result and its ordered reference coordinates.
    """
    if not x.index.equals(meta.index) or meta.guide.eq("EMPTY").any():
        raise ValueError("Encoder input and labelled reference metadata must align.")
    device = resolve_torch_device(requested=settings["device"])
    config = NativeContrastiveConfig(
        latent_dim=settings["dimensions"],
        hidden_dims=[512, 256],
        epochs=settings["epochs"],
        early_stopping_patience=settings["patience"],
        batch_size=256,
        validation_fraction=0.15,
        domain_column="plate",
        positive_column="guide",
        n_threads=settings["threads"],
        random_state=settings["seed"],
        device=str(device),
        domain_aware_validation=True,
    )
    aligned = (
        meta[META].reset_index(drop=True).assign(Dataset="reference", Sample=np.arange(len(meta)))
    )
    result = fit_native_contrastive_backend(
        cleaned={"reference": x.reset_index(drop=True)}, metadata=aligned, config=config, logger=LOG
    )
    membership = result.split_membership
    if not membership[["plate", "well"]].reset_index(drop=True).equals(
        aligned[["plate", "well"]]
    ) or result.training_summary.iloc[0]["device"] != str(device):
        raise RuntimeError("Native fit returned an unexpected row order or training device.")
    directory.mkdir(parents=True, exist_ok=False)
    for name, frame in {
        "training": result.training_summary,
        "loss": result.training_loss,
        "membership": membership,
        "internal_validation": result.validation_to_train_summary,
        "label_support": result.positive_label_report,
    }.items():
        frame.to_csv(directory / f"{name}.tsv", index=False, sep="\t")
    torch.save(result.model.state_dict(), directory / "encoder_weights.pt")
    coords = result.latent_table.filter(regex=r"^latent_\d+$").to_numpy()
    if coords.shape != (len(x), settings["dimensions"]) or not np.isfinite(coords).all():
        raise RuntimeError("Native fit did not produce the requested finite latent coordinates.")
    return result, coords


def encode(*, fit, matrix: pd.DataFrame, device: str) -> np.ndarray:
    """Project untouched wells using the fitted weights and L2-normalise each row.

    Args:
        fit: Native CPATK training result with restored best checkpoint.
        matrix: Matrix transformed using the reference fit.
        device: Requested PyTorch device.

    Returns:
        Unit-length encoded profiles.
    """
    coordinates = encode_matrix(
        model=fit.model,
        X=matrix.to_numpy(dtype=np.float32, copy=True),
        device=resolve_torch_device(requested=device),
        chunk_size=1024,
    )
    norms = np.linalg.norm(coordinates, axis=1, keepdims=True)
    if not np.isfinite(coordinates).all() or (norms <= 0).any():
        raise ValueError("Native encoder produced undefined or zero-length coordinates.")
    return coordinates / norms


def score_neighbours(
    *, query: pd.DataFrame, reference: pd.DataFrame, distances: np.ndarray, method: str
) -> pd.DataFrame:
    """Score held-out guide identities with both position policies and explicit denominators.

    Args:
        query: All held-out wells including EMPTY controls.
        reference: Non-EMPTY candidates from different plates of the same cell line.
        distances: Finite squared Euclidean distances in the representation being evaluated.
        method: Representation label for the audit.

    Returns:
        Per-query credits, expectations and verifiable nearest-neighbour identities.
    """
    if (
        not set(query.plate).isdisjoint(reference.plate)
        or set(query.cell_line) != set(reference.cell_line)
        or query.cell_line.nunique() != 1
        or reference.guide.eq("EMPTY").any()
        or distances.shape != (len(query), len(reference))
        or not np.isfinite(distances).all()
    ):
        raise ValueError("Invalid outer fold, candidate identities or distances.")
    labels = reference.guide.to_numpy()
    addresses = reference.well.to_numpy()
    result = []
    for rule in RULES:
        for i, q in enumerate(query[META].itertuples(index=False)):
            record = dict(zip(META, q))
            record.update(
                method=method,
                candidate_set=rule,
                status="excluded",
                n_candidates=0,
                n_matching=0,
                min_ties=0,
                nearest_plate="",
                nearest_well="",
                nearest_guide="",
                top1_credit=np.nan,
                expected=np.nan,
            )
            if q.guide != "EMPTY":
                allowed = (
                    np.arange(len(reference))
                    if rule == RULES[0]
                    else np.flatnonzero(addresses != q.well)
                )
                matches = labels[allowed] == q.guide
                record.update(
                    n_candidates=len(allowed), n_matching=int(matches.sum()), status="no_candidates"
                )
                if len(allowed):
                    d = distances[i, allowed]
                    tied = d == d.min()
                    nearest = reference.iloc[allowed[np.flatnonzero(tied)[0]]]
                    record.update(
                        status="scored" if matches.any() else "unseen_label",
                        nearest_plate=nearest.plate,
                        nearest_well=nearest.well,
                        nearest_guide=nearest.guide,
                        min_ties=int(tied.sum()),
                        top1_credit=float(matches[tied].mean()) if matches.any() else np.nan,
                        expected=float(matches.mean()),
                    )
            result.append(record)
    return pd.DataFrame(result)


def run_fold(
    *, wells: pd.DataFrame, features: list[str], plate: str, settings: dict, directory: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit two representations on other plates of this line and evaluate the third plate.

    Args:
        wells: All physical wells.
        features: Shared input morphology in standard order.
        plate: Outer test plate.
        settings: Native training parameters.
        directory: Fresh path for fit outputs, projections and scaling.

    Returns:
        Three-method query evidence and one fold provenance record.
    """
    q = wells.loc[wells.plate.eq(plate)]
    if q.empty or q.cell_line.nunique() != 1:
        raise ValueError(f"Unknown or ambiguous test plate {plate}")
    ref = wells.loc[
        wells.cell_line.eq(q.cell_line.iloc[0]) & wells.plate.ne(plate) & wells.guide.ne("EMPTY")
    ]
    stats = fit_scale(reference=ref[features])
    x = transform(matrix=ref[features], scale=stats)
    y = transform(matrix=q[features], scale=stats)
    fit, native_x = fit_encoder(x=x, meta=ref, settings=settings, directory=directory)
    native_y = encode(fit=fit, matrix=y, device=settings["device"])
    pca = PCA(
        n_components=settings["dimensions"], svd_solver="randomized", random_state=settings["seed"]
    )
    pca_x = pca.fit_transform(x)
    pca_y = pca.transform(y)
    outputs = []
    for method, train, test in zip(
        METHODS, (x.to_numpy(), pca_x, native_x), (y.to_numpy(), pca_y, native_y)
    ):
        dist = cdist(test, train, metric="sqeuclidean")
        outputs.append(score_neighbours(query=q, reference=ref, distances=dist, method=method))
    stats.to_csv(directory / "scale.tsv.gz", sep="\t")
    np.savez_compressed(
        directory / "pca.npz",
        components=pca.components_,
        mean=pca.mean_,
        variance_ratio=pca.explained_variance_ratio_,
    )
    coordinates = pd.concat(
        [ref[META].assign(role="reference"), q[META].assign(role="outer_test")], ignore_index=True
    )
    for prefix, values in [
        ("native", np.vstack([native_x, native_y])),
        ("PCA", np.vstack([pca_x, pca_y])),
    ]:
        for j in range(values.shape[1]):
            coordinates[f"{prefix}_{j + 1}"] = values[:, j]
    coordinates.to_parquet(directory / "coordinates.parquet", index=False)
    split = fit.split_membership.contrastive_split.value_counts()
    summary = fit.training_summary.assign(
        test_plate=plate,
        cell_line=q.cell_line.iloc[0],
        reference_plates="|".join(sorted(ref.plate.unique())),
        reference_wells=len(ref),
        optimisation_wells=int(split.get("train", 0)),
        stopping_wells=int(split.get("validation", 0)),
        test_wells=len(q),
        eligible_test_wells=int(q.guide.ne("EMPTY").sum()),
        used_features=x.shape[1],
        pca_explained=float(pca.explained_variance_ratio_.sum()),
    )
    return pd.concat(outputs, ignore_index=True), summary


def validate_baseline(*, queries: pd.DataFrame, benchmark: Path) -> None:
    """Check physical identities, exclusions, candidate counts and scores against Dundee 693425.

    Args:
        queries: Three-method outer-test results.
        benchmark: Original Dundee guide-retrieval query file.

    Returns:
        None.
    """
    keys = ["cell_line", "plate", "well", "candidate_set"]
    cols = ["guide", "status", "n_candidates", "top1_credit", "expected"]
    truth = (
        pd.read_table(benchmark)
        .rename(
            columns={
                "Metadata_Plate": "plate",
                "Metadata_Well": "well",
                "Metadata_pert_name": "guide",
            }
        )
        .set_index(keys)
    )
    raw = queries[queries.method.eq(METHODS[0])].set_index(keys)
    if not raw.index.is_unique or not truth.index.is_unique:
        raise ValueError("Duplicate physical query in baseline.")
    pd.testing.assert_frame_equal(
        raw[cols].sort_index(),
        truth[cols].sort_index(),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-14,
    )
