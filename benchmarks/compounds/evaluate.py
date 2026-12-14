"""Evaluate three representations on exactly the same unseen-compound queries."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from benchmarks.public_full.public_models import encode, fit_scale, transform
from cpatk.contrastive import NativeContrastiveConfig, fit_native_contrastive_backend

LOG = logging.getLogger(__name__)
METHODS = ("Scaled features", "PCA", "CPATK encoder")
PRIMARY = "other_compound"


def score(
    *, queries: pd.DataFrame, reference: pd.DataFrame, distances: np.ndarray, method: str, seed: int
) -> pd.DataFrame:
    """Score top-one mechanism retrieval and the random-candidate expectation.

    Args:
        queries: Held-out treatment rows sharing one compound identity.
        reference: Consensus treatments from every other compound.
        distances: Query by reference cosine distances in one representation.
        method: Representation name for the evidence table.
        seed: Encoder seed, retained on the matched baseline records too.

    Returns:
        One record per treatment and candidate rule, including ties and exclusions.
    """
    if set(queries.compound) & set(reference.compound):
        raise ValueError("Query compounds occur in the reference pool.")
    if distances.shape != (len(queries), len(reference)):
        raise ValueError("Distance shape does not match query and reference rows.")
    addresses = [set(value.split("|")) for value in reference.addresses]
    rows = []
    for idx, query in enumerate(queries.itertuples(index=False)):
        disjoint = [set(query.addresses.split("|")).isdisjoint(a) for a in addresses]
        for rule, eligible in [
            (PRIMARY, np.ones(len(reference), dtype=bool)),
            ("disjoint_well_addresses", np.asarray(disjoint)),
        ]:
            same = reference.moa.eq(query.moa).to_numpy()
            pool = np.flatnonzero(eligible)
            row = dict(
                compound=query.compound,
                name=query.name,
                dose=query.dose,
                moa=query.moa,
                method=method,
                seed=seed,
                rule=rule,
                candidates=len(pool),
                positives=int(same[pool].sum()),
                candidate_chance=np.nan,
                credit=np.nan,
                tied=0,
                best_distance=np.nan,
                first_reference="",
                first_reference_dose="",
                first_moa="",
            )
            if not same[pool].any():
                row["status"] = "no_eligible_positive"
            elif not np.isfinite(distances[idx, pool]).all():
                row["status"] = "undefined_cosine"
            else:
                near = distances[idx, pool]
                top = pool[np.isclose(near, near.min(), atol=1e-10, rtol=0)]
                first = reference.iloc[top[0]]
                row.update(
                    status="scored",
                    candidate_chance=same[pool].mean(),
                    credit=same[top].mean(),
                    tied=len(top),
                    best_distance=near.min(),
                    first_reference=first.compound,
                    first_reference_dose=first.dose,
                    first_moa=first.moa,
                )
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate(
    *,
    units: pd.DataFrame,
    x: pd.DataFrame,
    seeds: tuple[int, ...],
    device: str,
    threads: int,
    epochs: int = 40,
    clip_abs: float | None = None,
) -> tuple:
    """Fit fold-specific preprocessing, PCA and the native supervised encoder.

    Args:
        units: Treatment metadata aligned to matrix rows.
        x: Vehicle-centred unscaled treatment means.
        seeds: Distinct prespecified model seeds. Baselines are shared across seeds.
        device: Explicit CPU or CUDA device.
        threads: Positive thread count for native model training.
        epochs: Maximum training epochs with training-loss checkpoint selection.
        clip_abs: Optional absolute IQR-unit bound shared by training and query data.

    Returns:
        Per-query decisions, fold audits, preprocessing statistics and native training diagnostics.
    """
    if not seeds or len(set(seeds)) != len(seeds) or threads < 1 or epochs < 1:
        raise ValueError("Provide distinct seeds, positive epochs and a positive thread count.")
    if not units.index.equals(x.index) or units.duplicated(["compound", "dose"]).any():
        raise ValueError("Metadata and profiles must align with a single row per treatment.")
    scores, folds, stats, training = [], [], [], []
    if clip_abs is not None and (not np.isfinite(clip_abs) or clip_abs <= 0):
        raise ValueError("clip_abs must be positive and finite.")
    for compound in sorted(units.compound.unique()):
        held = units.compound.eq(compound)
        ref, query = units.loc[~held], units.loc[held]
        scale = fit_scale(reference=x.loc[~held])
        train = transform(matrix=x.loc[~held], scale=scale)
        test = transform(matrix=x.loc[held], scale=scale)
        train_abs = np.abs(train.to_numpy())
        query_abs = np.abs(test.to_numpy())
        if clip_abs is not None:
            train = train.clip(-clip_abs, clip_abs)
            test = test.clip(-clip_abs, clip_abs)
        dim = min(16, train.shape[1], len(train) - 1)
        if dim < 2:
            raise ValueError("Too few reference features or treatments for two latent dimensions.")
        pca = PCA(n_components=dim, svd_solver="full").fit(train)
        base = [
            cdist(test, train, metric="cosine"),
            cdist(pca.transform(test), pca.transform(train), metric="cosine"),
        ]
        stats.append(scale.reset_index().assign(held_compound=compound))
        folds.append(
            dict(
                held_compound=compound,
                test_doses=len(query),
                train_doses=len(ref),
                train_compounds=ref.compound.nunique(),
                raw_features=x.shape[1],
                retained_features=train.shape[1],
                dimensions=dim,
                pca_variance=pca.explained_variance_ratio_.sum(),
                max_abs_before_clip=train_abs.max(),
                max_query_abs_before_clip=query_abs.max(),
                training_fraction_above_10=(train_abs > 10).mean(),
                max_abs_after_transform=np.abs(train.to_numpy()).max(),
            )
        )
        meta = ref.reset_index(drop=True).assign(Dataset="reference", Sample=np.arange(len(ref)))
        LOG.info(
            "Testing %s (%d doses) against %d other compounds",
            compound,
            len(query),
            ref.compound.nunique(),
        )
        for seed in seeds:
            config = NativeContrastiveConfig(
                latent_dim=dim,
                hidden_dims=[128, 64],
                epochs=epochs,
                early_stopping_patience=epochs + 1,
                batch_size=64,
                steps_per_epoch=4,
                validation_fraction=0,
                positive_column="moa",
                domain_column="compound",
                random_state=seed,
                device=device,
                n_threads=threads,
            )
            fit = fit_native_contrastive_backend(
                cleaned={"reference": train.reset_index(drop=True)}, metadata=meta, config=config
            )
            if not fit.split_membership.compound.tolist() == ref.compound.tolist():
                raise RuntimeError("Encoder training membership differs from the reference fold.")
            training.append(fit.training_summary.assign(held_compound=compound, seed=seed))
            learned = cdist(
                encode(fit=fit, matrix=test, device=device),
                encode(fit=fit, matrix=train, device=device),
                metric="cosine",
            )
            for method, distances in zip(METHODS, [*base, learned]):
                scores.append(
                    score(
                        queries=query, reference=ref, distances=distances, method=method, seed=seed
                    )
                )
    return (
        pd.concat(scores, ignore_index=True),
        pd.DataFrame(folds),
        pd.concat(stats, ignore_index=True),
        pd.concat(training, ignore_index=True),
    )


def summarise(*, queries: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate treatment, compound and mechanism averages and paired compound differences.

    Args:
        queries: Unrounded per-treatment scores from all methods and both candidate rules.

    Returns:
        Per-method metrics, per-mechanism detail and paired encoder differences with conditional
        95% percentile intervals from resampling whole compounds within mechanisms.
    """
    rows, details, paired = [], [], []
    for (rule, seed), part in queries.groupby(["rule", "seed"], sort=False):
        pivot = part.pivot(index=["compound", "dose", "moa"], columns="method", values="credit")
        common = pivot.dropna(subset=list(METHODS))
        for method in METHODS:
            chosen = part.loc[part.method.eq(method)].set_index(["compound", "dose", "moa"])
            matched = chosen.loc[common.index]
            drugs = matched.groupby(level=["moa", "compound"])[
                ["credit", "candidate_chance"]
            ].mean()
            classes = drugs.groupby(level="moa").mean()
            details.extend(
                classes.reset_index()
                .assign(
                    rule=rule,
                    seed=seed,
                    method=method,
                    compounds=drugs.groupby(level="moa").size().values,
                )
                .to_dict("records")
            )
            rows.append(
                dict(
                    rule=rule,
                    seed=seed,
                    method=method,
                    attempted=len(chosen),
                    scored=len(matched),
                    compounds=len(drugs),
                    mechanisms=len(classes),
                    correct_credit=matched.credit.sum(),
                    treatment_accuracy=matched.credit.mean(),
                    treatment_chance=matched.candidate_chance.mean(),
                    compound_accuracy=drugs.credit.mean(),
                    balanced_accuracy=classes.credit.mean(),
                )
            )
        if common.empty:
            continue
        drug_rates = common.groupby(level=["moa", "compound"]).mean()
        for baseline in METHODS[:2]:
            delta = drug_rates[METHODS[2]] - drug_rates[baseline]
            rng = np.random.default_rng(7342)
            draws = np.zeros(2000)
            for _, group in delta.groupby(level="moa"):
                values = group.to_numpy()
                draws += rng.choice(values, (len(draws), len(values)), replace=True).sum(axis=1)
            low, high = np.quantile(draws / len(delta), [0.025, 0.975])
            paired.append(
                dict(
                    rule=rule,
                    seed=seed,
                    baseline=baseline,
                    compounds=len(delta),
                    difference=delta.mean(),
                    lower95=low,
                    upper95=high,
                    improved=int((delta > 0).sum()),
                    tied=int((delta == 0).sum()),
                    worsened=int((delta < 0).sum()),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(details), pd.DataFrame(paired)
