"""Exercise the contrastive encoder's sampling, split and leakage safeguards."""

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cpatk import clipn_adapter as adapter
from cpatk import contrastive as native


@pytest.mark.parametrize(
    "parameter,invalid",
    [
        ("latent_dim", 1),
        ("hidden_dims", []),
        ("dropout", 1.0),
        ("learning_rate", 0),
        ("weight_decay", -0.1),
        ("epochs", 0),
        ("batch_size", 1),
        ("positives_per_label", 1),
        ("temperature", 0),
        ("validation_fraction", 1),
        ("early_stopping_patience", 0),
        ("early_stopping_min_delta", -1),
        ("eval_batches", 0),
        ("steps_per_epoch", 0),
        ("encode_chunk_size", 0),
        ("n_threads", 0),
        ("feature_dropout_fraction", 1),
        ("gaussian_noise_std", -1),
        ("cross_domain_positive_fraction", 2),
    ],
)
def test_invalid_encoder_option(parameter, invalid):
    """Reject each invalid setting by name before the model allocates memory.

    Args:
        parameter: Encoder setting to validate.
        invalid: Out-of-range value supplied for this option.

    Returns:
        None. Assertions check the expected behaviour.
    """
    config = native.NativeContrastiveConfig(**{parameter: invalid})
    with pytest.raises(ValueError, match=parameter):
        native.validate_native_contrastive_config(config=config)


def test_encoder_dependencies_and_configuration(monkeypatch):
    """Provide actionable errors on invalid config types and missing tensor support.

    Args:
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(TypeError, match="NativeContrastiveConfig"):
        native.validate_native_contrastive_config(config={})
    monkeypatch.setattr(native, "torch", None)
    with pytest.raises(ImportError, match="encoding"):
        native.require_torch_stack(purpose="encoding")


@pytest.mark.parametrize(
    "settings,reason",
    [
        ({"validation_fraction": -1}, "fraction"),
        ({"labels": [[1]]}, "one-dimensional"),
        ({"domains": [1]}, "domains"),
    ],
)
def test_split_boundaries(settings, reason):
    """Reject invalid split proportions and inconsistent row dimensions.

    Args:
        settings: Settings that override the valid starting configuration.
        reason: Diagnostic phrase expected for this invalid case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    opts = dict(labels=np.arange(6), validation_fraction=0.2, random_state=1)
    with pytest.raises(ValueError, match=reason):
        native.make_stratified_validation_split(**{**opts, **settings})


@pytest.mark.parametrize("domains", [None, ["A"] * 11, ["A"] * 7 + ["B"] * 4, ["A"] * 10 + ["B"]])
def test_split_keeps_rare_positives_in_training(domains):
    """Retain rare groups and assign each available profile to exactly one split.

    Args:
        domains: Source assignment for each profile, or None for an unrestricted split.

    Returns:
        None. Assertions check the expected behaviour.
    """
    labels = np.repeat([1, 2], [3, 8])
    training, val, report = native.make_stratified_validation_split(
        labels=labels,
        domains=None if domains is None else np.array(domains),
        validation_fraction=0.5,
        random_state=11,
    )
    assert training[:3].all() and val.sum() == 4 and (training ^ val).all()
    assert len(report) == 2


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"labels": np.ones((1, 4))}, "one-dimensional"),
        ({"indices": np.array([])}, "non-empty"),
        ({"indices": np.array([-1])}, "outside"),
        ({"batch_size": 1}, "batch_size"),
        ({"positives_per_label": 1}, "positives_per_label"),
        ({"positives_per_label": 8}, "exceed"),
        ({"cross_domain_positive_fraction": -1}, "fraction"),
        ({"domains": np.array([0])}, "domains"),
        ({"labels": np.arange(4)}, "repeated"),
    ],
)
def test_batch_sampling_rejects_impossible_pairs(updates, reason):
    """Keep inconsistent indices and undersized batches out of paired sampling.

    Args:
        updates: Overrides applied to the valid input arguments.
        reason: Diagnostic phrase expected for this invalid case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = dict(
        labels=np.array([1, 1, 2, 2]),
        indices=np.arange(4),
        batch_size=4,
        positives_per_label=2,
        rng=np.random.default_rng(17),
    )
    with pytest.raises(ValueError, match=reason):
        native.sample_positive_batch_with_audit(**{**args, **updates})


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"label_indices": np.arange(1)}, "indices"),
        ({"per_label": 1}, "per_label"),
        ({"cross_domain_positive_fraction": 1.1}, "fraction"),
        ({"domains": np.arange(1)}, "domains"),
    ],
)
def test_per_label_sampling_validates_domain_inputs(updates, reason):
    """Require two positives and known domain assignments for the requested sample.

    Args:
        updates: Overrides applied to the valid input arguments.
        reason: Diagnostic phrase expected for this invalid case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = dict(
        label_indices=np.arange(2),
        domains=None,
        per_label=2,
        cross_domain_positive_fraction=1,
        rng=np.random.default_rng(12),
    )
    with pytest.raises(ValueError, match=reason):
        native._domain_aware_label_sample(**{**args, **updates})


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"latent": np.ones(2)}, "two-dimensional"),
        ({"labels": np.arange(3)}, "same row"),
        ({"train_mask": [1, 1]}, "overlap"),
        ({"latent": np.array([[1], [np.inf]])}, "finite"),
        ({"domains": ["a"]}, "domains"),
    ],
)
def test_no_retrieval_on_leaking_or_invalid_folds(updates, reason):
    """Disallow a query in its own reference bank and check alignment before scoring.

    Args:
        updates: Overrides applied to the valid input arguments.
        reason: Diagnostic phrase expected for this invalid case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = dict(latent=np.eye(2), labels=np.arange(2), train_mask=[1, 0], validation_mask=[0, 1])
    with pytest.raises(ValueError, match=reason):
        native.calculate_validation_to_train_retrieval(**{**args, **updates})


def test_singletons_and_impossible_cross_domain_retrieval():
    """Express undefined retrieval and chance as missing measurements.

    Returns:
        None. Assertions check the expected behaviour.
    """
    labels = np.ones(2, dtype=int)
    for opts in [{"labels": np.eye(2)}, {"labels": labels, "include_mask": np.ones(1)}]:
        with pytest.raises(ValueError, match="dimensional|row count"):
            native.expected_random_same_label_rate(**opts)
    assert np.isnan(native.expected_random_same_label_rate(labels=labels[:1]))
    assert not native.normalise_positive_value_set(values=None)
    for size, mask in [(1, None), (2, np.array([True, False]))]:
        assert np.isnan(
            native._same_label_neighbour_rate(
                latent=np.eye(size), labels=labels[:size], include_mask=mask
            )
        )
    assert np.isnan(
        native._cross_domain_same_label_rate(
            latent=np.eye(1), labels=labels[:1], domains=labels[:1]
        )
    ).all()
    assert np.isnan(
        native._cross_domain_validation_to_train_rate(
            latent=np.eye(2),
            labels=labels,
            domains=labels,
            train_indices=np.array([0]),
            validation_indices=np.array([1]),
            n_jobs=1,
        )
    ).all()


@pytest.mark.parametrize(
    "dims,labels,reason",
    [
        ((2,), [1, 1], "Embeddings"),
        ((2, 2), [[1, 1]], "Labels"),
        ((2, 2), [1], "row count"),
        ((1, 1), [1], "two samples"),
        ((2, 2), [1, 2], "no positive"),
    ],
)
def test_invalid_minibatch_loss(dims, labels, reason):
    """Never assign an apparently excellent loss to a batch without a valid positive.

    Args:
        dims: Dimensions of the input tensor.
        labels: Known labels aligned to the input observations.
        reason: Diagnostic phrase expected for this invalid case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match=reason):
        native.supervised_contrastive_loss(
            embeddings=torch.ones(dims), labels=torch.tensor(labels), temperature=0.1
        )


def test_encoder_layers_augmented_input_and_empty_predictions(monkeypatch):
    """Check activation choice, augmentation, empty chunks and explicit device selection.

    Args:
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        native.resolve_torch_device(requested="cuda")
    with pytest.raises(ValueError, match="activation"):
        native._activation_layer(name="softmax")
    for name, kind in [("relu", "ReLU"), ("elu", "ELU"), ("leaky_relu", "LeakyReLU")]:
        assert type(native._activation_layer(name=name)).__name__ == kind
    model = native.ContrastiveEncoder(
        input_dim=3,
        latent_dim=2,
        hidden_dims=[0, 4],
        normalisation="batchnorm",
        activation="relu",
        dropout=0.0,
    )
    assert model(torch.ones((8, 3))).shape == (8, 2)
    assert native.encode_matrix(
        model=model, X=np.empty((0, 3)), device=torch.device("cpu"), chunk_size=3
    ).shape == (0, 0)
    with pytest.raises(ValueError, match="two-dimensional"):
        native.augment_contrastive_batch(
            values=torch.ones(2), feature_dropout_fraction=0.2, gaussian_noise_std=0.1
        )
    x = torch.ones(30, 2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        changed = native.augment_contrastive_batch(
            values=x, feature_dropout_fraction=0.4, gaussian_noise_std=0.1
        )
    assert torch.isfinite(changed).all() and not torch.equal(changed, x)
    assert (x == 1).all()


def test_alignment_and_positive_label_failures():
    """Distinguish missing labels, incompatible matrices and invalid input measurements.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = pd.DataFrame({"x": [1.0, 2.0]})
    metadata = pd.DataFrame({"Dataset": "a", "Sample": [0, 1], "cpd_id": ["a", "b"]})
    config = native.NativeContrastiveConfig()
    for cleaned, meta, reason in [
        ({"a": table.iloc[:0]}, metadata, "non-empty"),
        ({"a": table, "b": table.assign(y=0)}, metadata, "features"),
        ({"a": table}, metadata.drop(columns="cpd_id"), "positive column"),
        ({"a": table.assign(x=np.inf)}, metadata, "non-finite"),
    ]:
        with pytest.raises(ValueError, match=reason):
            native.combine_cleaned_matrices(cleaned=cleaned, metadata=meta, config=config)
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="repeated|positive"):
        native.fit_native_contrastive_backend(
            cleaned={"a": table}, metadata=metadata, config=config
        )
    with pytest.raises(ValueError, match="training|eligible"):
        native.fit_native_contrastive_backend(
            cleaned={"a": table},
            metadata=metadata.assign(cpd_id="x"),
            config=replace(config, heldout_positive_values=["x"], domain_column="absent"),
            logger=logging.getLogger(),
        )


def test_full_holdout_retrains_at_each_repeat(tmp_path):
    """Train on repeated measurements and verify complete compound exclusion in each repeat.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    pytest.importorskip("torch")
    table = pd.DataFrame(np.random.default_rng(8).normal(size=(20, 4)), columns=list("abcd"))
    table["cpd_id"] = np.repeat(["X", "Y", "Z", "W", "EMPTY"], 4)
    table["cpd_type"] = "assay"
    config = adapter.LatentAdapterConfig(
        feature_columns=list("abcd"),
        latent_dim=3,
        epochs=2,
        native_batch_size=6,
        native_steps_per_epoch=1,
        native_eval_batches=1,
        native_hidden_dims=[6],
        native_device="cpu",
        compound_holdout_repeats=2,
        run_compound_holdout_validation=True,
        native_domain_column="unavailable",
        early_stopping_patience=1,
        early_stopping_min_delta=1e6,
    )
    meta = table.assign(Dataset="assay", Sample=range(20))
    log = logging.getLogger(__name__)
    results = adapter.run_native_compound_holdout_validation(
        cleaned={"assay": table[list("abcd")]}, metadata=meta, config=config, logger=log
    )
    sel = results["compound_holdout_validation_selection_report"]
    assert len(sel) == 2 and sel.heldout_group.nunique() == 2
    assert "EMPTY" not in set(sel.heldout_group) and sel.n_profiles.eq(4).all()
    assert set(results["compound_holdout_validation_summary"].repeat) == {1, 2}
    for cfg, phrase in [
        (replace(config, backend_module="other"), "only implemented"),
        (replace(config, compound_holdout_column="unrecorded"), "missing"),
    ]:
        status = adapter.run_native_compound_holdout_validation(
            cleaned={}, metadata=meta, config=cfg
        )["compound_holdout_validation_summary"]
        assert phrase in status.message.iloc[0]
    source = {
        "one": table.iloc[::2].reset_index(drop=True),
        "two": table.iloc[1::2].reset_index(drop=True),
    }
    light = adapter.run_clipn_adapter(datasets=source, config=config, logger=log)
    assert len(light["clipn_latent"]) == 20
    model = tmp_path / "model.pkl"
    adapter.run_latent_workflow(
        datasets=source, output_dir=tmp_path, config=config, logger=log, save_model_path=model
    )
    assert model.stat().st_size > 0
    assert "Latent space" in (tmp_path / "contrastive_learning_report.html").read_text()
    assert list(tmp_path.glob("*holdout*selection*tsv*"))
