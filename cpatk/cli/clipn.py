"""Command-line latent embedding workflow for CPATK."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from cpatk.clipn_adapter import (
    LatentAdapterConfig,
    load_latent_datasets,
    read_datasets_manifest,
    run_latent_workflow,
    split_single_dataset_by_group,
)
from cpatk.features import parse_column_list
from cpatk.logging_utils import configure_logging
from cpatk.threading_utils import configure_threading


def parse_native_ignore_values(
    *,
    inline_values: str | None,
    file_path: str | None,
    train_on_all: bool,
) -> list[str]:
    """Parse labels to exclude from native contrastive supervision.

    Parameters
    ----------
    inline_values : str | None
        Comma-separated values supplied directly on the command line.
    file_path : str | None
        Path to the file containing the requested input records.
    train_on_all : bool
        Whether all profiles are used for fitting without a held-out validation split.

    Returns
    -------
    list[str]
        List containing the generated values in deterministic order.
    """
    if train_on_all:
        return []
    values = parse_column_list(value=inline_values)
    if file_path:
        path = Path(file_path)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                clean = line.strip()
                if clean and not clean.startswith("#"):
                    values.append(clean)
    seen = set()
    parsed = []
    for value in values:
        if value not in seen:
            parsed.append(value)
            seen.add(value)
    return parsed


def build_parser(
    *, default_backend: str = "cpatk_contrastive"
) -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Parameters
    ----------
    default_backend : str
        Backend selected when the caller does not explicitly request one.

    Returns
    -------
    argparse.ArgumentParser
        Argument parser configured with the command-line options, defaults, validation rules, and help text for this command.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the optional CPATK latent embedding workflow. Inputs should usually be "
            "preprocessed CPATK profile tables, one per dataset/reference/query."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--datasets_csv",
        default=None,
        help="CSV/TSV/CSV.GZ/TSV.GZ manifest with columns dataset and path.",
    )
    input_group.add_argument(
        "--dataset",
        action="append",
        help="Named dataset as name=path. Can be repeated.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--experiment", default="cpatk_contrastive_learning")
    parser.add_argument(
        "--mode",
        choices=["integrate_all", "reference_only"],
        default="integrate_all",
        help="Train on all datasets or train on references and project all datasets.",
    )
    parser.add_argument(
        "--reference_names",
        default=None,
        help="Comma-separated reference dataset names for --mode reference_only.",
    )
    parser.add_argument(
        "--backend_module",
        default=default_backend,
        help="Latent backend module. cpatk_contrastive is the CPATK-native default. Use clipn only for the published external implementation.",
    )
    parser.add_argument("--model_class", default=None)
    parser.add_argument("--fit_method", default="fit")
    parser.add_argument("--predict_method", default="predict")
    parser.add_argument("--latent_dim", type=int, default=20)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Learning rate for external latent backends such as published CLIPn.",
    )
    parser.add_argument(
        "--native_learning_rate",
        type=float,
        default=1e-3,
        help="Learning rate for CPATK-native contrastive learning.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Maximum latent-backend training epochs.",
    )
    parser.add_argument(
        "--early_stopping",
        "--clipn_early_stopping",
        dest="clipn_early_stopping",
        action="store_true",
        help="Train in chunks and stop when reported training loss has plateaued. This monitors training loss, not validation loss, because common CLIPn backends do not expose a validation callback.",
    )
    parser.add_argument(
        "--patience",
        "--clipn_patience",
        dest="clipn_patience",
        type=int,
        default=20,
        help="Reported loss rows without improvement before stopping when --clipn_early_stopping is enabled.",
    )
    parser.add_argument(
        "--min_delta",
        "--clipn_min_delta",
        dest="clipn_min_delta",
        type=float,
        default=1e-4,
        help="Minimum loss improvement required to reset CLIPn early-stopping patience.",
    )
    parser.add_argument(
        "--epoch_chunk_size",
        "--clipn_epoch_chunk_size",
        dest="clipn_epoch_chunk_size",
        type=int,
        default=10,
        help="Epochs per backend fit call when --clipn_early_stopping is enabled.",
    )
    parser.add_argument(
        "--validation_fraction",
        "--clipn_validation_fraction",
        dest="clipn_validation_fraction",
        type=float,
        default=0.15,
        help="Validation fraction for native contrastive learning; retained as provenance for external CLIPn.",
    )
    parser.add_argument(
        "--native_positive_column",
        default=None,
        help="Positive-pair column for --backend_module cpatk_contrastive. Defaults to --id_column, usually cpd_id.",
    )
    parser.add_argument(
        "--native_hidden_dims",
        default="512,256",
        help="Comma-separated hidden layer sizes for the CPATK-native contrastive encoder.",
    )
    parser.add_argument(
        "--native_activation",
        choices=["gelu", "relu", "elu", "leaky_relu"],
        default="gelu",
    )
    parser.add_argument(
        "--native_normalisation",
        choices=["none", "layernorm", "batchnorm"],
        default="layernorm",
    )
    parser.add_argument("--native_dropout", type=float, default=0.10)
    parser.add_argument("--native_batch_size", type=int, default=256)
    parser.add_argument("--native_positives_per_label", type=int, default=2)
    parser.add_argument("--native_temperature", type=float, default=0.10)
    parser.add_argument("--native_weight_decay", type=float, default=1e-4)
    parser.add_argument("--native_eval_batches", type=int, default=4)
    parser.add_argument(
        "--native_steps_per_epoch",
        type=int,
        default=0,
        help="Sampled training mini-batches per epoch for cpatk_contrastive. Use 0 for automatic sizing from training rows and batch size.",
    )
    parser.add_argument(
        "--native_device",
        default="auto",
        help="auto, cpu, cuda, or a specific torch device such as cuda:0.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(
            os.environ.get(
                "SLURM_CPUS_PER_TASK",
                os.environ.get("THREADS", os.environ.get("NSLOTS", "1")),
            )
        ),
        help="Thread count for supported CPU/native-library operations. GPU training still uses the selected CUDA device.",
    )
    parser.add_argument("--native_encode_chunk_size", type=int, default=32768)
    parser.add_argument(
        "--native_domain_column",
        default="Dataset",
        help="Metadata column used for cross-domain positive sampling and leakage diagnostics.",
    )
    parser.add_argument(
        "--native_cross_domain_positive_fraction",
        type=float,
        default=1.0,
        help="Fraction of eligible positive groups sampled across domains when possible.",
    )
    parser.add_argument(
        "--native_feature_dropout_fraction",
        type=float,
        default=0.0,
        help="Optional training-only random feature dropout. Default 0 disables augmentation.",
    )
    parser.add_argument(
        "--native_gaussian_noise_std",
        type=float,
        default=0.0,
        help="Optional training-only Gaussian jitter after preprocessing. Default 0 disables augmentation.",
    )
    parser.add_argument(
        "--disable_native_domain_aware_validation",
        action="store_true",
        help=(
            "Use an ordinary label-stratified validation split rather than "
            "preserving dataset/domain diversity within repeated labels."
        ),
    )
    parser.add_argument(
        "--native_ignore_positive_values",
        default="empty,blank,missing,none,na,nan",
        help=(
            "Comma-separated positive labels to encode but exclude from supervised "
            "contrastive training and whole-compound holdout selection. The default "
            "protects mitotox-style empty wells from dominating training."
        ),
    )
    parser.add_argument(
        "--native_ignore_positive_values_file",
        default=None,
        help="Optional one-label-per-line file appended to --native_ignore_positive_values.",
    )
    parser.add_argument(
        "--native_train_on_all_positive_values",
        action="store_true",
        help="Disable the native ignore-positive-values filter and train on every repeated positive label.",
    )
    parser.add_argument(
        "--run_compound_holdout_validation",
        action="store_true",
        help=(
            "Run repeated CPATK-native contrastive validation where whole compounds/positive groups "
            "are excluded from training, then encoded and evaluated for held-out replicate cohesion. "
            "This is stricter than ordinary row-level validation and only applies to cpatk_contrastive."
        ),
    )
    parser.add_argument(
        "--compound_holdout_column",
        default=None,
        help="Positive/group column to hold out. Defaults to --native_positive_column or --id_column.",
    )
    parser.add_argument("--compound_holdout_fraction", type=float, default=0.20)
    parser.add_argument("--compound_holdout_repeats", type=int, default=5)
    parser.add_argument("--compound_holdout_seed", type=int, default=42)
    parser.add_argument(
        "--compound_holdout_min_profiles",
        type=int,
        default=4,
        help="Minimum profiles required for a compound/group to be eligible for whole-group holdout.",
    )
    parser.add_argument(
        "--compound_holdout_max_profiles_per_group",
        type=int,
        default=250,
        help="Exclude very large groups from holdout selection so controls cannot dominate a repeat. Use 0 to disable.",
    )
    parser.add_argument(
        "--compound_holdout_excluded_values",
        default="DMSO,empty,blank,missing,none,na,nan,control,negative_control,vehicle",
        help="Values excluded from whole-group holdout selection.",
    )
    parser.add_argument(
        "--imputation_method",
        choices=["none", "median", "mean", "knn"],
        default="median",
    )
    parser.add_argument(
        "--imputation_group_columns",
        default="Dataset,Plate_Metadata",
        help="Comma-separated group columns for grouped median/mean imputation.",
    )
    parser.add_argument("--max_feature_missing_fraction", type=float, default=0.3)
    parser.add_argument("--max_sample_missing_fraction", type=float, default=0.8)
    parser.add_argument(
        "--scaling_method",
        choices=["none", "robust", "standard"],
        default="robust",
    )
    parser.add_argument("--feature_columns", default=None)
    parser.add_argument("--metadata_columns", default=None)
    parser.add_argument("--id_column", default="cpd_id")
    parser.add_argument("--label_column", default="cpd_type")
    parser.add_argument("--n_neighbours", type=int, default=15)
    parser.add_argument(
        "--distance_metric",
        choices=["cosine", "euclidean"],
        default="cosine",
    )
    parser.add_argument(
        "--disable_latent_l2_normalisation",
        action="store_true",
        help="Do not row-wise L2-normalise latent vectors before diagnostics.",
    )
    parser.add_argument(
        "--allow_pca_fallback",
        action="store_true",
        help=(
            "If CLIPn is unavailable or fails, produce PCA fallback latent output for "
            "debugging only. This is clearly labelled and is not CLIPn."
        ),
    )
    parser.add_argument(
        "--save_model",
        default=None,
        help="Optional pickle path for fitted backend model.",
    )
    parser.add_argument(
        "--split_single_dataset_by_column",
        default=None,
        help=(
            "If exactly one dataset is supplied, split it into two CLIPn datasets by this "
            "grouping column, usually cpd_id or Metadata_Compound. Compound groups are not split."
        ),
    )
    parser.add_argument(
        "--single_dataset_split_names",
        default="split_a,split_b",
        help="Comma-separated names for --split_single_dataset_by_column output datasets.",
    )
    parser.add_argument(
        "--single_dataset_split_seed",
        type=int,
        default=42,
        help="Random seed for reproducible single-dataset splitting.",
    )
    parser.add_argument(
        "--drop_rows_with_any_zero",
        action="store_true",
        help=(
            "Strict legacy/debug option: drop any row containing at least one literal zero "
            "after imputation/scaling. This is usually too aggressive for Cell Painting; "
            "Latent backends can accept literal zeros, so the default is to keep them."
        ),
    )
    parser.add_argument(
        "--zero_policy",
        "--clipn_zero_policy",
        dest="clipn_zero_policy",
        choices=["drop_rows", "keep", "error"],
        default="keep",
        help=(
            "How to handle literal zeros after imputation/scaling before latent learning. "
            "keep leaves real zeros untouched and records an audit; this is the default. "
            "drop_rows/error are mainly for legacy/debugging checks."
        ),
    )
    parser.add_argument(
        "--clipn_zero_epsilon",
        type=float,
        default=1e-8,
        help="Deprecated compatibility argument retained for old scripts; CPATK does not epsilon-replace zeros.",
    )
    parser.add_argument(
        "--keep_all_zero_rows",
        action="store_true",
        help="Do not remove all-zero latent-input rows. Not recommended.",
    )
    parser.add_argument(
        "--keep_all_zero_features",
        action="store_true",
        help="Do not remove all-zero latent-input features. Not recommended.",
    )
    parser.add_argument("--log_level", default="INFO")
    return parser


def parse_named_datasets(*, values: list[str]) -> dict[str, Path]:
    """Parse name=path dataset arguments.

    Parameters
    ----------
    values : list[str]
        Input values to transform, compare, or encode.

    Returns
    -------
    dict[str, Path]
        Mapping from each dataset label to its input profile-table path.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    datasets = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Dataset argument must use name=path syntax: {value}")
        name, path = value.split("=", 1)
        datasets[name] = Path(path)
    return datasets


def _dataset_paths_from_args(args: argparse.Namespace, logger) -> dict[str, Path]:
    """Resolve dataset paths from CLI arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Additional positional arguments forwarded to the wrapped callable.
    logger : object
        Optional logger used to record progress, warnings, and diagnostic
        information.

    Returns
    -------
    dict[str, Path]
        Resolved dataset-to-path mapping assembled from repeated CLI arguments or a dataset manifest.
    """
    if args.datasets_csv:
        manifest = read_datasets_manifest(path=args.datasets_csv, logger=logger)
        base_dir = Path(args.datasets_csv).resolve().parent
        paths = {}
        for _, row in manifest.iterrows():
            path = Path(str(row["path"]))
            if not path.exists():
                candidate = base_dir / path
                path = candidate if candidate.exists() else path
            paths[str(row["dataset"])] = path
        return paths
    return parse_named_datasets(values=args.dataset or [])


def parse_int_list(*, value: str) -> list[int]:
    """Parse a comma-separated integer list.

    Parameters
    ----------
    value : str
        Input value to validate, normalise, or transform.

    Returns
    -------
    list[int]
        List containing the generated values in deterministic order.
    """
    output = []
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        output.append(int(item))
    return output


def main(
    *, default_backend: str = "cpatk_contrastive", command_name: str = "cpatk-latent"
) -> None:
    """Run the shared latent-learning command-line entry point.

    Parameters
    ----------
    default_backend : str
        Backend selected when the caller does not explicitly request one.
    command_name : str
        Command name displayed in parser help and log messages.

    Returns
    -------
    None
        None.


    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    args = build_parser(default_backend=default_backend).parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(
        log_file=output_dir
        / (
            "external_clipn.log"
            if str(args.backend_module).lower() == "clipn"
            else "contrastive_learning.log"
        ),
        log_level=args.log_level,
    )
    threads = configure_threading(n_threads=args.threads, logger=logger)
    logger.info("Starting CPATK latent embedding workflow via %s", command_name)
    logger.info("Arguments: %s", vars(args))
    dataset_paths = _dataset_paths_from_args(args, logger)
    datasets, alias_report = load_latent_datasets(
        dataset_paths=dataset_paths, logger=logger
    )
    split_report = None
    if len(datasets) == 1 and args.split_single_dataset_by_column:
        original_name = next(iter(datasets))
        split_names = parse_column_list(value=args.single_dataset_split_names) or [
            "split_a",
            "split_b",
        ]
        if len(split_names) != 2:
            raise ValueError(
                "--single_dataset_split_names must provide exactly two names."
            )
        datasets, split_report = split_single_dataset_by_group(
            data_frame=datasets[original_name],
            group_column=args.split_single_dataset_by_column,
            random_state=args.single_dataset_split_seed,
            split_names=(split_names[0], split_names[1]),
        )
        logger.info(
            "Split single CLIPn dataset '%s' into %s using group column '%s'.",
            original_name,
            ",".join(split_names),
            args.split_single_dataset_by_column,
        )
    if not alias_report.empty:
        alias_report.to_csv(
            output_dir / "latent_metadata_alias_report.tsv", sep="\t", index=False
        )
    if split_report is not None:
        split_report.to_csv(
            output_dir / "latent_single_dataset_split_report.tsv", sep="\t", index=False
        )
    config = LatentAdapterConfig(
        backend_module=args.backend_module,
        model_class=args.model_class,
        fit_method=args.fit_method,
        predict_method=args.predict_method,
        reference_names=parse_column_list(value=args.reference_names),
        metadata_columns=parse_column_list(value=args.metadata_columns),
        feature_columns=parse_column_list(value=args.feature_columns),
        id_column=args.id_column,
        label_column=args.label_column,
        mode=args.mode,
        latent_dim=args.latent_dim,
        learning_rate=args.lr,
        epochs=args.epochs,
        early_stopping=args.clipn_early_stopping,
        early_stopping_patience=args.clipn_patience,
        early_stopping_min_delta=args.clipn_min_delta,
        early_stopping_chunk_size=args.clipn_epoch_chunk_size,
        validation_fraction=args.clipn_validation_fraction,
        imputation_method=args.imputation_method,
        imputation_group_columns=parse_column_list(value=args.imputation_group_columns)
        or ["Dataset", "Plate_Metadata"],
        max_feature_missing_fraction=args.max_feature_missing_fraction,
        max_sample_missing_fraction=args.max_sample_missing_fraction,
        scaling_method=args.scaling_method,
        normalise_latent=not args.disable_latent_l2_normalisation,
        n_neighbours=args.n_neighbours,
        distance_metric=args.distance_metric,
        remove_all_zero_rows=not args.keep_all_zero_rows,
        remove_all_zero_features=not args.keep_all_zero_features,
        drop_rows_with_any_zero=args.drop_rows_with_any_zero,
        zero_policy=args.clipn_zero_policy,
        zero_epsilon=args.clipn_zero_epsilon,
        allow_pca_fallback=args.allow_pca_fallback,
        native_positive_column=args.native_positive_column,
        native_hidden_dims=parse_int_list(value=args.native_hidden_dims),
        native_activation=args.native_activation,
        native_normalisation=args.native_normalisation,
        native_dropout=args.native_dropout,
        native_batch_size=args.native_batch_size,
        native_positives_per_label=args.native_positives_per_label,
        native_temperature=args.native_temperature,
        native_weight_decay=args.native_weight_decay,
        native_eval_batches=args.native_eval_batches,
        native_steps_per_epoch=(
            None if args.native_steps_per_epoch <= 0 else args.native_steps_per_epoch
        ),
        native_device=args.native_device,
        native_encode_chunk_size=args.native_encode_chunk_size,
        native_learning_rate=args.native_learning_rate,
        native_domain_column=args.native_domain_column,
        native_cross_domain_positive_fraction=(
            args.native_cross_domain_positive_fraction
        ),
        native_feature_dropout_fraction=args.native_feature_dropout_fraction,
        native_gaussian_noise_std=args.native_gaussian_noise_std,
        native_domain_aware_validation=(
            not args.disable_native_domain_aware_validation
        ),
        run_compound_holdout_validation=args.run_compound_holdout_validation,
        native_ignore_positive_values=parse_native_ignore_values(
            inline_values=args.native_ignore_positive_values,
            file_path=args.native_ignore_positive_values_file,
            train_on_all=args.native_train_on_all_positive_values,
        ),
        compound_holdout_column=args.compound_holdout_column,
        compound_holdout_fraction=args.compound_holdout_fraction,
        compound_holdout_repeats=args.compound_holdout_repeats,
        compound_holdout_seed=args.compound_holdout_seed,
        compound_holdout_min_profiles=args.compound_holdout_min_profiles,
        compound_holdout_max_profiles_per_group=(
            None
            if args.compound_holdout_max_profiles_per_group <= 0
            else args.compound_holdout_max_profiles_per_group
        ),
        compound_holdout_excluded_values=parse_column_list(
            value=args.compound_holdout_excluded_values
        ),
        n_threads=threads,
    )
    run_latent_workflow(
        datasets=datasets,
        output_dir=output_dir,
        config=config,
        logger=logger,
        save_model_path=Path(args.save_model) if args.save_model else None,
    )
    logger.info("CPATK latent embedding workflow complete")


if __name__ == "__main__":
    main()
