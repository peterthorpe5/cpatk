"""Public adapter API for CPATK latent representation workflows.

The implementation remains in :mod:`cpatk.clipn_adapter` for compatibility with
older imports. New code should import from this module so CPATK-native contrastive
learning is not described as CLIPn.
"""

from cpatk.clipn_adapter import (
    LatentAdapterConfig,
    backend_run_succeeded,
    check_latent_backend,
    collect_latent_backend_provenance,
    latent_backend_namespace,
    load_latent_config,
    load_latent_datasets,
    run_latent_workflow,
    save_latent_config,
)

__all__ = [
    "LatentAdapterConfig",
    "backend_run_succeeded",
    "check_latent_backend",
    "collect_latent_backend_provenance",
    "latent_backend_namespace",
    "load_latent_config",
    "load_latent_datasets",
    "run_latent_workflow",
    "save_latent_config",
]
