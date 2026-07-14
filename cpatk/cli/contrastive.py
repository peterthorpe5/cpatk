"""Command-line entry point for CPATK-native contrastive learning."""

from cpatk.cli.clipn import main as _shared_main


def main() -> None:
    """Run the CPATK-native contrastive-learning workflow.

    The command selects ``cpatk_contrastive`` as the backend and writes
    results using the ``contrastive_learning`` namespace.

    Returns
    -------
    None
        Results are written to the requested output directory.
    """
    _shared_main(
        default_backend="cpatk_contrastive",
        command_name="cpatk-contrastive",
    )


if __name__ == "__main__":
    main()
