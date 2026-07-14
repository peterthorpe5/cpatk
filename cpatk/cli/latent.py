"""General command-line entry point for CPATK latent representation learning."""

from cpatk.cli.clipn import main as _shared_main


def main() -> None:
    """Run CPATK latent learning with the native backend by default.

    Returns
    -------
    None
        Results are written to the requested output directory.
    """
    _shared_main(
        default_backend="cpatk_contrastive",
        command_name="cpatk-latent",
    )


if __name__ == "__main__":
    main()
