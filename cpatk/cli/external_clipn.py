"""Command-line entry point for the published external CLIPn implementation."""

from cpatk.cli.clipn import main as _shared_main


def main() -> None:
    """Run the external published CLIPn backend explicitly.

    Returns
    -------
    None
        Results are written to the requested output directory.
    """
    _shared_main(default_backend="clipn", command_name="cpatk-clipn")


if __name__ == "__main__":
    main()
