"""Command-line entry point for the City Hotel booking project."""

import argparse
from pathlib import Path


def main(argv=None):
    """Parse the command and run the requested workflow."""
    parser = argparse.ArgumentParser(description="City Hotel booking project")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "analyze", help="Run H2 data preparation and exploratory analysis"
    )
    from hotel_booking.regression import cli as regression_cli

    regression = commands.add_parser("regression", help="Study and predict Lisbon City Hotel ADR")
    regression_cli.configure(regression)
    args = parser.parse_args(argv)

    if args.command == "analyze":
        from hotel_booking.workflow import run

        run(Path(__file__).resolve().parent)
    elif args.command == "regression":
        try:
            regression_cli.dispatch(args)
        except (OSError, ValueError, KeyError) as error:
            regression.error(str(error))


if __name__ == "__main__":
    main()
