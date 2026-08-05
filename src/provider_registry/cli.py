"""Command-line entry points for the provider registry package."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import get_settings


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser used by the package entry point."""
    parser = argparse.ArgumentParser(
        prog="provider-registry",
        description="Unified Canadian healthcare provider registry tooling.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")
    subparsers.required = False

    subparsers.add_parser("status", help="Show the current runtime configuration")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "status":
        settings = get_settings()
        print(f"provider-registry {__version__}")
        print(f"environment: {settings.environment}")
        print(f"database_url: {settings.database_url}")
        print(f"debug: {settings.debug}")
        return 0

    parser.parse_args([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
