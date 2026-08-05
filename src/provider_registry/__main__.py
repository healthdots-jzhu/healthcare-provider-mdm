"""Module entry point for python -m provider_registry."""

from __future__ import annotations

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
