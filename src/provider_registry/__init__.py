"""Unified Canadian healthcare provider registry.

Ingests heterogeneous provider registry extracts (regulatory college public
registers, provincial payer files, private-benefit and auto-insurance provider
files), normalises them against pan-Canadian conventions, resolves them into
master provider identities, and exposes the result for search.

See ``docs/architecture.md`` for the component map and
``docs/canadian-provider-registries.md`` for the domain research that drives the
normalisation and matching rules.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
