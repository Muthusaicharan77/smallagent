"""tau2-bench access: task loading, the German user simulator and rollouts.

Imports tau2 lazily so the package stays importable where the harness is not installed.
"""
from __future__ import annotations

DOMAINS = ("airline", "retail", "telecom")


def load_tasks(domain: str) -> list:
    """The pinned default task set of a domain (tau2 v0.2.0 tasks.json), sorted by task ID."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; expected one of {DOMAINS}")
    from tau2.registry import registry

    return sorted(registry.get_tasks_loader(domain)(), key=lambda t: str(t.id))
