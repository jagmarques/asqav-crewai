"""Shared test helper: patch the API key wherever the installed SDK keeps it"""

from contextlib import ExitStack
from unittest.mock import patch


def _patch_api_key():
    import asqav.client as client_mod

    targets = []
    if hasattr(client_mod, "_api_key"):
        targets.append(client_mod)
    transport = getattr(client_mod, "_transport", None)
    if transport is not None and hasattr(transport, "_api_key"):
        targets.append(transport)
    if not targets:
        raise AssertionError("asqav SDK API key location missing; pin is stale")
    stack = ExitStack()
    for target in targets:
        stack.enter_context(patch.object(target, "_api_key", "sk_test_key"))
    return stack
