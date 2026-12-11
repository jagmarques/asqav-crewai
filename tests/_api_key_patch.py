"""Shared test helper: patch the API key wherever the installed SDK keeps it"""

from unittest.mock import patch


def _patch_api_key():
    import asqav.client as client_mod

    transport = getattr(client_mod, "_transport", None)
    if transport is None or not hasattr(transport, "_api_key"):
        raise AssertionError("asqav SDK transport key location missing; pin is stale")
    return patch.object(transport, "_api_key", "sk_test_key")
