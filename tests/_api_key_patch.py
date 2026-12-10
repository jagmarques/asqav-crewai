"""Shared test helper: patch the API key wherever the installed SDK keeps it"""

from unittest.mock import patch


def _patch_api_key():
    import asqav.client as client_mod

    transport = getattr(client_mod, "_transport", None)
    if transport is not None and hasattr(transport, "_api_key"):
        return patch.object(transport, "_api_key", "sk_test_key")
    return patch.object(client_mod, "_api_key", "sk_test_key", create=True)
