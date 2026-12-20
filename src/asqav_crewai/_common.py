"""Shared helpers for the Asqav CrewAI integrations"""

from __future__ import annotations

import hashlib
import json

_MAX_SIGNATURES = 1000


def _json_default(value: object) -> object:
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    return str(value)


def _hash_input(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_json_default
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class BoundedSignaturesMixin:
    def _sign_action(self, action_type, context=None, **compliance_kwargs):
        sig = super()._sign_action(action_type, context, **compliance_kwargs)
        excess = len(self._signatures) - _MAX_SIGNATURES
        if excess > 0:
            del self._signatures[:excess]
        return sig
