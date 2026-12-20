"""Shared helpers for the Asqav CrewAI integrations"""

from __future__ import annotations

import hashlib
import json

_MAX_SIGNATURES = 1000


def _json_default(value: object) -> object:
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    return str(value)


def _normalise_key(key: object) -> str:
    if isinstance(key, str):
        return key
    return json.dumps(
        key, sort_keys=True, separators=(",", ":"), default=_json_default
    )


def _normalise_keys(value: object, active: set[int]) -> object:
    if isinstance(value, dict):
        if id(value) in active:
            raise ValueError("Circular reference detected")
        active.add(id(value))
        try:
            return {
                _normalise_key(key): _normalise_keys(item, active)
                for key, item in value.items()
            }
        finally:
            active.discard(id(value))
    if isinstance(value, (list, tuple)):
        if id(value) in active:
            raise ValueError("Circular reference detected")
        active.add(id(value))
        try:
            return [_normalise_keys(item, active) for item in value]
        finally:
            active.discard(id(value))
    return value


def _hash_input(value: object) -> str:
    payload = json.dumps(
        _normalise_keys(value, set()),
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class BoundedSignaturesMixin:
    def _sign_action(self, action_type, context=None, **compliance_kwargs):
        sig = super()._sign_action(action_type, context, **compliance_kwargs)
        excess = len(self._signatures) - _MAX_SIGNATURES
        if excess > 0:
            del self._signatures[:excess]
        return sig
