"""Shared helpers for the Asqav CrewAI integrations"""

from __future__ import annotations

import hashlib
import json
import re

_MAX_SIGNATURES = 1000
_PAIRS_KEY = "$typed_pairs"
_PAIRS_KEY_FORM = re.compile(r"\$*" + re.escape(_PAIRS_KEY))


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


def _key_tag(key: object) -> list[str]:
    return [type(key).__name__, _normalise_key(key)]


def _normalise_keys(value: object, active: set[int]) -> object:
    if isinstance(value, dict):
        if id(value) in active:
            raise ValueError("Circular reference detected")
        active.add(id(value))
        try:
            entries = [
                (_normalise_key(key), key, _normalise_keys(item, active))
                for key, item in value.items()
            ]
        finally:
            active.discard(id(value))
        normalised_keys = [normalised for normalised, _, _ in entries]
        if len(set(normalised_keys)) == len(normalised_keys):
            if len(normalised_keys) == 1 and _PAIRS_KEY_FORM.fullmatch(normalised_keys[0]):
                return {"$" + normalised_keys[0]: entries[0][2]}
            return {normalised: item for normalised, _, item in entries}
        pairs = [[_key_tag(key), item] for _, key, item in entries]
        return {
            _PAIRS_KEY: sorted(
                pairs,
                key=lambda pair: json.dumps(
                    pair, sort_keys=True, separators=(",", ":"), default=_json_default
                ),
            )
        }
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
