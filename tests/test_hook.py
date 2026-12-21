"""Tests for asqav-crewai hook integration. No network, no real crewai."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from tests._api_key_patch import _patch_api_key


def _install_fake_crewai() -> None:
    """Stub crewai.hooks so the package imports without the real framework."""
    if "crewai.hooks" in sys.modules:
        return
    crewai_pkg = types.ModuleType("crewai")
    hooks_mod = types.ModuleType("crewai.hooks")

    class ToolCallHookContext:
        def __init__(self, tool_name="search", tool_input=None, tool_result=None):
            self.tool_name = tool_name
            self.tool_input = tool_input if tool_input is not None else {}
            self.tool = MagicMock()
            self.agent = None
            self.task = None
            self.crew = None
            self.tool_result = tool_result

    hooks_mod.ToolCallHookContext = ToolCallHookContext
    hooks_mod.register_before_tool_call_hook = MagicMock()
    hooks_mod.register_after_tool_call_hook = MagicMock()
    crewai_pkg.hooks = hooks_mod
    sys.modules["crewai"] = crewai_pkg
    sys.modules["crewai.hooks"] = hooks_mod


_install_fake_crewai()


@pytest.fixture()
def mock_asqav():
    """Mock asqav so no real API calls are made."""
    mock_agent = MagicMock()
    mock_agent.sign.return_value = MagicMock(signature="mock-sig", timestamp=1.0)
    with (
        _patch_api_key(),
        patch("asqav.client.Agent.create", return_value=mock_agent),
        patch("asqav.client.Agent.get", return_value=mock_agent),
    ):
        yield mock_agent


class TestAsqavHooks:
    def test_before_tool_signs_start(self, mock_asqav: MagicMock):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks

        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_input={"q": "hi"})
        result = hooks._before_tool(ctx)

        assert result is None  # fail-open allows execution
        mock_asqav.sign.assert_called_once()
        action_type, context = mock_asqav.sign.call_args[0][:2]
        assert action_type == "tool:start"
        assert context["tool"] == "search"
        assert "input" not in context
        from asqav_crewai._common import _hash_input

        expected = _hash_input({"q": "hi"})
        assert context["input_sha256"] == expected

    def test_signatures_list_is_bounded(self, mock_asqav: MagicMock):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks

        hooks = AsqavHooks(agent_name="test-crew")
        stale = [MagicMock() for _ in range(1005)]
        hooks._signatures = list(stale)
        ctx = ToolCallHookContext(tool_name="search", tool_input={})
        hooks._before_tool(ctx)
        assert len(hooks._signatures) == 1000
        assert hooks._signatures[0] is stale[6]
        assert hooks._signatures[-1] is mock_asqav.sign.return_value

    def test_before_tool_hashes_empty_input_when_absent(self, mock_asqav: MagicMock):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks
        from asqav_crewai._common import _hash_input

        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search")
        assert hooks._before_tool(ctx) is None
        _, context = mock_asqav.sign.call_args[0][:2]
        assert context["input_sha256"] == _hash_input("")

    def test_after_tool_signs_end(self, mock_asqav: MagicMock):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks

        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_result="some output")
        result = hooks._after_tool(ctx)

        assert result is None
        assert mock_asqav.sign.call_args[0][0] == "tool:end"

    def test_register_wires_both_hooks(self, mock_asqav: MagicMock):
        from crewai import hooks as crewai_hooks

        from asqav_crewai import AsqavHooks

        crewai_hooks.register_before_tool_call_hook.reset_mock()
        crewai_hooks.register_after_tool_call_hook.reset_mock()

        AsqavHooks(agent_name="test-crew").register()

        crewai_hooks.register_before_tool_call_hook.assert_called_once()
        crewai_hooks.register_after_tool_call_hook.assert_called_once()

    def test_fail_closed_blocks_when_sign_refused(self, mock_asqav: MagicMock):
        from asqav.client import AsqavError
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks

        hooks = AsqavHooks(agent_name="test-crew", fail_closed=True)
        mock_asqav.sign.side_effect = AsqavError("network error")
        ctx = ToolCallHookContext(tool_name="delete_file", tool_input={})

        # refused sign -> _sign_action returns None -> hook returns False (block)
        assert hooks._before_tool(ctx) is False

    def test_fail_open_allows_when_sign_refused(self, mock_asqav: MagicMock):
        from asqav.client import AsqavError
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks

        hooks = AsqavHooks(agent_name="test-crew")
        mock_asqav.sign.side_effect = AsqavError("network error")
        ctx = ToolCallHookContext(tool_name="delete_file", tool_input={})

        assert hooks._before_tool(ctx) is None  # fail-open never blocks


class TestHashInput:
    def test_unordered_set_matches_sorted_list(self):
        from asqav_crewai._common import _hash_input

        assert _hash_input({"tags": {"b", "a"}}) == _hash_input({"tags": ["a", "b"]})

    @pytest.mark.parametrize(
        "tool_input",
        [{"q": {1: "a", "b": 2}}, {("a", 1): "x"}],
        ids=["mixed_key_types", "tuple_key"],
    )
    def test_before_tool_signs_mixed_and_tuple_keys(
        self, mock_asqav: MagicMock, tool_input: dict
    ):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks
        from asqav_crewai._common import _hash_input

        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_input=tool_input)
        assert hooks._before_tool(ctx) is None
        mock_asqav.sign.assert_called_once()
        _, context = mock_asqav.sign.call_args[0][:2]
        assert context["input_sha256"] == _hash_input(tool_input)

    @pytest.mark.parametrize(
        ("first", "second", "plain_a", "plain_b"),
        [
            ({1: "a", "1": "b"}, {"1": "b", 1: "a"}, {"1": "b"}, {"1": "a"}),
            (
                {None: "a", "null": "b"},
                {"null": "b", None: "a"},
                {"null": "b"},
                {"null": "a"},
            ),
            (
                {(1, 2): "a", "[1,2]": "b"},
                {"[1,2]": "b", (1, 2): "a"},
                {"[1,2]": "b"},
                {"[1,2]": "a"},
            ),
            (
                {True: "a", "true": "b"},
                {"true": "b", True: "a"},
                {"true": "b"},
                {"true": "a"},
            ),
            (
                {frozenset({"a", "b"}): "a", '["a","b"]': "b"},
                {'["a","b"]': "b", frozenset({"a", "b"}): "a"},
                {'["a","b"]': "b"},
                {'["a","b"]': "a"},
            ),
        ],
        ids=["int_str", "none_null", "tuple_json", "bool_str", "frozenset_json"],
    )
    def test_before_tool_signs_colliding_keys_distinctly(
        self, mock_asqav: MagicMock, first: dict, second: dict, plain_a: dict, plain_b: dict
    ):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks
        from asqav_crewai._common import _hash_input

        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_input=first)
        assert hooks._before_tool(ctx) is None
        mock_asqav.sign.assert_called_once()
        _, context = mock_asqav.sign.call_args[0][:2]
        digest = context["input_sha256"]
        assert digest == _hash_input(first)
        assert digest != _hash_input(plain_a)
        assert digest != _hash_input(plain_b)
        assert digest == _hash_input(second)

    def test_distinct_nan_keys_do_not_collapse(self, mock_asqav: MagicMock):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks
        from asqav_crewai._common import _hash_input

        first, second = float("nan"), float("nan")
        colliding = {first: "a", second: "b"}
        assert len(colliding) == 2
        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_input=colliding)
        assert hooks._before_tool(ctx) is None
        mock_asqav.sign.assert_called_once()
        _, context = mock_asqav.sign.call_args[0][:2]
        digest = context["input_sha256"]
        assert digest == _hash_input(colliding)
        assert digest != _hash_input({first: "a"})
        assert digest != _hash_input({second: "b"})
        assert digest == _hash_input({second: "b", first: "a"})

    @pytest.mark.parametrize(
        "wrap",
        [
            lambda value: [value],
            lambda value: (value,),
            lambda value: {"items": [value]},
        ],
        ids=["list", "tuple", "dict_list"],
    )
    def test_nested_colliding_keys_are_distinct(self, mock_asqav: MagicMock, wrap):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks
        from asqav_crewai._common import _hash_input

        colliding = wrap({1: "a", "1": "b"})
        plain = wrap({"1": "b"})
        reordered = wrap({"1": "b", 1: "a"})
        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_input=colliding)
        assert hooks._before_tool(ctx) is None
        mock_asqav.sign.assert_called_once()
        _, context = mock_asqav.sign.call_args[0][:2]
        digest = context["input_sha256"]
        assert digest == _hash_input(colliding)
        assert digest != _hash_input(plain)
        assert digest == _hash_input(reordered)

    @pytest.mark.parametrize(
        "wrap",
        [
            lambda value: {"q": value},
            lambda value: {"q": [value]},
            lambda value: {"q": {"inner": value}},
            lambda value: {"q": {1: value, "1": "b"}},
        ],
        ids=["value", "list", "dict", "colliding_dict"],
    )
    def test_colliding_keys_differ_from_plain_lookalikes(self, wrap):
        from asqav_crewai._common import _hash_input

        pairs = [[["int", "1"], "a"], [["str", "1"], "b"]]
        inputs = [
            {1: "a", "1": "b"},
            pairs,
            {"$typed_pairs": pairs},
            {"$$typed_pairs": pairs},
            {"$typed_pairs": {"$typed_pairs": pairs}},
            {"$typed_pairs": {1: "a", "1": "b"}},
        ]
        digests = {_hash_input(wrap(value)) for value in inputs}
        assert len(digests) == len(inputs)

    @pytest.mark.parametrize(
        ("tool_input", "expected"),
        [
            (
                {1: "a", "1": "b"},
                "eaac581da569cb198313c7ea3316423bfd7798c2c2d906242c0d8ccc06116781",
            ),
            (
                {None: "a", "null": "b"},
                "b7e8c1a7e8f7499f9566b4effb40cdf45f0f906a4bd59b87e3f42f1bb797aa49",
            ),
            ({(1, 2): "a"}, "526f782b7b426a506a714178468cace93eded5744bc97e4d257ee741ca362e69"),
            (
                {"q": [{1: "a", "1": "b"}]},
                "3ff2af23cb72507f722d30beadcbbe28c682e8d1ec29d7ad104f9593fce4c0b9",
            ),
            (
                {"$typed_pairs": [[["int", "1"], "a"], [["str", "1"], "b"]]},
                "c6a14c89c5361a14850f86e38eb438a27935020a16d9f165aa8ec904569d89a5",
            ),
            (
                {"q": {"$$typed_pairs": 1}},
                "4affbc3b797363fa54beab98c2d8bb4b9c97261fd3ea6f228b0fe31656ea2288",
            ),
            (
                {"$typed_pairs": 1, "a": 2},
                "04de5b33b65e1f668b70052648883d25e595455ce8f25853592be16f73bb090d",
            ),
            (
                {"typed_pairs": 1},
                "28fe6f397e859021d6aa66d26210e0b84f3b3701e5d048f018042d9712a1e8ed",
            ),
        ],
        ids=[
            "int_str_pair",
            "none_null_pair",
            "tuple_key_json",
            "nested_list_pair",
            "marker_key",
            "nested_escaped_marker_key",
            "marker_key_with_sibling",
            "bare_marker_name",
        ],
    )
    def test_hashed_digests_are_pinned(
        self, mock_asqav: MagicMock, tool_input: dict, expected: str
    ):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks

        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_input=tool_input)
        assert hooks._before_tool(ctx) is None
        mock_asqav.sign.assert_called_once()
        _, context = mock_asqav.sign.call_args[0][:2]
        assert context["input_sha256"] == expected

    @pytest.mark.parametrize(
        ("keyed", "plain"),
        [
            ({1: "a"}, {"1": "a"}),
            ({True: "a"}, {"true": "a"}),
            ({None: "a"}, {"null": "a"}),
        ],
        ids=["int", "bool", "none"],
    )
    def test_single_non_string_key_matches_json_key_semantics(self, keyed, plain):
        from asqav_crewai._common import _hash_input

        assert _hash_input(keyed) == _hash_input(plain)

    def test_circular_dict_raises_value_error(self):
        from asqav_crewai._common import _hash_input

        circular: dict = {}
        circular["self"] = circular
        with pytest.raises(ValueError, match="Circular reference detected"):
            _hash_input(circular)

    def test_circular_dict_through_containers_raises_value_error(self):
        from asqav_crewai._common import _hash_input

        in_list: dict = {}
        in_list["items"] = [in_list]
        with pytest.raises(ValueError, match="Circular reference detected"):
            _hash_input(in_list)
        in_tuple: dict = {}
        in_tuple["items"] = (in_tuple,)
        with pytest.raises(ValueError, match="Circular reference detected"):
            _hash_input(in_tuple)

    def test_circular_list_raises_value_error(self):
        from asqav_crewai._common import _hash_input

        circular: list = []
        circular.append(circular)
        with pytest.raises((ValueError, RecursionError)) as caught:
            _hash_input({"items": circular})
        assert caught.type is ValueError

    def test_circular_tuple_raises_value_error(self):
        from asqav_crewai._common import _hash_input

        inner: list = []
        circular = (inner,)
        inner.append(circular)
        with pytest.raises((ValueError, RecursionError)) as caught:
            _hash_input({"items": circular})
        assert caught.type is ValueError

    @pytest.mark.parametrize("shared", [{"k": "v"}, ["v"]], ids=["dict", "list"])
    def test_value_used_twice_is_signed(self, mock_asqav: MagicMock, shared):
        from crewai.hooks import ToolCallHookContext

        from asqav_crewai import AsqavHooks
        from asqav_crewai._common import _hash_input

        hooks = AsqavHooks(agent_name="test-crew")
        ctx = ToolCallHookContext(tool_name="search", tool_input={"a": shared, "b": shared})
        hooks._before_tool(ctx)
        mock_asqav.sign.assert_called_once()
        _, context = mock_asqav.sign.call_args[0][:2]
        assert context["input_sha256"] == _hash_input({"a": shared.copy(), "b": shared.copy()})
