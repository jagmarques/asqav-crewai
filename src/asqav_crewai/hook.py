"""CrewAI tool-call hooks that attempt to sign tool:start and tool:end
events via the Asqav API. Signing is fail-open by default; an optional
fail-closed mode blocks the tool when a tool:start signature is refused.
See README for usage."""

from __future__ import annotations

import logging

from asqav.extras._base import AsqavAdapter

from ._common import BoundedSignaturesMixin, _hash_input

try:
    from crewai.hooks import (
        ToolCallHookContext,
        register_after_tool_call_hook,
        register_before_tool_call_hook,
    )
except ImportError as err:
    raise ImportError(
        "asqav-crewai requires crewai. Install with: pip install 'crewai>=1.9.1'"
    ) from err

logger = logging.getLogger("asqav")




class AsqavHooks(BoundedSignaturesMixin, AsqavAdapter):
    """Attempt to sign CrewAI tool-call events via the Asqav API.

    Signing errors are logged and allow execution by default. Pass
    ``fail_closed=True`` to block a call through CrewAI's before hook when
    the start signature is absent. A failed signing request does not guarantee
    a receipt. Agent creation or lookup can raise during construction.
    CrewAI hook dispatch determines whether this hook runs; hook-dispatch
    errors may allow execution without its signing decision.

    Args:
        api_key: Optional API key override (uses ``asqav.init()`` default).
        agent_name: Name for an Asqav agent (calls ``Agent.create``).
        agent_id: ID of an existing Asqav agent (calls ``Agent.get``).
        fail_closed: When True, block a tool if its tool:start sign is refused.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        agent_name: str | None = None,
        agent_id: str | None = None,
        fail_closed: bool = False,
    ) -> None:
        super().__init__(api_key=api_key, agent_name=agent_name, agent_id=agent_id)
        self._fail_closed = fail_closed

    def _before_tool(self, ctx: ToolCallHookContext) -> bool | None:
        """Sign tool:start; return False to block when fail_closed and sign refused."""
        try:
            sig = self._sign_action(
                "tool:start",
                {
                    "tool": ctx.tool_name,
                    "input_sha256": _hash_input(ctx.tool_input if ctx.tool_input else {}),
                },
            )
        except Exception as exc:
            logger.warning("asqav tool:start signing failed (fail-open): %s", exc)
            sig = None
        # fail-closed: a refused signature means the action is not authorized to run
        if self._fail_closed and sig is None:
            logger.warning("asqav blocked tool %s (fail-closed, sign refused)", ctx.tool_name)
            return False
        return None

    def _after_tool(self, ctx: ToolCallHookContext) -> str | None:
        """Sign tool:end with output metadata; never alters the result."""
        result = ctx.tool_result
        try:
            self._sign_action(
                "tool:end",
                {
                    "tool": ctx.tool_name,
                    "output_type": type(result).__name__,
                    "output_length": len(str(result)) if result is not None else 0,
                },
            )
        except Exception as exc:
            logger.warning("asqav tool:end signing failed (fail-open): %s", exc)
        return None

    def register(self) -> None:
        """Register the Asqav before/after tool-call hooks globally with CrewAI.

        Hooks observe calls routed through CrewAI's tool-hook dispatch.
        """
        register_before_tool_call_hook(self._before_tool)
        register_after_tool_call_hook(self._after_tool)
