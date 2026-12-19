from __future__ import annotations

import copy

from cs329z_hw1.agent.tool_protocol import parse_response, render_tools
from cs329z_hw1.agent.tool_registry import ToolRegistry
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import AgentConfig, AgentResult, LMCallable, StopReason, ToolSpec

# Registry statuses that make a reply malformed ("tool_error" and "denied" do not).
MALFORMED_STATUSES = ("unknown_tool", "invalid_args")
MAX_MALFORMED_IN_A_ROW = 3


class AgentSession:
    """
    Create one agent session. ``lm`` is the model for the agent's own turns.
    Every other model call (a compaction summary, the LLM calls inside the
    email_qa and daily_digest tools) must go to ``config.aux_lm``. The
    tests always set it. If it is None, use ``lm``.

    The session keeps two lists that grow across sends:
    * ``_context``: the messages sent to the model (roles system, user,
      assistant). Later problems (compaction) may shorten it.
    * ``_events``: the transcript, an append-only log of event dicts (see
      cs329z_hw1/types.py). It is never changed or shortened.
    """

    SYSTEM_PROMPT = "You are a helpful assistant."

    def __init__(
        self,
        lm: LMCallable,
        tools: list[ToolSpec] | None,
        config: AgentConfig,
    ) -> None:
        self.lm = lm
        self.config = config
        self.aux_lm = config.aux_lm if config.aux_lm is not None else lm
        # None means the Cardinal toolset, not "no tools" (see run_agent_session).
        self.tools_registry = ToolRegistry(tools if tools is not None else self._cardinal_tools())

        system = self.SYSTEM_PROMPT + "\n\n" + render_tools(self.tools_registry.schemas())
        self._context: list[dict] = [{"role": "system", "content": system}]
        self._events: list[dict] = []

    def _cardinal_tools(self) -> list[ToolSpec]:
        """The default toolset for ``tools=None``: the ten Cardinal tools,
        built with ``cardinal.cardinal_spec``. Must not read the email archive."""
        raise NotImplementedError("the Cardinal toolset (tools=None) is not built yet")

    @property
    def transcript(self) -> list[dict]:
        """A copy of the append-only event log."""
        return copy.deepcopy(self._events)

    def send(self, user_message: str) -> AgentResult:
        """Run the agent on one user message until it answers or a limit stops it.

        Before each model call: stop with "max_turns" once this send has made
        ``config.max_turns`` calls, else with "token_budget" once this send's
        token total (sum of count_message_tokens(messages) +
        count_tokens(reply) per call) is >= ``config.token_budget``. A reply
        with no call is the final answer ("done"). A malformed reply (parse
        error, cut-off output, unknown_tool or invalid_args) is fed back to
        the model; the third in a row stops with "malformed". Exceptions from
        ``lm`` other than OutputTruncated propagate.
        """
        self._log({"type": "user", "content": user_message})
        self._context.append({"role": "user", "content": user_message})

        calls = 0
        tokens = 0
        malformed_in_a_row = 0

        while True:
            if calls >= self.config.max_turns:
                return self._stop("max_turns", f"I stopped after {calls} model calls without reaching a final answer.")
            if tokens >= self.config.token_budget:
                return self._stop("token_budget", f"I stopped after using this request's token budget ({tokens} tokens) without reaching a final answer.")

            sent_tokens = count_message_tokens(self._context)
            calls += 1
            try:
                reply = self.lm(list(self._context))
            except OutputTruncated as exc:
                tokens += sent_tokens + count_tokens(exc.text)
                self._feed_back_error(
                    "Your last reply was cut off because it was too long. "
                    "Reply again, more briefly."
                )
                malformed_in_a_row += 1
                if malformed_in_a_row >= MAX_MALFORMED_IN_A_ROW:
                    return self._stop_malformed()
                continue
            tokens += sent_tokens + count_tokens(reply)

            self._log({"type": "assistant", "content": reply})
            self._context.append({"role": "assistant", "content": reply})

            parsed = parse_response(reply)
            if parsed.error is not None:
                self._feed_back_error(f"Your last reply could not be used: {parsed.error}")
                malformed_in_a_row += 1
                if malformed_in_a_row >= MAX_MALFORMED_IN_A_ROW:
                    return self._stop_malformed()
                continue

            call = parsed.tool_call
            if call is None:
                text = parsed.text or "(The assistant returned an empty answer.)"
                return self._result("done", text)

            result = self.tools_registry.execute(call.name, call.args)
            self._log({"type": "tool_call", "name": call.name, "args": copy.deepcopy(call.args)})
            self._log({"type": "tool_result", "name": call.name, "status": result.status, "content": result.content})
            self._context.append({
                "role": "user",
                "content": f"Tool result from {call.name} (status: {result.status}):\n{result.content}",
            })

            if result.status in MALFORMED_STATUSES:
                malformed_in_a_row += 1
                if malformed_in_a_row >= MAX_MALFORMED_IN_A_ROW:
                    return self._stop_malformed()
            else:
                malformed_in_a_row = 0

    def set_mode(self, mode: str) -> None:
        pass

    # ------------------------------------------------------------ helpers --

    def _log(self, event: dict) -> None:
        self._events.append(event)

    def _feed_back_error(self, message: str) -> None:
        """Record an error event and show the same text to the model."""
        self._log({"type": "error", "content": message})
        self._context.append({"role": "user", "content": message})

    def _stop(self, status: StopReason, text: str) -> AgentResult:
        return self._result(status, text)

    def _stop_malformed(self) -> AgentResult:
        return self._stop(
            "malformed",
            f"I stopped because my last {MAX_MALFORMED_IN_A_ROW} replies could not be used as answers or tool calls.",
        )

    def _result(self, status: StopReason, text: str) -> AgentResult:
        return AgentResult(text=text, status=status, transcript=self.transcript)
