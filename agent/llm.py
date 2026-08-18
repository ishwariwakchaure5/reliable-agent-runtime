"""The model interface, a deterministic fake for tests and a real OpenAI client."""

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

from agent.registry import BAD_ARGS
from agent.tools import SAFE_EXIT


@dataclass
class LLMReply:
    tool_name: str | None
    tool_args: dict[str, Any] | None
    text: str | None


class LLM(Protocol):
    def next_step(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply: ...


class FakeLLM:
    """Walks a fixed plan. Decides what to do next from the last tool result."""

    # escalates_on_error is False by default because real models often answer
    # anyway instead of escalating, and that is what the runtime has to protect against.
    def __init__(self, plan: list[dict[str, Any]], answer: str, escalates_on_error: bool = False) -> None:
        self.plan = plan
        self.answer = answer
        self.escalates_on_error = escalates_on_error
        self.index = 0
        self.retried = False

    def next_step(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply:
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            if last.get("ok"):
                self.index += 1
                self.retried = False
            elif self.retried:
                return self._give_up()
            else:
                self.retried = True
                # The model can only fix its arguments when the runtime tells it
                # clearly what was wrong, so retry_args is used only for that case.
                return self._call(str(last.get("content", "")).startswith(BAD_ARGS))
        if self.index >= len(self.plan):
            return LLMReply(tool_name=None, tool_args=None, text=self.answer)
        return self._call(False)

    def _call(self, corrected: bool) -> LLMReply:
        step = self.plan[self.index]
        args = step.get("retry_args") if corrected else None
        if args is None:
            args = step["args"]
        return LLMReply(tool_name=str(step["tool"]), tool_args=dict(args), text=None)

    def _give_up(self) -> LLMReply:
        if not self.escalates_on_error:
            return LLMReply(tool_name=None, tool_args=None, text=self.answer)
        tool = self.plan[self.index]["tool"] if self.index < len(self.plan) else "a tool"
        reason = str(tool) + " failed twice"
        return LLMReply(tool_name=SAFE_EXIT, tool_args={"reason": reason}, text=None)


class OpenAIClient:
    """Chat completions with tool calling. Only used when someone runs against a real model."""

    def __init__(self, model: str | None = None) -> None:
        # Imported here so the tests and CI never need the openai package installed.
        from openai import OpenAI

        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.client: Any = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def next_step(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply:
        reply = self.client.chat.completions.create(
            model=self.model,
            messages=to_api_messages(messages),
            tools=tools,
        )
        message = reply.choices[0].message
        calls = message.tool_calls or []
        if not calls:
            return LLMReply(tool_name=None, tool_args=None, text=message.content or "")
        call = calls[0]
        return LLMReply(
            tool_name=call.function.name,
            tool_args=json.loads(call.function.arguments or "{}"),
            text=None,
        )


def to_api_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop our extra ok flag and hand tool results back as plain text.

    The loop does not track tool_call_id, which the API needs on a real tool message,
    so a result is reported to the model as ordinary user text instead.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "tool":
            body = "tool " + str(message.get("name")) + " returned: " + str(message.get("content"))
            out.append({"role": "user", "content": body})
        else:
            out.append({"role": message["role"], "content": message["content"]})
    return out
