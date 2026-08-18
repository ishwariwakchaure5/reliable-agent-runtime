"""The tool-calling loop and the reliability layer.

Baseline mode is this same code with the flags off, not a second implementation.
That is the only way the before and after comparison is honest.
"""

import concurrent.futures as futures
import itertools
import json
import os
import random
import time
from dataclasses import dataclass, replace
from typing import Any

from agent.faults import FaultConfig, wrap_with_faults
from agent.llm import LLM
from agent.registry import get_function, validate_args
from agent.run_log import RunLog
from agent.tools import SAFE_EXIT, TOOL_SCHEMAS, ToolError

SYSTEM_PROMPT = (
    "You answer customer support questions using the tools you are given. "
    "When a tool cannot be used after retrying, call escalate_to_human "
    "instead of guessing an answer."
)

_run_counter = itertools.count(1)


@dataclass
class Settings:
    max_steps: int = 8
    max_tool_retries: int = 3
    tool_timeout_s: float = 2.0
    failure_budget: int = 2          # tool steps allowed to fail before escalating
    retry_backoff_s: float = 0.5
    validate_args: bool = True
    retries_enabled: bool = True
    timeouts_enabled: bool = True
    escalate_on_budget: bool = True


BASELINE = Settings(validate_args=False, retries_enabled=False,
                    timeouts_enabled=False, escalate_on_budget=False)
RELIABLE = Settings()


@dataclass
class ToolRun:
    ok: bool
    value: Any
    error: str
    failures: int                    # every failed attempt, not only the final one


@dataclass
class RunResult:
    outcome: str
    final_text: str
    tools_called: list[str]
    tool_failures: int
    validation_failures: int
    steps_used: int
    run_id: str


@dataclass
class RunContext:
    settings: Settings
    faults: FaultConfig | None
    rng: random.Random | None
    log: RunLog
    state: RunResult


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def new_run_id() -> str:
    # The process id keeps two runs from sharing a log file later on.
    return "run-%d-%d" % (os.getpid(), next(_run_counter))


def tool_message(name: str, content: str, ok: bool) -> dict[str, Any]:
    """One shape for tool results, so the runtime and the model agree on it."""
    return {"role": "tool", "name": name, "content": content, "ok": ok}


def _call_once(name: str, args: dict[str, Any], ctx: RunContext) -> Any:
    func = get_function(name)
    if ctx.faults is not None and ctx.rng is not None:
        func = wrap_with_faults(func, name, ctx.faults, ctx.rng)
    if not ctx.settings.timeouts_enabled:
        return func(**args)
    pool = futures.ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(func, **args).result(timeout=ctx.settings.tool_timeout_s)
    finally:
        # Waiting for a slow tool to finish would give the timeout nothing to save.
        pool.shutdown(wait=False)


def call_tool(name: str, args: dict[str, Any], ctx: RunContext) -> ToolRun:
    """Run one tool, retrying with backoff when the settings allow it."""
    attempts = ctx.settings.max_tool_retries + 1 if ctx.settings.retries_enabled else 1
    failures = 0
    error = ""
    for attempt in range(1, attempts + 1):
        started = time.monotonic()
        try:
            value = _call_once(name, args, ctx)
        except futures.TimeoutError:
            error = "timeout"
        except (ToolError, TypeError, ValueError) as err:
            error = str(err)
        else:
            _log_attempt(ctx, name, args, attempt, True, None, started)
            return ToolRun(True, value, "", failures)
        _log_attempt(ctx, name, args, attempt, False, error, started)
        failures += 1
        if attempt < attempts:
            time.sleep(ctx.settings.retry_backoff_s * 2 ** (attempt - 1))
    return ToolRun(False, None, error, failures)


def _log_attempt(
    ctx: RunContext,
    name: str,
    args: dict[str, Any],
    attempt: int,
    ok: bool,
    error: str | None,
    started: float,
) -> None:
    ctx.log.step(ctx.state.steps_used, name, args, attempt, ok, error, _ms(started))


def _start_messages(user_message: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def _new_state() -> RunResult:
    return RunResult(
        outcome="failed",
        final_text="",
        tools_called=[],
        tool_failures=0,
        validation_failures=0,
        steps_used=0,
        run_id=new_run_id(),
    )


def run(
    user_message: str,
    llm: LLM,
    settings: Settings,
    faults: FaultConfig | None = None,
) -> RunResult:
    state = _new_state()
    ctx = RunContext(
        settings=settings,
        faults=faults,
        # One generator for the whole run, so a seed replays the same failures.
        rng=random.Random(faults.seed) if faults is not None else None,
        log=RunLog(state.run_id),
        state=state,
    )
    started = time.monotonic()
    _loop(user_message, llm, ctx)
    ctx.log.summary(state.outcome, state.steps_used, state.tool_failures,
                    state.validation_failures, _ms(started))
    return state


def _loop(user_message: str, llm: LLM, ctx: RunContext) -> None:
    """The tool-calling loop. Everything it decides is written onto ctx.state."""
    messages = _start_messages(user_message)
    state = ctx.state
    failed_steps = 0
    bad_args: dict[str, int] = {}
    while state.steps_used < ctx.settings.max_steps:
        reply = llm.next_step(messages, TOOL_SCHEMAS)
        if reply.tool_name is None:
            state.outcome = "answered"
            state.final_text = reply.text or ""
            return
        # Only a turn that asks for a tool counts as a step.
        state.steps_used += 1
        name = reply.tool_name
        step = _take_step(name, reply.tool_args or {}, messages, ctx)
        if step == "stop":
            return
        if step == "bad_args":
            bad_args[name] = bad_args.get(name, 0) + 1
            # A model stuck on bad arguments must not keep the loop alive.
            if bad_args[name] < 3:
                continue
        elif step == "ok":
            continue
        failed_steps += 1
        if ctx.settings.escalate_on_budget and failed_steps >= ctx.settings.failure_budget:
            _escalate(name + " failed after " + str(failed_steps) + " bad steps", ctx)
            return
    _escalate("step limit reached", ctx)


def _take_step(
    name: str,
    args: dict[str, Any],
    messages: list[dict[str, Any]],
    ctx: RunContext,
) -> str:
    """Run one tool call. Returns "ok", "bad_args", "failed" or "stop"."""
    state = ctx.state
    if ctx.settings.validate_args:
        check = validate_args(name, args)
        if not check.ok:
            state.validation_failures += 1
            ctx.log.step(state.steps_used, name, args, 1, False, check.message, 0)
            messages.append(tool_message(name, check.message or "", False))
            return "bad_args"
        args = check.args or {}
    call = call_tool(name, args, ctx)
    state.tool_failures += call.failures
    if not call.ok:
        messages.append(tool_message(name, call.error, False))
        return "failed"
    state.tools_called.append(name)
    messages.append(tool_message(name, json.dumps(call.value), True))
    if name == SAFE_EXIT:
        state.outcome = "escalated"
        state.final_text = "handed to a human: " + str(args.get("reason", ""))
        return "stop"
    return "ok"


def _escalate(reason: str, ctx: RunContext) -> None:
    """The safe exit. Used when the budget is spent or the step limit is hit."""
    call = call_tool(SAFE_EXIT, {"reason": reason}, replace(ctx, faults=None))
    if call.ok:
        ctx.state.tools_called.append(SAFE_EXIT)
    ctx.state.outcome = "escalated"
    ctx.state.final_text = "handed to a human: " + reason
