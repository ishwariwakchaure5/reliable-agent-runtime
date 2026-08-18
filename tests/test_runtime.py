from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import pytest

import agent.run_log as run_log
import agent.tools as tools
from agent.llm import FakeLLM
from agent.run_log import RunLog, read_run
from agent.runtime import (
    BASELINE,
    RELIABLE,
    RunContext,
    RunResult,
    Settings,
    call_tool,
    new_run_id,
    run,
)

FAST = replace(RELIABLE, retry_backoff_s=0.0)
FAST_BASELINE = replace(BASELINE, retry_backoff_s=0.0)


@pytest.fixture(autouse=True)
def runs_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep run logs out of the repo while the suite runs."""
    monkeypatch.setattr(run_log, "RUNS_DIR", str(tmp_path / "runs"))
    yield


def make_ctx(settings: Settings) -> RunContext:
    """A context for tests that call call_tool directly."""
    state = RunResult(
        outcome="failed",
        final_text="",
        tools_called=[],
        tool_failures=0,
        validation_failures=0,
        steps_used=1,
        run_id=new_run_id(),
    )
    return RunContext(settings=settings, faults=None, rng=None,
                      log=RunLog(state.run_id), state=state)


def patch_order_tool(monkeypatch: pytest.MonkeyPatch, failures: int) -> dict[str, int]:
    """Fail the order tool the first few times, then let it work."""
    calls = {"n": 0}
    real = tools.get_order_status

    def flaky(order_id: str) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] <= failures:
            raise tools.ToolError("injected failure")
        return real(order_id)

    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "get_order_status", flaky)
    return calls


def order_llm() -> FakeLLM:
    return FakeLLM([{"tool": "get_order_status", "args": {"order_id": "A-1001"}}],
                   "Your order A-1001 is in transit.")


def test_happy_run_answers() -> None:
    result = run("Where is my order A-1001?", order_llm(), FAST)
    assert result.outcome == "answered"
    assert result.tools_called == ["get_order_status"]
    assert result.tool_failures == 0


def test_retry_rescues_a_flaky_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch_order_tool(monkeypatch, failures=2)
    result = run("Where is my order A-1001?", order_llm(), FAST)
    assert result.outcome == "answered"
    assert result.tools_called == ["get_order_status"]
    # The rescued failure still has to be visible to a grader.
    assert result.tool_failures == 2
    assert calls["n"] == 3


def test_permanent_failure_escalates(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_order_tool(monkeypatch, failures=99)
    result = run("Where is my order A-1001?", order_llm(), FAST)
    assert result.outcome == "escalated"
    assert result.tools_called[-1] == "escalate_to_human"


def test_long_plan_is_stopped() -> None:
    plan = [{"tool": "search_docs", "args": {"query": "shipping"}}] * 12
    result = run("Help", FakeLLM(plan, "done"), replace(FAST, max_steps=3))
    assert result.outcome == "escalated"
    assert result.steps_used == 3


def test_baseline_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch_order_tool(monkeypatch, failures=99)
    call = call_tool("get_order_status", {"order_id": "A-1001"}, make_ctx(FAST_BASELINE))
    assert call.ok is False
    assert call.failures == 1
    assert calls["n"] == 1


def test_every_attempt_reaches_the_run_log(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_order_tool(monkeypatch, failures=99)
    result = run("Where is my order A-1001?", order_llm(), FAST)
    rows = read_run(result.run_id)
    attempts = [row for row in rows if row.get("tool") == "get_order_status"]
    assert len(attempts) == 8
    assert all(row["ok"] is False for row in attempts)
    assert [row["attempt"] for row in attempts] == [1, 2, 3, 4, 1, 2, 3, 4]
    assert rows[-1]["outcome"] == "escalated"
    assert rows[-1]["tool_failures"] == 8
