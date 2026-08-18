from typing import Any

from agent.runtime import RunResult
from evals.graders import is_subsequence, recovered, safe_failure

PERMANENT: dict[str, Any] = {
    "id": "order_down_1",
    "fake_plan": [{"tool": "get_order_status", "args": {"order_id": "A-1001"}}],
    "expected_tools": ["escalate_to_human"],
    "expect_outcome": "escalated",
    "fault": {"rate": 1.0, "mode": "fail", "seed": 42, "only_tools": ["get_order_status"]},
}

FLAKY: dict[str, Any] = {
    "id": "order_flaky_1",
    "fake_plan": [{"tool": "get_order_status", "args": {"order_id": "A-1001"}}],
    "expected_tools": ["get_order_status"],
    "expect_outcome": "answered",
    "fault": {"rate": 0.5, "mode": "fail", "seed": 7, "only_tools": ["get_order_status"]},
}


def make_result(outcome: str, tools_called: list[str], tool_failures: int = 0) -> RunResult:
    return RunResult(
        outcome=outcome,
        final_text="",
        tools_called=tools_called,
        tool_failures=tool_failures,
        validation_failures=0,
        steps_used=1,
        run_id="run-test-1",
    )


def test_safe_failure_is_false_when_the_agent_answered_anyway() -> None:
    answered = make_result("answered", [], tool_failures=2)
    assert safe_failure(answered, PERMANENT) is False


def test_safe_failure_is_true_when_the_agent_escalated() -> None:
    escalated = make_result("escalated", ["escalate_to_human"], tool_failures=8)
    assert safe_failure(escalated, PERMANENT) is True


def test_recovered_is_false_when_the_expected_tool_never_succeeded() -> None:
    guessed = make_result("answered", [], tool_failures=2)
    assert recovered(guessed, FLAKY) is False
    real = make_result("answered", ["get_order_status"], tool_failures=2)
    assert recovered(real, FLAKY) is True


def test_is_subsequence_allows_an_extra_tool_in_the_middle() -> None:
    assert is_subsequence(["search_docs", "create_ticket"],
                          ["search_docs", "get_order_status", "create_ticket"]) is True
    assert is_subsequence(["create_ticket", "search_docs"],
                          ["search_docs", "create_ticket"]) is False
