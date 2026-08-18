from random import Random

import pytest

from agent.faults import FaultConfig, should_fault, wrap_with_faults
from agent.tools import ToolError, escalate_to_human, get_order_status


def sequence(seed: int, draws: int = 8) -> list[str]:
    """The ok and fail pattern one seed produces."""
    config = FaultConfig(rate=0.5, seed=seed, only_tools=["get_order_status"])
    wrapped = wrap_with_faults(get_order_status, "get_order_status", config, Random(seed))
    out = []
    for _ in range(draws):
        try:
            wrapped(order_id="A-1001")
            out.append("ok")
        except ToolError:
            out.append("fail")
    return out


def test_rate_one_always_raises() -> None:
    config = FaultConfig(rate=1.0)
    wrapped = wrap_with_faults(get_order_status, "get_order_status", config, Random(1))
    for _ in range(5):
        with pytest.raises(ToolError):
            wrapped(order_id="A-1001")


def test_rate_zero_never_raises() -> None:
    config = FaultConfig(rate=0.0)
    wrapped = wrap_with_faults(get_order_status, "get_order_status", config, Random(1))
    for _ in range(5):
        assert wrapped(order_id="A-1001")["status"] == "in transit"


def test_same_seed_gives_the_same_sequence() -> None:
    assert sequence(3) == sequence(3)
    assert sequence(3) != sequence(4)


def test_safe_exit_is_never_faulted() -> None:
    config = FaultConfig(rate=1.0, only_tools=None)
    assert should_fault("escalate_to_human", config) is False
    wrapped = wrap_with_faults(escalate_to_human, "escalate_to_human", config, Random(1))
    assert wrapped(reason="everything is down") == {"escalated": True, "reason": "everything is down"}
