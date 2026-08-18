"""Breaking tools on purpose, so the reliability layer has something to survive."""

import time
from dataclasses import dataclass
from random import Random
from typing import Any, Callable

from agent.tools import SAFE_EXIT, ToolError


@dataclass
class FaultConfig:
    rate: float = 0.0                      # 0.0 to 1.0
    mode: str = "fail"                     # "fail" | "slow" | "garbage"
    seed: int = 42
    only_tools: list[str] | None = None    # None means all tools except the safe exit
    slow_seconds: float = 2.5


def should_fault(name: str, config: FaultConfig) -> bool:
    # The safe exit is never broken. If escalation can fail, the experiment says nothing.
    if name == SAFE_EXIT:
        return False
    if config.only_tools is None:
        return True
    return name in config.only_tools


def wrap_with_faults(
    func: Callable[..., Any],
    name: str,
    config: FaultConfig,
    rng: Random,
) -> Callable[..., Any]:
    """Return func with a chance of failing, stalling or returning nonsense."""

    def wrapped(**kwargs: Any) -> Any:
        # Draw only for a tool this config targets, so the sequence of draws does
        # not shift depending on which tools the model happened to call.
        if should_fault(name, config) and rng.random() < config.rate:
            if config.mode == "fail":
                raise ToolError("injected failure")
            if config.mode == "slow":
                time.sleep(config.slow_seconds)
                return func(**kwargs)
            if config.mode == "garbage":
                return {"unexpected": "shape"}
            raise ValueError("unknown fault mode: " + config.mode)
        return func(**kwargs)

    return wrapped
