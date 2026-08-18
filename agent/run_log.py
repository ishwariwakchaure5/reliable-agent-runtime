"""One JSON object per line, so a finished run can be read back and checked."""

import json
import os
from typing import Any

RUNS_DIR = "runs"


def run_path(run_id: str) -> str:
    return os.path.join(RUNS_DIR, run_id + ".jsonl")


class RunLog:
    """Appends the steps of one run to its own file."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.path = run_path(run_id)
        os.makedirs(RUNS_DIR, exist_ok=True)

    def step(
        self,
        step: int,
        tool: str,
        args: dict[str, Any],
        attempt: int,
        ok: bool,
        error: str | None,
        latency_ms: int,
    ) -> None:
        self._write({
            "step": step,
            "tool": tool,
            "args": args,
            "attempt": attempt,
            "ok": ok,
            "error": error,
            "latency_ms": latency_ms,
        })

    def summary(
        self,
        outcome: str,
        steps_used: int,
        tool_failures: int,
        validation_failures: int,
        total_ms: int,
    ) -> None:
        self._write({
            "outcome": outcome,
            "steps_used": steps_used,
            "tool_failures": tool_failures,
            "validation_failures": validation_failures,
            "total_ms": total_ms,
        })

    def _write(self, row: dict[str, Any]) -> None:
        with open(self.path, "a") as handle:
            handle.write(json.dumps(row) + "\n")


def read_run(run_id: str) -> list[dict[str, Any]]:
    path = run_path(run_id)
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]
