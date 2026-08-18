# reliable-agent-runtime

[![ci](https://github.com/ishwariwakchaure5/reliable-agent-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/ishwariwakchaure5/reliable-agent-runtime/actions/workflows/ci.yml)

A small Python agent runtime with four fake tools, a reliability layer, a fault
injector that breaks tools on purpose, and an eval harness that measures the
difference. The single claim it makes is this: the same agent, on the same 18
scenarios, with the same injected failures, fails safely when the reliability
layer is on, and answers confidently on top of a broken tool when it is off.

## Result

| | No reliability layer | With reliability layer |
|---|---|---|
| Scenarios passed | 8/18 | 18/18 |
| Recovered from tool failure | 2/9 | 9/9 |
| Wrong answers after a failure | 3 | 0 |
| Clean escalations | 0 | 3 |

The row that matters is the third. Without the layer the agent answered three
questions confidently after the tool it needed had already failed.

## How the reliability layer works

- Argument validation before execution. Bad arguments are caught by a pydantic
  model and the problem is handed back to the model as the tool result, so it
  can correct itself instead of crashing a tool.
- Retry with backoff. Up to three retries at 0.5s, 1.0s and 2.0s.
- Per tool timeout. A tool that stalls is abandoned after 2 seconds.
- Step limit. A run stops after 8 steps. An agent that loops forever is a
  production incident.
- Failure budget. Two tool steps may fail for good before the run gives up.
- Safe escalation. When the budget is spent or the step limit is hit, the
  runtime calls escalate_to_human itself rather than letting the model guess.

Both modes are the same code with different flags:

    BASELINE = Settings(validate_args=False, retries_enabled=False,
                        timeouts_enabled=False, escalate_on_budget=False)
    RELIABLE = Settings()

Baseline is not a second implementation. It is the same loop with the flags off,
which is the only way the before and after comparison is honest.

## How to run it

    pip install -r requirements.txt
    pytest -q
    mypy agent evals
    python -m evals.run_evals --mode baseline
    python -m evals.run_evals --mode reliable
    python -m evals.run_evals --compare

No API key is needed. Every test and every eval runs on FakeLLM, a deterministic
stand-in for a real model. Reliable mode takes about 30 seconds because the real
retry backoff is part of what is being measured.

## What a run log looks like

One JSON object per line in runs/<run_id>.jsonl, one line per attempt plus a
summary line at the end. Three real lines from a permanently failing run:

    {"step": 1, "tool": "get_order_status", "args": {"order_id": "A-1001"}, "attempt": 1, "ok": false, "error": "injected failure", "latency_ms": 1}
    {"step": 1, "tool": "get_order_status", "args": {"order_id": "A-1001"}, "attempt": 2, "ok": false, "error": "injected failure", "latency_ms": 0}
    {"outcome": "escalated", "steps_used": 2, "tool_failures": 8, "validation_failures": 0, "total_ms": 7020}

## Limitations

- The tools are fake. There is no real order system, just a dict with six
  orders in it.
- The numbers come from a deterministic FakeLLM, so they measure the runtime and
  not a real model's judgement. A real model would vary from run to run.
- FakeLLM defaults to escalates_on_error False, meaning it answers rather than
  escalating when a tool has failed twice. Flipping it to True narrows the gap
  in the table. The point of the project is that you should not have to rely on
  the model choosing to do that.
- Baseline passes two of the flaky scenarios only because FakeLLM retries a
  failed step once on its own and the seed happened to succeed the second time.
  That is luck, not a mechanism.
- The garbage fault mode is inert. Nothing validates tool return shapes, so a
  wrong shaped result passes straight through as a success.
- The graders judge outcomes and which tools ran, not whether the final answer
  text is any good.

## Layout

    agent/tools.py       the four fake tools, their pydantic models and schemas
    agent/registry.py    tool lookup and argument validation before execution
    agent/faults.py      seeded fault injection, never applied to the safe exit
    agent/llm.py         the LLM protocol, FakeLLM for tests, OpenAIClient
    agent/runtime.py     the tool-calling loop and the reliability layer
    agent/run_log.py     one JSON object per line, per run
    evals/scenarios.json 18 scenarios in four groups
    evals/graders.py     right_tools, recovered, safe_failure
    evals/run_evals.py   the runner, the results files and --compare
    tests/               17 tests, all on FakeLLM, no network
    results/             committed output of both eval modes

The style rule that actually held throughout is functions under 40 lines. The
file length rule did not: runtime.py is about 250 lines, because the loop, the
retry logic and the escalation paths were kept in one file rather than split for
the sake of a number.
