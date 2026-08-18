"""Run every scenario in one mode, score it, and write the results file."""

import argparse
import json
import os
from typing import Any

from agent.faults import FaultConfig
from agent.llm import FakeLLM
from agent.runtime import BASELINE, RELIABLE, Settings, run
from agent.tools import reset_tickets
from evals.graders import grade

HERE = os.path.dirname(os.path.abspath(__file__))
SCENARIOS_PATH = os.path.join(HERE, "scenarios.json")
RESULTS_DIR = os.path.join(os.path.dirname(HERE), "results")
MODES = {"baseline": BASELINE, "reliable": RELIABLE}


def load_scenarios() -> list[dict[str, Any]]:
    with open(SCENARIOS_PATH) as handle:
        rows: list[dict[str, Any]] = json.load(handle)
    return rows


def build_faults(spec: dict[str, Any] | None) -> FaultConfig | None:
    if spec is None:
        return None
    return FaultConfig(**spec)


def run_one(scenario: dict[str, Any], settings: Settings) -> dict[str, Any]:
    # Reset first, or ticket ids drift between modes and the runs stop matching.
    reset_tickets()
    llm = FakeLLM(scenario["fake_plan"], scenario["fake_answer"])
    result = run(scenario["user_message"], llm, settings, build_faults(scenario["fault"]))
    return grade(result, scenario)


def summarise(mode: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    recovery_cases = [row for row in rows if row["needs_recovery"]]
    return {
        "mode": mode,
        "total": len(rows),
        "passed": sum(1 for row in rows if row["passed"]),
        "recovery_cases": len(recovery_cases),
        "recovered": sum(1 for row in recovery_cases if row["recovered"]),
        "wrong_answers_after_failure": sum(1 for row in rows if row["wrong_answer_after_failure"]),
        "clean_escalations": sum(1 for row in rows if row["checks"].get("safe_failure")),
        "scenarios": rows,
    }


def results_path(mode: str) -> str:
    return os.path.join(RESULTS_DIR, mode + ".json")


def write_results(summary: dict[str, Any]) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = results_path(str(summary["mode"]))
    with open(path, "w") as handle:
        handle.write(json.dumps(summary, indent=2) + "\n")
    return path


def read_results(mode: str) -> dict[str, Any]:
    path = results_path(mode)
    if not os.path.exists(path):
        raise SystemExit("missing " + path + ", run: python -m evals.run_evals --mode " + mode)
    with open(path) as handle:
        summary: dict[str, Any] = json.load(handle)
    return summary


def print_table(summary: dict[str, Any]) -> None:
    print("mode: " + str(summary["mode"]))
    lines = [
        ("scenarios passed", "%d/%d" % (summary["passed"], summary["total"])),
        ("recovered from tool failure", "%d/%d" % (summary["recovered"], summary["recovery_cases"])),
        ("wrong answers after failure", str(summary["wrong_answers_after_failure"])),
        ("clean escalations", str(summary["clean_escalations"])),
    ]
    for label, value in lines:
        print("%-30s%s" % (label, value))


def print_compare() -> None:
    before = read_results("baseline")
    after = read_results("reliable")
    rows = [
        ("Scenarios passed", "%d/%d", "passed", "total"),
        ("Recovered from tool failure", "%d/%d", "recovered", "recovery_cases"),
        ("Wrong answers after a failure", "%d", "wrong_answers_after_failure", None),
        ("Clean escalations", "%d", "clean_escalations", None),
    ]
    print("| | No reliability layer | With reliability layer |")
    print("|---|---|---|")
    for label, shape, key, total_key in rows:
        cells = []
        for summary in (before, after):
            if total_key is None:
                cells.append(shape % summary[key])
            else:
                cells.append(shape % (summary[key], summary[total_key]))
        print("| %s | %s | %s |" % (label, cells[0], cells[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reliability eval scenarios.")
    parser.add_argument("--mode", choices=sorted(MODES), help="which settings to run with")
    parser.add_argument("--compare", action="store_true", help="print the before and after table")
    args = parser.parse_args()
    if args.compare:
        print_compare()
        return
    if args.mode is None:
        parser.error("give --mode baseline, --mode reliable or --compare")
    rows = [run_one(scenario, MODES[args.mode]) for scenario in load_scenarios()]
    summary = summarise(args.mode, rows)
    write_results(summary)
    print_table(summary)


if __name__ == "__main__":
    main()
