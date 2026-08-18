"""Tool lookup and argument checking.

Models invent argument names, send strings where numbers belong and make up enum
values, so catching that before the tool runs is the cheapest reliability win here.
"""

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import ValidationError
from pydantic_core import ErrorDetails

from agent.tools import TOOL_FUNCTIONS, TOOL_MODELS

BAD_ARGS = "invalid arguments: "

# Friendly text for the fields a model gets wrong most often.
HINTS = {
    "order_id": "order_id must look like A-1234, got {value!r}",
    "priority": "priority must be low, normal or high, got {value!r}",
    "summary": "summary must be 10 to 200 characters",
    "query": "query must be a string",
    "reason": "reason must be a string",
}


@dataclass
class ArgCheck:
    ok: bool
    args: dict[str, Any] | None
    message: str | None


def tool_names() -> list[str]:
    return sorted(TOOL_MODELS)


def validate_args(name: str, raw_args: dict[str, Any]) -> ArgCheck:
    model = TOOL_MODELS.get(name)
    if model is None:
        known = ", ".join(tool_names())
        return ArgCheck(False, None, BAD_ARGS + "unknown tool " + repr(name) + ", valid tools are " + known)
    try:
        parsed = model(**raw_args)
    except ValidationError as err:
        return ArgCheck(False, None, BAD_ARGS + _explain(err))
    return ArgCheck(True, parsed.model_dump(), None)


def get_function(name: str) -> Callable[..., Any]:
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        raise KeyError("unknown tool " + repr(name) + ", valid tools are " + ", ".join(tool_names()))
    return func


def _explain(err: ValidationError) -> str:
    return "; ".join(_one_problem(problem) for problem in err.errors())


def _one_problem(problem: ErrorDetails) -> str:
    field = str(problem["loc"][0]) if problem["loc"] else "arguments"
    if problem["type"] == "missing":
        return field + " is required"
    hint = HINTS.get(field)
    if hint is not None:
        return hint.format(value=problem.get("input"))
    return field + ": " + problem["msg"]
