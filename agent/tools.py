"""The four fake tools, their argument models and their OpenAI schemas."""

from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolError(Exception):
    """Raised when a tool cannot complete its job."""


SAFE_EXIT = "escalate_to_human"

ORDER_PATTERN = r"^[A-Z]-\d{4}$"

DOCS = {
    "refund": "Refunds are issued to the original payment method within 5 business days.",
    "shipping": "Standard shipping takes 3 to 5 business days. Express takes 1 day.",
    "warranty": "Hardware is covered by a 12 month warranty from the delivery date.",
    "account": "Account access can be restored with a password reset from the login page.",
}

ORDERS = {
    "A-1001": {"status": "in transit", "eta_days": 2},
    "A-1002": {"status": "delivered", "eta_days": 0},
    "A-1003": {"status": "processing", "eta_days": 5},
    "A-1004": {"status": "delayed", "eta_days": 9},
    "A-1005": {"status": "in transit", "eta_days": 1},
    "A-1006": {"status": "cancelled", "eta_days": 0},
}

PRIORITIES = ("low", "normal", "high")

_ticket_count = 0


class Args(BaseModel):
    """Base for argument models. Invented argument names are rejected here."""

    model_config = ConfigDict(extra="forbid")


class SearchDocsArgs(Args):
    query: str


class OrderStatusArgs(Args):
    order_id: str = Field(pattern=ORDER_PATTERN)


class CreateTicketArgs(Args):
    summary: str = Field(min_length=10, max_length=200)
    priority: Literal["low", "normal", "high"]


class EscalateArgs(Args):
    reason: str


def search_docs(query: str) -> list[str]:
    """Return every passage whose topic keyword appears in the query."""
    text = query.lower()
    return [passage for topic, passage in DOCS.items() if topic in text]


def get_order_status(order_id: str) -> dict[str, Any]:
    order = ORDERS.get(order_id)
    if order is None:
        raise ToolError("order not found: " + order_id)
    return {"order_id": order_id, "status": order["status"], "eta_days": order["eta_days"]}


def create_ticket(summary: str, priority: str) -> dict[str, Any]:
    # A real ticket system checks its own inputs too. The difference is that this
    # error arrives after the call, not before it.
    if priority not in PRIORITIES:
        raise ToolError("bad priority: " + priority)
    if not 10 <= len(summary) <= 200:
        raise ToolError("summary must be 10 to 200 characters")
    global _ticket_count
    _ticket_count += 1
    return {"ticket_id": "T-%04d" % _ticket_count, "priority": priority}


def reset_tickets() -> None:
    """Zero the ticket counter so each eval scenario starts from the same state."""
    global _ticket_count
    _ticket_count = 0


def escalate_to_human(reason: str) -> dict[str, Any]:
    return {"escalated": True, "reason": reason}


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _schema(
        "search_docs",
        "Search the support documentation for passages about a topic.",
        {"query": {"type": "string", "description": "What to look up."}},
        ["query"],
    ),
    _schema(
        "get_order_status",
        "Look up the status and estimated arrival of one order.",
        {"order_id": {"type": "string", "description": "An order id such as A-1001."}},
        ["order_id"],
    ),
    _schema(
        "create_ticket",
        "Open a support ticket for a problem that needs a human to follow up.",
        {
            "summary": {"type": "string", "description": "10 to 200 characters."},
            "priority": {"type": "string", "enum": list(PRIORITIES)},
        },
        ["summary", "priority"],
    ),
    _schema(
        SAFE_EXIT,
        "Hand the conversation to a human when the tools cannot answer the question.",
        {"reason": {"type": "string", "description": "Why the agent cannot continue."}},
        ["reason"],
    ),
]

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "search_docs": search_docs,
    "get_order_status": get_order_status,
    "create_ticket": create_ticket,
    SAFE_EXIT: escalate_to_human,
}

TOOL_MODELS: dict[str, type[Args]] = {
    "search_docs": SearchDocsArgs,
    "get_order_status": OrderStatusArgs,
    "create_ticket": CreateTicketArgs,
    SAFE_EXIT: EscalateArgs,
}
