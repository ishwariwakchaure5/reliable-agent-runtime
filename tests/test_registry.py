from agent.registry import BAD_ARGS, validate_args


def test_valid_args_pass() -> None:
    check = validate_args("get_order_status", {"order_id": "A-1001"})
    assert check.ok
    assert check.args == {"order_id": "A-1001"}
    assert check.message is None


def test_bad_order_id_is_rejected() -> None:
    check = validate_args("get_order_status", {"order_id": "1001"})
    assert not check.ok
    assert check.args is None
    assert check.message is not None
    assert check.message.startswith(BAD_ARGS)
    assert "order_id must look like A-1234" in check.message


def test_unknown_tool_is_rejected() -> None:
    check = validate_args("lookup_order", {"order_id": "A-1001"})
    assert not check.ok
    assert check.message is not None
    assert check.message.startswith(BAD_ARGS)
    for name in ("search_docs", "get_order_status", "create_ticket", "escalate_to_human"):
        assert name in check.message
