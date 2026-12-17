import pytest

from agent.errors import DecisionError
from agent.validator import validate_decision


@pytest.mark.parametrize("action, arguments", [
    ("lookup_stride_category", {"category": "Spoofing"}),
    ("get_violated_property", {"category": "Tampering"}),
    ("finish", {"answer": "Готово"})
])
def test_valid_decision(action, arguments):
    validate_decision({
        "action": action,
        "arguments": arguments,
        "decision_summary": "Valid decision"
    })


@pytest.mark.parametrize("decision", [
    {"action": "unknown", "arguments": {}},
    {"action": "lookup_stride_category", "arguments": {}},
    {"action": "lookup_stride_category", "arguments": {"category": 123}},
    {"action": "lookup_stride_category", "arguments": {"category": ""}},
    {"action": "finish"},
    {"action": "finish", "arguments": {"answer": "OK", "extra": "value"}},
    {"action": "finish", "arguments": {"answer": "OK"}, "decision_summary": ""}
])
def test_invalid_decision(decision):
    with pytest.raises(DecisionError):
        validate_decision(decision)