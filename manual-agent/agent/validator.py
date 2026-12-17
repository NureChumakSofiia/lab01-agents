from .errors import DecisionError


ALLOWED_ACTIONS = {
    "lookup_stride_category": {"category"},
    "get_violated_property": {"category"},
    "finish": {"answer"}
}


def validate_decision(decision: dict) -> None:
    if not isinstance(decision, dict):
        raise DecisionError("Decision must be a JSON object")

    action = decision.get("action")

    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        raise DecisionError(f"Unknown action: {action!r}")

    arguments = decision.get("arguments")

    if not isinstance(arguments, dict):
        raise DecisionError("Arguments must be a JSON object")

    required = ALLOWED_ACTIONS[action]

    missing = required - arguments.keys()
    if missing:
        raise DecisionError(f"Missing arguments: {sorted(missing)}")

    extra = arguments.keys() - required
    if extra:
        raise DecisionError(f"Unexpected arguments: {sorted(extra)}")

    for key in required:
        value = arguments[key]

        if not isinstance(value, str) or not value.strip():
            raise DecisionError(
                f"Argument {key!r} must be a non-empty string"
            )

    summary = decision.get("decision_summary")

    if not isinstance(summary, str) or not summary.strip():
        raise DecisionError("Invalid decision_summary")