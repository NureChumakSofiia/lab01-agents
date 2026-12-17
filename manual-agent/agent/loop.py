from google.genai.errors import APIError

import time
from collections.abc import Callable

from .environment import lookup_stride_category, get_violated_property
from .errors import DecisionError
from .reasoning import get_decision
from .state import AgentState
from .validator import validate_decision


MAX_STEPS = 8
MAX_LLM_CALLS = 10

DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState) -> str | None:
    action = decision["action"]
    arguments = decision["arguments"]

    if action == "lookup_stride_category":
        state.tool_calls += 1
        return lookup_stride_category(arguments["category"])

    if action == "get_violated_property":
        state.tool_calls += 1
        return get_violated_property(arguments["category"])

    if action == "finish":
        state.final_answer = arguments["answer"]
        state.finished = True
        state.stop_reason = "finish"
        return None

    raise DecisionError(f"No handler for action {action!r}")


def print_step(record: dict) -> None:
    print(f"\nSTEP {record['step']}")
    print(f"ACTION: {record['action']} {record['arguments'] or ''}")

    if record.get("decision_summary"):
        print(f"DECISION: {record['decision_summary']}")

    if record["observation"] is not None:
        print(f"OBSERVATION: {record['observation']}")

    print(f"TIME: {record['seconds']} s")


def run_agent(
    goal: str,
    decide: DecideFn = get_decision,
    max_steps: int = MAX_STEPS,
    max_llm_calls: int = MAX_LLM_CALLS
) -> AgentState:
    state = AgentState(goal=goal)

    while not state.finished:
        if state.step >= max_steps:
            state.finished = True
            state.stop_reason = "max_steps"
            state.final_answer = (
                f"Агент зупинився: вичерпано ліміт кроків ({max_steps})."
            )
            break

        if state.llm_calls >= max_llm_calls:
            state.finished = True
            state.stop_reason = "max_llm_calls"
            state.final_answer = (
                f"Агент зупинився: вичерпано ліміт викликів LLM "
                f"({max_llm_calls})."
            )
            break

        state.step += 1
        record = {"step": state.step}
        decision = None
        started = time.perf_counter()

        try:
            state.llm_calls += 1

            decision = decide(
                state.goal,
                state.observations,
                state.step,
                max_steps
            )

            validate_decision(decision)

            observation = execute_action(decision, state)

            record.update(
                action=decision["action"],
                arguments=decision["arguments"],
                decision_summary=decision["decision_summary"]
            )

        except DecisionError as exc:
            observation = f"ERROR: {exc}"

            record.update(
                action="rejected",
                arguments=None,
                decision_summary="",
                rejected=decision
            )

        except APIError as exc:
            observation = f"API_ERROR: {exc.code}"

            record.update(
                action="api_error",
                arguments=None,
                decision_summary=""
            )

            state.finished = True
            state.stop_reason = "api_error"
            state.final_answer = (
                f"Агент зупинився через помилку Gemini API ({exc.code})."
            )

        record["observation"] = observation
        record["seconds"] = round(
            time.perf_counter() - started, 2
        )

        state.trace.append(record)

        if observation is not None:
            state.observations.append(observation)

        print_step(record)

    return state