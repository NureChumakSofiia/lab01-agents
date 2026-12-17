import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from google.genai.errors import APIError

from agent.loop import run_agent
from agent.reasoning import MODEL
from baseline import one_shot_answer


def save_trace(payload: dict) -> Path:
    directory = Path("traces")
    directory.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"{payload['mode']}_{timestamp}.json"

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return path


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("goal")
    parser.add_argument(
        "--mode",
        choices=["agent", "oneshot"],
        default="agent"
    )

    args = parser.parse_args()
    started = time.perf_counter()

    if args.mode == "oneshot":
        try:
            answer = one_shot_answer(args.goal)
            stop_reason = "completed"
        except APIError as exc:
            answer = f"Помилка Gemini API ({exc.code})."
            stop_reason = "api_error"

        payload = {
            "mode": "oneshot",
            "model": MODEL,
            "goal": args.goal,
            "steps": 0,
            "llm_calls": 1,
            "tool_calls": 0,
            "stop_reason": stop_reason,
            "final_answer": answer,
            "trace": []
        }

    else:
        state = run_agent(args.goal)

        payload = {
            "mode": "agent",
            "model": MODEL,
            "goal": state.goal,
            "steps": state.step,
            "llm_calls": state.llm_calls,
            "tool_calls": state.tool_calls,
            "stop_reason": state.stop_reason,
            "final_answer": state.final_answer,
            "trace": state.trace
        }

    payload["seconds"] = round(
        time.perf_counter() - started, 2
    )

    print("\nFINAL ANSWER:")
    print(payload["final_answer"])

    print(f"\nMode: {payload['mode']}")
    print(f"Steps: {payload['steps']}")
    print(f"LLM calls: {payload['llm_calls']}")
    print(f"Tool calls: {payload['tool_calls']}")
    print(f"Stop reason: {payload['stop_reason']}")
    print(f"Time: {payload['seconds']} s")
    print(f"Trace saved: {save_trace(payload)}")


if __name__ == "__main__":
    main()