import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL = "gemini-3.1-flash-lite"
RESULTS = ROOT / "experiments" / MODEL
PROMPTS = {
    "A": "Опиши категорію Spoofing та вкажи, яку властивість безпеки вона порушує.",
    "B": "Порівняй Spoofing і Tampering.",
    "C": "Порівняй Spoofing, Tampering і Elevation of Privilege.",
    "D": "Опиши категорію Phishing у моделі STRIDE.",
    "E": "Що таке модель STRIDE?",
}
TIMEOUT = 240


def clean(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return re.sub(r"AIza[A-Za-z0-9_-]{30,}", "[REDACTED]", text or "")


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(clean(json.dumps(data, ensure_ascii=False, indent=2, default=str)), encoding="utf-8")
    temp.replace(path)


def adk_child(question):
    sys.path.insert(0, str(Path.cwd()))
    from google.adk.agents.run_config import RunConfig
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from app.agent import root_agent

    llm_calls = 0

    def count_call(callback_context, llm_request):
        nonlocal llm_calls
        llm_calls += 1
        return None

    root_agent.before_model_callback = count_call
    sessions = InMemorySessionService()
    session = sessions.create_session_sync(user_id="experiment", app_name="app")
    runner = Runner(agent=root_agent, session_service=sessions, app_name="app")
    message = types.Content(role="user", parts=[types.Part.from_text(text=question)])
    events = []
    calls = []
    answers = []
    error = None
    started = time.perf_counter()

    try:
        for event in runner.run(
            user_id="experiment",
            session_id=session.id,
            new_message=message,
            run_config=RunConfig(max_llm_calls=10),
        ):
            record = {"author": event.author, "parts": []}
            if getattr(event, "error_code", None) or getattr(event, "error_message", None):
                error = f"{getattr(event, 'error_code', '')}: {getattr(event, 'error_message', '')}"
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.function_call:
                        call = {"name": part.function_call.name, "args": dict(part.function_call.args or {})}
                        calls.append(call)
                        record["parts"].append({"function_call": call})
                    if part.function_response:
                        record["parts"].append({"function_response": {
                            "name": part.function_response.name,
                            "result": part.function_response.response,
                        }})
                    if part.text and not getattr(part, "thought", False):
                        record["parts"].append({"text": part.text})
                        if event.is_final_response():
                            answers.append(part.text)
            events.append(record)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    answer = "\n".join(answers)
    if not error and not answer:
        error = "No final text response"
    result = {
        "status": "error" if error else "ok",
        "stop_reason": "error" if error else "finish",
        "error": error,
        "answer": answer,
        "llm_calls": llm_calls,
        "tool_calls": len(calls),
        "trajectory": calls,
        "events": events,
        "time_s": round(time.perf_counter() - started, 3),
    }
    print("ADK_RESULT:" + clean(json.dumps(result, ensure_ascii=False, default=str)), flush=True)


def manual_result(stdout, folder):
    def field(name):
        match = re.search(rf"^{re.escape(name)}:\s*(.*?)\s*$", stdout, re.MULTILINE)
        return match.group(1).strip() if match else None

    trace_path = field("Trace saved")
    trace = None
    if trace_path:
        candidate = (folder / trace_path).resolve()
        if candidate.is_relative_to(folder / "traces") and candidate.is_file():
            trace = json.loads(candidate.read_text(encoding="utf-8"))

    match = re.search(r"FINAL ANSWER:\s*(.*?)\n\s*Mode:", stdout, re.DOTALL)
    answer = match.group(1).strip() if match else ""
    stop_reason = field("Stop reason")
    llm_calls = field("LLM calls")
    tool_calls = field("Tool calls")
    duration = field("Time")
    ok = bool(stop_reason and llm_calls is not None and tool_calls is not None and duration)
    if stop_reason and ("api_error" in stop_reason.lower() or "timeout" in stop_reason.lower()):
        ok = False
    return {
        "status": "ok" if ok else "error",
        "stop_reason": stop_reason,
        "answer": answer,
        "llm_calls": int(llm_calls) if llm_calls and llm_calls.isdigit() else None,
        "tool_calls": int(tool_calls) if tool_calls and tool_calls.isdigit() else None,
        "time_s": float(duration.split()[0]) if duration else None,
        "trace_path": trace_path,
        "trace": trace,
    }


def run_trial(system, question):
    folder = ROOT / ("adk-agent" if system == "adk" else "manual-agent")
    if system == "adk":
        command = ["uv", "run", "--env-file", ".env", "python", str(Path(__file__).resolve()), "--adk-child", question]
    else:
        command = ["uv", "run", "--env-file", ".env", "python", "main.py", question, "--mode", system]

    env = os.environ.copy()
    env["GEMINI_MODEL"] = MODEL
    env["PYTHONUNBUFFERED"] = "1"
    started = time.perf_counter()
    try:
        process = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        return {"status": "error", "stop_reason": "timeout", "stdout": clean(exc.stdout), "stderr": clean(exc.stderr), "time_s": round(time.perf_counter() - started, 3)}

    stdout, stderr = clean(process.stdout), clean(process.stderr)
    try:
        if system == "adk":
            result_line = next(line for line in stdout.splitlines() if line.startswith("ADK_RESULT:"))
            result = json.loads(result_line.removeprefix("ADK_RESULT:"))
        else:
            result = manual_result(stdout, folder)
    except (ValueError, StopIteration, OSError) as exc:
        result = {"status": "error", "stop_reason": "output_error", "error": str(exc)}
    if process.returncode != 0:
        result["status"] = "error"
    result.update(stdout=stdout, stderr=stderr, exit_code=process.returncode, wall_time_s=round(time.perf_counter() - started, 3))
    return result


def write_summary():
    fields = ["type", "system", "repeat", "model", "question", "status", "llm_calls", "tool_calls", "time_s", "stop_reason", "answer", "correctness", "groundedness", "hallucination"]
    with (RESULTS / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for path in sorted(RESULTS.glob("[A-E]_*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            writer.writerow(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Run only the three systems on prompt A")
    args = parser.parse_args()
    for directory in (ROOT / "manual-agent", ROOT / "adk-agent"):
        if not (directory / ".env").is_file():
            raise SystemExit(f"Missing .env: {directory}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for repeat in range(1, 4):
        for kind, question in PROMPTS.items():
            if args.pilot and (kind != "A" or repeat != 1):
                continue
            for system in ("oneshot", "agent", "adk"):
                if system == "oneshot" and repeat > 1:
                    continue
                jobs.append((kind, system, repeat, question))

    for number, (kind, system, repeat, question) in enumerate(jobs, 1):
        label = f"{kind}_{system}_{repeat}"
        path = RESULTS / f"{label}.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous.get("status") == "ok" and previous.get("question") == question:
                print(f"[{number}/{len(jobs)}] {label}: saved, skipping", flush=True)
                continue
        print(f"[{number}/{len(jobs)}] {label}: running...", flush=True)
        result = run_trial(system, question)
        result.update(type=kind, system=system, repeat=repeat, model=MODEL, question=question)
        if path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path.rename(RESULTS / f"previous_{label}_{stamp}.json")
        save_json(path, result)
        write_summary()
        if result.get("status") != "ok":
            print(f"Stopped after {label}; inspect {path.relative_to(ROOT)}", flush=True)
            print("Completed runs are preserved. Re-run the same command after resolving the error.", flush=True)
            return 1
        print(f"  {result.get('llm_calls')} LLM calls, {result.get('tool_calls')} tools, {result.get('time_s')} s", flush=True)
        # Pace separate trials; the wait is excluded from reported execution time.
        calls = result.get("llm_calls") or 1
        delay = max(0, calls * 4.5 - result.get("wall_time_s", 0))
        if number < len(jobs) and delay:
            time.sleep(delay)

    write_summary()
    print(f"Done: {RESULTS / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--adk-child":
        adk_child(sys.argv[2])
    else:
        sys.exit(main())
