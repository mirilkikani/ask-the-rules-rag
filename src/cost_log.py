"""Cost log: one CSV row per Gemini call (token counts and time only, never any text).

It is OFF by default, so the live app does not write anything. An evaluation script turns it on:

    cost_log.start("eval/cost/calls.csv", run_id="20261227-1200", variant="baseline")
    cost_log.set_request("ai01")
    ... rag.answer(...) ...
    cost_log.save_request()
    cost_log.stop()

Rows are written only by save_request(). When a question fails and is asked again, the calls of the
failed try are dropped, so every question counts exactly once.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["run_id", "variant", "request_id", "call_no", "ts_utc", "step", "model",
          "input_tokens", "cached_tokens", "output_tokens", "thinking_tokens", "latency_ms"]

_state = {"path": None, "run_id": "", "variant": "", "request_id": "", "rows": []}


def start(path, run_id, variant):
    _state.update(path=Path(path), run_id=run_id, variant=variant, request_id="", rows=[])


def stop():
    _state["path"] = None


def set_request(request_id):
    _state.update(request_id=request_id, rows=[])


def log_call(response, step, model, seconds):
    """Remember the token counts that Gemini reports for this call. Does nothing while the log is off."""
    if _state["path"] is None:
        return
    usage = getattr(response, "usage_metadata", None)
    if usage is None or getattr(usage, "prompt_token_count", None) is None:
        raise ValueError("Gemini returned no token counts, so the cost cannot be measured")

    def count(name):
        return getattr(usage, name, None) or 0          # Gemini leaves unused counts empty

    _state["rows"].append({
        "run_id": _state["run_id"], "variant": _state["variant"], "request_id": _state["request_id"],
        "call_no": len(_state["rows"]) + 1,
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "step": step, "model": model,
        "input_tokens": count("prompt_token_count"),    # includes the cached tokens
        "cached_tokens": count("cached_content_token_count"),
        "output_tokens": count("candidates_token_count"),
        "thinking_tokens": count("thoughts_token_count"),
        "latency_ms": round(seconds * 1000),
    })


def save_request():
    """Write the calls of the current question to the file."""
    for row in _state["rows"]:
        append_row(_state["path"], FIELDS, row)
    _state["rows"] = []


def append_row(path, fields, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
