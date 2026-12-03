
import json
import time
from pathlib import Path

LOG_FILE = Path("calls.jsonl")


def log_call(provider: str, model: str, seconds: float, **extra) -> None:
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "provider": provider,
              "model": model, "seconds": round(seconds, 3), **extra}
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_calls(limit: int = 50) -> list[dict]:
    if not LOG_FILE.exists():
        return []
    lines = LOG_FILE.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines[-limit:]]
