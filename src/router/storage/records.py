"""On-disk record format for one (problem, model) generation+scoring result.

Fields follow the proposal's "Collected information": problem statement,
benchmark tags, the model's generated answer, pass/fail, and basic serving
measurements. `gpu_util_pct` is a placeholder -- it stays None until this
pipeline is wired to a real GPU box and can read actual utilization.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RunRecord:
    task_id: str
    tags: list[str]
    model_name: str
    model_id: str
    prompt_text: str
    raw_response: str
    extracted_code: str
    passed: bool
    score_reason: str
    latency_s: float
    timestamp: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    gpu_util_pct: float | None = None
    """Placeholder for Step 4 (load-aware slack) -- unset until a real GPU
    serving backend reports utilization."""
    call_error: str | None = None
    """Set if the model call itself failed (timeout, connection error, ...)."""
    extra: dict = field(default_factory=dict)
    """Escape hatch for fields added later without a schema migration."""


def append_record(path: str | Path, record: RunRecord) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def read_records(path: str | Path) -> list[RunRecord]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(RunRecord(**json.loads(line)))
    return records
