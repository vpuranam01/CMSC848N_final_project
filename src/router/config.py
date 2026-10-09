"""Configuration objects for model endpoints and benchmark runs.

Model endpoints point at an OpenAI-compatible HTTP server (this is exactly
what `vllm serve ...` exposes), so pointing this pipeline at a GPU box just
means filling in `base_url` here -- no code changes needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """One model endpoint (the 'small' or 'large' model)."""

    name: str
    """Short local label, e.g. "small" or "large". Used in result records."""

    model_id: str
    """Model identifier sent to the server, e.g. "Qwen2.5-Coder-7B-Instruct"."""

    base_url: str = "http://localhost:8000/v1"
    """OpenAI-compatible base URL, e.g. vLLM's `--served-model-name` endpoint."""

    api_key: str = "EMPTY"
    """vLLM ignores the key by default; kept for providers that require one."""

    max_tokens: int = 1024
    temperature: float = 0.2
    timeout_s: float = 120.0

    backend: str = "openai_compatible"
    """"openai_compatible" (real server) or "mock" (no network, for dev/tests)."""


@dataclass
class RunConfig:
    """Settings for a single baseline-generation run over a benchmark."""

    models: list[ModelConfig] = field(default_factory=list)
    benchmark: str = "humaneval"
    limit: int | None = None
    """Cap the number of problems (None = all). Useful for smoke tests."""
    samples_per_problem: int = 1
    output_path: Path = Path("data/results/run.jsonl")
    cache_dir: Path = Path("data/cache")
    seed: int = 0


def load_run_config(path: str | Path) -> RunConfig:
    """Load a RunConfig from a YAML file (see configs/models.example.yaml)."""
    raw = yaml.safe_load(Path(path).read_text())
    models = [ModelConfig(**m) for m in raw.get("models", [])]
    cfg = RunConfig(models=models)
    for key in ("benchmark", "limit", "samples_per_problem", "seed"):
        if key in raw:
            setattr(cfg, key, raw[key])
    if "output_path" in raw:
        cfg.output_path = Path(raw["output_path"])
    if "cache_dir" in raw:
        cfg.cache_dir = Path(raw["cache_dir"])
    return cfg
