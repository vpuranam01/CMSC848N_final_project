"""Shared interface every model backend (real server or mock) implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class GenerationResult:
    """Everything the pipeline needs to know about one generation call."""

    text: str
    """Raw completion text (before code extraction)."""

    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None
    """Set (and `text` left empty) if the call failed, e.g. timeout/connection error."""

    @property
    def ok(self) -> bool:
        return self.error is None


class ModelClient(ABC):
    """A code-generation backend: either a real OpenAI-compatible server
    (vLLM) or an offline mock used for pipeline development/tests.
    """

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def generate(self, prompt: str) -> GenerationResult:
        """Generate a completion for `prompt`. Must not raise on ordinary
        failures (timeouts, HTTP errors) -- those are reported via
        GenerationResult.error so a benchmark run doesn't crash on one bad
        request.
        """
        raise NotImplementedError
