"""Offline model backend for developing/testing the pipeline without a GPU.

This does NOT attempt to actually solve coding problems -- by default it
returns a stub that fails every test, so a full generate -> extract ->
sandbox -> score run exercises every stage of the pipeline deterministically.
Pass a custom `responder` to simulate specific behavior (e.g. in tests that
check the "passed" path).
"""

from __future__ import annotations

from collections.abc import Callable

from router.models.base import GenerationResult, ModelClient


def _default_responder(prompt: str) -> str:
    return "```python\n    raise NotImplementedError('mock model stub')\n```"


class MockModelClient(ModelClient):
    def __init__(self, config, responder: Callable[[str], str] | None = None):
        super().__init__(config)
        self.responder = responder or _default_responder

    def generate(self, prompt: str, priority: int | None = None) -> GenerationResult:
        try:
            text = self.responder(prompt)
        except Exception as e:  # noqa: BLE001 - mirror real-client error reporting
            return GenerationResult(text="", latency_s=0.0, error=str(e))
        return GenerationResult(
            text=text,
            latency_s=0.0,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
        )
