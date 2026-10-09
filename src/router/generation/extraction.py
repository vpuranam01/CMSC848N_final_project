"""Pulls a Python code block out of a model's raw chat response."""

from __future__ import annotations

import re

_FENCED_PYTHON = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
_FENCED_ANY = re.compile(r"```\s*\n?(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """Extract code from a model response.

    Tries, in order: a ```python fenced block, any fenced block, then falls
    back to the raw text (some models omit fences entirely).
    """
    for pattern in (_FENCED_PYTHON, _FENCED_ANY):
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    return text.strip()
