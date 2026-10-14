"""Builds the instruction prompt sent to chat/instruct code models.

We target instruct models (not raw completion), so the model is asked to
return the *complete* function (signature + body) rather than just a
continuation. `extraction.extract_code` pulls that back out, and
`execution.scorer` runs it after `problem.prompt` (for its imports and
helper functions) against the test oracle.
"""

from __future__ import annotations

from router.data.types import Problem

_TEMPLATE = """\
Complete the following Python function. Return ONLY the complete function \
implementation (including the `def` line) inside a single ```python code \
block. Do not include any explanation, tests, or extra text.

{prompt}"""


def build_prompt(problem: Problem) -> str:
    return _TEMPLATE.format(prompt=problem.prompt)
