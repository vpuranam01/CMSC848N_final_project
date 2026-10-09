"""Builds the instruction prompt sent to chat/instruct code models.

We target instruct models (not raw completion), so the model is asked to
return the *complete* function (signature + body) rather than just a
continuation. `extraction.extract_code` pulls that back out, and
`execution.scorer` runs it directly against the test oracle (it does not
re-prepend `problem.prompt`).
"""

from __future__ import annotations

from CMSC848N_final_project.src.router.data.types import Problem

_TEMPLATE = """\
Complete the following Python function. Return ONLY the complete function \
implementation (including the `def` line) inside a single ```python code \
block. Do not include any explanation, tests, or extra text.

{prompt}"""


def build_prompt(problem: Problem) -> str:
    return _TEMPLATE.format(prompt=problem.prompt)
