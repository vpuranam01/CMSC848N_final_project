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

# MBPP problems are a one-line task plus example asserts (the only place the
# function name appears), not a signature + docstring.
_MBPP_TEMPLATE = """\
Write a Python function for the task below. Return ONLY the complete \
implementation (any imports it needs, then the `def` line and body) inside a \
single ```python code block. Do not include any explanation, tests, or extra \
text.

{prompt}"""


# MBPP+ (EvalPlus): one sentence plus ONE visible example assert inside a
# docstring; the hidden tests are many more inputs. Same wording as the
# Ollama MBPP+ run (Aadesh, commit 138536b) so the two setups are comparable.
_MBPP_PLUS_TEMPLATE = """\
Write a Python function named `{entry_point}` that solves the problem below; \
the example assert shows how it is called. Return ONLY the complete function \
(including any imports it needs) inside a single ```python code block. Do not \
include any explanation, tests, or extra text.

{prompt}"""


def build_prompt(problem: Problem) -> str:
    if problem.benchmark == "mbpp_plus":
        body = problem.prompt.strip().strip('"').strip()
        return _MBPP_PLUS_TEMPLATE.format(entry_point=problem.entry_point, prompt=body)
    template = _MBPP_TEMPLATE if problem.task_id.startswith("Mbpp/") else _TEMPLATE
    return template.format(prompt=problem.prompt)
