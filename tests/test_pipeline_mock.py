"""End-to-end pipeline test using MockModelClient -- validates
generate -> extract -> score without needing a GPU or network access.
"""

from CMSC848N_final_project.src.router.config import ModelConfig
from CMSC848N_final_project.src.router.data.types import Problem
from CMSC848N_final_project.src.router.execution.scorer import score_candidate
from CMSC848N_final_project.src.router.generation.extraction import extract_code
from CMSC848N_final_project.src.router.generation.prompting import build_prompt
from CMSC848N_final_project.src.router.models.mock import MockModelClient

PROBLEM = Problem(
    task_id="synthetic/0",
    prompt="def double(x):\n    \"\"\"Return x doubled.\"\"\"\n",
    canonical_solution="    return x * 2\n",
    test="def check(candidate):\n    assert candidate(3) == 6\n",
    entry_point="double",
)


def _run_once(client: MockModelClient) -> bool:
    prompt = build_prompt(PROBLEM)
    gen = client.generate(prompt)
    assert gen.ok
    code = extract_code(gen.text)
    return score_candidate(code, PROBLEM).passed


def test_default_mock_stub_fails():
    client = MockModelClient(ModelConfig(name="small", model_id="mock-small", backend="mock"))
    assert _run_once(client) is False


def test_custom_responder_can_pass():
    def correct_responder(_prompt: str) -> str:
        return "```python\ndef double(x):\n    return x * 2\n```"

    client = MockModelClient(
        ModelConfig(name="large", model_id="mock-large", backend="mock"),
        responder=correct_responder,
    )
    assert _run_once(client) is True


def test_build_client_dispatches_mock_backend():
    from CMSC848N_final_project.src.router.models import build_client

    client = build_client(ModelConfig(name="small", model_id="mock-small", backend="mock"))
    assert isinstance(client, MockModelClient)
