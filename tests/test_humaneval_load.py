"""Touches the network to download the real benchmark. Skips gracefully if
offline so the rest of the suite stays runnable without network access.
"""

import pytest
import requests

from CMSC848N_final_project.src.router.data.humaneval import load_humaneval


def _online() -> bool:
    try:
        requests.head("https://raw.githubusercontent.com", timeout=5)
        return True
    except requests.exceptions.RequestException:
        return False


@pytest.mark.skipif(not _online(), reason="no network access")
def test_load_humaneval_full_set(tmp_path):
    problems = load_humaneval(cache_dir=tmp_path)
    assert len(problems) == 164
    assert problems[0].task_id.startswith("HumanEval/")
    assert all(p.entry_point for p in problems)


@pytest.mark.skipif(not _online(), reason="no network access")
def test_load_humaneval_respects_limit(tmp_path):
    problems = load_humaneval(cache_dir=tmp_path, limit=3)
    assert len(problems) == 3
