from CMSC848N_final_project.src.router.execution.sandbox import run_python_snippet


def test_successful_program_returns_zero():
    result = run_python_snippet("print('hello')\n")
    assert result.ok
    assert result.returncode == 0
    assert "hello" in result.stdout


def test_assertion_failure_is_nonzero_not_timeout():
    result = run_python_snippet("assert 1 == 2\n")
    assert not result.timed_out
    assert result.returncode != 0
    assert not result.ok


def test_infinite_loop_times_out():
    result = run_python_snippet("while True:\n    pass\n", timeout_s=1.0)
    assert result.timed_out
    assert not result.ok


def test_exception_is_captured_in_stderr():
    result = run_python_snippet("raise ValueError('boom')\n")
    assert not result.ok
    assert "boom" in result.stderr
