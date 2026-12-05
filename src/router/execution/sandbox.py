"""Best-effort sandbox for running untrusted, model-generated Python.

This runs each snippet as its own subprocess (so a crash/segfault can't take
down the harness), in a throwaway temp directory, under a wall-clock
timeout and (on POSIX) CPU-time / memory / process-count rlimits, using
`python -I` (isolated mode: ignores PYTHONPATH and user site-packages).

This matches the safety level of the reference HumanEval/EvalPlus execution
harnesses and is adequate for benchmarking known coding-benchmark problems
in a research setting. It is NOT a hard security boundary: there is no
network/filesystem namespace isolation. Do not point this at untrusted code
from the open internet without adding a stronger sandbox (gVisor, Docker
with seccomp, firejail, etc.).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

try:
    import resource

    _HAS_RESOURCE = True
except ImportError:  # Windows has no `resource` module.
    _HAS_RESOURCE = False


@dataclass
class SandboxResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.returncode == 0


def _limit_resources(memory_mb: int, cpu_s: int) -> Callable[[], None] | None:
    if not _HAS_RESOURCE:
        return None

    def _apply() -> None:
        mem_bytes = memory_mb * 1024 * 1024
        # Each limit is set independently and best-effort: some platforms
        # (notably macOS for RLIMIT_AS) don't fully support every resource,
        # and a missing one shouldn't take down the whole sandboxed run.
        for res, limit in (
            (getattr(resource, "RLIMIT_AS", None), (mem_bytes, mem_bytes)),
            (getattr(resource, "RLIMIT_CPU", None), (cpu_s, cpu_s)),
            # Cap child processes to block fork bombs; a couple of slack
            # slots are left for the interpreter's own bookkeeping.
            (getattr(resource, "RLIMIT_NPROC", None), (16, 16)),
            (getattr(resource, "RLIMIT_CORE", None), (0, 0)),
        ):
            if res is None:
                continue
            try:
                resource.setrlimit(res, limit)
            except (OSError, ValueError):
                pass

    return _apply


def run_python_snippet(
    code: str, timeout_s: float = 10.0, memory_mb: int = 512, stdin: str | None = None
) -> SandboxResult:
    """Run `code` as a standalone Python program and capture the result.

    `stdin`, if given, is fed to the program's standard input (stdin/stdout
    problems such as APPS); otherwise the program gets an empty stdin."""
    with tempfile.TemporaryDirectory(prefix="router_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "snippet.py"
        script_path.write_text(code, encoding="utf-8")

        preexec_fn = _limit_resources(memory_mb, cpu_s=int(timeout_s) + 2)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                input=stdin if stdin is not None else "",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                preexec_fn=preexec_fn,
            )
            return SandboxResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as e:
            return SandboxResult(
                returncode=None,
                stdout=e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
                stderr=e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""),
                timed_out=True,
            )
