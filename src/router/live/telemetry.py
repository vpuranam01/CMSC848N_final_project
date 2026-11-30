"""Background samplers for real serving telemetry during a live run:

* `GpuSampler` -- measured GPU utilization / memory via `nvidia-smi`
  (the hardware number the simulator can only model);
* `VllmQueueSampler` -- vLLM's own `num_requests_running` /
  `num_requests_waiting` gauges from its Prometheus `/metrics` endpoint
  (the server-side view of queueing, vs. this client's in-flight count).

Both are best-effort: if nvidia-smi is missing or /metrics is unreachable,
the sampler records nothing and its summary says so, rather than failing
the run.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from statistics import mean

import requests


class _Sampler:
    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def _sample(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception as e:  # noqa: BLE001 -- telemetry must never kill the run
                self.error = str(e)
            self._stop.wait(self.interval_s)

    def start(self) -> "_Sampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


class GpuSampler(_Sampler):
    def __init__(self, interval_s: float = 1.0):
        super().__init__(interval_s)
        self.available = shutil.which("nvidia-smi") is not None
        self.samples: dict[int, list[tuple[float, float]]] = {}
        """GPU index -> [(utilization %, memory used MiB), ...]."""

    def _sample(self) -> None:
        if not self.available:
            return
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        for line in out.strip().splitlines():
            idx, util, mem = (x.strip() for x in line.split(","))
            self.samples.setdefault(int(idx), []).append((float(util), float(mem)))

    def summary(self) -> dict:
        if not self.available:
            return {"available": False, "note": "nvidia-smi not found -- no measured GPU utilization"}
        return {
            "available": True,
            "error": self.error,
            "gpus": {
                str(idx): {
                    "n_samples": len(s),
                    "mean_util_pct": mean(u for u, _ in s),
                    "max_util_pct": max(u for u, _ in s),
                    "max_mem_mib": max(m for _, m in s),
                }
                for idx, s in sorted(self.samples.items())
                if s
            },
        }


_GAUGE_RE = re.compile(r"^(vllm:num_requests_(?:running|waiting))(?:\{[^}]*\})?\s+([0-9.eE+-]+)")


def parse_vllm_queue_gauges(metrics_text: str) -> dict[str, float]:
    """Sum vLLM's running/waiting gauges across label sets."""
    totals: dict[str, float] = {}
    for line in metrics_text.splitlines():
        m = _GAUGE_RE.match(line)
        if m:
            key = m.group(1).split("num_requests_")[1]
            totals[key] = totals.get(key, 0.0) + float(m.group(2))
    return totals


def server_root(base_url: str) -> str:
    """'http://host:8000/v1' -> 'http://host:8000'."""
    root = base_url.rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


class VllmQueueSampler(_Sampler):
    def __init__(self, base_url: str, interval_s: float = 1.0):
        super().__init__(interval_s)
        self.url = f"{server_root(base_url)}/metrics"
        self.samples: list[tuple[float, float]] = []
        """[(running, waiting), ...]"""

    def _sample(self) -> None:
        resp = requests.get(self.url, timeout=5)
        resp.raise_for_status()
        g = parse_vllm_queue_gauges(resp.text)
        if g:
            self.samples.append((g.get("running", 0.0), g.get("waiting", 0.0)))

    def summary(self) -> dict:
        if not self.samples:
            return {"available": False, "error": self.error}
        return {
            "available": True,
            "n_samples": len(self.samples),
            "mean_running": mean(r for r, _ in self.samples),
            "max_running": max(r for r, _ in self.samples),
            "mean_waiting": mean(w for _, w in self.samples),
            "max_waiting": max(w for _, w in self.samples),
        }


def wait_until_idle(base_urls: list[str], timeout_s: float = 600.0, poll_s: float = 2.0) -> bool:
    """Block until every server reports 0 running and 0 waiting requests
    (so one policy's stragglers don't load the next policy's run). Returns
    False on timeout, or True immediately if /metrics is unavailable."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        busy = False
        for url in base_urls:
            try:
                resp = requests.get(f"{server_root(url)}/metrics", timeout=5)
                g = parse_vllm_queue_gauges(resp.text)
            except requests.RequestException:
                return True
            if not g:
                return True
            if g.get("running", 0) > 0 or g.get("waiting", 0) > 0:
                busy = True
        if not busy:
            return True
        time.sleep(poll_s)
    return False
