"""Stand-in for `vllm serve` so cli.run_live_routing can be exercised
end-to-end without a GPU (local dev / CI). Not a model: it answers
/v1/chat/completions with HumanEval's canonical solution (pass) or a
failing stub, after a simulated delay, with a cap on concurrently
"running" requests so queueing actually happens. Also serves /v1/models
and a /metrics endpoint with vLLM-style running/waiting gauges.

    python scripts/fake_vllm_server.py --port 8000 --pass-rate 0.5 --latency-s 0.5
    python scripts/fake_vllm_server.py --port 8001 --pass-rate 0.8 --latency-s 2 --max-running 4
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model-id", default="fake-model")
    ap.add_argument("--pass-rate", type=float, default=0.5)
    ap.add_argument("--latency-s", type=float, default=0.5, help="Service time per request once running.")
    ap.add_argument("--max-running", type=int, default=8, help="Concurrent requests 'on the GPU'; extra wait.")
    ap.add_argument("--humaneval", default="data/cache/HumanEval.jsonl.gz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    solutions = []
    path = Path(args.humaneval)
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    solutions.append((row["prompt"], row["canonical_solution"]))

    rng = random.Random(args.seed)
    rng_lock = threading.Lock()
    slots = threading.Semaphore(args.max_running)
    state = {"running": 0, "waiting": 0}
    state_lock = threading.Lock()

    def answer(prompt_text: str) -> str:
        with rng_lock:
            ok = rng.random() < args.pass_rate
        if ok:
            for p, sol in solutions:
                if p.strip() and p.strip() in prompt_text:
                    return f"```python\n{p}{sol}```"
        return "```python\nraise NotImplementedError('fake server stub')\n```"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the console quiet
            pass

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/v1/models"):
                self._json(200, {"data": [{"id": args.model_id}]})
            elif self.path.startswith("/health"):
                self._json(200, {})
            elif self.path.startswith("/metrics"):
                with state_lock:
                    text = (
                        f'vllm:num_requests_running{{model_name="{args.model_id}"}} {state["running"]}.0\n'
                        f'vllm:num_requests_waiting{{model_name="{args.model_id}"}} {state["waiting"]}.0\n'
                    )
                body = text.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                self._json(404, {"error": "not found"})
                return
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            prompt = payload["messages"][-1]["content"]
            with state_lock:
                state["waiting"] += 1
            slots.acquire()
            with state_lock:
                state["waiting"] -= 1
                state["running"] += 1
            try:
                time.sleep(args.latency_s)
                text = answer(prompt)
            finally:
                with state_lock:
                    state["running"] -= 1
                slots.release()
            self._json(200, {
                "choices": [{"message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split())},
            })

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"fake vLLM server '{args.model_id}' on :{args.port} "
          f"(pass_rate={args.pass_rate}, latency={args.latency_s}s, max_running={args.max_running})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
