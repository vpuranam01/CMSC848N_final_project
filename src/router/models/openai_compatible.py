"""Client for any OpenAI-compatible chat-completions server.

vLLM's `vllm serve <model> --api-key EMPTY` exposes exactly this API, so
this is the client to use once the small/large models are up on the GPU
box: set ModelConfig.base_url to "http://<gpu-host>:8000/v1".
"""

from __future__ import annotations

import time

import requests

from router.models.base import GenerationResult, ModelClient


class OpenAICompatibleClient(ModelClient):
    def generate(self, prompt: str, priority: int | None = None) -> GenerationResult:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.config.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if priority is not None:
            payload["priority"] = priority  # vLLM extension; needs --scheduling-policy priority
        headers = {"Authorization": f"Bearer {self.config.api_key}"}

        start = time.monotonic()
        try:
            resp = requests.post(
                url, json=payload, headers=headers, timeout=self.config.timeout_s
            )
            latency = time.monotonic() - start
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return GenerationResult(
                text=text,
                latency_s=latency,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )
        except requests.exceptions.RequestException as e:
            latency = time.monotonic() - start
            return GenerationResult(text="", latency_s=latency, error=str(e))
        except (KeyError, IndexError, ValueError) as e:
            latency = time.monotonic() - start
            return GenerationResult(
                text="", latency_s=latency, error=f"malformed response: {e}"
            )
