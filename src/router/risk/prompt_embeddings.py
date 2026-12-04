"""Prompt embeddings from a small off-the-shelf text encoder, for the
learned-router baselines (RouteLLM / Hybrid LLM style).

The encoder is deliberately NOT one of the two code models: these routers
stand for "a router trained on the prompt alone", independent of the small
model's own hidden states (that is the probe).

Embeddings are cached on disk keyed by a hash of the text, so the 20-split
analyses embed each prompt once.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

DEFAULT_ENCODER = "BAAI/bge-small-en-v1.5"


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: str | Path, encoder: str) -> Path:
    return Path(cache_dir) / f"prompt_embeddings_{encoder.replace('/', '__')}.npz"


def _encode(texts: list[str], encoder: str, batch_size: int = 32, max_length: int = 512) -> np.ndarray:
    """CLS-pooled, L2-normalised embeddings (the BGE recipe)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
            cls = model(**batch).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(cls, dim=-1).numpy())
    return np.concatenate(out).astype(np.float32)


def embed_prompts(texts: list[str], cache_dir: str | Path = "data/cache",
                  encoder: str = DEFAULT_ENCODER, encode_fn=None) -> np.ndarray:
    """[len(texts), dim] embeddings; only texts not yet in the cache are encoded.

    `encode_fn(texts) -> array` replaces the real encoder (for tests)."""
    path = _cache_path(cache_dir, encoder)
    cached: dict[str, np.ndarray] = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        cached = dict(zip(map(str, z["keys"]), z["emb"]))

    keys = [_key(t) for t in texts]
    todo = {k: t for k, t in zip(keys, texts) if k not in cached}
    if todo:
        print(f"embedding {len(todo)} prompts with {encoder} ({len(cached)} cached)")
        new = (encode_fn or (lambda ts: _encode(ts, encoder)))(list(todo.values()))
        cached.update(zip(todo.keys(), np.asarray(new, np.float32)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=np.array(list(cached.keys())), emb=np.stack(list(cached.values())))
    return np.stack([cached[k] for k in keys])
