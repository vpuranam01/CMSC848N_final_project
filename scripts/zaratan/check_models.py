"""Check that HF-cached model snapshots are complete enough to load offline.

Standard library only (no torch / transformers import), so it starts in
about a second even on slow scratch. It runs on the login node and also as
the preflight step of every Zaratan Slurm job.

For each repo it checks:
  * refs/main -> snapshots/<commit>/ exists
  * config.json, tokenizer_config.json and a tokenizer (tokenizer.json or
    vocab.json+merges.txt) are present and their symlinks resolve
  * every weight shard named in model.safetensors.index.json (or the single
    model.safetensors) exists, and its byte length equals what its own
    safetensors header says it should be. A truncated download fails this
    check even when `du` and `ls` disagree for other reasons
    (compression/sparse files)
  * with --hash: the sha256 of every LFS blob equals its blob filename (HF
    names LFS blobs by their sha256). This reads every byte, so it takes
    minutes; run it once on the login node, not in every job.

Usage:
    python scripts/zaratan/check_models.py Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct
    python scripts/zaratan/check_models.py --hash Qwen/Qwen2.5-Coder-7B-Instruct
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return Path(hf_home) / "hub"


def safetensors_expected_size(path: Path) -> tuple[int, int]:
    """(expected file size from the header, tensor count)."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("file shorter than the 8-byte header length")
        (n,) = struct.unpack("<Q", raw)
        if n > 100 * 1024 * 1024:
            raise ValueError(f"implausible header length {n}")
        header = json.loads(f.read(n))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    end = max((v["data_offsets"][1] for v in tensors.values()), default=0)
    return 8 + n + end, len(tensors)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_repo(hub: Path, repo: str, do_hash: bool) -> list[str]:
    errors: list[str] = []
    base = hub / f"models--{repo.replace('/', '--')}"
    ref = base / "refs" / "main"
    if not ref.is_file():
        return [f"{ref} missing (model never downloaded into this HF_HOME?)"]
    snap = base / "snapshots" / ref.read_text().strip()
    if not snap.is_dir():
        return [f"{snap} missing"]
    print(f"  snapshot: {snap}")

    def need(name: str) -> Path | None:
        p = snap / name
        if not p.exists():  # exists() follows symlinks: False for a dangling one
            errors.append(f"{name} missing or dangling symlink")
            return None
        return p

    need("config.json")
    need("tokenizer_config.json")
    if not (snap / "tokenizer.json").exists() and not (
        (snap / "vocab.json").exists() and (snap / "merges.txt").exists()
    ):
        errors.append("no tokenizer.json and no vocab.json+merges.txt")
    if not (snap / "generation_config.json").exists():
        print("  note: no generation_config.json (vLLM falls back to defaults)")

    index = snap / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = ["model.safetensors"]

    for shard in shards:
        p = need(shard)
        if p is None:
            continue
        actual = p.stat().st_size
        try:
            expected, n_tensors = safetensors_expected_size(p)
        except Exception as e:  # noqa: BLE001 -- report any parse failure as corruption
            errors.append(f"{shard}: unreadable header ({e})")
            continue
        status = "ok" if actual == expected else "SIZE MISMATCH"
        print(f"  {shard}: {actual / 1e6:,.0f} MB, {n_tensors} tensors, {status}")
        if actual != expected:
            errors.append(f"{shard}: {actual} bytes on disk, header implies {expected} (truncated?)")
        if do_hash:
            blob = p.resolve()
            if SHA256_RE.match(blob.name):
                t = time.monotonic()
                digest = sha256_file(blob)
                ok = digest == blob.name
                print(f"    sha256 {'ok' if ok else 'MISMATCH'} ({time.monotonic() - t:.0f}s)")
                if not ok:
                    errors.append(f"{shard}: sha256 {digest} != blob name {blob.name}")
            else:
                print(f"    (blob {blob.name} is not sha256-named; hash not checkable)")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos", nargs="+")
    ap.add_argument("--hash", action="store_true", help="Also sha256 every weight blob (slow).")
    args = ap.parse_args()

    hub = hub_dir()
    print(f"HF hub cache: {hub}")
    bad = False
    for repo in args.repos:
        print(f"{repo}:")
        errors = check_repo(hub, repo, args.hash)
        for e in errors:
            print(f"  ERROR: {e}")
        print(f"  => {'FAIL' if errors else 'OK'}")
        bad |= bool(errors)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
