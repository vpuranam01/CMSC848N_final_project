"""Build a failure taxonomy for the "large-only" problems: problems the small
model fails and the large model solves. These are the only problems where a
routing decision changes the outcome, so what they have in common tells us
which risk signal is worth building.

Three stages, each writing a file a human reviews before the next stage:

  1. describe  -- re-run the small model's failing code to capture the real
                  error, then ask an LLM for a free-text account of what went
                  wrong (no categories given yet: "open coding").
                  -> descriptions.jsonl
  2. propose   -- show the LLM all descriptions and ask it to group them into
                  a small set of root-cause categories.
                  -> categories.json   (EDIT THIS BY HAND before stage 3)
  3. label     -- assign every problem to one category from the (edited)
                  categories.json.
                  -> labels.csv  (has blank human_category / notes columns
                                  for the hand check)
  4. summarize -- no LLM: marks which problems are large-only in EVERY run
                  in the results file (adds columns to labels.csv, keeping
                  your hand edits) and prints category counts for those
                  consistent problems and for all of them, plus human-vs-LLM
                  agreement once human_category is filled in.

The judge LLM is, by default, Claude through the Claude Code CLI (`claude -p`,
billed to your Claude plan; --model defaults to the "sonnet" alias = latest
Sonnet). With --provider openai it is instead any OpenAI-compatible chat
endpoint (Ollama, vLLM, OpenAI, ...), configured with --base-url / --model /
--api-key-env or the env vars LLM_BASE_URL, LLM_MODEL, LLM_API_KEY. Use a
strong model for the judge: the 1.5B/7B models being routed are too weak to
diagnose their own bugs.

Usage (from repo root):
    python -m router.cli.categorize_failures describe
    python -m router.cli.categorize_failures propose
    #   ... edit data/labels/failure_taxonomy/categories.json ...
    python -m router.cli.categorize_failures label
    python -m router.cli.categorize_failures describe --limit 3   # quick test
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import requests

from router.data.benchmarks import BENCHMARKS, load_benchmark
from router.data.types import Problem
from router.execution import score_candidate
from router.storage import RunRecord, read_records

DEFAULT_RESULTS = Path("data/results/local_full.jsonl")
DEFAULT_OUT_DIR = Path("data/labels/failure_taxonomy")
MAX_CODE_CHARS = 4000
MAX_TRACE_CHARS = 2000


# --------------------------------------------------------------------------
# Finding the large-only problems
# --------------------------------------------------------------------------

def latest_records(records: list[RunRecord]) -> dict[tuple[str, str], RunRecord]:
    """The results file holds several runs per (task, model); keep the latest.
    (Same convention the midterm numbers used: this yields 41 large-only.)"""
    latest: dict[tuple[str, str], RunRecord] = {}
    for r in records:
        key = (r.task_id, r.model_name)
        if key not in latest or r.timestamp > latest[key].timestamp:
            latest[key] = r
    return latest


def find_large_only(records: list[RunRecord]) -> list[tuple[RunRecord, RunRecord]]:
    """Returns [(small_record, large_record)] where small failed, large passed."""
    latest = latest_records(records)
    tasks = sorted({t for t, _ in latest}, key=_task_sort_key)
    pairs = []
    for t in tasks:
        small, large = latest.get((t, "small")), latest.get((t, "large"))
        if small and large and large.passed and not small.passed:
            pairs.append((small, large))
    return pairs


def _task_sort_key(task_id: str):
    m = re.search(r"(\d+)$", task_id)
    return (task_id.rsplit("/", 1)[0], int(m.group(1)) if m else 0)


# --------------------------------------------------------------------------
# Error capture: the stored score_reason is just "runtime error", so re-run
# the small model's code to get the actual traceback.
# --------------------------------------------------------------------------

def error_type_from(stderr: str, timed_out: bool, code: str) -> str:
    """Deterministic coarse error type -- no LLM needed for this part."""
    if not code.strip():
        return "empty_or_unextracted"
    if timed_out:
        return "timeout"
    last = next((ln for ln in reversed(stderr.strip().splitlines()) if ln.strip()), "")
    m = re.match(r"^(\w+(?:\.\w+)*)(?::|$)", last.strip())
    exc = m.group(1).split(".")[-1] if m else "unknown"
    if exc == "AssertionError":
        return "wrong_answer"  # a HumanEval test assertion failed
    if exc in ("SyntaxError", "IndentationError", "TabError"):
        return "syntax_error"
    if exc in ("NameError", "ImportError", "ModuleNotFoundError"):
        return "missing_name_or_import"
    return f"exception:{exc}"


def capture_error(code: str, problem: Problem) -> tuple[str, str]:
    res = score_candidate(code, problem)
    stderr = res.sandbox.stderr or ""
    etype = error_type_from(stderr, res.sandbox.timed_out, code)
    if res.passed:
        # Run-to-run noise: it passes on re-execution (shouldn't happen for a
        # deterministic program, but flag it rather than hide it).
        etype = "passes_on_rerun"
    return etype, stderr[-MAX_TRACE_CHARS:]


# --------------------------------------------------------------------------
# LLM client
# --------------------------------------------------------------------------

class Judge:
    def __init__(self, base_url: str, model: str, api_key: str, timeout_s: float = 300):
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout_s = timeout_s

    def ask_json(self, system: str, user: str, retries: int = 2) -> dict:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        last_err = None
        for _ in range(retries + 1):
            try:
                resp = requests.post(self.url, json=payload, headers=self.headers, timeout=self.timeout_s)
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                return parse_json(text)
            except (requests.RequestException, KeyError, IndexError, ValueError) as e:
                last_err = e
        raise RuntimeError(f"judge call failed after {retries + 1} tries: {last_err}")


class ClaudeCodeJudge:
    """One plain model call through the Claude Code CLI in print mode, billed to
    the user's Claude plan rather than an API account.

    Everything agentic is switched off: no tools, no MCP servers (without
    --strict-mcp-config every call carries the user's MCP tool definitions,
    ~100k tokens), our own system prompt, no saved session, an empty working
    folder. Prompts travel by file and stdin, never as arguments: on Windows
    claude.cmd runs through cmd.exe, which mangles < > & | ^ %.
    """

    def __init__(self, model: str, effort: str | None = None, timeout_s: float = 600):
        self.model = model
        """Always the model passed to --model; never changed after init."""
        self.last_model = model
        """The model that actually produced the most recent reply."""
        self.effort = effort
        self.timeout_s = timeout_s
        self.command = shutil.which("claude.exe") or shutil.which("claude.cmd") or shutil.which("claude")
        if self.command is None:
            sys.exit("Claude Code is not installed or not on PATH (the 'claude' command).")

    def ask_json(self, system: str, user: str, retries: int = 2) -> dict:
        last_err = None
        for _ in range(retries + 1):
            try:
                return parse_json(self._call(system, user))
            except (RuntimeError, ValueError) as e:
                last_err = e
        raise RuntimeError(f"Claude Code call failed after {retries + 1} tries: {last_err}")

    def _call(self, system: str, user: str) -> str:
        with tempfile.TemporaryDirectory(prefix="judge_") as work:
            system_file = Path(work) / "system.txt"
            system_file.write_text(system, encoding="utf-8")
            cmd = [
                self.command, "-p",
                "--model", self.model,
                "--output-format", "json",
                "--system-prompt-file", str(system_file),
                "--tools", "",
                "--strict-mcp-config",
                "--no-session-persistence",
            ]
            if self.effort:
                cmd += ["--effort", self.effort]
            # Claude Code prefers ANTHROPIC_API_KEY over the user's login if it is
            # set; drop it so this provider always uses the Claude plan.
            env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
            try:
                result = subprocess.run(
                    cmd, input=user, cwd=work, capture_output=True, text=True,
                    encoding="utf-8", timeout=self.timeout_s, env=env,
                )
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"Claude Code took longer than {self.timeout_s:g}s") from None

        if result.returncode != 0 and not result.stdout.strip():
            raise RuntimeError(f"Claude Code exited {result.returncode}: {result.stderr.strip()[:500]}")
        try:
            reply = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"unreadable Claude Code output: {result.stdout[:300]!r}") from None
        if reply.get("is_error"):
            raise RuntimeError(f"Claude Code error: {reply.get('result') or reply.get('subtype')}")
        # Record which model actually wrote the answer, for reproducibility.
        # modelUsage can also list small side calls the CLI makes on its own
        # (e.g. Haiku), so take the model with the most output tokens -- and
        # never feed this back into --model.
        usage = reply.get("modelUsage") or {}
        if usage:
            self.last_model = max(usage, key=lambda m: usage[m].get("outputTokens", 0))
        return reply["result"]


def parse_json(text: str) -> dict:
    """Accepts bare JSON or JSON inside a ```json fence / surrounding prose."""
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def _clip(s: str, n: int = MAX_CODE_CHARS) -> str:
    return s if len(s) <= n else s[:n] + "\n# ... [truncated]"


# --------------------------------------------------------------------------
# Stage 1: describe (open coding)
# --------------------------------------------------------------------------

DESCRIBE_SYSTEM = """You are analyzing why a SMALL code model failed a Python \
programming problem that a LARGER model solved. Be concrete and specific to \
this problem; do not speculate beyond the evidence. Reply with ONLY a JSON object."""

DESCRIBE_TEMPLATE = """## Problem (the prompt both models saw)
```python
{prompt}
```

## Small model's code (FAILED)
```python
{small_code}
```

## Error when running the tests on the small model's code
Coarse type: {error_type}
```
{trace}
```

## Large model's code (PASSED)
```python
{large_code}
```

## Reference solution
```python
{canonical}
```

Return JSON with exactly these keys:
{{
  "what_went_wrong": "1-2 sentences: the specific mistake in the small model's code",
  "root_cause": "a short phrase (3-8 words) naming the underlying reason, e.g. 'ignored a condition stated in the docstring'",
  "key_difference_from_large": "1 sentence: what the large model got right that the small one did not",
  "predictable_from_prompt": "yes | no | partly -- could someone reading ONLY the problem prompt (no code) have predicted this problem is risky for a small model?",
  "prompt_risk_cue": "if yes/partly: which feature of the prompt signals risk (e.g. 'many interacting rules', 'unusual output format'); else empty string"
}}"""


def cmd_describe(args, judge: Judge) -> None:
    problems = {p.task_id: p for p in load_benchmark(args.benchmark, cache_dir=args.cache_dir)}
    pairs = find_large_only(read_records(args.results))
    print(f"Found {len(pairs)} large-only problems in {args.results}.")
    if args.limit:
        pairs = pairs[: args.limit]

    out_path = args.out_dir / "descriptions.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists() and not args.overwrite:
        done = {d["task_id"] for d in read_json_objects(out_path)}
        if done:
            print(f"Resuming: {len(done)} already described (use --overwrite to redo).")
    elif out_path.exists():
        out_path.unlink()

    for i, (small, large) in enumerate(pairs, 1):
        if small.task_id in done:
            continue
        problem = problems[small.task_id]
        error_type, trace = capture_error(small.extracted_code, problem)
        user = DESCRIBE_TEMPLATE.format(
            prompt=_clip(problem.prompt),
            small_code=_clip(small.extracted_code or small.raw_response or "(empty)"),
            error_type=error_type,
            trace=trace or "(no stderr captured)",
            large_code=_clip(large.extracted_code),
            canonical=_clip(problem.prompt + problem.canonical_solution),
        )
        try:
            reply = judge.ask_json(DESCRIBE_SYSTEM, user)
        except RuntimeError as e:
            print(f"[{i}/{len(pairs)}] {small.task_id}: SKIPPED ({e})", file=sys.stderr)
            continue
        row = {
            "task_id": small.task_id,
            "error_type": error_type,
            "error_tail": trace.strip().splitlines()[-1] if trace.strip() else "",
            **{k: reply.get(k, "") for k in (
                "what_went_wrong", "root_cause", "key_difference_from_large",
                "predictable_from_prompt", "prompt_risk_cue",
            )},
            "judge_model": getattr(judge, "last_model", judge.model),
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i}/{len(pairs)}] {small.task_id}: {error_type} | {row['root_cause']}")

    print(f"\nWrote {out_path}. Read through it before running `propose`.")


# --------------------------------------------------------------------------
# Stage 2: propose categories
# --------------------------------------------------------------------------

PROPOSE_SYSTEM = """You are building a failure taxonomy for a research project \
on routing coding problems between a small and a large model. Reply with ONLY \
a JSON object."""

PROPOSE_TEMPLATE = """Below are descriptions of {n} problems a small code model \
failed but a large model solved. Group them into a taxonomy of ROOT CAUSES.

Rules:
- Between {min_k} and {max_k} categories, plus one "other" category.
- Categories must be mutually exclusive: each problem fits exactly one best.
- Categorize by WHY the model failed (the cognitive/skill gap), not by the \
Python exception type.
- Each category should cover at least 3 problems; merge smaller ones.
- Give each a snake_case name, a one-sentence definition precise enough that \
two people would assign the same problems to it, and the task_ids it covers.

Descriptions:
{items}

Return JSON:
{{
  "categories": [
    {{"name": "snake_case_name", "definition": "...", "task_ids": ["HumanEval/..."]}}
  ],
  "notes": "anything ambiguous or problems that were hard to place"
}}"""


def _load_descriptions(out_dir: Path) -> list[dict]:
    path = out_dir / "descriptions.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found -- run `describe` first.")
    return read_json_objects(path)


def read_json_objects(path: Path) -> list[dict]:
    """Read a file of JSON objects: one per line (JSONL), or the same objects
    pretty-printed across several lines (which some editors do on save), or a
    single JSON array of them."""
    text = path.read_text(encoding="utf-8-sig").strip()
    if text.startswith("["):
        return json.loads(text)
    decoder, objs, i = json.JSONDecoder(), [], 0
    while i < len(text):
        obj, end = decoder.raw_decode(text, i)
        objs.append(obj)
        i = end
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
    return objs


def cmd_propose(args, judge: Judge) -> None:
    descs = _load_descriptions(args.out_dir)
    items = "\n".join(
        f"- {d['task_id']} [{d['error_type']}]: {d['what_went_wrong']} (root cause: {d['root_cause']})"
        for d in descs
    )
    reply = judge.ask_json(
        PROPOSE_SYSTEM,
        PROPOSE_TEMPLATE.format(n=len(descs), min_k=args.min_categories, max_k=args.max_categories, items=items),
    )
    out_path = args.out_dir / "categories.json"
    if out_path.exists() and not args.overwrite:
        out_path = args.out_dir / "categories.proposed.json"
        print(f"categories.json exists (maybe hand-edited); writing to {out_path.name} instead.")
    reply["_meta"] = {
        "judge_model": getattr(judge, "last_model", judge.model),
        "status": "LLM PROPOSAL -- review, rename, merge or split by hand before `label`.",
    }
    out_path.write_text(json.dumps(reply, indent=2), encoding="utf-8")

    print(f"Proposed {len(reply.get('categories', []))} categories -> {out_path}\n")
    for c in reply.get("categories", []):
        print(f"  {c['name']} ({len(c.get('task_ids', []))}): {c['definition']}")
    if reply.get("notes"):
        print(f"\nNotes: {reply['notes']}")


# --------------------------------------------------------------------------
# Stage 3: label against the fixed taxonomy
# --------------------------------------------------------------------------

LABEL_SYSTEM = """You assign coding-model failures to categories of a fixed \
taxonomy. Use only the category names given. Reply with ONLY a JSON object."""

LABEL_TEMPLATE = """Taxonomy:
{taxonomy}

Problem prompt (what the small model was asked to do):
```python
{problem_prompt}
```

Failure to classify ({task_id}, error type: {error_type}):
- What went wrong: {what_went_wrong}
- Root cause: {root_cause}
- What the large model did differently: {key_difference_from_large}

Small model's code:
```python
{small_code}
```

Return JSON:
{{
  "category": "one name from the taxonomy",
  "runner_up": "second-best name, or empty string",
  "confidence": "high | medium | low",
  "rationale": "one sentence"
}}"""


def cmd_label(args, judge: Judge) -> None:
    descs = _load_descriptions(args.out_dir)
    cat_path = args.out_dir / "categories.json"
    if not cat_path.exists():
        sys.exit(f"{cat_path} not found -- run `propose` and review it first.")
    spec = read_json_objects(cat_path)[0]
    cats = spec["categories"]
    names = {c["name"] for c in cats} | {"other"}
    parent_of = {c["name"]: c.get("parent", c["name"]) for c in cats}
    parent_of.setdefault("other", "other")
    # The LLM's draft placement from `propose` (if kept), to show what moved.
    proposed_of = {
        t: c["name"] for c in cats for t in c.get("proposed_task_ids", c.get("task_ids", []))
    }
    taxonomy = "\n".join(f"- {c['name']}: {c['definition']}" for c in cats)
    if "other" not in {c["name"] for c in cats}:
        taxonomy += "\n- other: does not fit any category above"
    if spec.get("decision_rules"):
        taxonomy += "\n\nDecision rules:\n" + "\n".join(f"- {r}" for r in spec["decision_rules"])

    problems = {p.task_id: p for p in load_benchmark(args.benchmark, cache_dir=args.cache_dir)}
    latest = latest_records(read_records(args.results))
    rows = []
    for i, d in enumerate(descs, 1):
        small = latest[(d["task_id"], "small")]
        try:
            reply = judge.ask_json(LABEL_SYSTEM, LABEL_TEMPLATE.format(
                taxonomy=taxonomy, small_code=_clip(small.extracted_code),
                problem_prompt=_clip(problems[d["task_id"]].prompt), **d,
            ))
        except RuntimeError as e:
            print(f"[{i}/{len(descs)}] {d['task_id']}: SKIPPED ({e})", file=sys.stderr)
            continue
        cat = reply.get("category", "")
        if cat not in names:
            print(f"  warning: {d['task_id']} got unknown category {cat!r}; marking 'other'")
            reply["rationale"] = f"[judge said {cat!r}] " + reply.get("rationale", "")
            cat = "other"
        rows.append({
            "task_id": d["task_id"],
            "error_type": d["error_type"],
            "llm_parent": parent_of.get(cat, cat),
            "llm_category": cat,
            "proposed_category": proposed_of.get(d["task_id"], ""),
            "llm_runner_up": reply.get("runner_up", ""),
            "llm_confidence": reply.get("confidence", ""),
            "llm_rationale": reply.get("rationale", ""),
            "what_went_wrong": d["what_went_wrong"],
            "predictable_from_prompt": d.get("predictable_from_prompt", ""),
            "prompt_risk_cue": d.get("prompt_risk_cue", ""),
            "judge_model": getattr(judge, "last_model", judge.model),
            "human_category": "",
            "notes": "",
        })
        print(f"[{i}/{len(descs)}] {d['task_id']}: {cat} ({reply.get('confidence', '?')})")

    if not rows:
        sys.exit("No problems were labeled (every judge call failed).")
    out_path = args.out_dir / "labels.csv"
    if out_path.exists() and not args.overwrite:
        out_path = args.out_dir / "labels.new.csv"
        print(f"labels.csv exists (maybe hand-checked); writing to {out_path.name} instead.")
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {out_path}. Fill in human_category to verify.\n")
    print("Counts by parent group, then category (LLM labels):")
    for parent, n in Counter(r["llm_parent"] for r in rows).most_common():
        print(f"  {parent:42s} {n:3d}")
        for name, m in Counter(r["llm_category"] for r in rows if r["llm_parent"] == parent).most_common():
            print(f"    {name:40s} {m:3d}")
    moved = [r for r in rows if r["proposed_category"] and r["proposed_category"] != r["llm_category"]]
    if moved:
        print(f"\nMoved from the propose-stage draft ({len(moved)}):")
        for r in moved:
            print(f"  {r['task_id']:15s} {r['proposed_category']} -> {r['llm_category']}")
    print("\nError types:")
    for name, n in Counter(r["error_type"] for r in rows).most_common():
        print(f"  {name:40s} {n:3d}")
    print("\nPredictable from prompt alone:")
    for name, n in Counter(r["predictable_from_prompt"] for r in rows).most_common():
        print(f"  {name or '(blank)':40s} {n:3d}")


# --------------------------------------------------------------------------
# Stage 4: summarize (no LLM) -- mark which problems are reliably large-only
# across ALL runs in the results file, and report counts both ways.
# --------------------------------------------------------------------------

def run_consistency(records: list[RunRecord]) -> dict[str, dict[str, tuple[int, int]]]:
    """{task_id: {model_name: (passes, runs)}} over every run with a real
    outcome (model-call failures excluded)."""
    out: dict[str, dict[str, list[int]]] = {}
    for r in records:
        if r.call_error:
            continue
        stats = out.setdefault(r.task_id, {}).setdefault(r.model_name, [0, 0])
        stats[0] += int(bool(r.passed))
        stats[1] += 1
    return {t: {m: (p, n) for m, (p, n) in per.items()} for t, per in out.items()}


def _print_counts(title: str, rows: list[dict], cat_key: str, parent_of: dict[str, str]) -> None:
    print(f"\n{title} ({len(rows)} problems):")
    for parent, n in Counter(parent_of.get(r[cat_key], r[cat_key]) for r in rows).most_common():
        print(f"  {parent:42s} {n:3d}  ({n / len(rows):.0%})")
        sub = Counter(r[cat_key] for r in rows if parent_of.get(r[cat_key], r[cat_key]) == parent)
        for name, m in sub.most_common():
            print(f"    {name:40s} {m:3d}")


def cmd_summarize(args, judge=None) -> None:
    path = args.out_dir / "labels.csv"
    if not path.exists():
        sys.exit(f"{path} not found -- run `label` first.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    cons = run_consistency(read_records(args.results))
    for r in rows:
        per = cons.get(r["task_id"], {})
        sp, sn = per.get("small", (0, 0))
        lp, ln = per.get("large", (0, 0))
        r["small_passes"] = f"{sp}/{sn}"
        r["large_passes"] = f"{lp}/{ln}"
        r["consistent_large_only"] = "yes" if (sn and ln and sp == 0 and lp == ln) else "no"
    new_cols = ("consistent_large_only", "small_passes", "large_passes")
    fields = [c for c in fields if c not in new_cols]
    at = fields.index("llm_category") + 1 if "llm_category" in fields else len(fields)
    fields[at:at] = list(new_cols)

    # Writes the same file back: every existing column (incl. human_category
    # and notes) is kept; only the three columns above are added/refreshed.
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    cat_path = args.out_dir / "categories.json"
    parent_of = {}
    if cat_path.exists():
        parent_of = {c["name"]: c.get("parent", c["name"]) for c in read_json_objects(cat_path)[0]["categories"]}

    runs = sorted({n for per in cons.values() for _, n in per.values()})
    consistent = [r for r in rows if r["consistent_large_only"] == "yes"]
    print(f"Runs per problem in {args.results}: {runs}")
    print(f"Consistent large-only (small failed every run, large passed every run): "
          f"{len(consistent)} of {len(rows)}")
    flaky = [r for r in rows if r["consistent_large_only"] == "no"]
    if flaky:
        print("Not consistent (kept in the file, excluded from the main counts):")
        for r in flaky:
            print(f"  {r['task_id']:15s} small {r['small_passes']}, large {r['large_passes']}  [{r['llm_category']}]")

    _print_counts("LLM categories, consistent problems (report these)", consistent, "llm_category", parent_of)
    _print_counts("LLM categories, all problems", rows, "llm_category", parent_of)

    human = [r for r in rows if r.get("human_category", "").strip()]
    if human:
        agree = sum(r["human_category"].strip() == r["llm_category"] for r in human)
        print(f"\nHuman check: {len(human)} labeled, LLM agrees on {agree} ({agree / len(human):.0%}).")
        _print_counts("Human categories (labeled rows)", human, "human_category", parent_of)
    print(f"\nUpdated {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["describe", "propose", "label", "summarize"])
    ap.add_argument("--provider", choices=["claude_code", "openai"], default="claude_code",
                    help="claude_code: the `claude` CLI on your Claude plan (default); "
                         "openai: any OpenAI-compatible endpoint (--base-url)")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                    help="claude_code only: reasoning effort (default: the CLI's own)")
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--benchmark", choices=BENCHMARKS, default="humaneval")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL"))
    ap.add_argument("--api-key-env", default="LLM_API_KEY",
                    help="name of the env var holding the API key (default LLM_API_KEY)")
    ap.add_argument("--limit", type=int, help="describe: only the first N problems (for testing)")
    ap.add_argument("--min-categories", type=int, default=4)
    ap.add_argument("--max-categories", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    if args.stage == "summarize":  # no LLM needed
        cmd_summarize(args)
        return
    if args.provider == "claude_code":
        judge = ClaudeCodeJudge(args.model or "sonnet", effort=args.effort)
    else:
        if not args.model:
            sys.exit("Set the judge model with --model or the LLM_MODEL env var.")
        judge = Judge(args.base_url, args.model, os.environ.get(args.api_key_env, "EMPTY"))
    {"describe": cmd_describe, "propose": cmd_propose, "label": cmd_label}[args.stage](args, judge)


if __name__ == "__main__":
    main()
