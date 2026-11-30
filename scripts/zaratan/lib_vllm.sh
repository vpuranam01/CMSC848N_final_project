# shellcheck shell=bash
# Shared helpers for the Zaratan Slurm scripts (smoke, run_baseline,
# serve_both_models, import_probe). Source it after `set -euo pipefail`:
#
#   source "$SCRATCH_DIR/risk-aware-router/scripts/zaratan/lib_vllm.sh"
#
# Use an absolute path. Inside a Slurm job $0 is slurmd's spooled copy of
# the script, not the repo file.
#
# What this fixes compared with the original run_baseline/smoke scripts:
#   * The old wait_for_server only polled /health. If vLLM crashed, the job
#     still burned the full 10 minutes and then reported "not healthy",
#     with nothing explaining why. wait_healthy now checks every 5 s that
#     the server process is still alive, reports its exit status if it
#     died, prints a heartbeat every minute (process state, CPU time, log
#     size, last log line) and, on timeout, makes Python dump every
#     thread's stack into the server log via SIGUSR1/faulthandler.
#   * The venv lives on scratch, which is slow for many small files:
#     `import torch` alone took 142 s on login-1. stage_venv extracts a
#     one-file tarball of the venv onto node-local disk, so tens of
#     thousands of .py/.so opens hit local disk instead of scratch.
#   * Compile/kernel caches (vLLM torch.compile, Triton, Inductor) go to
#     node-local disk too.
#   * Servers start in their own process group. On exit, error, scancel or
#     the time limit, the EXIT trap kills the whole group (API server +
#     engine-core children), so no orphaned GPU processes are left.

log() { echo "[$(date +%H:%M:%S) +${SECONDS}s] $*"; }

SERVER_PIDS=()
VLLM_PID=""
RESULT_FILES=()   # jobs append their output .jsonl files; summarised in the results email

zaratan_env() {
  SCRATCH_DIR="${SCRATCH_DIR:-/scratch/zt1/project/cmsc848n/user/$USER}"
  PROJECT_DIR="$SCRATCH_DIR/risk-aware-router"
  VENV_DIR="$SCRATCH_DIR/venvs/router"
  VENV_TAR="$SCRATCH_DIR/venvs/router.tar"

  export HF_HOME="$SCRATCH_DIR/hf_cache"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # no internet on compute nodes: fail fast, never hang on a fetch
  export PYTHONUNBUFFERED=1                         # Slurm .out/.err are files; don't let Python sit on output

  LOCAL_ROOT="${TMPDIR:-/tmp}/router_${SLURM_JOB_ID:-$$}"
  mkdir -p "$LOCAL_ROOT"
  export XDG_CACHE_HOME="$LOCAL_ROOT/cache"
  export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
  export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
  export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"

  module purge
  module load python/3.10.10
  unset PYTHONPATH  # the module points it at its own site-packages, which shadows the venv

  # Results email on exit (Slurm's own BEGIN/END/FAIL mails carry no results).
  # NOTIFY_EMAIL="" at submit time turns it off.
  NOTIFY_EMAIL="${NOTIFY_EMAIL-$USER@umd.edu}"
  JOB_OUT="$(readlink -f /proc/$$/fd/1 2>/dev/null || true)"

  trap _cleanup EXIT
  trap 'log "caught SIGTERM (scancel or time limit)"; exit 143' TERM
  trap 'exit 130' INT
}

_cleanup() {
  local rc=$?
  set +e
  local pid
  for pid in "${SERVER_PIDS[@]}"; do
    stop_vllm "$pid"
  done
  [[ -n "${LOCAL_ROOT:-}" && "$LOCAL_ROOT" == */router_* ]] && rm -rf "$LOCAL_ROOT"
  log "exit status $rc"
  _email_results "$rc"
}

_results_summary() {
  local f n pass errs
  for f in "${RESULT_FILES[@]}"; do
    if [[ -s "$f" ]]; then
      n=$(( $(wc -l < "$f") ))
      pass=$(grep -c '"passed": true' "$f")
      errs=$(( n - $(grep -c '"call_error": null' "$f") ))
      echo "  $f: $pass/$n passed, $errs model-call errors"
    else
      echo "  $f: missing or empty"
    fi
  done
}

# _email_results <exit status>: mails a short report if NOTIFY_EMAIL is set
# and the node has mail/mailx/sendmail. Never fails the job.
_email_results() {
  local rc="$1" status subject body mailer
  [[ -n "${NOTIFY_EMAIL:-}" ]] || return 0
  status=OK; (( rc == 0 )) || status="FAILED (exit $rc)"
  subject="[${SLURM_JOB_NAME:-job} ${SLURM_JOB_ID:-?}] $status after $(( SECONDS / 60 )) min"
  body="$(
    echo "Job ${SLURM_JOB_NAME:-?} ${SLURM_JOB_ID:-?} on $(hostname): $status, ran $(( SECONDS / 60 ))m$(( SECONDS % 60 ))s"
    echo "Project dir: ${PROJECT_DIR:-?}"
    echo
    if (( ${#RESULT_FILES[@]} )); then echo "Results:"; _results_summary; echo; fi
    if [[ -n "${JOB_OUT:-}" && -f "$JOB_OUT" ]]; then
      echo "Last 40 lines of $JOB_OUT:"; tail -n 40 "$JOB_OUT"
      local err="${JOB_OUT%.out}.err"
      if [[ "$err" != "$JOB_OUT" && -s "$err" ]]; then echo; echo "Last 20 lines of $err:"; tail -n 20 "$err"; fi
    fi
    true
  )"
  for mailer in mail mailx; do
    if command -v "$mailer" >/dev/null; then
      printf '%s\n' "$body" | timeout 60 "$mailer" -s "$subject" "$NOTIFY_EMAIL" \
        && log "results emailed to $NOTIFY_EMAIL" || log "WARNING: $mailer failed; no results email"
      return 0
    fi
  done
  if [[ -x /usr/sbin/sendmail ]]; then
    printf 'To: %s\nSubject: %s\n\n%s\n' "$NOTIFY_EMAIL" "$subject" "$body" | timeout 60 /usr/sbin/sendmail -t \
      && log "results emailed to $NOTIFY_EMAIL" || log "WARNING: sendmail failed; no results email"
    return 0
  fi
  log "WARNING: no mail/mailx/sendmail on $(hostname); no results email (Slurm's END/FAIL mail still comes)"
}

# Importing torch+vLLM from the scratch venv takes 400-950 s per process
# (job 24018278), so a job that can't stage the venv stops here instead of
# quietly running slow. ALLOW_SLOW_IMPORTS=1 overrides (debugging only).
_no_stage() {
  if [[ "${ALLOW_SLOW_IMPORTS:-0}" == 1 ]]; then
    log "WARNING: $1; ALLOW_SLOW_IMPORTS=1, so using the scratch venv (imports will take minutes)"
  else
    log "ERROR: $1. Refusing to import from scratch (400-950 s per process). Set ALLOW_SLOW_IMPORTS=1 to override."
    exit 1
  fi
}

# Sets $PY to the interpreter to use (staged copy if possible, else the
# scratch venv) and puts its bin/ first on PATH.
stage_venv() {
  PY="$VENV_DIR/bin/python"
  if [[ "${STAGE_VENV:-1}" != 1 ]]; then
    log "STAGE_VENV=0: using scratch venv $VENV_DIR"
  elif [[ ! -f "$VENV_TAR" ]]; then
    _no_stage "no $VENV_TAR (build it with setup_login_node.sh)"
  elif [[ -n "$(find "$VENV_DIR/lib/python3.10/site-packages" -maxdepth 1 -newer "$VENV_TAR" -print -quit)" ]]; then
    _no_stage "venv was modified after $VENV_TAR was made (stale tarball; re-run the packing block of setup_login_node.sh)"
  else
    local need_kb avail_kb
    need_kb=$(( $(stat -c %s "$VENV_TAR") / 1024 * 12 / 10 ))
    avail_kb=$(df -Pk "$LOCAL_ROOT" | awk 'NR==2 {print $4}')
    if (( avail_kb > need_kb )); then
      log "staging venv tarball ($(( need_kb / 1200 / 1024 )) GB) into $LOCAL_ROOT"
      tar -C "$LOCAL_ROOT" -xf "$VENV_TAR"
      PY="$LOCAL_ROOT/router/bin/python"
      log "staged"
    else
      _no_stage "only $(( avail_kb / 1024 / 1024 )) GB free in $LOCAL_ROOT, need ~$(( need_kb / 1024 / 1024 )) GB"
    fi
  fi
  # A venv is relocatable enough for `python -m ...`: Python finds
  # pyvenv.cfg next to the interpreter path it was invoked by. Don't use
  # bin/vllm etc. from the staged copy; their shebangs still point at
  # scratch.
  export VIRTUAL_ENV="${PY%/bin/python}"
  export PATH="$VIRTUAL_ENV/bin:$PATH"
  log "python: $PY ($("$PY" -c 'import sys; print(sys.prefix)'))"
}

# Checks that are cheap and need no GPU memory: GPU visibility and driver,
# local disk, model files complete offline, torch sees CUDA.
preflight() {
  log "host $(hostname)  job ${SLURM_JOB_ID:-none}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader \
      || log "WARNING: nvidia-smi failed"
  else
    log "no nvidia-smi on this node"
  fi
  log "local disk: $(df -h "$LOCAL_ROOT" | awk 'NR==2 {print $4 " free on " $6}')"
  log "checking model files (offline)"
  "$PY" "$PROJECT_DIR/scripts/zaratan/check_models.py" "$@"
  if [[ "${REQUIRE_CUDA:-1}" == 1 ]]; then
    log "importing torch + CUDA init"
    timeout 900 "$PY" -c '
import sys, time
t = time.monotonic()
import torch
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) imported in {time.monotonic() - t:.1f}s", flush=True)
if not torch.cuda.is_available():
    sys.exit("torch.cuda.is_available() is False: driver too old for this CUDA build, or no GPU visible")
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
'
  fi
}

# Runs `vllm serve` via a tiny launcher that times the import and registers
# a SIGUSR1 stack dump. Usage:
#   start_vllm <gpu index or -> <port> <logfile> <model> [extra vllm args...]
# Sets $VLLM_PID.
_VLLM_LAUNCHER='
import faulthandler, signal, sys, time
faulthandler.register(signal.SIGUSR1, all_threads=True)
t = time.monotonic()
print(f"[launcher] pid ok, python {sys.version.split()[0]}, prefix {sys.prefix}; importing vllm", flush=True)
from vllm.entrypoints.cli.main import main
print(f"[launcher] vllm CLI imported in {time.monotonic() - t:.1f}s", flush=True)
sys.argv[0] = "vllm"
main()
'
start_vllm() {
  local gpu="$1" port="$2" logf="$3" model="$4"
  shift 4
  log "starting vLLM: $model on port $port (GPU ${gpu}), log $logf, extra args: ${*:-none}"
  if [[ "$gpu" == "-" ]]; then
    setsid "$PY" -u -c "$_VLLM_LAUNCHER" serve "$model" --host 127.0.0.1 --port "$port" --api-key EMPTY "$@" \
      >"$logf" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$gpu" setsid "$PY" -u -c "$_VLLM_LAUNCHER" serve "$model" \
      --host 127.0.0.1 --port "$port" --api-key EMPTY "$@" >"$logf" 2>&1 &
  fi
  VLLM_PID=$!
  SERVER_PIDS+=("$VLLM_PID")
}

_dump_log() {
  echo "----- last 80 lines of $1 -----" >&2
  tail -n 80 "$1" >&2 || true
  echo "----- end of $1 -----" >&2
}

# wait_healthy <pid> <port> <logfile> [timeout_s=1200]
wait_healthy() {
  local pid="$1" port="$2" logf="$3" timeout="${4:-1200}"
  local start=$SECONDS next_beat=60 rc
  while :; do
    if curl -sf --max-time 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      log "port $port healthy after $(( SECONDS - start ))s"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      rc=0
      wait "$pid" || rc=$?
      log "vLLM (pid $pid) EXITED with status $rc before becoming healthy"
      (( rc > 128 )) && log "  (killed by signal $(( rc - 128 )); 9 usually means out of memory: check 'seff $SLURM_JOB_ID')"
      _dump_log "$logf"
      return 1
    fi
    if (( SECONDS - start >= timeout )); then
      log "port $port NOT healthy after ${timeout}s; asking Python to dump its stacks into $logf"
      kill -USR1 "$pid" 2>/dev/null || true
      sleep 3
      ps -o pid,stat,etime,time,rss,args --forest -g "$pid" | cut -c1-200 || true
      _dump_log "$logf"
      return 1
    fi
    if (( SECONDS - start >= next_beat )); then
      # STAT D = blocked on I/O (slow filesystem); R/S with CPU time growing = working.
      log "waiting on :$port $(( SECONDS - start ))s | $(ps -o stat=,time=,rss= -p "$pid" | xargs) (stat cputime rssKB)" \
          "| log $(stat -c %s "$logf")B | $(tail -n 1 "$logf" 2>/dev/null | cut -c1-150)"
      next_beat=$(( next_beat + 60 ))
    fi
    sleep 5
  done
}

# build_router_artifacts <tag> <records files, comma-separated>
# CPU only, seconds. Runs INSIDE the job with the cluster's own
# scikit-learn, so no pickle-version mismatch with a laptop-trained model.
# Merges whichever of the records files exist (e.g. the MBPP results if that
# job has finished by now), trains the group classifier if it's missing
# (CodeContests parquet must be in data/raw: compute nodes are offline),
# then the risk predictor and per-group thresholds (target $TARGET_RISK,
# default 0.2). Sets ROUTER_RECORDS, ROUTER_GC, ROUTER_RP, ROUTER_TH.
build_router_artifacts() {
  local tag="$1" f
  local -a files used=()
  IFS=, read -r -a files <<< "$2"
  ROUTER_RECORDS="data/results/${tag}_records.jsonl"
  ROUTER_GC=data/cache/group_classifier.joblib
  ROUTER_RP="data/cache/${tag}_risk_predictor.joblib"
  ROUTER_TH="data/cache/${tag}_thresholds.json"
  local ns nl
  for f in "${files[@]}"; do
    if [[ ! -s "$f" ]]; then log "records file $f not there (yet): leaving it out"; continue; fi
    # A baseline job still writing f has fewer large than small records
    # (one-file-per-model results have 0 of one kind and are fine).
    ns=$(grep -c '"model_name": "small"' "$f" || true)
    nl=$(grep -c '"model_name": "large"' "$f" || true)
    if (( ns > 0 && nl > 0 && ns != nl )); then
      log "records file $f looks unfinished (small $ns, large $nl): leaving it out"; continue
    fi
    used+=("$f")
  done
  (( ${#used[@]} )) || { log "none of the records files exist: $2"; return 1; }
  cat "${used[@]}" > "$ROUTER_RECORDS"
  log "router built from: ${used[*]} ($(( $(wc -l < "$ROUTER_RECORDS") )) records), target risk ${TARGET_RISK:-0.2}"
  if [[ ! -f "$ROUTER_GC" ]]; then
    log "no $ROUTER_GC: training it on CodeContests (data/raw)"
    "$PY" -m router.cli.train_group_classifier --cache-dir data/raw --model-out "$ROUTER_GC"
  fi
  "$PY" -m router.cli.train_risk_predictor --records "$ROUTER_RECORDS" --benchmark humaneval+mbpp \
      --group-classifier "$ROUTER_GC" --model-out "$ROUTER_RP" --report-out "${ROUTER_RP%.joblib}_report.json"
  "$PY" -m router.cli.calibrate_thresholds --records "$ROUTER_RECORDS" --benchmark humaneval+mbpp \
      --group-classifier "$ROUTER_GC" --risk-predictor "$ROUTER_RP" \
      --risk-predictor-report "${ROUTER_RP%.joblib}_report.json" --thresholds-out "$ROUTER_TH" \
      --target-risk "${TARGET_RISK:-0.2}"
}

# stop_vllm <pid>: TERM the process group, then KILL after 30 s.
stop_vllm() {
  local pid="$1" i
  kill -0 "$pid" 2>/dev/null || return 0
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for i in $(seq 1 30); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  log "stopped vLLM pid $pid"
}
