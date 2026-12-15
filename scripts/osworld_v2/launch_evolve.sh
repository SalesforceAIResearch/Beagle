#!/usr/bin/env bash
# Launch a beagle evolve (default) or evaluate (--evaluate) on OSWorld-V2, after checks.
#
#   scripts/osworld_v2/launch_evolve.sh <config> [--evaluate] [--resume] [--dry-run] [--pin]
#       [--env-file <path>]... [--vm-ledger <path>] [--launch-branch <branch>] [--python <path>]
#
# --python: the interpreter beagle runs under (default: <repo>/.venv/bin/python, else python3).
#
# Checks run in order; the first failure is the last line and a non-zero exit. Nothing starts a
# guest before the last step, and --dry-run stops before it.
#   A. env files     every --env-file is owner-only (mode 600) and is sourced; no value is printed
#   B. config        tracked by git and unmodified (the run is reproducible from a commit)
#   C. branch        --launch-branch: HEAD is reachable from that branch
#   D. pin           --pin: re-run from a detached worktree at HEAD (<repo>/../beagle-runs/<sha12>),
#                    so a later merge into this tree does not change the running code
#   E. preflight     python -m beagle.benchmarks.osworld_v2.preflight: hooks, options, guests
#                    (num_envs vs options.vm_cap and running neighbours; --vm-ledger), disk
#   F. plan          beagle <mode> --dry-run (config validation, tasks, the resolved hooks)
#   G. launch        nohup beagle <mode>; prints the pid and the log; records beagle_commit.txt
set -euo pipefail

fail() { echo "launch: $*" >&2; exit 1; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=""

CONFIG="" MODE="evolve" RESUME=0 DRY=0 PIN=0 LEDGER="" BRANCH=""
ENV_FILES=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[$i]}" in
        --evaluate) MODE="evaluate" ;;
        --resume) RESUME=1 ;;
        --dry-run) DRY=1 ;;
        --pin) PIN=1 ;;
        --env-file) i=$((i + 1)); [[ $i -lt ${#args[@]} ]] || fail "usage: --env-file <path>"; ENV_FILES+=("${args[$i]}") ;;
        --vm-ledger) i=$((i + 1)); [[ $i -lt ${#args[@]} ]] || fail "usage: --vm-ledger <path>"; LEDGER="${args[$i]}" ;;
        --launch-branch) i=$((i + 1)); [[ $i -lt ${#args[@]} ]] || fail "usage: --launch-branch <branch>"; BRANCH="${args[$i]}" ;;
        --python) i=$((i + 1)); [[ $i -lt ${#args[@]} ]] || fail "usage: --python <path>"; PY="${args[$i]}" ;;
        -*) fail "unknown flag ${args[$i]}" ;;
        *) [[ -z "$CONFIG" ]] || fail "one config only"; CONFIG="${args[$i]}" ;;
    esac
done
[[ -n "$CONFIG" ]] || fail "usage: scripts/osworld_v2/launch_evolve.sh <config> [--evaluate] [--resume] [--dry-run] [--pin] [--env-file <path>]... [--vm-ledger <path>] [--launch-branch <branch>] [--python <path>]"
if [[ -z "$PY" ]]; then
    PY="${ROOT}/.venv/bin/python"
    [[ -x "$PY" ]] || PY="$(command -v python3)" || fail "no python"
fi
[[ -x "$PY" ]] || fail "--python is not executable: $PY"
[[ "$CONFIG" == /* ]] || CONFIG="$PWD/$CONFIG"
[[ -f "$CONFIG" ]] || fail "config not found: $CONFIG"

# A. env files: credentials only; owner-only; sourced, never printed.
for f in "${ENV_FILES[@]}"; do
    [[ -f "$f" ]] || fail "env file not found: $f"
    mode="$(stat -c %a "$f")"
    [[ "$mode" == "600" || "$mode" == "400" ]] || fail "env file $f has mode $mode (want 600)"
    set -a
    # shellcheck disable=SC1090
    source "$f"
    set +a
    echo "env file: $(basename "$f") ($(grep -cE '^[[:space:]]*(export[[:space:]]+)?[A-Za-z_][A-Za-z0-9_]*=' "$f") variables)"
done
if [[ ${#ENV_FILES[@]} -eq 0 ]]; then
    echo "env file: none (credentials come from the current environment)"
fi

# B. config tracked and clean.
case "$CONFIG" in
    "$ROOT"/*) rel="${CONFIG#"$ROOT"/}" ;;
    *) fail "config must be inside $ROOT (tracked by git): $CONFIG" ;;
esac
git -C "$ROOT" ls-files --error-unmatch -- "$rel" >/dev/null 2>&1 || fail "config is not tracked by git: $rel"
[[ -z "$(git -C "$ROOT" status --porcelain -- "$rel")" ]] || fail "config has uncommitted changes: $rel"
echo "config: $rel"

# C. launch branch.
HEAD_SHA="$(git -C "$ROOT" rev-parse HEAD)"
if [[ -n "$BRANCH" ]]; then
    git -C "$ROOT" rev-parse --verify --quiet "refs/heads/$BRANCH" >/dev/null || fail "no local branch $BRANCH"
    git -C "$ROOT" merge-base --is-ancestor "$HEAD_SHA" "refs/heads/$BRANCH" \
        || fail "HEAD ${HEAD_SHA:0:12} is not on --launch-branch $BRANCH"
    echo "branch: HEAD ${HEAD_SHA:0:12} is on $BRANCH"
fi

# D. pin.
if [[ "$PIN" -eq 1 ]]; then
    [[ -z "$(git -C "$ROOT" status --porcelain)" ]] || fail "--pin needs a clean tree"
    if [[ "$(basename "$(dirname "$ROOT")")" == "beagle-runs" && "$(basename "$ROOT")" == "${HEAD_SHA:0:12}" ]]; then
        PIN_DIR="$ROOT"                                   # already running from the pin
    else
        PIN_DIR="$(cd "$ROOT/.." && pwd)/beagle-runs/${HEAD_SHA:0:12}"
    fi
    if [[ "$ROOT" != "$PIN_DIR" ]]; then
        if [[ ! -d "$PIN_DIR" ]]; then
            mkdir -p "$(dirname "$PIN_DIR")"
            git -C "$ROOT" worktree add --detach "$PIN_DIR" "$HEAD_SHA" >/dev/null || fail "cannot create the pin worktree"
        fi
        [[ "$(git -C "$PIN_DIR" rev-parse HEAD)" == "$HEAD_SHA" ]] || fail "pin worktree is not at ${HEAD_SHA:0:12}"
        pass=()
        for ((i = 0; i < ${#args[@]}; i++)); do
            case "${args[$i]}" in
                --python) i=$((i + 1)); continue ;;
            esac
            [[ "${args[$i]}" == "$CONFIG" || "${args[$i]}" == "${CONFIG#"$PWD"/}" ]] && continue
            pass+=("${args[$i]}")
        done
        echo "pin: re-running from ${PIN_DIR} (${HEAD_SHA:0:12})"
        exec bash "$PIN_DIR/scripts/osworld_v2/launch_evolve.sh" "$PIN_DIR/$rel" "${pass[@]}" --python "$PY"
    fi
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
where="$(cd / && "$PY" -c 'import beagle, os; print(os.path.realpath(beagle.__file__))')" || fail "beagle does not import"
case "$where" in
    "$(cd "$ROOT" && pwd -P)"/*) echo "beagle: $where (${HEAD_SHA:0:12})" ;;
    *) fail "beagle imports from outside $ROOT: $where" ;;
esac
[[ "$PIN" -eq 1 ]] || echo "pin: none (a merge into $ROOT changes the code of a running campaign)"

# E. preflight (no guest started).
pf=("$PY" -m beagle.benchmarks.osworld_v2.preflight "$CONFIG" --mode "$MODE" --launcher-pid $$)
[[ -z "$LEDGER" ]] || pf+=(--vm-ledger "$LEDGER")
out="$("${pf[@]}" 2>&1)" || { printf '%s\n' "$out"; fail "preflight refused"; }
printf '%s\n' "$out"

# F. plan.
plan=("$PY" -m beagle.cli "$MODE" --dry-run --config "$CONFIG")
[[ "$RESUME" -eq 0 ]] || [[ "$MODE" != "evaluate" ]] || plan+=(--resume)
"${plan[@]}" || fail "beagle $MODE --dry-run failed"
if [[ "$DRY" -eq 1 ]]; then
    echo "dry run: nothing launched"
    exit 0
fi

# G. launch.
RUN_DIR="$("$PY" -c '
import sys, yaml
from pathlib import Path
raw = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
run = raw.get("run") or {}
print(Path(str(run.get("dir") or ".")) / str(run.get("name") or "run"))' "$CONFIG")"
[[ "$RUN_DIR" == /* ]] || RUN_DIR="$ROOT/$RUN_DIR"
if [[ "$RESUME" -eq 0 && -d "$RUN_DIR" && -n "$(ls -A "$RUN_DIR" 2>/dev/null)" ]]; then
    fail "run dir is not empty (use --resume, or a new run.name): $RUN_DIR"
fi
mkdir -p "$RUN_DIR"
echo "$HEAD_SHA" > "$RUN_DIR/beagle_commit.txt"
cmd=("$PY" -m beagle.cli "$MODE" --config "$CONFIG")
[[ "$RESUME" -eq 0 ]] || [[ "$MODE" != "evaluate" ]] || cmd+=(--resume)
(cd "$ROOT" && nohup "${cmd[@]}" > "$RUN_DIR/launch.log" 2>&1 &
 echo "launched: pid $! log $RUN_DIR/launch.log")
