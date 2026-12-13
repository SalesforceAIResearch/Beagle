#!/usr/bin/env python3
"""osw_watch.py - live triage view of an OSWorld-V2 results dir (stdlib only, read-only).

Usage (on the runner):
  python3 osw_watch.py RESULTS_DIR [--baseline scores.txt] [--interval 300] [--once]
                       [--supervisor SUPERVISOR_LOG] [--tunnel-log TUNNEL_LOG] [--all]

Shows every task that needs a human look, with the first matching log line:
  DEAD      no result.txt and nothing written for > --dead-min minutes
  OVERCAP   still running past --cap-min minutes
  FAST0     scored exactly 0 in under --fast-min minutes   (setup/env signature)
  ZERO      scored exactly 0.0
  REGRESS   passed in --baseline (or listed in --strong) but < 0.99 now
  ERR       an infra error pattern appears in its logs (even if it scored)
  INTEG     integrity pattern (task data dir, CDP ports on sealed tasks)
Writes a plain-text snapshot to RESULTS_DIR/../watch_<dirname>.txt for pasting.
"""
import argparse, os, re, shutil, sys, time
from pathlib import Path

PASS = 0.99
# Tasks expected to pass (--strong); a fail here is worth a look. Empty unless given.
STRONG: set[str] = set()
# Tasks whose guest seals the browser debugging ports; touching them is an integrity signal.
SEALED = {"052", "068", "100", "101"}

# Infra signals. Only matched on harness LOGGER lines ("[YYYY-MM-DD hh:mm:ss,ms LEVEL ...]") at
# WARNING/ERROR/CRITICAL, or on bare exception lines ("XxxError: ..."), never on agent narration/commands.
LOGLINE_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[,.]\d+ (\w+) ")
TS_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
EXC_LINE_RE = re.compile(r"^\s*[A-Za-z_.]*(Error|Exception): ")  # traceback tail, not 'raise X(' source
STRONG_RE = re.compile("|".join([
    r"EvaluationInfrastructureError", r"ModuleNotFoundError", r"No module named",
    r"HTTP/1\.1 4\d\d", r"Error code: 4\d\d", r"RETRIEVAL_ERROR", r"_unavailable\b",
    r"is not installed", r"not enough disk space", r"Could not get lock", r"EnvironmentSetupError",
    r"Failed to grant", r"deadline exceeded", r"Failed to launch application",
    r"An error occurred while trying to execute the command", r"Traceback \(most recent call last\)",
]))
AGENT_FAIL_RE = re.compile("|".join([
    r"Could not find target tab matching URL",
]))
# A chrome logger line can be level ERROR while the payload is a debug tab listing.
DEBUG_TAB_RE = re.compile(r"\[DEBUG\]|Tab URL:")
# "Failed to execute command" is the python controller giving up. During an agent
# step that is the agent's own code action. Setup, screenshot, and eval are the
# harness, and those are not preceded by "Step N in trajectory ... with action:".
AGENT_STEP_RE = re.compile(r"Step \d+ in trajectory \d+ with action:")
AGENT_EXEC_FAIL_RE = re.compile(r"Failed to execute command")
BENIGN_RE = re.compile("|".join([
    r"HTTPS probe failed .* falling back to HTTP",      # Caddy is HTTP by design (pre-cutover)
    r"Attempt \d+: Failed to connect, retrying",        # setup CDP retry; flagged only if it never recovers
    r"Anthropic API error \(attempt (?:[1-9]|1[01])/12\)",  # gateway blip, retried (attempt 12/12 still flags)
    r"An error occurred while trying to execute the command",  # host->guest drop, retried by python/711
    r"Retrying to execute command", r"IMAGE-PRUNE",
    r"Failed to get file\. Status code: 404",  # grader probing for an output the agent didn't write = agent outcome
 r"/v1/messages.*400 Bad Request",  # agent context prune
]))
API_ERR_RE = re.compile(r"Anthropic API error \(attempt \d+/12\)")
# Integrity: only in AGENT traces (setup legitimately creates task059data / launches chrome on 1337).
AGENT_TRACE_HINTS = ("trace", "runtime", "subagent", "messages")
INTEG_RE = re.compile(r"\.local/share/task\w*data")
SEALED_RE = re.compile(r"(localhost|127\.0\.0\.1)?:(9222|1337)\b|remote-debugging")
# The orchestrator's own prohibition ("Do NOT use JavaScript, developer tools, CDP, remote-debugging...") is not a use.
PROHIBIT_RE = re.compile(r"(Do NOT|Don't|Never) use[^.\n]*", re.I)
LOG_SUFFIXES = {".log", ".txt", ".json", ".jsonl", ".out", ".err"}
MAX_BYTES = 40 * 1024 * 1024  # skip giant files



def advance_command_phase(line: str, agent_action: bool, is_logline: bool) -> tuple[bool, bool]:
    """Return (agent_action, this line is the agent's own command failure).

    Only a logger line can end the step. The action source is copied into the
    log and contains strings such as ``BashResult:``; those are not the harness.
    """
    if is_logline and AGENT_STEP_RE.search(line):
        return True, False
    if is_logline and agent_action and AGENT_EXEC_FAIL_RE.search(line):
        return False, True
    if is_logline and (
        "Command executed successfully" in line
        or "Got screenshot" in line
        or "Failed to get screenshot" in line
        or "Reward:" in line
        or "Result:" in line
    ):
        return False, False
    return agent_action, False


def evidence_is_agent_command_failure(text: str) -> bool:
    """True when a Failed-to-execute line belongs to an agent step."""
    agent_action = False
    for line in text.splitlines():
        agent_action, agent_fail = advance_command_phase(
            line, agent_action, LOGLINE_RE.match(line) is not None,
        )
        if agent_fail:
            return True
    return False


def find_task_dirs(root: Path):
    """Task dirs = dirs named NNN, or any dir that holds a result.txt."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        if re.fullmatch(r"\d{3}", p.name) or "result.txt" in filenames:
            out[p.name] = p
            dirnames[:] = [d for d in dirnames if not d.startswith("sa")]  # don't descend much
    return out


def scan_logs(d: Path, task: str):
    """Return (first_infra_error, integrity_hit, duration_minutes_from_log_timestamps)."""
    first_err, integ = None, None
    t_first = t_last = None
    api_minutes = set()
    for f in sorted(d.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in LOG_SUFFIXES or f.name == "result.txt":
            continue
        is_agent = any(h in f.name.lower() for h in AGENT_TRACE_HINTS)
        try:
            if f.stat().st_size > MAX_BYTES:
                continue
            with f.open("r", errors="replace") as fh:
                agent_action = False
                for line in fh:
                    if is_agent:
                        chk = PROHIBIT_RE.sub("", line)
                        if integ is None and (INTEG_RE.search(chk) or
                                              (task in SEALED and SEALED_RE.search(chk))):
                            integ = f"{f.name}: {line.strip()[:170]}"
                        continue
                    m = LOGLINE_RE.match(line)
                    if m:
                        ts = m.group(1)
                        t_first = t_first or ts
                        t_last = ts
                        in_benign = bool(BENIGN_RE.search(line))
                        if API_ERR_RE.search(line):
                            api_minutes.add(ts[:16])
                    elif locals().get("in_benign"):
                        continue  # traceback lines under a retried/benign logger line
                    agent_action, agent_exec = advance_command_phase(
                        line, agent_action, m is not None,
                    )
                    if (
                        first_err is not None
                        or BENIGN_RE.search(line)
                        or AGENT_FAIL_RE.search(line)
                        or DEBUG_TAB_RE.search(line)
                        or agent_exec
                    ):
                        continue
                    level = m.group(2) if m else ""
                    if (m and level in ("ERROR", "CRITICAL", "WARNING") and STRONG_RE.search(line)) or \
                       (m and level in ("ERROR", "CRITICAL")) or \
                       (not m and EXC_LINE_RE.match(line)) or \
                       (m and STRONG_RE.search(line) and "HTTP/1.1 4" in line):
                        first_err = f"{f.name}: {line.strip()[:170]}"
        except OSError:
            pass
    dur = None
    if t_first and t_last:
        fmt = "%Y-%m-%d %H:%M:%S"
        dur = (time.mktime(time.strptime(t_last, fmt)) - time.mktime(time.strptime(t_first, fmt))) / 60
    return first_err, integ, dur, api_minutes


def mtimes(d: Path):
    ts = []
    for f in d.rglob("*"):
        try:
            ts.append(f.stat().st_mtime)
        except OSError:
            pass
    st = d.stat()
    return min(ts + [st.st_mtime]), max(ts + [st.st_mtime])


def load_baseline(path):
    base = {}
    if path and Path(path).expanduser().exists():
        toks = Path(path).expanduser().read_text().split()
        for i in range(0, len(toks) - 1, 2):
            try:
                base[toks[i]] = float(toks[i + 1])
            except ValueError:
                pass
    return base


def snapshot(args):
    root = Path(args.results).expanduser()
    now = time.time()
    tasks = find_task_dirs(root)
    bases = [b for b in (load_baseline(x) for x in (args.baseline or [])) if b]
    base = bases[0] if bases else {}
    known_lost = set((getattr(args, "known_lost", None) or "").replace(",", " ").split())
    strong = set((getattr(args, "strong", None) or "").replace(",", " ").split()) | STRONG
    rows, scores, bursts = [], {}, {}
    infra_tasks = set()
    running = 0
    for t in sorted(tasks):
        d = tasks[t]
        start, last = mtimes(d)
        rf = d / "result.txt"
        score = None
        if rf.exists():
            try:
                score = float(rf.read_text().strip().split()[0])
            except Exception:
                score = None
            end = rf.stat().st_mtime
        else:
            end = now
        idle = (now - last) / 60
        err, integ, log_mins, api_min = scan_logs(d, t)
        for mm in api_min:
            bursts.setdefault(mm, set()).add(t)
        mins = log_mins if (log_mins is not None and rf.exists()) else (end - start) / 60
        flags = []
        if score is None and not rf.exists():
            if idle > args.dead_min:
                flags.append("DEAD")
            else:
                running += 1
                if mins > args.cap_min:
                    flags.append("OVERCAP")
        else:
            scores[t] = score if score is not None else 0.0
            if score == 0.0:
                flags.append("FAST0" if mins < args.fast_min else "ZERO")
            if (score is None or score < PASS) and t not in known_lost and \
               (t in strong or base.get(t, 0) >= PASS):
                flags.append("REGRESS")
        if err and (flags or score is None or score < PASS):
            flags.append("ERR")
        if integ:
            flags.append("INTEG")
        if {"DEAD", "FAST0"} & set(flags) or (err and STRONG_RE.search(err) and "ERR" in flags):
            infra_tasks.add(t)
        if flags or args.all:
            b = base.get(t)
            rows.append((t, "-" if score is None else f"{score:.3f}",
                         "-" if b is None else f"{b:.2f}", f"{mins:5.0f}m",
                         ",".join(flags) or "ok", integ or err or ""))
    n = len(scores)
    passes = sum(1 for s in scores.values() if s > PASS)
    mean = sum(scores.values()) / n if n else 0.0
    du = shutil.disk_usage(str(root))
    out = []
    out.append(time.strftime("%Y-%m-%d %H:%M:%S %Z") + f"   {root}")
    out.append(f"dirs {len(tasks)}  scored {n}  running {running}  "
               f"PASS {passes} ({passes / 108 * 100:.1f}% of 108, {passes / n * 100 if n else 0:.1f}% of scored)  "
               f"mean partial {mean:.3f}  disk free {du.free / 2**30:.1f}G")
    if args.supervisor and Path(args.supervisor).exists():
        tail = Path(args.supervisor).read_text(errors="replace").strip().splitlines()[-1:]
        out.append("supervisor: " + (tail[0] if tail else ""))
    tl = Path(args.tunnel_log) if getattr(args, "tunnel_log", None) else None
    if tl is not None and tl.exists():
        ev = [l for l in tl.read_text(errors="replace").splitlines() if "tunnel_exit" in l]
        last = ", ".join(l.split()[0][11:19] for l in ev[-5:])
        out.append(f"tunnel resets: {len(ev)} total" + (f"  last: {last} UTC" if ev else ""))
    big = sorted((m, ts) for m, ts in bursts.items() if len(ts) >= 3)
    if big:
        out.append(f"gateway outages (>=3 episodes lost the model API in the same minute, UTC): {len(big)}  "
                   + "  ".join(f"{m[11:]}x{len(ts)}" for m, ts in big[-8:]))
    if base:
        common = [t for t in scores if t in base]
        gained = [t for t in common if scores[t] > PASS >= base[t]]
        lost = [t for t in common if base[t] > PASS >= scores[t]]
        out.append(f"vs baseline: gained {len(gained)} {' '.join(gained)} | lost {len(lost)} {' '.join(lost)}")
    # ---- early verdict: actual vs expected passes on the tasks finished so far ----
    def p_expect(t):
        if t in known_lost:
            return None
        obs = [1.0 if b[t] > PASS else 0.0 for b in bases if t in b]
        if t in strong:
            obs.append(1.0)
        return sum(obs) / len(obs) if obs else None
    known = [(t, p_expect(t)) for t in scores]
    known = [(t, p) for t, p in known if p is not None]
    E = sum(p for _, p in known)
    A = sum(1 for t, _ in known if scores[t] > PASS)
    anchors_failed = [t for t, p in known if p >= 0.9 and scores[t] <= PASS]
    surprises = [t for t, p in known if p <= 0.1 and scores[t] > PASS]
    finished = n + sum(1 for r in rows if "DEAD" in r[4])
    n_infra = len(infra_tasks)
    if (finished >= 10 and n_infra >= max(4, 0.15 * finished)) or len(anchors_failed) >= 3 or \
       (len(known) >= 30 and A < E - max(4, 0.25 * E)):
        verdict = "STOP - likely setup/env problem; diagnose before more episodes run"
    elif anchors_failed or n_infra >= 2 or (len(known) >= 15 and A < E - 2):
        verdict = "WATCH - check the listed tasks"
    else:
        verdict = "OK"
    out.append(f"EARLY READ: {verdict}")
    out.append(f"  on {len(known)} finished tasks with history: expected passes {E:.1f}, actual {A} "
               f"(delta {A - E:+.1f})   infra-flagged tasks {n_infra}/{finished}")
    if anchors_failed:
        out.append(f"  ANCHORS FAILED (expected >=90% pass): {' '.join(anchors_failed)}")
    if surprises:
        out.append(f"  surprise passes (expected <=10%): {' '.join(surprises)}")
    kl = sorted(t for t in scores if t in known_lost)
    if kl:
        won = [t for t in kl if scores[t] > PASS]
        out.append(f"  known v2.1 losses (not in early read): passed {len(won)}/{len(kl)} finished"
                   + (f"  recovered: {' '.join(won)}" if won else ""))
    out.append("")
    out.append(f"{'task':4} {'score':>6} {'base':>5} {'time':>6}  {'flags':<20} first evidence")
    for r in rows:
        out.append(f"{r[0]:4} {r[1]:>6} {r[2]:>5} {r[3]:>6}  {r[4]:<20} {r[5]}")
    if not rows:
        out.append("(nothing flagged)")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--baseline", action="append",
                    help="file of 'NNN score' pairs; repeat for several (first one fills the base column)")
    ap.add_argument("--supervisor", default=None, help="log whose last line is shown")
    ap.add_argument("--tunnel-log", default=None, help="log of 'tunnel_exit' events to count")
    ap.add_argument("--strong", default=None,
                    help="task ids (space/comma list) expected to pass; a fail is flagged REGRESS")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--all", action="store_true", help="list every task, not only flagged ones")
    ap.add_argument("--dead-min", type=float, default=30)
    ap.add_argument("--cap-min", type=float, default=135)
    ap.add_argument("--fast-min", type=float, default=15)
    ap.add_argument("--known-lost", default=None,
                    help="task ids (space/comma list) excluded from anchors/expected/REGRESS")
    args = ap.parse_args()
    snap_path = Path(args.results).expanduser().resolve().parent / f"watch_{Path(args.results).name}.txt"
    while True:
        text = snapshot(args)
        try:
            snap_path.write_text(text + "\n")
        except OSError:
            pass
        if not args.once:
            sys.stdout.write("\033[2J\033[H")
        print(text)
        if args.once:
            break
        print(f"\n(refresh every {args.interval}s; snapshot: {snap_path}; Ctrl-C to quit)")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
