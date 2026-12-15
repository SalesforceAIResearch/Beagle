"""Classify mid-episode crashes that must stay unmeasured.

A screenshot that arrives as None, an evaluation that cannot reach its
browser, and a proxy 502 are infrastructure. They are not a task score.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def classify_episode_infra(error: BaseException, traceback_text: str = "") -> str | None:
    """Return a kind name, or None when the episode should keep a normal score."""
    name = type(error).__name__
    blob = f"{name}: {error}\n{traceback_text}"
    if name == "EvaluationInfrastructureError" or "EvaluationInfrastructureError" in blob:
        return "EvaluationInfrastructureError"
    if "ModelDowngrade" in blob or ("proxy_error:" in blob and "502" in blob):
        return "proxy-502"
    if "HTTP Error 502" in blob or "HTTP 502" in blob:
        return "proxy-502"
    if name == "TypeError" and "NoneType" in blob and "screenshot" in blob:
        return "screenshot-None"
    # PIL could not decode a screenshot the VM sent. Matched on the error's own
    # message only, so an unrelated error with image code in its traceback is
    # still an agent crash.
    message = str(error)
    if any(phrase in message for phrase in _IMAGE_DECODE_PHRASES):
        return "screenshot-decode"
    return None


_IMAGE_DECODE_PHRASES = (
    "broken data stream when reading image file",
    "image file is truncated",
    "cannot identify image file",
)


def infra_error(kind: str, error: BaseException) -> str:
    return f"INFRA: {kind}: {type(error).__name__}: {error}"


def write_infra_marker(directory: str, kind: str, error: BaseException) -> None:
    """Record the crash beside the episode. Does not write result.txt."""
    path = os.path.join(directory, "infra.json")
    payload = {"infra": True, "kind": kind, "error": infra_error(kind, error)}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.write("\n")


def write_agent_crash(directory: str, error: BaseException, traceback_text: str) -> None:
    """A non-infra exception is a measured zero plus a crash record."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "result.txt"), "w", encoding="utf-8") as handle:
        handle.write("0.0\n")
    tail = "\n".join((traceback_text or "").splitlines()[-40:])
    payload = {
        "error": f"{type(error).__name__}: {error}",
        "traceback_tail": tail,
    }
    with open(os.path.join(directory, "crash.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.write("\n")


def read_infra_error(folder: Path) -> str | None:
    path = Path(folder) / "infra.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "INFRA: unreadable infra.json"
    if not isinstance(payload, dict):
        return "INFRA: unreadable infra.json"
    text = str(payload.get("error") or "").strip()
    if text.startswith("INFRA:"):
        return text
    kind = str(payload.get("kind") or "infra")
    return f"INFRA: {kind}"


#: R61: the grader found no state cookie (its per-sample cache dir was removed mid-episode).
STATE_COOKIE_MISSING = "[GET_STATE_WITH_COOKIE] Cookie file not found"


def eval_log_infra(folder: Path) -> str | None:
    """An infra kind read from the episode's eval.log, else None."""
    try:
        text = (Path(folder) / "eval.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return "state-cookie-missing" if STATE_COOKIE_MISSING in text else None


def void_eval_log_infra(native: Path) -> dict[str, str]:
    """R61: every episode whose eval.log shows an infra failure at grading becomes infra: an
    infra.json (kind) is written and result.txt is moved aside to result.txt.void, so no score
    is read from it. sample -> kind."""
    from beagle.benchmarks.osworld_v2 import zero_table as zt
    voided: dict[str, str] = {}
    for sample, folder in zt._samples(Path(native)).items():
        kind = eval_log_infra(folder)
        if not kind or (folder / "infra.json").is_file():
            continue
        void_eval_log_infra_one(folder, kind)
        voided[sample] = kind
    return voided


def void_eval_log_infra_one(folder: Path, kind: str) -> None:
    """infra.json (kind) and result.txt -> result.txt.void for one episode dir."""
    folder = Path(folder)
    payload = {"infra": True, "kind": kind,
               "error": f"INFRA: {kind}: grader could not read the sample's state cookie"}
    (folder / "infra.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    result = folder / "result.txt"
    if result.is_file():
        result.rename(folder / "result.txt.void")


#: R69 (display only): a CDP connection failure at setup followed by a command /
#: connection failure during the run. It does not separate failed episodes (39% vs 40% full), so it
#: is reported next to a score and NEVER voids one.
VM_CONNECTION_SETUP = "BrowserType.connect_over_cdp"
VM_CONNECTION_RUN = ("Failed to execute command", "Connection aborted")


def display_signals(folder: Path) -> list[str]:
    """Display-only kinds read from the episode's eval.log (never used to void a score)."""
    try:
        lines = (Path(folder) / "eval.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    seen_setup = False
    for line in lines:
        if " ERROR " not in line and "ERROR" not in line.split("]")[0]:
            continue
        if VM_CONNECTION_SETUP in line:
            seen_setup = True
        elif seen_setup and any(p in line for p in VM_CONNECTION_RUN):
            return ["vm-connection"]
    return []
