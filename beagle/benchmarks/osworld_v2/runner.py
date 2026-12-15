"""OSWorld-V2 driver copied into the beagle plugin.

Source: <OSWorld-V2 tree>/scripts/python/run_multienv_claude.py
source sha256: 20003d4df538995fce234b5692f90beebf38c2d5037ac171af3d92d8503a65d8
The frozen file is not modified. --repo-root puts that tree on sys.path.
"""

import sys
from pathlib import Path as _Path

def _bootstrap_repo_root() -> None:
    argv = sys.argv
    if "--repo-root" not in argv:
        return
    root = argv[argv.index("--repo-root") + 1]
    if root not in sys.path:
        sys.path.insert(0, root)

_bootstrap_repo_root()

import argparse
import datetime
import json
import logging
import os
import re
import shutil
import sys
import signal
import threading
import time
from typing import Any, Dict, List
from multiprocessing import Process, Manager, current_process
import lib_run_single
from lib_results_logger import log_task_error
from desktop_env.desktop_env import DesktopEnv
from mm_agents.anthropic import AnthropicAgent
from task_loader import load_task_config, resolve_task_json_path
try:
    from beagle.benchmarks.osworld_v2.skill_resolve import (
        resolve,
        skill_injection,
        write_skill_inject,
    )
except ImportError:  # python runner.py, not python -m
    from skill_resolve import resolve, skill_injection, write_skill_inject

# Same sample suffix darwinx strips in eval._base_task_id. The result directory
# keeps the full id (041__s0); the task config is the unsampled task.
_SAMPLE_SUFFIX_RE = re.compile(r"__s\d+$")


def _base_task_id(task_id: str) -> str:
    return _SAMPLE_SUFFIX_RE.sub("", task_id or "")


def _episode_cache_dir(cache_dir_base: str, task_id: str, example_id: str) -> str:
    """One directory per sample. The task config id stays the base id.

    ``DesktopEnv`` joins ``cache_dir_base`` with the config id, so 073__s0 and
    073__s1 would share ``cache/073`` (cookie files, downloads, GET_STATE).
    The grader and setup controller both read ``env.cache_dir``.
    """
    sample = example_id or ""
    if sample and sample != task_id:
        return os.path.join(cache_dir_base, sample)
    return os.path.join(cache_dir_base, task_id)


def _action_result_from(result: Any) -> dict:
    """Map the python controller's execute response onto one observation field."""
    if not isinstance(result, dict):
        return {"stdout": "", "stderr": "", "returncode": None, "timed_out": True}
    stdout = result.get("output")
    stderr = result.get("error")
    if not isinstance(stdout, str):
        stdout = "" if stdout is None else str(stdout)
    if not isinstance(stderr, str):
        stderr = "" if stderr is None else str(stderr)
    blob = f"{stderr} {result.get('message') or ''}".lower()
    return {
        "stdout": stdout,
        "stderr": stderr,
        "returncode": result.get("returncode"),
        "timed_out": "timeout" in blob or "timed out" in blob,
    }


class _PerSampleCacheEnv(DesktopEnv):
    """Keep the task id for config and CDP seal. Isolate the cache by sample."""

    sample_cache_id: str | None = None

    def _ensure_execute_capture(self) -> None:
        """Remember the return value desktop_env.step() otherwise discards."""
        controller = getattr(self, "controller", None)
        if controller is None or getattr(controller, "_beagle_execute_wrapped", False):
            return
        original = controller.execute_python_command
        host = self

        def wrapped(command: str):
            result = original(command)
            if not getattr(host, "_suppress_action_result", False):
                host._execute_seen = True
                host._action_result = _action_result_from(result)
            return result

        controller.execute_python_command = wrapped
        controller._beagle_execute_wrapped = True

    def _get_obs(self):
        obs = super()._get_obs()
        if getattr(self, "_suppress_action_result", False):
            obs["action_result"] = {}
        else:
            obs["action_result"] = dict(getattr(self, "_action_result", {}) or {})
        return obs

    def reset(self, **kwargs):
        self._action_result = {}
        self._execute_seen = False
        self._suppress_action_result = True
        obs = super().reset(**kwargs)
        self._suppress_action_result = False
        self._action_result = {}
        if isinstance(obs, dict):
            obs["action_result"] = {}
        return obs

    def step(self, action, pause=2):
        self._ensure_execute_capture()
        self._execute_seen = False
        self._action_result = {}
        obs, reward, done, info = super().step(action, pause)
        if not self._execute_seen and isinstance(obs, dict):
            obs["action_result"] = {}
            self._action_result = {}
        return obs, reward, done, info

    def _set_task_info(self, task_config: Any):
        super()._set_task_info(task_config)
        sample_id = getattr(self, "sample_cache_id", None) or ""
        self.cache_dir = _episode_cache_dir(self.cache_dir_base, self.task_id, sample_id)
        os.makedirs(self.cache_dir, exist_ok=True)
        # R61: the daily cache cleanup removes per-sample dirs by mtime; an existing dir keeps its
        # old mtime when its files are rewritten, so stamp it at episode start.
        try:
            os.utime(self.cache_dir, None)
        except OSError:
            pass
        logger.info(
            "per-sample cache %s (task config %s)",
            self.cache_dir,
            self.task_id,
        )


# Global variables for signal handling
active_environments = []
processes = []
is_terminating = False

# .env
from dotenv import load_dotenv
load_dotenv()


def _parse_volume_size(value: str) -> int:
    text = str(value).strip().lower()
    for suffix in ("gb", "g"):
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
            break
    try:
        size = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "volume size must be a positive integer in GB, e.g. 40 or 40G"
        ) from exc
    if size <= 0:
        raise argparse.ArgumentTypeError("volume size must be positive")
    return size


#  Logger Configs {{{ #
def config() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end evaluation on the benchmark"
    )

    # environment config
    parser.add_argument("--path_to_vm", type=str, default=None)
    parser.add_argument(
        "--headless", action="store_true", help="Run in headless machine"
    )
    parser.add_argument(
        "--action_space", type=str, default="claude_computer_use", help="Action type"
    )
    parser.add_argument(
        "--observation_type",
        choices=["screenshot", "a11y_tree", "screenshot_a11y_tree", "som"],
        default="a11y_tree",
        help="Observation type",
    )
    parser.add_argument(
        "--provider_name", type=str, default="aws", choices=["aws", "virtualbox", "vmware", "docker", "azure"], help="Provider name"
    )
    parser.add_argument(
        "--client_password", type=str, default="", help="Client password"
    )
    parser.add_argument(
        "--screen_width", type=int, default=1920, help="Screen width"
    )
    parser.add_argument(
        "--screen_height", type=int, default=1080, help="Screen height"
    )
    parser.add_argument("--sleep_after_execution", type=float, default=0.0)
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument(
        "--checkpoint_eval_mode",
        choices=["off", "inline"],
        default="off",
        help=(
            "Optional intermediate evaluation mode. 'off' preserves the historical "
            "single final evaluation behavior. 'inline' evaluates safe tasks at "
            "the steps listed in --checkpoint_steps without stopping the agent."
        ),
    )
    parser.add_argument(
        "--checkpoint_steps",
        type=str,
        default="",
        help=(
            "Comma-separated logical step numbers for optional checkpoint evals, "
            "for example '150'. The final max_steps evaluation is still written "
            "to result.txt as before.50,100,150"
        ),
    )
    parser.add_argument(
        "--trace_guest",
        dest="trace_guest",
        action="store_true",
        help="Trace Ubuntu guest resources, CPU, and network after each Claude action into trace.jsonl",
    )
    parser.add_argument(
        "--trace_guest_memory",
        dest="trace_guest",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--guest_trace_top_n",
        dest="guest_trace_top_n",
        type=int,
        default=30,
        help="Number of top RSS guest processes to record in trace.jsonl",
    )
    parser.add_argument(
        "--guest_memory_top_n",
        dest="guest_trace_top_n",
        type=int,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--guest_trace_timeout",
        dest="guest_trace_timeout",
        type=int,
        default=15,
        help="Timeout in seconds for one guest trace collection request",
    )
    parser.add_argument(
        "--guest_memory_trace_timeout",
        dest="guest_trace_timeout",
        type=int,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--preserve_problem_machine",
        action="store_true",
        help="Preserve the AWS machine for debugging when a task fails with a NoneType-related error",
    )
    parser.add_argument(
        "--enable_vnc",
        action="store_true",
        help="Enable VNC/noVNC when the task allows it. Disabled by default.",
    )
    parser.add_argument(
        "--enable_recording",
        action="store_true",
        help="Enable screen recording when the task allows it. Disabled by default.",
    )
    parser.add_argument(
        "--disable_vnc",
        dest="enable_vnc",
        action="store_false",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--disable_recording",
        dest="enable_recording",
        action="store_false",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )

    # agent config
    parser.add_argument("--max_trajectory_length", type=int, default=3)
    parser.add_argument(
        "--test_config_base_dir", type=str, default="evaluation_examples"
    )

    # lm config
    parser.add_argument("--model", type=str, default="claude-sonnet-4-5-20250929")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--max_tokens", type=int, default=3000)
    parser.add_argument("--stop_token", type=str, default=None)
    parser.add_argument("--api_provider", type=str, default="anthropic",
                       choices=["anthropic", "bedrock", "vertex"],
                       help="API provider: anthropic (default), bedrock, or vertex")
    parser.add_argument("--effort", type=str, default="max",
                       choices=["low", "medium", "high", "max"],
                       help="Effort level for Claude 4.7 adaptive thinking")

    # harness substrate. "baseline" is AnthropicAgent unchanged; "harness" is the same loop
    # decomposed into the C1-C9 component substrate. At seed workspace state the two emit
    # byte-identical request payloads (tests/harness_substrate/test_golden_payloads.py), so
    # selecting harness here is not itself a behavioral change.
    # "agentic" is a separate implementation with its own episode loop: subagents, a plan tool,
    # context compaction, a CDP browser and an adversarial finish gate. Unlike "harness" it is not
    # byte-equal to the baseline and is not meant to be -- it is a different design, evaluated
    # against the baseline rather than derived from it.
    parser.add_argument(
        "--agent", type=str, default="baseline",
        help="baseline, harness, agentic (alias of harness_agentic:HarnessAgent), "
             "or module:Class with reset() and predict(instruction, obs)"
    )
    parser.add_argument("--repo-root", type=str, default=None,
                        help="Frozen OSWorld tree to import. Parsed before the heavy imports.")
    parser.add_argument("--memory_enabled", type=str, default="off",
                        help="on/off. Sets MEMORY for the frozen harness. Not read from the environment.")
    parser.add_argument("--memory_dir", type=str, default="",
                        help="Memory store directory. Sets MEMORY_DIR when memory_enabled is on.")
    parser.add_argument("--thinking", type=str, default="off",
                        help="off/none/0 omits thinking; a digit is a token budget. Sets HARNESS_THINKING.")
    # Deliberately not defaulted from --max_steps. This agent runs a whole episode per predict()
    # call, so --max_steps 1 is the correct runner setting for it -- and inheriting that as a turn
    # budget would cap every episode at a single model turn.
    parser.add_argument(
        "--agentic_max_turns", type=int, default=200,
        help="Model turns per episode for --agent agentic. Independent of --max_steps, which for "
             "this agent bounds predict() calls (use 1) rather than turns"
    )
    parser.add_argument(
        "--agentic_wallclock_budget_s", type=float, default=12000.0,
        help="Per-episode wall-clock budget in seconds for --agent agentic"
    )
    parser.add_argument(
        "--stall_min", type=float, default=20.0,
        help="Stall watchdog: SIGTERM an EnvProcess whose episode dir has had no write for this "
             "many minutes (its handler grades the VM as it stands). 0 disables the idle rule"
    )
    parser.add_argument(
        "--stall_grace_s", type=float, default=600.0,
        help="Stall watchdog: SIGTERM an episode older than the wallclock budget + this. "
             "A negative value disables the age rule"
    )
    parser.add_argument(
        "--stall_eval_timeout_s", type=float, default=600.0,
        help="How long the SIGTERM handler waits for env.evaluate() before recording infra"
    )
    parser.add_argument(
        "--stall_kill_after_s", type=float, default=900.0,
        help="SIGKILL an EnvProcess this long after the watchdog's SIGTERM if it has not exited"
    )
    parser.add_argument(
        "--agentic_disable_subagents", action="store_true",
        help="Run --agent agentic without its subagent tool. Note this removes ALL GUI and browser "
             "access: the main loop holds only bash, the file editor, view_image and plan, and "
             "reaches the screen exclusively through subagents"
    )
    parser.add_argument(
        "--agentic_disable_finish_gate", action="store_true",
        help="Run --agent agentic without its adversarial verification gate on finish"
    )
    parser.add_argument(
        "--harness_workspace", type=str, default=None,
        help="Path to the harness workspace directory (default: <repo>/workspace)"
    )

    # thinking mode config
    parser.add_argument("--no-thinking", action="store_true", 
                       help="Disable thinking mode (no scratchpad)")
    parser.add_argument("--use-isp", action="store_true", 
                       help="Use interleaved scratchpad (ISP) mode")

    # example config
    parser.add_argument("--domain", type=str, default="all")
    parser.add_argument(
        "--test_all_meta_path", type=str, default="evaluation_examples/test_v2.json"
    )
    parser.add_argument(
        "--eval_version", type=str, default="v2", choices=["v1", "v2"], 
        help="Evaluation version: v1 for examples/, v2 for task_class/"
    )
    parser.add_argument(
        "--specific_task_id", type=str, default=None, 
        help="Run only a specific task ID (overrides domain filtering)"
    )

    # logging related
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="cache",
        help="Base directory for task setup/evaluation cache files.",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to run in parallel")
    parser.add_argument("--log_level", type=str, choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'], 
                       default='INFO', help="Set the logging level")

    # aws config
    parser.add_argument(
        "--region", type=str, default="us-east-1", help="AWS region for the VM"
    )
    parser.add_argument(
        "--snapshot_name", type=str, default="init_state", 
        help="Snapshot name to revert to (for VMware/VirtualBox, default: 'init_state')"
    )
    parser.add_argument(
        "--volume_size",
        type=_parse_volume_size,
        default=None,
        help=(
            "Default root volume size in GB for tasks without their own "
            "volume_size. Accepts values like 40, 40G, or 40GB."
        ),
    )
    parser.add_argument(
        "--os_type", type=str, default="Ubuntu", choices=["Ubuntu", "Windows"],
        help="OS type for environment and default AMI selection"
    )
    parser.add_argument(
        "--save_model_eval_raw_info",
        action="store_true",
        help=(
            "Save raw model-eval inputs (prompt, system, images) and responses to "
            "model_eval_file_log/ inside each task result directory. "
            "Useful for post-hoc inspection and re-scoring."
        ),
    )
    
    args = parser.parse_args()
    return args

args = config()  # Get command line arguments first

# Validate that model is specified to prevent accidental usage with empty model
if not args.model or args.model.strip() == "":
    print("ERROR: Model must be specified. Use --model <model_name>")
    print("Example: --model claude-sonnet-4-5-20250929")
    sys.exit(1)

# Validate model support before proceeding
from mm_agents.anthropic.utils import validate_model_support, APIProvider

API_PROVIDER_MAP = {
    "anthropic": APIProvider.ANTHROPIC,
    "bedrock": APIProvider.BEDROCK,
    "vertex": APIProvider.VERTEX,
}
api_provider = API_PROVIDER_MAP[args.api_provider]

# Pass same temperature/top_p and thinking parameters as will be used by the agent
validation_kwargs = {}
if args.temperature is not None:
    validation_kwargs['temperature'] = args.temperature
if args.top_p is not None:
    validation_kwargs['top_p'] = args.top_p
validation_kwargs['no_thinking'] = args.no_thinking
validation_kwargs['use_isp'] = args.use_isp
validation_kwargs['effort'] = args.effort

if not validate_model_support(args.model, provider=api_provider, **validation_kwargs):
    print(f"\n💥 Model '{args.model}' api sample failed")
    sys.exit(1)

# Validate thinking mode options are mutually exclusive
if args.no_thinking and args.use_isp:
    print("ERROR: --no-thinking and --use-isp are mutually exclusive")
    print("Choose one of:")
    print("  (default): Regular scratchpad mode")
    print("  --no-thinking: Disable thinking/scratchpad")
    print("  --use-isp: Use interleaved scratchpad (ISP)")
    sys.exit(1)

logger = logging.getLogger()
log_level = getattr(logging, args.log_level.upper())
logger.setLevel(log_level)

datetime_str: str = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")

file_handler = logging.FileHandler(
    os.path.join("logs", "normal-{:}.log".format(datetime_str)), encoding="utf-8"
)
debug_handler = logging.FileHandler(
    os.path.join("logs", "debug-{:}.log".format(datetime_str)), encoding="utf-8"
)
stdout_handler = logging.StreamHandler(sys.stdout)

file_handler.setLevel(logging.INFO)
debug_handler.setLevel(logging.DEBUG)
stdout_handler.setLevel(log_level)

formatter = logging.Formatter(
    fmt="\x1b[1;33m[%(asctime)s \x1b[31m%(levelname)s \x1b[32m%(module)s/%(lineno)d-%(processName)s\x1b[1;33m] \x1b[0m%(message)s"
)
file_handler.setFormatter(formatter)
debug_handler.setFormatter(formatter)
stdout_handler.setFormatter(formatter)

stdout_handler.addFilter(logging.Filter("desktopenv"))

logger.addHandler(file_handler)
logger.addHandler(debug_handler)
logger.addHandler(stdout_handler)
#  }}} Logger Configs #

logger = logging.getLogger("desktopenv.experiment")


def distribute_tasks(test_all_meta: dict) -> List[tuple]:
    """Distribute tasks evenly across environments."""
    # Flatten the tasks into a single list
    all_tasks = []
    for domain, examples in test_all_meta.items():
        for example_id in examples:
            all_tasks.append((domain, example_id))
    
    return all_tasks


def _append_jsonl(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as file_obj:
        file_obj.write(json.dumps(payload, ensure_ascii=False, default=str))
        file_obj.write("\n")


def _env_setup_failure_path(args) -> str:
    return os.path.join(args.result_dir, "env_setup_failures.jsonl")


def _record_env_setup_failure(args, domain: str, example_id: str, error: Exception) -> None:
    """Record a failure to build the environment, before the agent ever ran.

    These are infra faults, not task attempts: the episode writes no result.txt,
    so without a marker the run still exits 0 and the dispatcher books a missing
    score for a task that never started instead of retrying it.
    """
    try:
        _append_jsonl(
            _env_setup_failure_path(args),
            {
                "domain": domain,
                "example_id": example_id,
                "error": f"{type(error).__name__}: {error}",
                "timestamp": time.time(),
            },
        )
    except Exception as record_exc:
        logger.error("Failed to record env setup failure: %s", record_exc)


def _is_nonetype_error(error: Exception, traceback_text: str = "") -> bool:
    combined = f"{type(error).__name__}: {error}\n{traceback_text}"
    return "NoneType" in combined


def _get_problem_machine_report(env, args, domain: str, example_id: str, error: Exception, traceback_text: str, example_result_dir: str) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "reported_at": datetime.datetime.now().isoformat(),
        "process_name": current_process().name,
        "process_pid": os.getpid(),
        "domain": domain,
        "task_id": example_id,
        "provider_name": getattr(env, "provider_name", None),
        "region": getattr(env, "region", None),
        "os_type": getattr(env, "os_type", None),
        "instance_id": getattr(env, "path_to_vm", None),
        "vm_ip": getattr(env, "vm_ip", None),
        "server_port": getattr(env, "server_port", None),
        "chromium_port": getattr(env, "chromium_port", None),
        "vnc_port": getattr(env, "vnc_port", None),
        "vlc_port": getattr(env, "vlc_port", None),
        "http_server": getattr(getattr(env, "controller", None), "http_server", None),
        "result_dir": example_result_dir,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": traceback_text,
    }

    if getattr(env, "provider_name", None) == "aws" and getattr(env, "path_to_vm", None):
        try:
            import boto3

            ec2_client = boto3.client("ec2", region_name=getattr(env, "region", None))
            response = ec2_client.describe_instances(InstanceIds=[env.path_to_vm])
            instance = response["Reservations"][0]["Instances"][0]
            public_ip = instance.get("PublicIpAddress", "")
            private_ip = instance.get("PrivateIpAddress", "")
            report.update(
                {
                    "instance_state": (instance.get("State") or {}).get("Name"),
                    "public_ip": public_ip,
                    "private_ip": private_ip,
                    "vnc_url": f"http://{public_ip}:5910/vnc.html" if public_ip else None,
                }
            )
        except Exception as describe_exc:
            report["report_error"] = f"Failed to describe AWS instance: {describe_exc}"

    return report


def _write_problem_machine_report(args, report: Dict[str, Any], example_result_dir: str) -> str:
    report_path = os.path.join(example_result_dir, "problem_machine_report.json")
    with open(report_path, "w", encoding="utf-8") as file_obj:
        json.dump(report, file_obj, indent=2, ensure_ascii=False)
        file_obj.write("\n")

    aggregate_path = os.path.join(
        args.result_dir,
        args.action_space,
        args.observation_type,
        args.model,
        "problem_machines.jsonl",
    )
    _append_jsonl(aggregate_path, report)
    return report_path


def process_signal_handler(signum, frame, env_idx):
    """Signal handler for child processes to gracefully shut down their environments."""
    logger.info(f"Process {env_idx + 1} received signal {signum}. Shutting down...")
    
    # Get the active_environments from the caller's frame
    local_vars = frame.f_locals
    active_environments = local_vars.get('active_environments', [])
    
    # Close environment in the current process context
    for env in active_environments:
        if env is not None:
            try:
                logger.info(f"Process {env_idx + 1} closing environment...")
                env.close()
                logger.info(f"Process {env_idx + 1} environment closed successfully")
            except Exception as e:
                logger.error(f"Process {env_idx + 1} error closing environment: {e}")
    
    logger.info(f"Process {env_idx + 1} shutdown complete. Exiting.")
    sys.exit(0)


_LLM_TRANSPORT_MARK = "Anthropic API error (attempt 12/12)"
_LLM_TRANSPORT_REQUEUE_LIMIT = 3


# Harness-side retry exhaustion of the model call. opengcua raises
# ``model request failed after N attempts`` once its own retries are spent.
_LLM_RETRY_EXHAUSTED_RE = re.compile(r"model request failed after \d+ attempts")
# Any harness: a retries-exhausted message whose cause is a socket read or a
# connection reset. urllib3's "Max retries exceeded with url" is not on the
# list: the guest controller raises it too, and that is a VM failure.
_GENERIC_RETRY_EXHAUSTED_RE = re.compile(
    r"failed after \d+ (?:attempts|retries)|retries exhausted|too many (?:times|retries)",
    re.IGNORECASE,
)
_SOCKET_TRANSPORT_RE = re.compile(
    r"ConnectionResetError|Connection reset by peer|RemoteDisconnected|IncompleteRead"
    r"|ReadTimeout|ReadError|socket\.timeout|TimeoutError: The read operation timed out"
    r"|_ssl\.c|recv_into|\.sock\.recv|ssl\.SSLEOFError"
)


def _llm_transport_exhausted(error, traceback_text, example_result_dir):
    """True when this episode died because the harness ran out of model-call retries.

    Three forms, one requeue path (``_requeue_llm_transport``):

    - ``Anthropic API failed too many times``: the agent raises it only after
      logging attempt 12/12, which is checked in eval.log. A task that recovered
      from an earlier attempt does not raise.
    - ``model request failed after N attempts``: opengcua's own retries are spent.
    - any harness: a retries-exhausted message with a socket-read or
      connection-reset cause in the traceback.
    """
    message = f"{type(error).__name__}: {error}"
    blob = f"{message}\n{traceback_text}"
    if "Anthropic API failed too many times" not in blob:
        if _LLM_RETRY_EXHAUSTED_RE.search(blob):
            return True
        return bool(
            _GENERIC_RETRY_EXHAUSTED_RE.search(message)
            and _SOCKET_TRANSPORT_RE.search(blob)
        )
    if not example_result_dir:
        return True
    log_path = os.path.join(example_result_dir, "eval.log")
    try:
        with open(log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 65536))
            tail = handle.read().decode("utf-8", "replace")
    except OSError:
        return True
    return _LLM_TRANSPORT_MARK in tail


def _requeue_llm_transport(task_queue, requeue_counts, args, domain, example_id, example_result_dir, error):
    """Put the task back. Never write result.txt and never log a zero score."""
    key = f"{domain}/{example_id}"
    if example_result_dir:
        result_txt = os.path.join(example_result_dir, "result.txt")
        if os.path.exists(result_txt):
            os.remove(result_txt)
    count = int(requeue_counts.get(key, 0)) + 1
    requeue_counts[key] = count
    if count < _LLM_TRANSPORT_REQUEUE_LIMIT:
        task_queue.put((domain, example_id))
        logger.error(
            "INFRA LLM transport exhausted for %s (%d/%d); requeue, no score. %s",
            key, count, _LLM_TRANSPORT_REQUEUE_LIMIT, _LLM_TRANSPORT_MARK,
        )
        return
    _append_jsonl(
        os.path.join(args.result_dir, "llm_transport_exhausted.jsonl"),
        {
            "domain": domain,
            "example_id": example_id,
            "error": f"{type(error).__name__}: {error}",
            "attempts": count,
            "timestamp": time.time(),
        },
    )
    logger.error(
        "INFRA LLM transport exhausted for %s after %d episodes; left unscored. %s",
        key, count, _LLM_TRANSPORT_MARK,
    )




class _DropMemoryHit(logging.Filter):
    """Drop the harness memory_hit line when the store is off.

    A harness at its pinned baseline may still call logger.info even when MEMORY
    is off. The record must not reach the episode log.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("memory_hit=")


class _EpisodeWallclock:
    """Stop the outer step loop when one episode exceeds the wallclock.

    lib_run_single counts steps and has no episode clock. A harness may spend its
    own budget inside a single predict(); OpenGCUA uses one predict() per step,
    so the clock has to live here.

    That check is cooperative: it runs between predicts, so a model call or
    tool call that hangs inside predict() would block the episode forever.
    predict() therefore runs in a daemon thread, and the episode has a hard
    deadline of budget + _HARD_GRACE_S from its first predict. Past it the
    episode ends and lib_run_single grades the VM state as it stands.
    """

    _HARD_GRACE_S = 600.0

    def __init__(self, inner, budget_s: float) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_budget", float(budget_s))
        object.__setattr__(self, "_t0", None)
        object.__setattr__(self, "_worker", None)

    def reset(self, *args, **kwargs):
        object.__setattr__(self, "_t0", None)
        worker = self._worker
        if worker is not None and worker.is_alive():
            # A thread cannot be killed. Say so, since it shares the agent.
            logger.warning("a predict() from the previous episode is still running")
        object.__setattr__(self, "_worker", None)
        return self._inner.reset(*args, **kwargs)

    _SAVE_TIMEOUT_S = 30.0

    def _save(self, reason: str, what: str) -> None:
        save = getattr(self._inner, "_save_trace", None)
        if not callable(save):
            return

        def call():
            try:
                save("done", reason)
            except Exception:
                logger.warning("episode %s trace was not written", what)

        # The blocked predict() may hold what the save needs. Never let the save
        # keep the hard deadline from returning.
        saver = threading.Thread(target=call, name="episode-save", daemon=True)
        saver.start()
        saver.join(self._SAVE_TIMEOUT_S)
        if saver.is_alive():
            logger.warning("episode %s trace save is blocked; leaving it", what)

    def predict(self, instruction, obs):
        now = time.time()
        started = self._t0
        if started is None:
            object.__setattr__(self, "_t0", now)
            started = now
        elif self._budget > 0 and now - started > self._budget:
            logger.info("episode wallclock %.0fs exhausted", self._budget)
            self._save("wallclock", "wallclock")
            return "wallclock", ["DONE"]
        if self._budget <= 0:
            return self._inner.predict(instruction, obs)

        deadline = self._budget + self._HARD_GRACE_S
        box: dict = {}

        def call():
            try:
                box["result"] = self._inner.predict(instruction, obs)
            except BaseException as exc:  # noqa: BLE001 — re-raised in the caller
                box["error"] = exc

        worker = threading.Thread(target=call, name="episode-predict", daemon=True)
        object.__setattr__(self, "_worker", worker)
        worker.start()
        worker.join(max(0.0, started + deadline - time.time()))
        if worker.is_alive():
            logger.info("episode hard deadline %.0fs exceeded; grading final state", deadline)
            self._save("hard_deadline", "hard deadline")
            return "hard_deadline", ["DONE"]
        if "error" in box:
            raise box["error"]
        return box["result"]

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        setattr(self._inner, name, value)


def _with_episode_wallclock(agent, args):
    budget = float(getattr(args, "agentic_wallclock_budget_s", 0) or 0)
    if budget <= 0 or isinstance(agent, _EpisodeWallclock):
        return agent
    return _EpisodeWallclock(agent, budget)


class _RelatedAppsAgent:
    """Put resolved skill dirs onto obs before predict. The frozen episode loop is unchanged."""

    def __init__(self, inner, apps):
        self._inner = inner
        raw = list(apps or [])
        if isinstance(apps, str):
            raw = [part.strip() for part in apps.split(",") if part.strip()]
        self._raw_apps = [item for item in raw if str(item).strip()]

    def reset(self, *args, **kwargs):
        return self._inner.reset(*args, **kwargs)

    def predict(self, instruction, obs):
        wrapped = dict(obs or {})
        # Memory off means the store is not opened, even if a dir is still configured.
        memory_on = os.environ.get("MEMORY", "").strip().lower() in {"on", "1", "true", "yes"}
        root = os.environ.get("MEMORY_DIR", "").strip() if memory_on else ""
        record = skill_injection(self._raw_apps, root)
        wrapped["related_apps"] = list(record["related_apps"])
        wrapped["task_apps"] = list(record["task_apps"])
        wrapped["skills"] = record["skills"]
        logger.info("skill_inject=%s", "set" if record["skills"] else "none")
        logger.info(
            "skill_inject apps=%s injected=%s",
            ",".join(record["related_apps"]) or "none",
            ",".join(record["injected"]) or "none",
        )
        logger.info(
            "skills loaded: %d (%s)",
            len(record["injected"]),
            ", ".join(record["injected"]) or "none",
        )
        result_dir = getattr(self, "current_result_dir", None) or getattr(
            self._inner, "current_result_dir", None
        )
        try:
            write_skill_inject(result_dir, record)
        except OSError:
            logger.warning("skill_inject.json could not be written")
        return self._inner.predict(instruction, wrapped)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        # lib_run_single._configure_agent_for_task sets task_current_date and
        # related_apps on the agent it holds. Forward them to the harness.
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        setattr(self._inner, name, value)


def _with_related_apps(agent, example):
    apps = []
    if hasattr(example, "get"):
        apps = example.get("related_apps") or []
    if isinstance(apps, str):
        apps = [part.strip() for part in apps.split(",") if part.strip()]
    return _RelatedAppsAgent(agent, apps)


def _count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _usage_from_episode(folder) -> tuple:
    """Steps and turns recorded for one finished episode. None when unknown."""
    folder = _Path(folder)
    steps = turns = None
    trace = folder / "harness_trace.json"
    if not trace.is_file():
        trace = folder / "logs" / "harness_trace.json"
    payload = None
    if trace.is_file():
        try:
            loaded = json.loads(trace.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            payload = loaded
    if payload is not None:
        cost = payload.get("cost") if isinstance(payload.get("cost"), dict) else {}
        steps = _count(cost.get("steps"))
        if steps is None:
            steps = _count(payload.get("steps"))
        turns = _count(cost.get("turns"))
        if turns is None:
            turns = _count(payload.get("num_turns"))
        if steps is None:
            steps = _count(payload.get("num_turns"))
    if steps is None:
        traj = folder / "traj.jsonl"
        if traj.is_file():
            try:
                lines = [line for line in traj.read_text(encoding="utf-8").splitlines() if line.strip()]
            except OSError:
                lines = []
            if lines:
                steps = len(lines)
    return steps, turns


def _stamp_usage_table(episode_dir, result_root, *task_ids) -> None:
    """Write steps and turns onto the summary results row for this task."""
    steps, turns = _usage_from_episode(episode_dir)
    if steps is None and turns is None:
        return
    summary = _Path(result_root) / "summary" / "results.json"
    if not summary.is_file():
        return
    wanted = {str(item) for item in task_ids if item}
    if not wanted:
        return
    import fcntl
    try:
        with summary.open("r+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                raw = handle.read()
                rows = json.loads(raw) if raw.strip() else []
                if not isinstance(rows, list):
                    return
                for row in reversed(rows):
                    if isinstance(row, dict) and str(row.get("task_id")) in wanted:
                        if steps is not None:
                            row["steps"] = steps
                        if turns is not None:
                            row["turns"] = turns
                        break
                else:
                    return
                handle.seek(0)
                handle.truncate()
                json.dump(rows, handle, indent=2)
                handle.write("\n")
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (OSError, ValueError):
        logger.warning("usage was not written to the results table")


def _apply_driver_flags(args) -> None:
    """Push benchmark.options into the env the frozen harness already reads.

    The values come from CLI flags. Inherited MEMORY / MEMORY_DIR / HARNESS_THINKING
    are overwritten here so the shell cannot change the run.
    """
    enabled = str(getattr(args, "memory_enabled", "off") or "off").strip().lower()
    on = enabled in {"on", "1", "true", "yes"}
    os.environ["MEMORY"] = "on" if on else "off"
    memory_dir = str(getattr(args, "memory_dir", "") or "").strip()
    # A configured directory is not loaded unless memory is on.
    if on and memory_dir:
        os.environ["MEMORY_DIR"] = memory_dir
    else:
        os.environ.pop("MEMORY_DIR", None)
    os.environ["HARNESS_THINKING"] = str(getattr(args, "thinking", "off") or "off")
    agent_log = logging.getLogger("desktopenv.agent")
    for existing in list(agent_log.filters):
        if isinstance(existing, _DropMemoryHit):
            agent_log.removeFilter(existing)
    if not on:
        agent_log.addFilter(_DropMemoryHit())


def _resolve_agent(agent_spec: str):
    spec = agent_spec or "baseline"
    if spec == "agentic":
        spec = "harness_agentic:HarnessAgent"
    if spec in ("baseline", "harness"):
        return spec
    if ":" not in spec:
        raise RuntimeError(
            f"--agent must be baseline, harness, agentic, or module:Class, got {agent_spec!r}"
        )
    module_name, class_name = spec.split(":", 1)
    import importlib
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    if not callable(getattr(cls, "reset", None)) or not callable(getattr(cls, "predict", None)):
        raise RuntimeError(f"{agent_spec} must implement reset() and predict(instruction, obs)")
    return cls


def run_env_tasks(task_queue, args, shared_scores, requeue_counts=None, episode_state=None):

    """Run tasks for a single environment.

    ``episode_state`` (a Manager dict, pid -> current episode) feeds the main process's stall
    watchdog. On SIGTERM an episode in progress is graded as it stands (stall_watchdog), then
    the ``finally`` below tears the VM down.
    """
    _apply_driver_flags(args)
    if requeue_counts is None:
        requeue_counts = {}
    import stall_watchdog
    episode: dict = {}

    def _on_sigterm(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one grading, even if signalled again
        current = dict(episode)
        logger.warning("%s received signal %s; episode in progress: %s",
                       current_process().name, signum, current.get("task"))
        if current:
            from episode_infra import write_infra_marker
            try:
                marker = stall_watchdog.grade_on_sigterm(
                    current, persist=lib_run_single._persist_evaluation_result,
                    evaluate_timeout_s=float(getattr(args, "stall_eval_timeout_s", 600.0)),
                    infra_marker=write_infra_marker,
                )
                logger.warning("stall grading of %s: %s", current.get("task"), marker)
            except Exception as grade_e:  # noqa: BLE001
                logger.error("stall grading failed: %s", grade_e)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)
    active_environments = []
    env = None
    agent = None
    current_env_spec = None
    preserve_env_for_debug = False
    try:
        screen_size = (args.screen_width, args.screen_height)

        def _config_file_for(domain, example_id):
            return resolve_task_json_path(
                task_id=_base_task_id(example_id),
                base_dir=args.test_config_base_dir,
                domain=domain,
                eval_version=args.eval_version,
            )

        def _load_example(domain, example_id):
            config_file = _config_file_for(domain, example_id)
            return load_task_config(
                config_file,
                task_id=_base_task_id(example_id),
                base_dir=args.test_config_base_dir,
                domain=domain,
                eval_version=args.eval_version,
            )

        def _platform_to_os_type(platform_val):
            p = (platform_val or "").strip().lower()
            if p.startswith("win"):
                return "Windows"
            return "Ubuntu"

        def _get_task_os_type(example):
            # Backward compatibility: if task has no platform field, keep CLI os_type behavior.
            platform_hint = None
            if hasattr(example, "get") and callable(getattr(example, "get")):
                try:
                    platform_hint = example.get("platform", None)
                except TypeError:
                    platform_hint = example.get("platform")
            if platform_hint is None and hasattr(example, "platform"):
                platform_hint = getattr(example, "platform")

            if platform_hint:
                return _platform_to_os_type(platform_hint), platform_hint
            return args.os_type, None

        def _build_env_spec(example, task_os_type):
            task_volume_size = example.get("volume_size")
            if task_volume_size is None:
                task_volume_size = args.volume_size
            spec = {
                "os_type": task_os_type,
                "instance_type": example.get("instance_type"),
                "volume_size": task_volume_size,
                "ami_id": None,
                "snapshot_name": args.snapshot_name,
                "region": args.region if args.provider_name == "aws" else None,
            }
            if args.provider_name == "aws":
                from desktop_env.providers.aws.manager import get_default_ami_id
                spec["ami_id"] = example.get("image")
                if not spec["ami_id"]:
                    spec["ami_id"] = get_default_ami_id(
                        region=args.region,
                        screen_size=screen_size,
                        os_type=task_os_type,
                    )
                spec["snapshot_name"] = spec["ami_id"]
            return spec

        def _ensure_env_agent(example, domain, example_id):
            nonlocal env, agent, current_env_spec
            task_os_type, platform_hint = _get_task_os_type(example)
            env_spec = _build_env_spec(example, task_os_type)

            if platform_hint:
                logger.info(
                    "[%s][%s/%s] platform=%s -> os_type=%s",
                    current_process().name,
                    domain,
                    example_id,
                    platform_hint,
                    task_os_type,
                )

            needs_recreate = env is None or current_env_spec != env_spec
            if not needs_recreate:
                return

            if env is not None:
                logger.info(
                    "[%s] Recreating environment due to env spec change: %s -> %s",
                    current_process().name,
                    current_env_spec,
                    env_spec,
                )
                try:
                    env.close()
                except Exception as close_e:
                    logger.warning(
                        "[%s] Failed closing previous environment cleanly: %s",
                        current_process().name,
                        close_e,
                    )

            logger.info(
                "[%s] Creating environment: os_type=%s, instance_type=%s, volume_size=%s, snapshot_name=%s",
                current_process().name,
                env_spec["os_type"],
                env_spec["instance_type"],
                env_spec["volume_size"],
                env_spec["snapshot_name"],
            )
            env = _PerSampleCacheEnv(
                path_to_vm=args.path_to_vm,
                action_space=args.action_space,
                provider_name=args.provider_name,
                region=env_spec["region"],
                snapshot_name=env_spec["snapshot_name"],
                screen_size=screen_size,
                headless=args.headless,
                os_type=env_spec["os_type"],
                require_a11y_tree=args.observation_type in ["a11y_tree", "screenshot_a11y_tree", "som"],
                enable_proxy=True,
                client_password=args.client_password,
                instance_type=env_spec["instance_type"],
                volume_size=env_spec["volume_size"],
                cache_dir=args.cache_dir,
                force_disable_vnc=not getattr(args, 'enable_vnc', False),
                force_disable_recording=not getattr(args, 'enable_recording', False),
            )
            active_environments.clear()
            active_environments.append(env)
            resolved = _resolve_agent(args.agent)
            if resolved not in ("baseline", "harness"):
                module_root = getattr(resolved, "__module__", "").split(".", 1)[0]
                # Candidate checkout: harness.agent.HarnessAgent. That class is not a
                # subclass of the frozen tree's harness_agentic agent, and this path
                # does not import the frozen package to run the episode.
                use_agentic_ctor = (
                    getattr(resolved, "__name__", "") == "HarnessAgent"
                    and module_root == "harness"
                )
                if use_agentic_ctor:
                    # Deliberately not the baseline kwarg set. This agent runs its own episode loop, so
                    # the runner's max_steps is a cap on predict() calls rather than on model turns.
                    agent = resolved(
                        env,
                        platform=env_spec["os_type"],
                        model=args.model,
                        max_tokens=args.max_tokens,
                        action_space="pyautogui",
                        observation_type=args.observation_type,
                        client_password=args.client_password,
                        sleep_after_execution=args.sleep_after_execution,
                        effort=getattr(args, "effort", "max"),
                        max_turns=args.agentic_max_turns,
                        wallclock_budget_s=args.agentic_wallclock_budget_s,
                        enable_subagents=not args.agentic_disable_subagents,
                        enable_finish_gate=not args.agentic_disable_finish_gate,
                    )
                else:
                    agent = resolved(
                        env=env,
                        model=args.model,
                        max_tokens=args.max_tokens,
                        top_p=args.top_p,
                        temperature=args.temperature,
                        action_space=args.action_space,
                        observation_type=args.observation_type,
                        max_trajectory_length=args.max_trajectory_length,
                        provider=api_provider,
                        platform=env_spec["os_type"],
                        screen_size=(args.screen_width, args.screen_height),
                        no_thinking=str(getattr(args, "thinking", "off")).lower() in {"off", "none", "0"},
                        use_isp=getattr(args, "use_isp", False),
                        effort=getattr(args, "effort", "max"),
                        max_steps=args.max_steps,
                    )
            else:
                agent_cls = AnthropicAgent
                agent_extra = {}
                if resolved == "harness":
                    from harness import HarnessAgent

                    agent_cls = HarnessAgent
                    agent_extra["harness_workspace"] = args.harness_workspace
                agent = agent_cls(
                    env=env,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    top_p=args.top_p,
                    temperature=args.temperature,
                    action_space=args.action_space,
                    observation_type=args.observation_type,
                    max_trajectory_length=args.max_trajectory_length,
                    provider=api_provider,
                    platform=env_spec["os_type"],
                    screen_size=(args.screen_width, args.screen_height),
                    no_thinking=getattr(args, "no_thinking", False),
                    use_isp=getattr(args, "use_isp", False),
                    effort=getattr(args, "effort", "max"),
                    max_steps=args.max_steps,
                    **agent_extra,
                )
            agent = _with_episode_wallclock(agent, args)
            current_env_spec = env_spec

        logger.info(f"Process {current_process().name} started.")

        while True:
            try:
                item = task_queue.get(timeout=5)
            except Exception:
                break
            domain, example_id = item
            example = _load_example(domain, example_id)
            example_result_dir = None
            
            try:
                try:
                    _ensure_env_agent(example, domain, example_id)
                except Exception as env_exc:
                    _record_env_setup_failure(args, domain, example_id, env_exc)
                    raise
                logger.info(f"[{current_process().name}][Domain]: {domain}")
                logger.info(f"[{current_process().name}][Example ID]: {example_id}")
                if env is not None:
                    env.sample_cache_id = example_id
                logger.info(f"[{current_process().name}][Instruction]: {example['instruction']}")
                example_result_dir = os.path.join(
                    args.result_dir,
                    args.action_space,
                    args.observation_type,
                    args.model,
                    domain,
                    example_id,
                )
                os.makedirs(example_result_dir, exist_ok=True)
                stop_worker_after_task = False

                # Add per-task file handler so logs are also written to the task's result dir
                task_log_path = os.path.join(example_result_dir, "eval.log")
                task_file_handler = logging.FileHandler(task_log_path, encoding="utf-8")
                task_file_handler.setLevel(logging.DEBUG)
                task_formatter = logging.Formatter(
                    fmt="[%(asctime)s %(levelname)s %(module)s/%(lineno)d-%(processName)s] %(message)s"
                )
                task_file_handler.setFormatter(task_formatter)
                logging.getLogger().addHandler(task_file_handler)

                try:
                    # The agentic agent writes its own per-episode trace, but only if it knows
                    # where the episode's output lives; it is never told otherwise, and the write
                    # is silently skipped rather than failing loudly.
                    if hasattr(agent, "current_result_dir"):
                        agent.current_result_dir = example_result_dir
                    if getattr(args, 'save_model_eval_raw_info', False):
                        os.environ["OSWORLD_EVAL_SAVE_RAW_DIR"] = os.path.join(
                            example_result_dir, "model_eval_file_log"
                        )
                    episode.update(env=env, dir=example_result_dir, scores=shared_scores,
                                   task=example_id, started=time.time())
                    if episode_state is not None:
                        try:
                            episode_state[os.getpid()] = {
                                "dir": example_result_dir, "task": example_id,
                                "started": episode["started"], "vm": getattr(env, "path_to_vm", None),
                            }
                        except Exception as state_e:  # noqa: BLE001
                            logger.warning("episode state not shared: %s", state_e)
                    lib_run_single.run_single_example(
                        _with_related_apps(agent, example),
                        env,
                        example,
                        args.max_steps,
                        example["instruction"],
                        args,
                        example_result_dir,
                        shared_scores,
                    )
                    _stamp_usage_table(
                        example_result_dir,
                        args.result_dir,
                        example.get("id") if hasattr(example, "get") else None,
                        example_id,
                    )
                except Exception as e:
                    import traceback
                    traceback_text = traceback.format_exc()
                    logger.error(f"Exception in {current_process().name} {domain}/{example_id}: {e}")
                    logger.error(traceback_text)
                    
                    # A 12/12 transport failure is infra. Requeue it and do not
                    # log a zero: log_task_error writes score 0.0 into results.json.
                    from episode_infra import (
                        classify_episode_infra, write_agent_crash, write_infra_marker,
                    )
                    infra_kind = classify_episode_infra(e, traceback_text)
                    if infra_kind:
                        # No result.txt and no 0.0 in results.json. The harness
                        # reads infra.json and leaves the reward unmeasured.
                        try:
                            write_infra_marker(example_result_dir, infra_kind, e)
                        except Exception as log_e:
                            logger.error(f"Failed to record INFRA marker: {log_e}")
                    elif _llm_transport_exhausted(e, traceback_text, example_result_dir):
                        _requeue_llm_transport(
                            task_queue, requeue_counts, args, domain, example_id,
                            example_result_dir, e,
                        )
                    else:
                        # Log error to results.json and a measured zero. Infra
                        # stays on the branch above and writes neither file.
                        try:
                            error_example = {"id": example_id}
                            log_task_error(error_example, str(e), example_result_dir, args)
                        except Exception as log_e:
                            logger.error(f"Failed to log error to results.json: {log_e}")
                        try:
                            write_agent_crash(example_result_dir, e, traceback_text)
                        except Exception as crash_e:
                            logger.error(f"Failed to record agent crash: {crash_e}")
                    
                    try:
                        env.controller.end_recording(
                            os.path.join(example_result_dir, "recording.mp4")
                        )
                    except Exception as rec_e:
                        logger.error(f"Failed to end recording: {rec_e}")
                    with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                        f.write(
                            json.dumps(
                                {"Error": f"{domain}/{example_id} - {e}"}
                            )
                        )
                        f.write("\n")

                    if (
                        args.preserve_problem_machine
                        and args.provider_name == "aws"
                        and env is not None
                        and _is_nonetype_error(e, traceback_text)
                    ):
                        preserve_env_for_debug = True
                        stop_worker_after_task = True
                        active_environments.clear()
                        report = _get_problem_machine_report(
                            env,
                            args,
                            domain,
                            example_id,
                            e,
                            traceback_text,
                            example_result_dir,
                        )
                        report_path = _write_problem_machine_report(args, report, example_result_dir)
                        logger.error(
                            "Preserving AWS machine for NoneType error. "
                            "instance_id=%s public_ip=%s private_ip=%s vnc_url=%s report=%s",
                            report.get("instance_id"),
                            report.get("public_ip"),
                            report.get("private_ip"),
                            report.get("vnc_url"),
                            report_path,
                        )
                finally:
                    episode.clear()
                    if episode_state is not None:
                        try:
                            episode_state.pop(os.getpid(), None)
                        except Exception:  # noqa: BLE001
                            pass
                    # Remove per-task file handler
                    logging.getLogger().removeHandler(task_file_handler)
                    task_file_handler.close()
                    # Clear per-task raw eval save directory so the next task starts fresh
                    os.environ.pop("OSWORLD_EVAL_SAVE_RAW_DIR", None)
                if stop_worker_after_task:
                    logger.error(
                        "%s is stopping after task %s/%s so the AWS machine remains available for debugging.",
                        current_process().name,
                        domain,
                        example_id,
                    )
                    break
            except Exception as e:
                logger.error(f"Task-level error in {current_process().name}: {e}")
                import traceback
                traceback_text = traceback.format_exc()
                logger.error(traceback_text)
                if (
                    args.preserve_problem_machine
                    and args.provider_name == "aws"
                    and env is not None
                    and example_result_dir
                    and _is_nonetype_error(e, traceback_text)
                ):
                    preserve_env_for_debug = True
                    active_environments.clear()
                    report = _get_problem_machine_report(
                        env,
                        args,
                        domain,
                        example_id,
                        e,
                        traceback_text,
                        example_result_dir,
                    )
                    report_path = _write_problem_machine_report(args, report, example_result_dir)
                    logger.error(
                        "Preserving AWS machine for task-level NoneType error. "
                        "instance_id=%s public_ip=%s private_ip=%s vnc_url=%s report=%s",
                        report.get("instance_id"),
                        report.get("public_ip"),
                        report.get("private_ip"),
                        report.get("vnc_url"),
                        report_path,
                    )
                    break
    except Exception as e:
        logger.error(f"Process-level error in {current_process().name}: {e}")
        import traceback
        logger.error(traceback.format_exc())
    finally:
        logger.info(f"{current_process().name} cleaning up environment...")
        if preserve_env_for_debug and env and args.provider_name == "aws":
            logger.warning(
                "%s is preserving AWS environment %s for debugging and will skip cleanup.",
                current_process().name,
                getattr(env, "path_to_vm", None),
            )
        else:
            try:
                if env:
                    env.close()
                    logger.info(f"{current_process().name} environment closed successfully")
            except Exception as e:
                logger.error(f"{current_process().name} error during environment cleanup: {e}")


def signal_handler(signum, frame):
    """Handle termination signals (SIGINT, SIGTERM) to gracefully shutdown environments."""
    global is_terminating, active_environments, processes
    
    # Avoid duplicate handling
    if is_terminating:
        return
    
    is_terminating = True
    logger.info(f"Received signal {signum}. Gracefully shutting down...")
    
    # Close all registered environments in the main process
    for env in active_environments:
        try:
            logger.info(f"Closing environment...")
            env.close()
            logger.info(f"Environment closed successfully")
        except Exception as e:
            logger.error(f"Error closing environment: {e}")
    
    # Send termination signal to all child processes first
    for p in processes:
        if p.is_alive():
            try:
                logger.info(f"Sending termination signal to process {p.name}...")
                p.terminate()
            except Exception as e:
                logger.error(f"Error sending termination signal to process: {e}")
    
    # Allow a short time for processes to handle their own cleanup
    time.sleep(1)
    
    # Forcefully terminate any processes that didn't exit
    for p in processes:
        if p.is_alive():
            try:
                logger.info(f"Forcefully terminating process {p.name}...")
                import signal as sig
                os.kill(p.pid, sig.SIGKILL)
            except Exception as e:
                logger.error(f"Error forcefully terminating process: {e}")
    
    logger.info("Shutdown complete. Exiting.")
    sys.exit(0)


def test(args: argparse.Namespace, test_all_meta: dict) -> None:
    global processes
    logger.info("Args: %s", args)
    all_tasks = distribute_tasks(test_all_meta)
    logger.info(f"Total tasks: {len(all_tasks)}")
    with Manager() as manager:
        shared_scores = manager.list()
        requeue_counts = manager.dict()
        episode_state = manager.dict()
        task_queue = manager.Queue()
        for item in all_tasks:
            task_queue.put(item)
        num_envs = args.num_envs
        processes = []
        import stall_watchdog
        stall_min = float(getattr(args, "stall_min", 0) or 0)
        grace = float(getattr(args, "stall_grace_s", -1))
        budget = float(getattr(args, "agentic_wallclock_budget_s", 0) or 0)
        watchdog = stall_watchdog.Watchdog(
            args.result_dir,
            stall_s=stall_min * 60,
            max_age_s=(budget + grace) if (budget > 0 and grace >= 0) else 0,
            kill_after_s=float(getattr(args, "stall_kill_after_s", 900.0)),
        )
        logger.info("stall watchdog: idle %.0f min, max episode age %.0f s",
                    stall_min, watchdog.max_age_s)
        for i in range(num_envs):
            p = Process(
                target=run_env_tasks,
                args=(task_queue, args, shared_scores, requeue_counts, episode_state),
                name=f"EnvProcess-{i+1}"
            )
            p.daemon = True
            p.start()
            processes.append(p)
            logger.info(f"Started process {p.name} with PID {p.pid}")
        try:
            while True:
                watchdog.tick(processes, episode_state)
                alive_count = 0
                for idx, p in enumerate(processes):
                    if not p.is_alive():
                        logger.warning(f"Process {p.name} died, restarting...")
                        new_p = Process(
                            target=run_env_tasks,
                            args=(task_queue, args, shared_scores, requeue_counts, episode_state),
                            name=f"EnvProcess-Restart-{idx+1}"
                        )
                        new_p.daemon = True
                        new_p.start()
                        processes[idx] = new_p
                        logger.info(f"Restarted process {new_p.name} with PID {new_p.pid}")
                    else:
                        alive_count += 1
                if task_queue.empty():
                    logger.info("All tasks finished.")
                    break
                if alive_count == 0:
                    logger.error("All processes died, exiting.")
                    break
                time.sleep(5)
            # The queue is empty but episodes may still run. Keep watching them: a stuck one
            # used to hold this join for hours.
            while any(p.is_alive() for p in processes):
                watchdog.tick(processes, episode_state)
                time.sleep(5)
            for p in processes:
                p.join()
            counts = stall_watchdog.stall_counts(args.result_dir)
            if counts:
                logger.warning("stall events per task: %s", counts)
        except KeyboardInterrupt:
            logger.info("Main process received KeyboardInterrupt. Initiating graceful shutdown...")
            raise
        except Exception as e:
            logger.error(f"Unexpected error while waiting for processes: {e}", exc_info=True)
            for p in processes:
                if p.is_alive():
                    try:
                        logger.info(f"Terminating process {p.name} due to error...")
                        p.terminate()
                    except Exception as term_e:
                        logger.error(f"Error terminating process {p.name}: {term_e}")
            raise
        scores = list(shared_scores)
    logger.info(f"Average score: {sum(scores) / len(scores) if scores else 0}")


def get_unfinished(
    action_space, use_model, observation_type, result_dir, total_file_json
):
    target_dir = os.path.join(result_dir, action_space, observation_type, use_model)

    if not os.path.exists(target_dir):
        return total_file_json

    finished = {}
    for domain in os.listdir(target_dir):
        finished[domain] = []
        domain_path = os.path.join(target_dir, domain)
        if os.path.isdir(domain_path):
            for example_id in os.listdir(domain_path):
                if example_id == "onboard":
                    continue
                example_path = os.path.join(domain_path, example_id)
                if os.path.isdir(example_path):
                    if "result.txt" not in os.listdir(example_path):
                        # empty all files under example_id
                        for file in os.listdir(example_path):
                            path = os.path.join(example_path, file)
                            # --save_model_eval_raw_info writes a model_eval_file_log/ subdirectory,
                            # so an ungraded task can contain directories as well as files. os.remove
                            # raises IsADirectoryError on those, and because this runs before any
                            # work starts it aborted the whole resume: every restart died in seconds
                            # on the first interrupted task it met.
                            if os.path.isdir(path):
                                shutil.rmtree(path, ignore_errors=True)
                            else:
                                os.remove(path)
                    else:
                        finished[domain].append(example_id)

    if not finished:
        return total_file_json

    for domain, examples in finished.items():
        if domain in total_file_json:
            total_file_json[domain] = [
                x for x in total_file_json[domain] if x not in examples
            ]

    return total_file_json


def get_result(action_space, use_model, observation_type, result_dir, total_file_json):
    target_dir = os.path.join(result_dir, action_space, observation_type, use_model)
    if not os.path.exists(target_dir):
        print("New experiment, no result yet.")
        return None

    all_result = []

    for domain in os.listdir(target_dir):
        domain_path = os.path.join(target_dir, domain)
        if os.path.isdir(domain_path):
            for example_id in os.listdir(domain_path):
                example_path = os.path.join(domain_path, example_id)
                if os.path.isdir(example_path):
                    if "result.txt" in os.listdir(example_path):
                        # empty all files under example_id
                        try:
                            all_result.append(
                                float(
                                    open(
                                        os.path.join(example_path, "result.txt"), "r"
                                    ).read()
                                )
                            )
                        except:
                            all_result.append(0.0)

    if not all_result:
        print("New experiment, no result yet.")
        return None
    else:
        print("Current Success Rate:", sum(all_result) / len(all_result) * 100, "%")
        return all_result


if __name__ == "__main__":
    ####### The complete version of the list of examples #######
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Register signal handlers for graceful termination
    signal.signal(signal.SIGINT, signal_handler)  # Handle Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # Handle termination signal
    
    try:
        # args already defined globally above
        
        # save args to json in result_dir/action_space/observation_type/model/args.json
        path_to_args = os.path.join(
            args.result_dir,
            args.action_space,
            args.observation_type,
            args.model,
            "args.json",
        )
        os.makedirs(os.path.dirname(path_to_args), exist_ok=True)
        with open(path_to_args, "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4)

        
        if args.eval_version == "v1":
            config_file_path = "evaluation_examples/test_all.json"
        elif args.eval_version == "v2":  # v2
            config_file_path = "evaluation_examples/test_v2.json"
        
       
        if args.test_all_meta_path != "evaluation_examples/test_v2.json":
            config_file_path = args.test_all_meta_path

        with open(config_file_path, "r", encoding="utf-8") as f:
            test_all_meta = json.load(f)

        # Filter for specific task ID if provided
        if args.specific_task_id:
            logger.info(f"Filtering for specific task ID: {args.specific_task_id}")
            filtered_meta = {}
            task_found = False
            
            for domain, task_ids in test_all_meta.items():
                for task_id in task_ids:
                    if task_id == args.specific_task_id:
                        filtered_meta[domain] = [task_id]
                        task_found = True
                        logger.info(f"Found task {args.specific_task_id} in domain: {domain}")
                        break
                if task_found:
                    break
            
            if not task_found:
                logger.error(f"Task ID {args.specific_task_id} not found in test file!")
                sys.exit(1)
                
            test_all_meta = filtered_meta
        elif args.domain != "all":
            test_all_meta = {args.domain: test_all_meta[args.domain]}

        test_file_list = get_unfinished(
            args.action_space,
            args.model,
            args.observation_type,
            args.result_dir,
            test_all_meta,
        )
        left_info = ""
        for domain in test_file_list:
            left_info += f"{domain}: {len(test_file_list[domain])}\n"
        logger.info(f"Left tasks:\n{left_info}")

        get_result(
            args.action_space,
            args.model,
            args.observation_type,
            args.result_dir,
            test_all_meta,
        )
        if args.provider_name == "aws":
            import boto3

            boto3.setup_default_session(region_name=args.region)
            boto3.client("sts", region_name=args.region).get_caller_identity()
        test(args, test_file_list)
    except KeyboardInterrupt:
        logger.info("Main process received KeyboardInterrupt.")
        # Signal handler will take care of cleanup
    except Exception as e:
        logger.error(f"Unexpected error in main process: {e}", exc_info=True)
        # Also trigger cleanup for unhandled exceptions
        signal_handler(signal.SIGTERM, None)
    finally:
        # Final cleanup in case any environments or processes remain
        logger.info("Main process final cleanup...")
        for env in active_environments:
            if env is not None:
                try:
                    logger.info(f"Closing environment in final cleanup...")
                    env.close()
                    logger.info(f"Environment closed successfully in final cleanup")
                except Exception as e:
                    logger.error(f"Error during final environment cleanup: {e}")
        
        # First try gentle termination
        for p in processes:
            if p is not None and p.is_alive():
                try:
                    logger.info(f"Terminating process {p.name}...")
                    p.terminate()
                except Exception as e:
                    logger.error(f"Error terminating process: {e}")
        
        # Wait a moment for processes to terminate
        time.sleep(1)
        
        # Then force kill if needed
        for p in processes:
            if p is not None and p.is_alive():
                try:
                    logger.info(f"Force killing process {p.name}...")
                    os.kill(p.pid, signal.SIGKILL)
                    logger.info(f"Process {p.name} force killed")
                except Exception as e:
                    logger.error(f"Error force killing process: {e}")

    _env_setup_failures = []
    try:
        _failure_marker = _env_setup_failure_path(args)
        if os.path.exists(_failure_marker):
            with open(_failure_marker, encoding="utf-8") as file_obj:
                _env_setup_failures = [line for line in file_obj if line.strip()]
    except Exception as marker_exc:
        logger.error(f"Could not read env setup failure marker: {marker_exc}")

    if _env_setup_failures:
        # Exit non-zero so the dispatcher classifies this as retryable pre-start
        # infra -- "EnvironmentSetupError" is in its PRE_START_INFRA_SIGNATURES --
        # instead of recording a missing score for an episode that never ran.
        # get_unfinished() skips tasks that already have result.txt, so a retry
        # re-runs only the failed ones.
        logger.error(
            "EnvironmentSetupError: %d episode(s) never started because the "
            "environment could not be built; see %s",
            len(_env_setup_failures),
            _failure_marker,
        )
        sys.exit(1)

    _transport_marker = os.path.join(args.result_dir, "llm_transport_exhausted.jsonl")
    _transport_failures = []
    try:
        if os.path.exists(_transport_marker):
            with open(_transport_marker, encoding="utf-8") as file_obj:
                _transport_failures = [line for line in file_obj if line.strip()]
    except Exception as marker_exc:
        logger.error(f"Could not read llm transport failure marker: {marker_exc}")
    if _transport_failures:
        # One exhausted task is already unscored (no result.txt, no 0.0).
        # Do not exit the runner: sibling tasks have finished or been requeued,
        # and a process exit of 1 would fail the whole rep.
        logger.warning(
            "LLMTransportExhausted: %d episode(s) ended on Anthropic API error "
            "(attempt 12/12) after requeue and were left unscored; see %s. "
            "The runner continues.",
            len(_transport_failures),
            _transport_marker,
        )
