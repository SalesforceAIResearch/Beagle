"""Runtime selection: config → a concrete :class:`ContainerRuntime`.

The one bit of new glue over the ported runtimes — picks ``local``, ``xrlenv-cluster`` or
``benchmark-managed`` from a run config.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beagle.rollout.runtime.protocol import ContainerRuntime
from beagle.rollout.runtime.runtime import ExecResult, LocalDockerRuntime
from beagle.rollout.runtime.xrlenv_runtime import XrlenvDockerRuntime


@dataclass
class RuntimeConfig:
    """Selects and parameterizes the runtime."""

    kind: str = "local"  # "local" | "xrlenv-cluster" | "benchmark-managed"
    grpc_host: str | None = None
    grpc_port: int | None = None
    token: str | None = None
    run_id: str | None = None
    artifact_root: Path | None = None
    options: dict[str, Any] = field(default_factory=dict)


class NoOpContainerRuntime:
    """The runtime of kind ``benchmark-managed``: the benchmark's own runner starts and stops its
    environments (for example cloud VMs), so this process provisions nothing.

    ``acquire`` hands back an inert handle and ``destroy`` does nothing. ``exec`` never raises (the
    protocol's rule) but reports exit 127, command not run: there is no container to run it in, and
    reporting success for a command that never ran would hide the mistake.
    """

    kind = "benchmark-managed"

    def acquire(self, *, image: str, **kwargs: Any) -> dict[str, str]:
        return {"kind": self.kind, "image": image}

    def exec(self, handle: Any, command: list[str], **kwargs: Any) -> ExecResult:
        return ExecResult(
            returncode=127, stdout="",
            stderr=("runtime kind 'benchmark-managed' runs no commands: the benchmark's own "
                    f"runner owns its environments (asked to run {command!r})"))

    def destroy(self, handle: Any) -> None:
        return None


def build_runtime(config: RuntimeConfig) -> ContainerRuntime:
    """Instantiate the runtime named by ``config.kind``."""
    if config.kind == "local":
        return LocalDockerRuntime()
    if config.kind == "xrlenv-cluster":
        return XrlenvDockerRuntime(
            grpc_host=config.grpc_host,
            grpc_port=config.grpc_port,
            consumer_token=config.token,
            run_id=config.run_id,
        )
    if config.kind == "benchmark-managed":
        return NoOpContainerRuntime()
    raise ValueError(f"unknown runtime kind {config.kind!r}")


__all__ = ["NoOpContainerRuntime", "RuntimeConfig", "build_runtime"]
