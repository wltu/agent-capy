"""Harbor custom agent adapter for agent-capy (Terminal-Bench).

Usage with Harbor:
    PYTHONPATH=. benchmarks/.venv/bin/harbor run \
        --dataset terminal-bench/terminal-bench-2-1 \
        --agent benchmarks.harbor_capy_agent:CapyAgent \
        --model ollama/qwen3.8-27b:latest \
        --base-url http://host.docker.internal:11434/v1 \
        --skip-credential-checks \
        --ak codeintel=treesitter \
        --ak max_turns=50
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shlex
from pathlib import Path
from typing import Any, override

from harbor.agents.agent_auth_resolution import ModelConnectionSpec, ProviderAccess
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.model_api_format import ModelApiFormat

_BENCHMARKS_DIR = Path(__file__).resolve().parent
_DEFAULT_BIN_DIR = _BENCHMARKS_DIR / "bin"
_DEFAULT_CONFIG_PATH = _BENCHMARKS_DIR / "capy-bench.toml"
_REMOTE_CAPY_BIN = "/usr/local/bin/capy"
_REMOTE_CONFIG_PATH = "/tmp/capy-bench.toml"
_REMOTE_INSTRUCTION_PATH = "/tmp/capy-instruction.txt"
_REMOTE_STREAM_PATH = "/tmp/capy-stream.jsonl"


def _resolve_local_binary(arch: str, override_path: str | None) -> Path:
    if override_path:
        path = Path(override_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Configured capy binary not found: {path}")
        return path

    normalized = arch.strip().lower()
    if normalized in ("aarch64", "arm64"):
        candidate = _DEFAULT_BIN_DIR / "capy-linux-aarch64"
    elif normalized in ("x86_64", "amd64"):
        candidate = _DEFAULT_BIN_DIR / "capy-linux-x86_64"
    else:
        raise RuntimeError(f"Unsupported container architecture for capy: {arch!r}")

    if not candidate.is_file():
        native = _BENCHMARKS_DIR.parent / "target" / "release" / "capy"
        host_arch = platform.machine().strip().lower()
        if (
            platform.system().lower() == "linux"
            and native.is_file()
            and host_arch in (normalized, "amd64" if normalized == "x86_64" else "arm64")
        ):
            return native
        raise FileNotFoundError(
            f"Linux capy binary for {normalized} not found at {candidate}. "
            "Build it first with `cargo build --release --bin capy` (on Linux) or "
            "`cargo zigbuild --release --target <arch>-unknown-linux-gnu`."
        )
    return candidate


_PROVIDER_ALIASES = {"google": "gemini"}


def _normalize_provider(provider: str) -> str:
    low = provider.strip().lower()
    return _PROVIDER_ALIASES.get(low, low)


def _split_provider_and_model(
    model_name: str | None, explicit_provider: str | None
) -> tuple[str, str]:
    norm_explicit = _normalize_provider(explicit_provider) if explicit_provider else None
    if not model_name:
        return (norm_explicit or "ollama", "qwen3.8-27b:latest")

    if "/" in model_name:
        prefix, rest = model_name.split("/", 1)
        norm_prefix = _normalize_provider(prefix)
        if norm_explicit is None:
            return (norm_prefix, rest)
        if norm_prefix == norm_explicit:
            return (norm_explicit, rest)
        return (norm_explicit, model_name)

    return (norm_explicit or "ollama", model_name)


class CapyAgent(BaseAgent):
    """Runs the cross-compiled Linux `capy` binary headlessly inside Harbor containers."""

    capabilities = AgentCapabilities(base_url=True)
    MODEL_CONNECTION = ModelConnectionSpec(
        base_url_destination_names={"default": None},
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=[
                "ANTHROPIC_API_KEY",
                "OPENAI_API_KEY",
                "GEMINI_API_KEY",
            ],
            base_url_candidate_names=["OLLAMA_HOST", "OPENAI_BASE_URL"],
        ),
        supported_api_formats=[
            ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
            ModelApiFormat.ANTHROPIC_MESSAGES,
            ModelApiFormat.GOOGLE_GENERATE_CONTENT,
        ],
    )

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        provider: str | None = None,
        endpoint: str | None = None,
        codeintel: str | None = None,
        attempts: int = 1,
        max_turns: int = 100,
        context_window: int = 65536,
        reserve_output: int = 16384,
        temperature: float | None = 0.0,
        timeout_secs: int = 120,
        binary_path: str | None = None,
        config_path: str | None = None,
        extra_args: list[str] | str | None = None,
        **kwargs: Any,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._provider_override = provider
        self._endpoint_override = endpoint or self._base_url
        self._codeintel = codeintel
        self._attempts = int(attempts)
        self._max_turns = int(max_turns)
        self._context_window = int(context_window)
        self._reserve_output = int(reserve_output)
        self._temperature = float(temperature) if temperature is not None else None
        self._timeout_secs = int(timeout_secs)
        self._binary_path = binary_path
        self._config_path = (
            Path(config_path).expanduser().resolve()
            if config_path
            else _DEFAULT_CONFIG_PATH
        )
        if isinstance(extra_args, str):
            self._extra_args = shlex.split(extra_args)
        elif extra_args:
            self._extra_args = list(extra_args)
        else:
            self._extra_args = []

    @staticmethod
    @override
    def name() -> str:
        return "capy"

    @override
    def version(self) -> str | None:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        arch_res = await environment.exec("uname -m", timeout_sec=15)
        if arch_res.return_code != 0 or not (arch_res.stdout or "").strip():
            raise RuntimeError(
                f"Failed to detect container architecture: {arch_res.stderr}"
            )
        arch = arch_res.stdout.strip()
        local_bin = _resolve_local_binary(arch, self._binary_path)

        await environment.upload_file(local_bin, _REMOTE_CAPY_BIN)
        await environment.upload_file(self._config_path, _REMOTE_CONFIG_PATH)

        chmod_res = await environment.exec(
            f"chmod +x {shlex.quote(_REMOTE_CAPY_BIN)} && "
            f"{shlex.quote(_REMOTE_CAPY_BIN)} --version",
            timeout_sec=30,
        )
        if chmod_res.return_code != 0:
            raise RuntimeError(
                f"Uploaded capy binary failed health check inside container: "
                f"stdout={chmod_res.stdout!r} stderr={chmod_res.stderr!r}"
            )

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        provider, model = _split_provider_and_model(
            self.model_name, self._provider_override
        )
        conn = getattr(self, "model_connection", None)
        conn_base_url = getattr(conn, "execution_base_url", None) if conn else None
        endpoint = self._endpoint_override or conn_base_url or (
            "http://host.docker.internal:8080/v1"
            if provider == "capy-infer"
            else "http://host.docker.internal:11434/v1"
            if provider == "ollama"
            else None
        )

        # Upload prompt via file so arbitrary quotes/newlines never break shell escaping.
        local_prompt = self.logs_dir / "instruction.txt"
        local_prompt.write_text(instruction, encoding="utf-8")
        await environment.upload_file(local_prompt, _REMOTE_INSTRUCTION_PATH)

        argv: list[str] = [
            _REMOTE_CAPY_BIN,
            "-p",
            "--allow-writes",
            "--dangerously-allow-all",
            "--no-sandbox",
            "--output-format",
            "stream-json",
            "--config",
            _REMOTE_CONFIG_PATH,
            "--provider",
            provider,
            "--model",
            model,
            "--max-turns",
            str(self._max_turns),
            "--context-window",
            str(self._context_window),
            "--reserve-output",
            str(self._reserve_output),
            "--timeout",
            str(self._timeout_secs),
        ]
        if endpoint:
            argv.extend(["--endpoint", endpoint])
        if self._temperature is not None:
            argv.extend(["--temperature", str(self._temperature)])
        if self._codeintel:
            argv.extend(["--codeintel", self._codeintel])
        if self._attempts > 1:
            argv.extend(["--attempts", str(self._attempts), "--apply"])
            has_judge = any(
                arg == "--check"
                or arg.startswith("--check=")
                or arg == "--model-judge"
                for arg in self._extra_args
            )
            if not has_judge:
                argv.append("--model-judge")
        argv.extend(self._extra_args)

        # Write stream & stderr directly into Harbor's mounted agent logs dir when available so
        # logs and token metrics survive trial timeouts (`CancelledError`).
        env_logs_dir = getattr(self, "environment_logs_dir", None)
        if env_logs_dir:
            remote_stream = f"{env_logs_dir}/capy-stream.jsonl"
            remote_stderr = f"{env_logs_dir}/capy-stderr.log"
        else:
            remote_stream = _REMOTE_STREAM_PATH
            remote_stderr = "/tmp/capy-stderr.log"

        cmd = (
            f"{shlex.join(argv)} < {shlex.quote(_REMOTE_INSTRUCTION_PATH)} "
            f"> {shlex.quote(remote_stream)} 2> {shlex.quote(remote_stderr)}"
        )

        env: dict[str, str] = {}
        conn_env = getattr(conn, "env", None) if conn else None
        if isinstance(conn_env, dict):
            env.update(conn_env)
        env.update(self._extra_env)
        for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            if key not in env and os.environ.get(key):
                env[key] = os.environ[key]
        if (
            provider == "openai"
            and "OPENAI_API_KEY" not in env
            and os.environ.get("OPENROUTER_API_KEY")
        ):
            env["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]

        local_stream = self.logs_dir / "capy-stream.jsonl"
        local_stderr = self.logs_dir / "capy-stderr.log"
        return_code = -1
        exec_result = None
        cancelled = False
        try:
            exec_result = await environment.exec(cmd, env=env or None)
            return_code = exec_result.return_code
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            try:
                if not cancelled and not local_stream.is_file():
                    try:
                        await environment.download_file(remote_stream, local_stream)
                    except Exception as exc:
                        self.logger.warning("Failed to download capy stream log: %s", exc)
                        if exec_result and exec_result.stdout:
                            local_stream.write_text(exec_result.stdout, encoding="utf-8")

                if not cancelled and not local_stderr.is_file():
                    try:
                        await environment.download_file(remote_stderr, local_stderr)
                    except Exception:
                        if exec_result and exec_result.stderr:
                            local_stderr.write_text(exec_result.stderr, encoding="utf-8")
            finally:
                self._populate_context_from_stream(local_stream, context, return_code)

    def _populate_context_from_stream(
        self, stream_path: Path, context: AgentContext, return_code: int
    ) -> None:
        if not stream_path.is_file():
            context.metadata = {"return_code": return_code}
            return

        total_prompt = 0
        total_completion = 0
        total_cost: float | None = None
        final_result: dict[str, Any] | None = None

        for raw_line in stream_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = event.get("type")
            if etype == "usage":
                total_prompt += int(event.get("prompt_tokens") or 0)
                total_completion += int(event.get("completion_tokens") or 0)
                if event.get("cost_usd") is not None:
                    total_cost = (total_cost or 0.0) + float(event["cost_usd"])
            elif etype == "result":
                final_result = event

        if final_result:
            usage = final_result.get("usage") or {}
            context.n_input_tokens = int(usage.get("prompt_tokens", total_prompt))
            context.n_output_tokens = int(usage.get("completion_tokens", total_completion))
            if usage.get("cost_usd") is not None:
                context.cost_usd = float(usage["cost_usd"])
            elif total_cost is not None:
                context.cost_usd = total_cost
            context.metadata = {
                "return_code": return_code,
                "status": final_result.get("status"),
                "turns": final_result.get("turns"),
                "resets": final_result.get("resets", 0),
                "early_wrap_ups": final_result.get("early_wrap_ups", 0),
                "session_id": final_result.get("session_id"),
                "error": final_result.get("error"),
            }
        else:
            if total_prompt or total_completion:
                context.n_input_tokens = total_prompt
                context.n_output_tokens = total_completion
            if total_cost is not None:
                context.cost_usd = total_cost
            context.metadata = {"return_code": return_code}
