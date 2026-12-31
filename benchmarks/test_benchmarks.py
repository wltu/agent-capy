"""Unit tests for benchmarks/harbor_capy_agent.py and benchmarks/run_swebench.py."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

_BENCHMARKS_DIR = Path(__file__).resolve().parent


def _load_swebench():
    sys.modules.setdefault("datasets", types.SimpleNamespace(load_dataset=None))
    spec = importlib.util.spec_from_file_location(
        "bench_run_swebench", _BENCHMARKS_DIR / "run_swebench.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_harbor_agent():
    for name in [
        "harbor",
        "harbor.agents",
        "harbor.agents.agent_auth_resolution",
        "harbor.agents.base",
        "harbor.agents.capabilities",
        "harbor.environments",
        "harbor.environments.base",
        "harbor.models",
        "harbor.models.agent",
        "harbor.models.agent.context",
        "harbor.models.model_api_format",
    ]:
        sys.modules.setdefault(name, types.ModuleType(name))

    sys.modules["harbor.agents.agent_auth_resolution"].ModelConnectionSpec = lambda **kw: kw
    sys.modules["harbor.agents.agent_auth_resolution"].ProviderAccess = lambda **kw: kw

    class _FakeBase:
        def __init__(self, logs_dir: Path, model_name: str | None = None, **kw):
            self.logs_dir = logs_dir
            self.model_name = model_name
            self._base_url = None
            self._extra_env: dict[str, str] = dict(kw.get("extra_env") or {})
            self.mcp_servers = kw.get("mcp_servers") or []
            self.skills_dir = kw.get("skills_dir")
            self.model_connection = None
            self.environment_logs_dir = None
            self.logger = types.SimpleNamespace(warning=lambda *a, **k: None)

    sys.modules["harbor.agents.base"].BaseAgent = _FakeBase
    sys.modules["harbor.agents.capabilities"].AgentCapabilities = lambda **kw: kw
    sys.modules["harbor.environments.base"].BaseEnvironment = object
    sys.modules["harbor.models.agent.context"].AgentContext = object
    sys.modules["harbor.models.model_api_format"].ModelApiFormat = types.SimpleNamespace(
        OPENAI_CHAT_COMPLETIONS="oai",
        ANTHROPIC_MESSAGES="ant",
        GOOGLE_GENERATE_CONTENT="goog",
    )

    spec = importlib.util.spec_from_file_location(
        "bench_harbor_capy_agent", _BENCHMARKS_DIR / "harbor_capy_agent.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class BenchmarkTests(unittest.TestCase):
    def test_stratified_sample_is_proportional_and_deterministic(self) -> None:
        mod = _load_swebench()
        items = [{"instance_id": f"a-{i:02d}", "repo": "repo-a"} for i in range(80)] + [
            {"instance_id": f"b-{i:02d}", "repo": "repo-b"} for i in range(20)
        ]
        s1 = mod.stratified_sample(items, 10, 42)
        s2 = mod.stratified_sample(items, 10, 42)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 10)
        self.assertEqual(sum(1 for x in s1 if x["repo"] == "repo-a"), 8)
        self.assertEqual(sum(1 for x in s1 if x["repo"] == "repo-b"), 2)

    def test_split_provider_and_model_handles_aliases_and_slashed_ids(self) -> None:
        mod = _load_harbor_agent()
        self.assertEqual(
            mod._split_provider_and_model("google/gemini-2.5-pro", None),
            ("gemini", "gemini-2.5-pro"),
        )
        self.assertEqual(
            mod._split_provider_and_model("meta-llama/Llama-3.3-70B", "openai"),
            ("openai", "meta-llama/Llama-3.3-70B"),
        )
        self.assertEqual(
            mod._split_provider_and_model("capy-infer/muse-glimmer-1.5-4bit", None),
            ("capy-infer", "muse-glimmer-1.5-4bit"),
        )

    def test_harbor_agent_merges_model_connection_and_preserves_logs_on_timeout(self) -> None:
        mod = _load_harbor_agent()
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            agent = mod.CapyAgent(
                logs_dir=logs_dir,
                model_name="anthropic/claude-sonnet-4-6",
                extra_args='--check "pytest -q"',
            )
            self.assertEqual(agent._extra_args, ["--check", "pytest -q"])
            agent.model_connection = types.SimpleNamespace(
                env={"ANTHROPIC_API_KEY": "sk-test-conn"},
                execution_base_url="https://proxy.example/v1",
            )
            agent.environment_logs_dir = str(logs_dir)

            seen: dict[str, object] = {}

            class _FakeEnv:
                async def upload_file(self, src: Path, dst: str) -> None:
                    seen["uploaded"] = (src, dst)

                async def exec(self, cmd: str, env=None, timeout_sec=None):
                    if cmd.startswith("[ -d "):
                        return types.SimpleNamespace(return_code=0, stdout="", stderr="")
                    seen["cmd"] = cmd
                    seen["env"] = env
                    # Simulate partial streamed usage before Harbor cancels on timeout.
                    (logs_dir / "capy-stream.jsonl").write_text(
                        json.dumps(
                            {
                                "type": "usage",
                                "prompt_tokens": 120,
                                "completion_tokens": 45,
                                "cached_tokens": 96,
                                "cost_usd": 0.00042,
                            }
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    raise asyncio.CancelledError()

                async def download_file(self, src: str, dst: Path) -> None:
                    raise asyncio.CancelledError()

            ctx = types.SimpleNamespace(
                n_input_tokens=0,
                n_cache_tokens=None,
                n_output_tokens=0,
                cost_usd=None,
                metadata=None,
            )
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(agent.run("solve it", _FakeEnv(), ctx))

            self.assertEqual(seen["env"]["ANTHROPIC_API_KEY"], "sk-test-conn")
            self.assertIn("--endpoint https://proxy.example/v1", str(seen["cmd"]))
            self.assertIn("--allow-outside-root", str(seen["cmd"]))
            self.assertNotIn("--temperature", str(seen["cmd"]))
            self.assertEqual(ctx.n_input_tokens, 120)
            self.assertEqual(ctx.n_cache_tokens, 96)
            self.assertEqual(ctx.n_output_tokens, 45)
            self.assertAlmostEqual(ctx.cost_usd, 0.00042)
            self.assertEqual(ctx.metadata["return_code"], -1)

    def test_harbor_agent_wires_skills_and_mcp_servers(self) -> None:
        mod = _load_harbor_agent()
        caps = mod.CapyAgent.capabilities
        self.assertTrue(caps["base_url"])
        self.assertTrue(caps["skills"])
        self.assertTrue(caps["mcp_servers"])
        self.assertTrue(caps["mcp_http_headers"])

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            mcp_srv = types.SimpleNamespace(
                name="playwright",
                transport="sse",
                url="http://playwright-mcp:3080/sse",
                command=None,
                args=[],
                headers={"Authorization": "Bearer ${MCP_TOKEN}"},
            )
            agent = mod.CapyAgent(
                logs_dir=logs_dir,
                model_name="openai/deepseek/deepseek-v4.1-flash-1214",
                mcp_servers=[mcp_srv],
                skills_dir="/app/site/.agents/skills",
                extra_env={"MCP_TOKEN": "tok-123"},
            )
            self.assertEqual(agent._max_turns, 200)

            uploads: dict[str, str] = {}

            class _FakeEnv:
                async def upload_file(self, src: Path, dst: str) -> None:
                    uploads[dst] = src.read_text(encoding="utf-8")

                async def exec(self, cmd: str, env=None, timeout_sec=None):
                    if "===SKILL_PATH:" in cmd:
                        return types.SimpleNamespace(
                            return_code=0,
                            stdout=(
                                "===SKILL_PATH:/app/site/.agents/skills/cls/SKILL.md===\n"
                                "---\n"
                                "name: fix-cls\n"
                                "description: Diagnose and fix cumulative layout shift\n"
                                "---\n"
                                "# Instructions\n"
                            ),
                            stderr="",
                        )
                    return types.SimpleNamespace(return_code=0, stdout="", stderr="")

                async def download_file(self, src: str, dst: Path) -> None:
                    dst.write_text("", encoding="utf-8")

            ctx = types.SimpleNamespace(
                n_input_tokens=0, n_output_tokens=0, cost_usd=None, metadata=None
            )
            asyncio.run(agent.run("fix layout shift", _FakeEnv(), ctx))

            cfg_text = uploads[mod._REMOTE_CONFIG_PATH]
            self.assertIn("[mcp_servers.playwright]", cfg_text)
            self.assertIn('transport = "sse"', cfg_text)
            self.assertIn('url = "http://playwright-mcp:3080/sse"', cfg_text)
            self.assertIn('"Authorization" = "Bearer tok-123"', cfg_text)
            # Plaintext MCP headers must never be persisted inside logs_dir.
            self.assertFalse((logs_dir / "capy-bench.toml").exists())

            prompt_text = uploads[mod._REMOTE_INSTRUCTION_PATH]
            self.assertIn("## Available Skills", prompt_text)
            self.assertIn("**fix-cls**", prompt_text)
            self.assertIn("/app/site/.agents/skills/cls/SKILL.md", prompt_text)
            self.assertIn("Diagnose and fix cumulative layout shift", prompt_text)

    def test_render_mcp_servers_toml_and_parse_skills_edge_cases(self) -> None:
        mod = _load_harbor_agent()
        servers = [
            types.SimpleNamespace(
                name="foo.bar",
                transport="http",
                url="https://api.example/mcp",
                headers={
                    "X-Env": "${APP_ENV:-prod}",
                    "Authorization": "Bearer ${MISSING_TOK:-}",
                },
            ),
            types.SimpleNamespace(
                name="foo_bar",
                transport="stdio",
                command="npx",
                args=["-y", "mcp-server"],
                headers={},
            ),
        ]
        rendered = mod._render_mcp_servers_toml(servers, {})
        self.assertIn("[mcp_servers.foo_bar]", rendered)
        self.assertIn("[mcp_servers.foo_bar_2]", rendered)
        self.assertIn('transport = "streamable-http"', rendered)
        self.assertIn('"X-Env" = "prod"', rendered)
        self.assertIn('"Authorization" = "Bearer "', rendered)
        self.assertIn('command = "npx"', rendered)
        self.assertIn('args = ["-y", "mcp-server"]', rendered)

        # Multi-line YAML block-scalar description and frontmatter-without-description fallback.
        raw_skills = (
            "===SKILL_PATH:/skills/my skill/SKILL.md===\n"
            "---\n"
            "name: folded-skill\n"
            "description: >\n"
            "  First line of folded\n"
            "  description text.\n"
            "---\n"
            "# Heading\n"
            "===SKILL_PATH:/skills/nodesc/SKILL.md===\n"
            "---\n"
            "name: no-desc-skill\n"
            "---\n"
            "# Heading\n"
            "Actual body summary line.\n"
        )
        catalog = mod._parse_skills_output("/skills", raw_skills)
        self.assertIn("**folded-skill** (`/skills/my skill/SKILL.md`): First line of folded description text.", catalog)
        self.assertIn("**no-desc-skill** (`/skills/nodesc/SKILL.md`): Actual body summary line.", catalog)
        self.assertNotIn(": >", catalog)
        self.assertNotIn(": name: no-desc-skill", catalog)

        # Empty skills output falls back to directory inspection guidance.
        empty_catalog = mod._parse_skills_output("/skills", "")
        self.assertIn("installed in `/skills`", empty_catalog)

    def test_populate_context_preserves_result_with_unicode_line_separators(self) -> None:
        mod = _load_harbor_agent()
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            agent = mod.CapyAgent(logs_dir=logs_dir, model_name="openai/test")
            stream = logs_dir / "capy-stream.jsonl"
            # Raw U+2028 / U+2029 inside JSON string values are valid JSON (and emitted by
            # serde_json unescaped), which `str.splitlines()` would split and corrupt.
            result_line = json.dumps(
                {
                    "type": "result",
                    "status": "ok",
                    "turns": 164,
                    "session_id": "sess-123",
                    "tool_calls": [
                        {"name": "bash", "output": "pdf\u2028line\u2029break\x85end"}
                    ],
                    "usage": {
                        "prompt_tokens": 9000,
                        "completion_tokens": 1200,
                        "cached_tokens": 7500,
                        "cost_usd": 0.00315,
                    },
                    "error": None,
                },
                ensure_ascii=False,
            )
            stream.write_text(result_line + "\n", encoding="utf-8")
            ctx = types.SimpleNamespace(
                n_input_tokens=0,
                n_cache_tokens=None,
                n_output_tokens=0,
                cost_usd=None,
                metadata=None,
            )
            agent._populate_context_from_stream(stream, ctx, 0)
            self.assertEqual(ctx.n_input_tokens, 9000)
            self.assertEqual(ctx.n_cache_tokens, 7500)
            self.assertEqual(ctx.n_output_tokens, 1200)
            self.assertAlmostEqual(ctx.cost_usd, 0.00315)
            self.assertEqual(ctx.metadata["status"], "ok")
            self.assertEqual(ctx.metadata["turns"], 164)
            self.assertEqual(ctx.metadata["session_id"], "sess-123")

    def test_non_root_setup_avoids_unnecessary_chmod_and_falls_back_to_tmp_logs(self) -> None:
        mod = _load_harbor_agent()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            logs_dir = tmp_path / "logs"
            logs_dir.mkdir()
            fake_bin = tmp_path / "capy"
            fake_bin.write_text("#!/bin/sh\necho capy 1.0.0\n", encoding="utf-8")
            fake_bin.chmod(0o700)  # intentionally missing world +rx to verify 0755 staging

            agent = mod.CapyAgent(
                logs_dir=logs_dir,
                model_name="openai/test",
                binary_path=str(fake_bin),
            )
            agent.environment_logs_dir = "/logs/agent"

            uploaded_modes: dict[str, int] = {}
            exec_cmds: list[str] = []

            class _FakeEnv:
                async def upload_file(self, src: Path, dst: str) -> None:
                    uploaded_modes[dst] = src.stat().st_mode & 0o777

                async def exec(self, cmd: str, env=None, timeout_sec=None):
                    exec_cmds.append(cmd)
                    if cmd == "uname -m":
                        return types.SimpleNamespace(return_code=0, stdout="x86_64\n", stderr="")
                    if cmd.startswith("[ -d "):
                        # Simulate non-root container where /logs/agent is not writable.
                        return types.SimpleNamespace(return_code=1, stdout="", stderr="")
                    return types.SimpleNamespace(return_code=0, stdout="capy 1.0.0\n", stderr="")

                async def download_file(self, src: str, dst: Path) -> None:
                    if src == mod._REMOTE_STREAM_PATH:
                        dst.write_text(
                            json.dumps(
                                {
                                    "type": "result",
                                    "status": "ok",
                                    "turns": 3,
                                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                                }
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                    else:
                        dst.write_text("", encoding="utf-8")

            env = _FakeEnv()
            asyncio.run(agent.setup(env))
            self.assertEqual(uploaded_modes[mod._REMOTE_CAPY_BIN] & 0o555, 0o555)
            self.assertTrue(
                any("([ -x /usr/local/bin/capy ] || chmod +x /usr/local/bin/capy)" in c for c in exec_cmds),
                exec_cmds,
            )

            ctx = types.SimpleNamespace(
                n_input_tokens=0, n_output_tokens=0, cost_usd=None, metadata=None
            )
            asyncio.run(agent.run("do task", env, ctx))
            self.assertEqual(uploaded_modes[mod._REMOTE_INSTRUCTION_PATH] & 0o444, 0o444)
            run_cmd = exec_cmds[-1]
            self.assertIn(f"> {mod._REMOTE_STREAM_PATH}", run_cmd)
            self.assertEqual(ctx.metadata["status"], "ok")
            self.assertEqual(ctx.metadata["turns"], 3)

    def test_extract_git_diff_demuxes_stderr_warnings(self) -> None:
        mod = _load_swebench()

        class _FakeContainer:
            def exec_run(self, cmd, *, workdir=None, demux=False):
                assert demux is True
                return (
                    0,
                    (
                        b"diff --git a/foo.py b/foo.py\n+ok\n",
                        b"warning: LF will be replaced by CRLF in foo.py\n",
                    ),
                )

        patch = mod._extract_git_diff(_FakeContainer())
        self.assertEqual(patch, "diff --git a/foo.py b/foo.py\n+ok\n")
        self.assertNotIn("warning:", patch)


if __name__ == "__main__":
    unittest.main()
