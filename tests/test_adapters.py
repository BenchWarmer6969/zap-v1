"""Tests for Zap Antigravity PreToolUse hooks and cross-agent config adapters."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zap import unpack
from zap.adapters import export_cfgs, install_agy
from zap.hooks_handler import on_hook


class TestZapHooksAndAdapters(unittest.TestCase):
    def test_pre_tool_use_hook_packs_large_subagent_prompt(self) -> None:
        root = Path(__file__).resolve().parents[1]
        large_prompt = (
            "Please inspect https://api.payments.internal.company.com/v2/transactions/authorize "
            "and verify https://api.payments.internal.company.com/v2/transactions/authorize against "
            "customer_authentication_service_validator_module and confirm that "
            "customer_authentication_service_validator_module rejects invalid tokens cleanly across "
            "customer_authentication_service_validator_module endpoints."
        )
        payload = {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "id": "tool_123",
                "name": "invoke_subagent",
                "args": {"TypeName": "research", "Role": "Reviewer", "Prompt": large_prompt},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["PLUGIN_DATA"] = tmp
            env["PYTHONIOENCODING"] = "utf-8"

            proc = subprocess.run(
                [sys.executable, "src/zap/hooks_handler.py"],
                cwd=str(root),
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                encoding="utf-8",
                env=env,
                timeout=10,
                check=True,
            )
            out = json.loads(proc.stdout)
            self.assertEqual(out["decision"], "allow")
            self.assertIn("overwrite", out)
            packed_prompt = out["overwrite"]["Prompt"]
            self.assertLess(len(packed_prompt), len(large_prompt))
            decoded = unpack(packed_prompt).out
            self.assertIn("https://api.payments.internal.company.com/v2/transactions/authorize", decoded)
            self.assertIn("customer_authentication_service_validator_module", decoded)

    def test_hook_ignores_small_or_unrelated_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_small = on_hook(
                {
                    "hookEventName": "PreToolUse",
                    "toolCall": {"name": "invoke_subagent", "args": {"Prompt": "Short prompt"}},
                },
                store_dir=Path(tmp),
            )
            self.assertEqual(out_small, {"decision": "allow"})

            out_other = on_hook(
                {
                    "hookEventName": "PreToolUse",
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "echo " + "x" * 400}},
                },
                store_dir=Path(tmp),
            )
            self.assertEqual(out_other, {"decision": "allow"})

    def test_export_configs_and_plugin_install(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exported = export_cfgs(plugin_root=root, out_dir=tmp_path / "agents")
            self.assertTrue(Path(exported["claude_mcp"]).exists())
            self.assertTrue(Path(exported["cursor_mcp"]).exists())
            self.assertTrue(Path(exported["gemini_cli_settings"]).exists())

            installed = install_agy(source_root=root, target_dir=tmp_path / "agy-plugin", remove_legacy=False)
            self.assertTrue((installed / "plugin.json").exists())
            self.assertTrue((installed / "mcp_config.json").exists())
            self.assertTrue((installed / "hooks.json").exists())
            self.assertTrue((installed / "rules" / "AGENTS.md").exists())
            self.assertTrue((installed / "skills" / "zap" / "SKILL.md").exists())
            self.assertTrue((installed / "assets" / "logo.svg").exists())


if __name__ == "__main__":
    unittest.main()
