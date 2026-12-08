"""Subprocess end-to-end tests for Zap MCP stdio server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestZapMCPServer(unittest.TestCase):
    def test_mcp_stdio_roundtrip(self) -> None:
        root = Path(__file__).resolve().parents[1]
        server = root / "src" / "zap" / "mcp_server.py"
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root / "src")
            env["ZAP_DATA_DIR"] = tmp
            env["PYTHONIOENCODING"] = "utf-8"

            sample = (
                "In order to validate https://api.payments.internal.company.com/v2/auth "
                "make sure that https://api.payments.internal.company.com/v2/auth checks "
                "customer_session_validator_middleware as well as customer_session_validator_middleware logs."
            )

            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "pack", "arguments": {"text": sample}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "check", "arguments": {"text": sample}}},
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "send", "arguments": {"text": sample, "target": "dry_run"}}},
                {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "cmp", "arguments": {"text": sample}}},
                {"jsonrpc": "2.0", "id": 7, "method": "resources/list"},
                {"jsonrpc": "2.0", "id": 8, "method": "resources/read", "params": {"uri": "zap://spec/1"}},
            ]
            stdin_data = "\n".join(json.dumps(r) for r in requests) + "\n"
            proc = subprocess.run(
                [sys.executable, "-u", str(server)],
                input=stdin_data,
                text=True,
                capture_output=True,
                encoding="utf-8",
                env=env,
                timeout=15,
                check=True,
            )

            responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            by_id = {r["id"]: r for r in responses}

            self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "zap")
            tool_names = {t["name"] for t in by_id[2]["result"]["tools"]}
            self.assertEqual(tool_names, {"pack", "unpack", "check", "cmp", "send", "cfgs", "stats", "hooks"})
            for t in by_id[2]["result"]["tools"]:
                self.assertLessEqual(len("mcp_zap_zap_" + t["name"]), 64)

            pack_data = by_id[3]["result"]["structuredContent"]
            self.assertTrue(pack_data["sem_ok"])
            self.assertGreater(pack_data["saved"], 0)

            chk_data = by_id[4]["result"]["structuredContent"]
            self.assertTrue(chk_data["ok"])

            send_data = by_id[5]["result"]["structuredContent"]
            self.assertEqual(send_data["status"], "prepared_not_sent")
            self.assertEqual(send_data["sent_prompt"], pack_data["out"])

            cmp_data = by_id[6]["result"]["structuredContent"]
            self.assertIn("short", cmp_data)
            self.assertIn("sem", cmp_data)
            self.assertIn("ultra", cmp_data)

            self.assertIn("ZAP-1 Spec:", by_id[8]["result"]["contents"][0]["text"])


if __name__ == "__main__":
    unittest.main()
