"""Integration tests for Zap transparent background HTTP compression proxy."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zap import unpack
from zap.proxy import ProxyConfig, mk_proxy, xform


class _MockUpstreamHandler(BaseHTTPRequestHandler):
    received_requests: list[dict] = []

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.received_requests.append({"path": self.path, "body": body})

        if ":streamGenerateContent" in self.path or body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"chunk": 1}\n\n')
            self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        resp = json.dumps({"ok": True, "echo_path": self.path}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


class TestZapProxy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
        cls.upstream_port = cls.upstream.server_address[1]
        cls.upstream_thread = threading.Thread(target=cls.upstream.serve_forever, daemon=True)
        cls.upstream_thread.start()

        upstream_url = f"http://127.0.0.1:{cls.upstream_port}"
        cfg = ProxyConfig(
            host="127.0.0.1",
            port=0,
            mode="auto",
            min_chars=60,
            openai_upstream=upstream_url,
            anthropic_upstream=upstream_url,
            gemini_upstream=upstream_url,
            store_dir=Path(cls.tmp.name),
        )
        cls.proxy = mk_proxy(cfg)
        cls.proxy_port = cls.proxy.server_address[1]
        cls.proxy_thread = threading.Thread(target=cls.proxy.serve_forever, daemon=True)
        cls.proxy_thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.proxy.shutdown()
        cls.proxy.server_close()
        cls.upstream.shutdown()
        cls.upstream.server_close()
        cls.tmp.cleanup()

    def _post(self, path: str, payload: dict) -> tuple[dict, dict]:
        url = f"http://127.0.0.1:{self.proxy_port}{path}"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read().decode("utf-8")
            return (json.loads(raw) if raw.startswith("{") else {"raw": raw}), hdrs

    def test_openai_anthropic_gemini_interception(self) -> None:
        verbose = (
            "In order to configure https://api.payments.internal.company.com/v2/transactions/authorize "
            "please make sure that https://api.payments.internal.company.com/v2/transactions/authorize "
            "validates customer_authentication_service tokens as well as logging failures from "
            "customer_authentication_service without dropping any customer_authentication_service metadata."
        )

        _MockUpstreamHandler.received_requests.clear()
        _, hdrs = self._post(
            "/v1/chat/completions",
            {"model": "gpt-4o", "messages": [{"role": "user", "content": verbose}]},
        )
        self.assertEqual(hdrs.get("x-zap-meaning-lossless"), "true")
        self.assertGreater(int(hdrs.get("x-zap-saved-tokens", "0")), 0)
        sent_oai = _MockUpstreamHandler.received_requests[-1]["body"]
        dec_oai = unpack([m for m in sent_oai["messages"] if m["role"] == "user"][0]["content"]).out
        self.assertIn("https://api.payments.internal.company.com/v2/transactions/authorize", dec_oai)
        self.assertIn("customer_authentication_service", dec_oai)
        self.assertIn("without", dec_oai)

        _MockUpstreamHandler.received_requests.clear()
        _, hdrs = self._post(
            "/v1/messages",
            {
                "model": "claude-3-5-sonnet-latest",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": [{"type": "text", "text": verbose}]}],
            },
        )
        self.assertEqual(hdrs.get("x-zap-meaning-lossless"), "true")
        self.assertGreater(int(hdrs.get("x-zap-saved-tokens", "0")), 0)
        sent_ant = _MockUpstreamHandler.received_requests[-1]["body"]
        dec_ant = unpack(sent_ant["messages"][0]["content"][0]["text"]).out
        self.assertIn("https://api.payments.internal.company.com/v2/transactions/authorize", dec_ant)

        _MockUpstreamHandler.received_requests.clear()
        _, hdrs = self._post(
            "/v1beta/models/gemini-2.5-flash:generateContent",
            {"contents": [{"role": "user", "parts": [{"text": verbose}]}]},
        )
        self.assertEqual(hdrs.get("x-zap-meaning-lossless"), "true")
        self.assertGreater(int(hdrs.get("x-zap-saved-tokens", "0")), 0)
        sent_gem = _MockUpstreamHandler.received_requests[-1]["body"]
        dec_gem = unpack(sent_gem["contents"][0]["parts"][0]["text"]).out
        self.assertIn("customer_authentication_service", dec_gem)

        exact_payload, exact_summary = xform(
            "openai",
            {"model": "gpt-4o", "messages": [{"role": "user", "content": verbose}]},
            mode="exact",
            min_chars=60,
        )
        self.assertTrue(exact_summary["byte_ok"])
        exact_user = [m for m in exact_payload["messages"] if m["role"] == "user"][0]["content"]
        self.assertEqual(unpack(exact_user).out, verbose)

    def test_streaming_sse_and_local_endpoints(self) -> None:
        verbose = "Repeat_long_identifier_service_alpha " * 6
        body, hdrs = self._post(
            "/v1/chat/completions",
            {"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": verbose}]},
        )
        self.assertIn("data: [DONE]", body["raw"])
        self.assertGreater(int(hdrs.get("x-zap-saved-tokens", "0")), 0)

        with urllib.request.urlopen(f"http://127.0.0.1:{self.proxy_port}/stats", timeout=5) as r:
            stats = json.loads(r.read().decode("utf-8"))
        self.assertGreaterEqual(stats["reqs"], 1)
        self.assertGreater(stats["saved_tok"], 0)


if __name__ == "__main__":
    unittest.main()
