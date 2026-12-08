"""Transparent background HTTP compression proxy for OpenAI, Anthropic, and Gemini AI agents."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from zap.codec import check, pack, unpack  # noqa: E402
from zap.lexicon import ZAP_LEGEND  # noqa: E402


def data_dir() -> Path:
    env_dir = os.environ.get("ZAP_DATA_DIR") or os.environ.get("PLUGIN_DATA")
    return Path(env_dir) if env_dir else (Path.home() / ".zap")


@dataclass
class ProxyConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    mode: str = "auto"
    min_chars: int = 80
    openai_upstream: str = "https://api.openai.com"
    anthropic_upstream: str = "https://api.anthropic.com"
    gemini_upstream: str = "https://generativelanguage.googleapis.com"
    store_dir: Path = field(default_factory=data_dir)


class StatsTracker:
    """Thread-safe persistent token savings and lossless-verification tracker."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.lock = threading.Lock()
        self.reqs = 0
        self.packed = 0
        self.src_tok = 0
        self.out_tok = 0
        self.saved_tok = 0
        self.verified = 0
        self.recent: list[dict[str, Any]] = []
        self._path = self.store_dir / "stats.jsonl"

    def record(self, entry: dict[str, Any]) -> None:
        with self.lock:
            self.reqs += 1
            if entry.get("saved", 0) > 0:
                self.packed += 1
            self.src_tok += int(entry.get("src_tok", 0))
            self.out_tok += int(entry.get("out_tok", 0))
            self.saved_tok += int(entry.get("saved", 0))
            if entry.get("sem_ok", entry.get("byte_ok", False)):
                self.verified += 1
            self.recent.append(entry)
            if len(self.recent) > 50:
                self.recent = self.recent[-50:]
            try:
                self.store_dir.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError:
                pass

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            pct = (self.saved_tok / self.src_tok * 100.0) if self.src_tok > 0 else 0.0
            return {
                "reqs": self.reqs,
                "packed": self.packed,
                "src_tok": self.src_tok,
                "out_tok": self.out_tok,
                "saved_tok": self.saved_tok,
                "pct": round(pct, 2),
                "verified": self.verified,
                "recent": list(self.recent[-10:]),
            }


def _pack_str(text: str, mode: str, min_chars: int) -> tuple[str, dict[str, Any]]:
    if len(text) < min_chars:
        return text, {
            "src_tok": 0,
            "out_tok": 0,
            "saved": 0,
            "static_n": 0,
            "byte_ok": True,
            "sem_ok": True,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    res = pack(text, mode=mode)
    return res.out, {
        "src_tok": res.src_tok,
        "out_tok": res.out_tok,
        "saved": max(0, res.saved),
        "static_n": res.static_n,
        "byte_ok": res.byte_ok,
        "sem_ok": res.sem_ok,
        "mode": res.mode,
        "sha256": res.sha256,
    }


def _inject_legend_oai(messages: list[dict[str, Any]]) -> None:
    for msg in messages:
        if msg.get("role") in ("system", "developer"):
            c = msg.get("content")
            if isinstance(c, str):
                if "ZAP-1 Spec:" not in c:
                    msg["content"] = f"{c}\n\n{ZAP_LEGEND}"
                return
            if isinstance(c, list):
                joined = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
                if "ZAP-1 Spec:" not in joined:
                    c.append({"type": "text", "text": ZAP_LEGEND})
                return
    messages.insert(0, {"role": "system", "content": ZAP_LEGEND})


def xform(
    provider: str,
    payload: dict[str, Any],
    mode: str = "auto",
    min_chars: int = 80,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compress user/context text inside an OpenAI, Anthropic, or Gemini JSON payload."""
    mut = json.loads(json.dumps(payload))
    s_tok = 0
    o_tok = 0
    used_static = False
    byte_ok = True
    sem_ok = True

    def proc(s: str) -> str:
        nonlocal s_tok, o_tok, used_static, byte_ok, sem_ok
        new_s, meta = _pack_str(s, mode=mode, min_chars=min_chars)
        s_tok += meta["src_tok"]
        o_tok += meta["out_tok"]
        if meta["static_n"] > 0:
            used_static = True
        if not meta["byte_ok"]:
            byte_ok = False
        if not meta.get("sem_ok", True):
            sem_ok = False
        return new_s

    if provider == "openai":
        msgs = mut.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if not isinstance(msg, dict) or msg.get("role") not in ("user", "tool"):
                    continue
                c = msg.get("content")
                if isinstance(c, str):
                    msg["content"] = proc(c)
                elif isinstance(c, list):
                    for part in c:
                        if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                            if isinstance(part.get("text"), str):
                                part["text"] = proc(part["text"])
            if used_static:
                _inject_legend_oai(msgs)

        inp = mut.get("input")
        if isinstance(inp, str):
            mut["input"] = proc(inp)
        elif isinstance(inp, list):
            for idx, item in enumerate(inp):
                if isinstance(item, str):
                    inp[idx] = proc(item)
                elif isinstance(item, dict) and item.get("role", "user") in ("user", "tool"):
                    c = item.get("content")
                    if isinstance(c, str):
                        item["content"] = proc(c)
                    elif isinstance(c, list):
                        for p in c:
                            if isinstance(p, dict) and isinstance(p.get("text"), str):
                                p["text"] = proc(p["text"])
        if used_static and "input" in mut:
            instr = mut.get("instructions") or ""
            if "ZAP-1 Spec:" not in instr:
                mut["instructions"] = f"{instr}\n\n{ZAP_LEGEND}".strip()

    elif provider == "anthropic":
        msgs = mut.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if not isinstance(msg, dict) or msg.get("role") != "user":
                    continue
                c = msg.get("content")
                if isinstance(c, str):
                    msg["content"] = proc(c)
                elif isinstance(c, list):
                    for block in c:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "text" and isinstance(block.get("text"), str):
                            block["text"] = proc(block["text"])
                        elif block.get("type") == "tool_result":
                            tc = block.get("content")
                            if isinstance(tc, str):
                                block["content"] = proc(tc)
                            elif isinstance(tc, list):
                                for sub in tc:
                                    if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                                        sub["text"] = proc(sub["text"])
        if used_static:
            sv = mut.get("system")
            if sv is None:
                mut["system"] = ZAP_LEGEND
            elif isinstance(sv, str) and "ZAP-1 Spec:" not in sv:
                mut["system"] = f"{sv}\n\n{ZAP_LEGEND}"
            elif isinstance(sv, list):
                joined = " ".join(b.get("text", "") for b in sv if isinstance(b, dict))
                if "ZAP-1 Spec:" not in joined:
                    sv.append({"type": "text", "text": ZAP_LEGEND})

    elif provider == "gemini":
        contents = mut.get("contents")
        if isinstance(contents, list):
            for entry in contents:
                if not isinstance(entry, dict) or entry.get("role", "user") not in ("user", "function"):
                    continue
                parts = entry.get("parts")
                if isinstance(parts, list):
                    for part in parts:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            part["text"] = proc(part["text"])
        if used_static:
            si = mut.get("systemInstruction")
            if not isinstance(si, dict):
                mut["systemInstruction"] = {"parts": [{"text": ZAP_LEGEND}]}
            else:
                parts = si.setdefault("parts", [])
                joined = " ".join(p.get("text", "") for p in parts if isinstance(p, dict))
                if "ZAP-1 Spec:" not in joined:
                    parts.append({"text": ZAP_LEGEND})

    saved = max(0, s_tok - o_tok)
    pct = (saved / s_tok * 100.0) if s_tok > 0 else 0.0
    summary = {
        "provider": provider,
        "src_tok": s_tok,
        "out_tok": o_tok,
        "saved": saved,
        "pct": round(pct, 2),
        "legend": used_static,
        "byte_ok": byte_ok,
        "sem_ok": sem_ok,
        "ts": time.time(),
    }
    return mut, summary


def provider_of(path: str, headers: dict[str, str]) -> str | None:
    clean = path.split("?", 1)[0]
    if clean.startswith("/v1/messages") or "anthropic-version" in {k.lower() for k in headers}:
        return "anthropic"
    if ":generateContent" in clean or ":streamGenerateContent" in clean or "/v1beta/models" in clean:
        return "gemini"
    if clean.endswith("/chat/completions") or clean.endswith("/responses") or clean.startswith("/v1/"):
        return "openai"
    return None


def _dashboard_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Zap — Lossless AI Prompt Compressor</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 960px; background: #0f172a; color: #e2e8f0; padding: 0 16px; }
  h1 { margin-bottom: 4px; }
  .sub { color: #94a3b8; margin-top: 0; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 16px 0; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
  .num { font-size: 26px; font-weight: 700; color: #38bdf8; }
  textarea { width: 100%; min-height: 140px; background: #020617; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 10px; font-family: ui-monospace, monospace; box-sizing: border-box; }
  button { background: #0284c7; color: white; border: none; border-radius: 8px; padding: 10px 14px; font-weight: 600; cursor: pointer; margin: 4px 6px 4px 0; }
  button:hover { background: #0369a1; }
  pre { background: #020617; border: 1px solid #334155; border-radius: 8px; padding: 12px; white-space: pre-wrap; word-break: break-word; }
  .ok { color: #4ade80; font-weight: 600; }
</style>
</head>
<body>
  <h1>Zap (ZAP-1)</h1>
  <p class="sub">Lossless AI-Understandable Prompt Compressor &amp; Background Proxy</p>
  <div class="grid" id="stats"></div>
  <h3>Playground</h3>
  <textarea id="inp" placeholder="Paste prompt, JSON, logs, or spec..."></textarea>
  <div style="margin: 10px 0;">
    <button onclick="runPack('auto')">Auto (Meaning-Lossless)</button>
    <button onclick="runPack('sem')">Semantic (Short)</button>
    <button onclick="runPack('ultra')">Ultra</button>
    <button onclick="runPack('exact')">Exact (Byte-Lossless)</button>
    <button onclick="runPack('short')">Short Exact</button>
    <button onclick="runPack('uni')">Universal</button>
    <button onclick="runUnpack()">Unpack &amp; Verify</button>
  </div>
  <div id="meta"></div>
  <pre id="out"></pre>
<script>
async function refreshStats() {
  const r = await fetch('/stats');
  const s = await r.json();
  document.getElementById('stats').innerHTML = `
    <div class="card"><div>Requests</div><div class="num">${s.reqs}</div></div>
    <div class="card"><div>Tokens Saved</div><div class="num">${s.saved_tok}</div></div>
    <div class="card"><div>Savings Rate</div><div class="num">${s.pct}%</div></div>
    <div class="card"><div>Verified</div><div class="num">${s.verified}</div></div>
  `;
}
async function runPack(mode) {
  const text = document.getElementById('inp').value;
  const r = await fetch('/v1/zap/pack', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text, mode})
  });
  const d = await r.json();
  document.getElementById('meta').innerHTML = `<span class="ok">Meaning OK: ${d.sem_ok} | Byte Exact: ${d.byte_ok}</span> | ${d.src_tok} -> ${d.out_tok} tok (Saved ${d.saved}, ${d.pct}%)`;
  document.getElementById('out').textContent = d.out;
  refreshStats();
}
async function runUnpack() {
  const text = document.getElementById('out').textContent || document.getElementById('inp').value;
  const orig = document.getElementById('inp').value;
  const r = await fetch('/v1/zap/unpack', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text})
  });
  const d = await r.json();
  const exact = orig ? (d.out === orig) : true;
  document.getElementById('meta').innerHTML = `<span class="ok">Exact Match: ${exact}</span> | SHA-256: <code>${d.sha256.slice(0,16)}...</code>`;
  document.getElementById('out').textContent = d.out;
}
refreshStats();
</script>
</body>
</html>"""


class ZapProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    config: ProxyConfig
    tracker: StatsTracker

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(length) if length > 0 else b""

    def do_GET(self) -> None:
        clean = self.path.split("?", 1)[0]
        if clean == "/health":
            self._send_json(200, {"status": "ok", "service": "zap-proxy", "mode": self.config.mode})
            return
        if clean == "/stats":
            self._send_json(200, self.tracker.snapshot())
            return
        if clean == "/":
            html = _dashboard_html().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self._forward(b"")

    def do_POST(self) -> None:
        clean = self.path.split("?", 1)[0]
        raw = self._read_body()

        if clean == "/v1/zap/pack":
            req = json.loads(raw.decode("utf-8") or "{}")
            res = pack(req.get("text", ""), mode=req.get("mode", self.config.mode))
            self.tracker.record(
                {
                    "provider": "local",
                    "src_tok": res.src_tok,
                    "out_tok": res.out_tok,
                    "saved": max(0, res.saved),
                    "byte_ok": res.byte_ok,
                    "sem_ok": res.sem_ok,
                    "ts": time.time(),
                }
            )
            self._send_json(200, res.to_dict())
            return

        if clean == "/v1/zap/unpack":
            req = json.loads(raw.decode("utf-8") or "{}")
            self._send_json(200, unpack(req.get("text", "")).to_dict())
            return

        if clean == "/v1/zap/check":
            req = json.loads(raw.decode("utf-8") or "{}")
            self._send_json(200, check(req.get("text", ""), mode=req.get("mode", "exact")).to_dict())
            return

        self._forward(raw)

    def _upstream(self, provider: str | None) -> str:
        override = self.headers.get("X-Zap-Upstream")
        if override:
            return override.rstrip("/")
        if provider == "anthropic":
            return self.config.anthropic_upstream.rstrip("/")
        if provider == "gemini":
            return self.config.gemini_upstream.rstrip("/")
        return self.config.openai_upstream.rstrip("/")

    def _forward(self, raw_body: bytes) -> None:
        hdrs = {k: v for k, v in self.headers.items()}
        provider = provider_of(self.path, hdrs)
        summary: dict[str, Any] | None = None

        fwd_body = raw_body
        if raw_body and provider is not None and "application/json" in self.headers.get("Content-Type", "").lower():
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if isinstance(payload, dict):
                    comp_payload, summary = xform(
                        provider=provider,
                        payload=payload,
                        mode=self.config.mode,
                        min_chars=self.config.min_chars,
                    )
                    fwd_body = json.dumps(comp_payload, ensure_ascii=False).encode("utf-8")
                    self.tracker.record(summary)
            except Exception:
                fwd_body = raw_body

        parsed = urllib.parse.urlparse(self._upstream(provider))
        base_path = parsed.path.rstrip("/")
        req_path = self.path
        if base_path.endswith("/v1") and req_path.startswith("/v1/"):
            req_path = req_path[3:]
        target_path = base_path + req_path

        hop = {
            "host",
            "connection",
            "content-length",
            "transfer-encoding",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailers",
            "upgrade",
            "x-zap-upstream",
        }
        fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in hop}
        fwd_headers["Host"] = parsed.netloc
        fwd_headers["Content-Length"] = str(len(fwd_body))

        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parsed.netloc, timeout=120)
        try:
            conn.request(self.command, target_path, body=fwd_body, headers=fwd_headers)
            resp = conn.getresponse()

            has_len = resp.getheader("Content-Length") is not None
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in ("transfer-encoding", "connection", "keep-alive"):
                    self.send_header(k, v)
            if not has_len:
                self.send_header("Transfer-Encoding", "chunked")
            if summary:
                self.send_header("X-Zap-Orig-Tokens", str(summary["src_tok"]))
                self.send_header("X-Zap-Comp-Tokens", str(summary["out_tok"]))
                self.send_header("X-Zap-Saved-Tokens", str(summary["saved"]))
                self.send_header("X-Zap-Byte-Lossless", str(summary["byte_ok"]).lower())
                self.send_header("X-Zap-Meaning-Lossless", str(summary["sem_ok"]).lower())
            self.end_headers()

            while True:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                if not chunk:
                    break
                if has_len:
                    self.wfile.write(chunk)
                else:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                self.wfile.flush()
            if not has_len:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except Exception as exc:
            self._send_json(502, {"error": f"Upstream proxy error: {exc}"})
        finally:
            conn.close()


def mk_proxy(config: ProxyConfig | None = None) -> ThreadingHTTPServer:
    cfg = config or ProxyConfig()
    tracker = StatsTracker(cfg.store_dir)

    class BoundHandler(ZapProxyHandler):
        pass

    BoundHandler.config = cfg
    BoundHandler.tracker = tracker
    return ThreadingHTTPServer((cfg.host, cfg.port), BoundHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zap background prompt compression HTTP proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--mode",
        choices=["auto", "exact", "uni", "ail", "short", "sem", "ultra"],
        default="auto",
    )
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--openai-upstream", default=os.environ.get("ZAP_OPENAI_UPSTREAM", "https://api.openai.com"))
    parser.add_argument("--anthropic-upstream", default=os.environ.get("ZAP_ANTHROPIC_UPSTREAM", "https://api.anthropic.com"))
    parser.add_argument("--gemini-upstream", default=os.environ.get("ZAP_GEMINI_UPSTREAM", "https://generativelanguage.googleapis.com"))
    args = parser.parse_args(argv)

    cfg = ProxyConfig(
        host=args.host,
        port=args.port,
        mode=args.mode,
        min_chars=args.min_chars,
        openai_upstream=args.openai_upstream,
        anthropic_upstream=args.anthropic_upstream,
        gemini_upstream=args.gemini_upstream,
    )
    srv = mk_proxy(cfg)
    print(f"Zap proxy listening on http://{cfg.host}:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
