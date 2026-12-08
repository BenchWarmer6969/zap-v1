"""Pure-stdlib JSON-RPC 2.0 MCP Server for Zap."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from zap.adapters import agent_cfgs  # noqa: E402
from zap.codec import check, cmp, pack, unpack  # noqa: E402
from zap.dispatcher import send  # noqa: E402
from zap.lexicon import ZAP_LEGEND  # noqa: E402
from zap.proxy import StatsTracker, data_dir  # noqa: E402

SERVER_NAME = "zap"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "pack",
        "description": (
            "Compress text into low-token AI-understandable form with zero meaning loss "
            "(auto default) or strict SHA-256 byte-reversibility (exact/uni/ail/short)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Input text to pack."},
                "mode": {
                    "type": "string",
                    "enum": ["auto", "exact", "uni", "ail", "short", "sem", "ultra", "raw"],
                    "default": "auto",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "unpack",
        "description": "Decode @ZAP1[...] or ¤ packed text back to the exact original input.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Packed text to unpack."}},
            "required": ["text"],
        },
    },
    {
        "name": "check",
        "description": "Pack, unpack, and verify exact SHA-256 byte-for-byte round-trip match.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Input text to verify."},
                "mode": {
                    "type": "string",
                    "enum": ["exact", "uni", "ail", "short"],
                    "default": "exact",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "cmp",
        "description": "Benchmark all Zap compression modes side-by-side on input text.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Input text to compare."}},
            "required": ["text"],
        },
    },
    {
        "name": "send",
        "description": "Pack text first, verify zero meaning/data loss, then send ONLY packed text to an AI agent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Original prompt."},
                "target": {
                    "type": "string",
                    "enum": [
                        "dry_run",
                        "antigravity",
                        "openai",
                        "anthropic",
                        "claude",
                        "gemini",
                        "ollama",
                        "openrouter",
                        "codex",
                        "cursor",
                    ],
                    "default": "dry_run",
                },
                "mode": {
                    "type": "string",
                    "enum": ["auto", "exact", "uni", "ail", "short", "sem", "ultra"],
                    "default": "auto",
                },
                "model": {"type": "string"},
                "sys_prompt": {"type": "string"},
                "base_url": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "cfgs",
        "description": "Generate setup configs for Antigravity, Claude, Cursor, Gemini CLI, Codex, and Windsurf.",
        "inputSchema": {
            "type": "object",
            "properties": {"proxy_url": {"type": "string", "default": "http://127.0.0.1:8787"}},
        },
    },
    {
        "name": "stats",
        "description": "Read cumulative Zap token savings and verification stats.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hooks",
        "description": "Configure automatic PreToolUse subagent compression hook.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean", "default": True},
                "min_chars": {"type": "integer", "default": 240},
                "min_pct": {"type": "number", "default": 12.0},
            },
        },
    },
]

RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "zap://spec/1",
        "name": "ZAP-1 Specification",
        "description": "Compact decoder specification for AI agents reading Zap prompts.",
        "mimeType": "text/plain",
    }
]


def _load_stats(store_dir: Path) -> dict[str, Any]:
    tracker = StatsTracker(store_dir)
    p = store_dir / "stats.jsonl"
    if p.exists():
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                e = json.loads(line)
                tracker.reqs += 1
                if e.get("saved", 0) > 0:
                    tracker.packed += 1
                tracker.src_tok += int(e.get("src_tok", 0))
                tracker.out_tok += int(e.get("out_tok", 0))
                tracker.saved_tok += int(e.get("saved", 0))
                if e.get("sem_ok", e.get("byte_ok", False)):
                    tracker.verified += 1
                tracker.recent.append(e)
            if len(tracker.recent) > 20:
                tracker.recent = tracker.recent[-20:]
        except Exception:
            pass
    return tracker.snapshot()


def run_tool(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    p = args or {}
    store = data_dir()

    if name == "pack":
        res = pack(p["text"], mode=p.get("mode", "auto"))
        StatsTracker(store).record(
            {
                "provider": "mcp:pack",
                "src_tok": res.src_tok,
                "out_tok": res.out_tok,
                "saved": max(0, res.saved),
                "byte_ok": res.byte_ok,
                "sem_ok": res.sem_ok,
            }
        )
        return res.to_dict()

    if name == "unpack":
        return unpack(p["text"]).to_dict()

    if name == "check":
        return check(p["text"], mode=p.get("mode", "exact")).to_dict()

    if name == "cmp":
        return cmp(p["text"])

    if name == "send":
        return send(
            text=p["text"],
            target=p.get("target", "dry_run"),
            mode=p.get("mode", "auto"),
            model=p.get("model"),
            sys_prompt=p.get("sys_prompt"),
            base_url=p.get("base_url"),
        )

    if name == "cfgs":
        root = Path(__file__).resolve().parents[2]
        return agent_cfgs(plugin_root=root, proxy_url=p.get("proxy_url", "http://127.0.0.1:8787"))

    if name == "stats":
        return _load_stats(store)

    if name == "hooks":
        cfg = {
            "enabled": bool(p.get("enabled", True)),
            "min_chars": int(p.get("min_chars", 240)),
            "min_pct": float(p.get("min_pct", 12.0)),
        }
        store.mkdir(parents=True, exist_ok=True)
        cfg_path = store / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return {"saved": True, "path": str(cfg_path), "config": cfg}

    raise ValueError(f"Unknown tool: {name}")


def handle_rpc(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if req_id is None:
        return None

    try:
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            data = run_tool(params.get("name", ""), params.get("arguments"))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2, ensure_ascii=False)}],
                    "structuredContent": data,
                },
            }
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": RESOURCES}}
        if method == "resources/read":
            uri = params.get("uri")
            if uri == "zap://spec/1":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"contents": [{"uri": uri, "mimeType": "text/plain", "text": ZAP_LEGEND}]},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown resource: {uri}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
        }


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        try:
            req = json.loads(s)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
