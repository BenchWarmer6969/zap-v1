"""Antigravity PreToolUse lifecycle hook handler for Zap."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from zap.codec import pack  # noqa: E402
from zap.proxy import StatsTracker, data_dir  # noqa: E402

_TOOL_ARG = {
    "invoke_subagent": "Prompt",
    "send_message": "Message",
}


def _load_cfg(store_dir: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {"enabled": True, "min_chars": 240, "min_pct": 12.0}
    cfg_path = store_dir / "config.json"
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                defaults.update(loaded)
        except Exception:
            pass
    return defaults


def on_hook(payload: dict[str, Any], store_dir: Path | None = None) -> dict[str, Any]:
    """Handle Antigravity PreToolUse hook safely; fail-open to allow."""
    resolved = store_dir or data_dir()
    if payload.get("hookEventName", "") != "PreToolUse":
        return {}

    cfg = _load_cfg(resolved)
    if not cfg.get("enabled", True):
        return {"decision": "allow"}

    tc = payload.get("toolCall") or {}
    t_name = str(tc.get("name", ""))
    arg_key = _TOOL_ARG.get(t_name)
    if not arg_key:
        return {"decision": "allow"}

    raw = (tc.get("args") or {}).get(arg_key)
    if not isinstance(raw, str) or len(raw) < int(cfg.get("min_chars", 240)):
        return {"decision": "allow"}

    res = pack(raw, mode="auto")
    if (
        res.sem_ok
        and res.saved > 0
        and res.pct >= float(cfg.get("min_pct", 12.0))
        and res.out != raw
    ):
        StatsTracker(resolved).record(
            {
                "provider": f"hook:{t_name}",
                "src_tok": res.src_tok,
                "out_tok": res.out_tok,
                "saved": res.saved,
                "byte_ok": res.byte_ok,
                "sem_ok": res.sem_ok,
            }
        )
        return {"decision": "allow", "overwrite": {arg_key: res.out}}

    return {"decision": "allow"}


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        raw = sys.stdin.read()
        out = on_hook(json.loads(raw) if raw.strip() else {})
    except Exception:
        out = {"decision": "allow"}

    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
