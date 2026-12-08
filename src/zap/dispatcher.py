"""Compress-first -> Send-to-AI-Agent dispatcher for Zap."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from .codec import PackResult, pack
from .lexicon import ZAP_LEGEND


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def envelope(res: PackResult, sys_prompt: str | None = None) -> tuple[str | None, str]:
    """Build (system_instruction, packed_user_prompt) injecting ZAP_LEGEND only when needed."""
    needs_legend = res.static_n > 0
    parts: list[str] = []
    if sys_prompt:
        parts.append(sys_prompt)
    if needs_legend and (not sys_prompt or "ZAP-1 Spec:" not in sys_prompt):
        parts.append(ZAP_LEGEND)
    return ("\n\n".join(parts) if parts else None), res.out


def send(
    text: str,
    target: str = "dry_run",
    mode: str = "auto",
    model: str | None = None,
    sys_prompt: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Pack input text first, verify lossless integrity, and send ONLY packed text to the AI agent."""
    res = pack(text, mode=mode)
    if mode in ("auto", "sem", "semantic", "ultra"):
        if not res.sem_ok:
            raise RuntimeError("Aborting dispatch: meaning-lossless check failed")
    elif not res.byte_ok:
        raise RuntimeError("Aborting dispatch: byte-lossless round-trip check failed")

    final_sys, payload_text = envelope(res, sys_prompt=sys_prompt)
    meta: dict[str, Any] = {
        "pack": res.to_dict(),
        "sys_sent": final_sys,
        "sent_prompt": payload_text,
        "target": target,
    }

    if target == "dry_run":
        return {**meta, "status": "prepared_not_sent"}

    if target == "antigravity":
        addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "localhost:5387")
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "")
        proj = os.environ.get("ANTIGRAVITY_PROJECT_ID", "")
        url = f"http://{addr}/product.v1.ConversationService/CreateConversation"
        prompt_text = f"[System Note]\n{final_sys}\n\n{payload_text}" if final_sys else payload_text
        body: dict[str, Any] = {"model": model or "flash", "prompt": [{"text": prompt_text}]}
        if proj:
            body["projectId"] = proj
        headers = {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        }
        return {**meta, "status": "sent", "resp": _post_json(url, body, headers)}

    if target in ("openai", "openrouter", "ollama", "codex", "cursor"):
        root = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or ("http://127.0.0.1:11434/v1" if target == "ollama" else "https://api.openai.com/v1")
        ).rstrip("/")
        key = api_key or os.environ.get("OPENAI_API_KEY", "ollama" if target == "ollama" else "")
        msgs: list[dict[str, str]] = []
        if final_sys:
            msgs.append({"role": "system", "content": final_sys})
        msgs.append({"role": "user", "content": payload_text})
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        resp = _post_json(f"{root}/chat/completions", {"model": model or "gpt-4o-mini", "messages": msgs}, headers)
        reply = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
        return {**meta, "status": "sent", "reply": reply, "raw": resp}

    if target in ("anthropic", "claude"):
        root = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        body = {
            "model": model or "claude-3-5-sonnet-latest",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": payload_text}],
        }
        if final_sys:
            body["system"] = final_sys
        headers = {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }
        resp = _post_json(f"{root}/v1/messages", body, headers)
        reply = "\n".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
        return {**meta, "status": "sent", "reply": reply, "raw": resp}

    if target == "gemini":
        root = (base_url or os.environ.get("GOOGLE_GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com").rstrip("/")
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        mdl = model or "gemini-2.5-flash"
        body = {"contents": [{"role": "user", "parts": [{"text": payload_text}]}]}
        if final_sys:
            body["systemInstruction"] = {"parts": [{"text": final_sys}]}
        headers = {"Content-Type": "application/json"}
        if key:
            headers["x-goog-api-key"] = key
        resp = _post_json(f"{root}/v1beta/models/{mdl}:generateContent", body, headers)
        cands = resp.get("candidates", [])
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        reply = "\n".join(p.get("text", "") for p in parts if "text" in p)
        return {**meta, "status": "sent", "reply": reply, "raw": resp}

    raise ValueError(f"Unsupported target: {target}")
