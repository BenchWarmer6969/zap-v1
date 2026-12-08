---
name: zap
description: >-
  Use this skill when the user wants to compress prompts or text into low-token
  AI-understandable form with Zap, verify zero meaning or byte loss, dispatch
  compressed prompts to an AI agent, or set up background compression across
  Antigravity, Claude, Cursor, Gemini CLI, and OpenAI/Codex.
---

# Zap

Lossless AI-understandable prompt compression, verification, background HTTP
proxying, and cross-agent dispatching.

## MCP Tools (`zap`)

1. **`pack`** — Compresses text (`auto` meaning-lossless default, `sem`, `ultra`,
   `exact`, `uni`, `ail`, `short`, `raw`).
2. **`unpack`** — Decodes `@ZAP1[...]` and `¤...` back to exact original text.
3. **`check`** — Runs `pack` + `unpack` + SHA-256 verification.
4. **`cmp`** — Benchmarks all compression modes side-by-side.
5. **`send`** — Packs input first and sends ONLY packed text to the target agent.
6. **`cfgs`** — Generates setup configs for all major AI agents.
7. **`stats`** / **`hooks`** — View cumulative token savings and configure `PreToolUse`.

## Background Proxy

```bash
python -m zap.proxy --host 127.0.0.1 --port 8787
```

Set `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`, `OPENAI_BASE_URL=http://127.0.0.1:8787/v1`,
or `GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787`.
