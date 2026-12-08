# Zap Architecture & Design Tradeoffs

## Overview

Zap sits between AI clients (CLIs, SDKs, IDEs, MCP hosts) and model providers (OpenAI, Anthropic, Google Gemini, Antigravity) to shrink input token usage without losing meaning or corrupting structured payloads.

```text
  Client / Agent (Claude, Codex, Cursor, Gemini CLI, OpenAI SDK)
         │
         ▼
  Zap Proxy / CLI / MCP Server
    ├─► Exact Byte-Lossless Path (`exact` / `uni` / `ail` / `short`)
    │     1. Structural JSON fold (`J2` / `J4` / `J2u` / `J4u`)
    │     2. Safe sigil selection (`§`..`°`, or `E` escape)
    │     3. Static phrase lexicon (`S`, `C`) — optional
    │     4. Greedy prefix-free dynamic dictionary (`§0`..`§Z`, `§_00`..`§_ZZ`)
    │     5. SHA-256 round-trip check + Token Guard
    │
    └─► Meaning-Lossless Path (`auto` / `sem` / `ultra`)
          1. Mask code blocks, quotes, URLs, paths, identifiers, numbers
          2. Compact conversational filler, copulas & duplicate words
          3. Verify 100% of masked spans + critical constraint keywords remain
          4. Optionally layer `@ZAP1` dynamic aliases (`ultra` / `auto`)
         │
         ▼
  Upstream Model Provider (OpenAI / Anthropic / Gemini / Antigravity)
```

## Key Engineering Tradeoffs

1. **Pure Python Standard Library (`dependencies = []`)**:
   - **Why**: Zero supply-chain bloat, <30 ms MCP stdio startup, and works out-of-the-box on Windows/Linux/macOS. `tiktoken` is kept strictly optional (`pip install .[exact-tokens]`).
   - **Tradeoff**: Uses `http.server.ThreadingHTTPServer` + `resp.read1(4096)` HTTP/1.1 chunked forwarding instead of `httpx`/`uvicorn`, prioritizing portability over extreme `C10K` concurrency.

2. **Prefix-Free Dynamic Alias Encoding (`§0`..`§Z`, `§_00`..`§_ZZ`)**:
   - **Why**: Variable-length numeric aliases (`§1` vs `§10`) can collide during single-pass expansion if `§1` is a prefix of `§10`. Restricting 1-char keys to `[0-9a-zA-Z]` and 3-char keys to `_[0-9a-zA-Z]{2}` makes every alias prefix-free. Reverse-order expansion guarantees `O(N)` exact round-trip reconstruction verified by `SHA-256`.

3. **Token Guard Over Blind Compression**:
   - **Why**: By information theory, adding a dictionary header to short, non-repetitive text can *increase* tokens. Zap checks total token count (including header overhead) before committing and passes the text through unchanged whenever compression does not strictly reduce tokens.

4. **Strict Separation of `exact` (`byte_ok`) vs `sem` (`sem_ok`)**:
   - **Why**: JSON, code, logs, and API specs must never be paraphrased. Pure JSON automatically bypasses `sem_pack`, and `exact`/`uni`/`ail`/`short` modes enforce `unpack(out) == original` byte-for-byte.

5. **Proxy Legend Injection Only When Needed**:
   - **Why**: Injecting a ~500-token decode legend on every request defeats compression on short prompts. The proxy injects `ZAP_LEGEND` into system instructions **only** when static symbols (`static_n > 0`) were emitted; `uni` (`@ZAP1[§0=...]`) and `sem` require zero legend tokens.
