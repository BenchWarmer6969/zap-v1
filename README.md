# Zap — Zero-Dependency Multi-Provider LLM Proxy & Lossless Context Compressor

[![CI](https://github.com/BenchWarmer6969/zap-v1/actions/workflows/ci.yml/badge.svg)](https://github.com/BenchWarmer6969/zap-v1/actions/workflows/ci.yml)

**Zap** is a pure-Python (`0` required dependencies) transparent HTTP proxy, MCP server, CLI, and Python library that compresses **JSON payloads, server logs, API specs, RAG context, and verbose prompts** before sending them to **OpenAI, Anthropic (Claude), Google Gemini, Antigravity, Cursor, and Ollama**.

- **Byte-for-Byte Lossless (`exact` / `uni` / `ail` / `short`)**: Structural JSON folding + prefix-free `@ZAP1[§0=...]` dynamic dictionary, verified by `SHA-256` round-trip check on every call.
- **Meaning-Lossless (`auto` / `sem` / `ultra`)**: Protects code blocks, quotes, URLs, file paths, identifiers, numbers, and negation/quantifier keywords while stripping conversational fluff.
- **Token Guard**: Automatically rejects any transform that does not strictly reduce token count.
- **Transparent Streaming Proxy**: Supports OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), and Google Gemini (`:generateContent`, `:streamGenerateContent`) with real-time SSE chunked streaming.

## Architecture

```mermaid
flowchart LR
    A["AI Client / SDK / IDE\n(Claude, Codex, Cursor, Gemini CLI)"] --> B["Zap Background Proxy\n(HTTP/1.1 + SSE)"]
    B --> C{"Zap Codec\n(auto / exact / uni / sem)"}
    C -->|"JSON fold + @ZAP1 aliases"| D["SHA-256 & Entity Guard"]
    C -->|"Meaning-exact AI-DSL"| D
    D -->|"Lower tokens verified"| E["Upstream AI Provider\n(OpenAI / Anthropic / Gemini)"]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for engineering tradeoffs.

## Measured Benchmarks

Run locally via `python benchmarks/bench.py --markdown` (tokenizer backend: `bpe-heuristic-v1`; install `tiktoken` for exact `o200k_base` / `cl100k_base` counts):

| Workload | Mode | Input Tokens | Packed Tokens | Saved | Verified | Pack (ms) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| JSON tool config (indent=2) | `uni` | 628 | 184 | 70.70% (444) | Byte SHA-256 | 41.36 |
| Service log stream (18 lines) | `uni` | 1097 | 187 | 82.95% (910) | Byte SHA-256 | 36.97 |
| API spec (15 endpoints) | `ultra` | 989 | 159 | 83.92% (830) | Meaning OK | 76.55 |
| RAG docs (9 sections) | `uni` | 575 | 128 | 77.74% (447) | Byte SHA-256 | 35.39 |
| Short natural prompt | `sem` | 48 | 33 | 31.25% (15) | Meaning OK | 1.41 |

## Quick Start

### 1. Run Tests & Benchmarks
```bash
python -m unittest discover -s tests -v
python benchmarks/bench.py --markdown
```

### 2. Start the Background Compression Proxy
```bash
PYTHONPATH=src python -m zap.proxy --host 127.0.0.1 --port 8787
```
Point any AI client or SDK to the proxy:
- **Claude Code / Anthropic SDK**: `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`
- **Codex / Cursor / OpenAI SDK**: `OPENAI_BASE_URL=http://127.0.0.1:8787/v1`
- **Gemini CLI / GenAI SDK**: `GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787`

Open `http://127.0.0.1:8787/` for the live stats dashboard & playground.

### 3. Python API & CLI
```python
from zap import pack, unpack, check, cmp

res = pack(json_payload, mode="exact")
assert res.byte_ok and unpack(res.out).out == json_payload
```

```bash
PYTHONPATH=src python -m zap.cli pack --file payload.json --mode exact --json
PYTHONPATH=src python -m zap.cli unpack --file packed.zap
PYTHONPATH=src python -m zap.cli check --file payload.json
PYTHONPATH=src python -m zap.cli cmp --file prompt.txt
PYTHONPATH=src python -m zap.cli send --file prompt.txt --target dry_run
```

## Compression Modes

| Mode | Guarantee | Best For |
| --- | --- | --- |
| `auto` (default) | Meaning-lossless + `@ZAP1` | Lowest tokens across structured context & prose with zero legend needed |
| `exact` | Byte-lossless (`SHA-256`) | Picks smallest byte-exact encoding (`uni`, `ail`, or `short`) |
| `uni` | Byte-lossless (`SHA-256`) | Self-contained `@ZAP1[§0=...]` + JSON fold (`J2`/`J4`) |
| `ail` | Byte-lossless (`SHA-256`) | Static phrase operators (`S`) + dynamic dictionary + JSON fold |
| `short` | Byte-lossless (`SHA-256`) | Short sentences via 1-token `¤` prefix + reversible pairs |
| `sem` | Meaning-lossless (`sem_ok`) | Short natural-language prompts |
| `ultra` | Meaning-lossless (`sem_ok`) | Semantic compaction + `@ZAP1` dynamic dictionary |
| `raw` | Byte-lossless (`SHA-256`) | Passthrough |

## MCP Server Tools (`zap`)

`pack`, `unpack`, `check`, `cmp`, `send`, `cfgs`, `stats`, `hooks` — ready-to-use configs for Claude, Cursor, Gemini CLI, Windsurf, and Antigravity are in [agent-configs/](agent-configs/).

## Tech Stack & How It Was Built

Built from scratch using **pure Python standard library (`0` mandatory third-party dependencies)** so it runs anywhere with <30 ms startup latency:

| Component | Technology & Implementation Details | Source |
| --- | --- | --- |
| **Lossless Codec (`ZAP-1`)** | Greedy substring & n-gram miner, prefix-free alias table (`§0`..`§Z`, `§_00`..`§_ZZ`), structural JSON minifier/restorer (`J2`/`J4`), `SHA-256` round-trip check (`hashlib`), and Token Guard | [codec.py](src/zap/codec.py), [lexicon.py](src/zap/lexicon.py) |
| **Semantic AI-DSL** | Multi-pass regex masking (`re`) for code blocks, URLs, paths, quotes, identifiers & numbers plus negation/constraint preservation checks | [semantic.py](src/zap/semantic.py) |
| **Token Counter** | Calibrated BPE pre-tokenizer (`bpe-heuristic-v1`) with automatic `tiktoken` (`o200k_base` / `cl100k_base`) integration when installed | [tokenizer.py](src/zap/tokenizer.py) |
| **Streaming Background Proxy** | Multithreaded HTTP/1.1 reverse proxy (`http.server.ThreadingHTTPServer` + `http.client`) with chunked SSE streaming (`read1`) for OpenAI, Anthropic, and Gemini APIs + HTML/JS live dashboard | [proxy.py](src/zap/proxy.py) |
| **MCP Stdio Server** | Pure JSON-RPC 2.0 server (`sys.stdin`/`sys.stdout`) implementing Model Context Protocol (`2024-11-05`) tools & resources | [mcp_server.py](src/zap/mcp_server.py) |
| **Hooks, CLI & Adapters** | `argparse` CLI, multi-agent config generators, and `PreToolUse` lifecycle hook handler | [cli.py](src/zap/cli.py), [hooks_handler.py](src/zap/hooks_handler.py), [adapters.py](src/zap/adapters.py) |
| **Testing & CI** | 17 automated `unittest` cases (codec fuzzing, subprocess MCP stdio, hook execution, live TCP proxy & SSE streaming) + GitHub Actions matrix across Linux & Windows (Python 3.10–3.12) | [tests/](tests/), [ci.yml](.github/workflows/ci.yml) |
