"""Token counting utilities with optional exact tiktoken support and stdlib BPE estimation."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Callable

_TIKTOKEN_ENCODER = None
_TIKTOKEN_CHECKED = False

_PRETOKEN_RE = re.compile(
    r"(?:'(?:[sSdDmMtT]|[lL]{2}|[vV][eE]|[rR]{2}))"
    r"| ?[A-Za-z]+"
    r"|\d{1,3}"
    r"| ?[^\sA-Za-z0-9]+"
    r"|\s*\n+"
    r"|\s+"
)

_COMMON_SHORT_OPS = frozenset(
    {
        "->",
        "=>",
        "!=",
        "==",
        ">=",
        "<=",
        "::",
        "//",
        "&&",
        "||",
        "...",
        " ->",
        " =>",
        " !=",
        " ==",
        " >=",
        " <=",
        " ::",
        " //",
        " &&",
        " ||",
    }
)

_ONE_TOKEN_UNICODE = frozenset(
    "§¶†‡•°±×÷«»¿¡¬·µ©®¢£¥ªº¹²³¼½¾ÆØÞßæøþÐð→⇒≠≤≥≈…✓"
)


def _load_tiktoken():
    global _TIKTOKEN_ENCODER, _TIKTOKEN_CHECKED
    if _TIKTOKEN_CHECKED:
        return _TIKTOKEN_ENCODER
    _TIKTOKEN_CHECKED = True
    try:
        import tiktoken  # type: ignore

        try:
            _TIKTOKEN_ENCODER = tiktoken.get_encoding("o200k_base")
        except Exception:
            _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _TIKTOKEN_ENCODER = None
    return _TIKTOKEN_ENCODER


def tok_info() -> str:
    """Return active tokenizer backend name."""
    enc = _load_tiktoken()
    return f"tiktoken:{enc.name}" if enc is not None else "bpe-heuristic-v1"


def _word_tok(token: str) -> int:
    core = token[1:] if token.startswith(" ") else token
    n = len(core)
    if n == 0:
        return 0
    if n <= 10 and (core.islower() or core.istitle() or core.isupper()):
        return 1
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)", core)
    if len(parts) > 1:
        return sum(max(1, math.ceil(len(p) / 7)) for p in parts)
    return max(1, math.ceil(n / 6))


def _punct_tok(token: str) -> int:
    if token in _COMMON_SHORT_OPS:
        return 1
    stripped = token.lstrip(" ")
    if len(stripped) == 1:
        ch = stripped
        if ord(ch) < 128:
            return 1
        if ch in _ONE_TOKEN_UNICODE:
            return 2 if token.startswith(" ") and ord(ch) > 255 else 1
        return max(1, len(ch.encode("utf-8")) - 1)
    total = 0
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == " " and i == 0:
            i += 1
            continue
        if ord(ch) < 128:
            j = i + 1
            while j < len(token) and token[j] == ch:
                j += 1
            total += max(1, math.ceil((j - i) / 3))
            i = j
        elif ch in _ONE_TOKEN_UNICODE:
            total += 1
            i += 1
        else:
            total += max(1, len(ch.encode("utf-8")) - 1)
            i += 1
    return max(1, total)


def _ws_tok(token: str) -> int:
    if "\n" in token:
        newlines = token.count("\n")
        rest = len(token) - newlines
        return max(1, math.ceil(newlines / 2)) + (math.ceil(rest / 4) if rest else 0)
    return max(1, math.ceil(len(token) / 4))


@lru_cache(maxsize=8192)
def _tok_heuristic(text: str) -> int:
    if not text:
        return 0
    total = 0
    for match in _PRETOKEN_RE.finditer(text):
        t = match.group(0)
        if t[0] == "'" and len(t) <= 3:
            total += 1
        elif t[-1].isalpha():
            total += _word_tok(t)
        elif t.isdigit():
            total += 1
        elif t[0].isspace() and t.strip() == "":
            total += _ws_tok(t)
        else:
            total += _punct_tok(t)
    return total


def tok(text: str, counter: Callable[[str], int] | None = None) -> int:
    """Count tokens using caller override, tiktoken, or calibrated BPE heuristic."""
    if not text:
        return 0
    if counter is not None:
        return counter(text)
    enc = _load_tiktoken()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return _tok_heuristic(text)
