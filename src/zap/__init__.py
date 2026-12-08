"""Zap: lossless AI-understandable prompt compression for all major AI agents."""

from .codec import (
    CheckResult,
    PackResult,
    UnpackResult,
    check,
    cmp,
    pack,
    unpack,
)
from .tokenizer import tok, tok_info

__all__ = [
    "PackResult",
    "UnpackResult",
    "CheckResult",
    "pack",
    "unpack",
    "check",
    "cmp",
    "tok",
    "tok_info",
]
__version__ = "1.0.0"
