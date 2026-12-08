"""Meaning-lossless AI-DSL compaction for natural language and short prompts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_PROTECTED_RE = re.compile(
    r"```[\s\S]*?```"
    r"|`[^`\n]+`"
    r'|"[^"\n]*"'
    r"|'[^'\n]*'"
    r"|https?://\S+"
    r"|[A-Za-z]:\\[^\s,;)}\]]+"
    r"|(?:/[\w.\-]+){2,}"
    r"|\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\bv?\d+(?:\.\d+)*%?\b"
)

_CODE_LINE_RE = re.compile(
    r"^(?:[ \t]{2,}|(?:def |class |async def |function |const |let |var |import |from |return |for |while |if |elif |else:|try:|except |catch |switch |case |public |private |protected ))"
)

_PHRASE_REWRITES: tuple[tuple[str, str], ...] = (
    ("could you please help me by", ""),
    ("would you please help me by", ""),
    ("can you please help me by", ""),
    ("it is important to note that", ""),
    ("please make sure that you", "ensure"),
    ("due to the fact that", "because"),
    ("because of the fact that", "because"),
    ("greater than or equal to", ">="),
    ("less than or equal to", "<="),
    ("approximately equal to", "~="),
    ("there should be no", "no"),
    ("there must be no", "no"),
    ("there will be no", "no"),
    ("there is no", "no"),
    ("there are no", "no"),
    ("under no circumstances", "never"),
    ("with the exception of", "except"),
    ("despite the fact that", "despite"),
    ("in the event that", "if"),
    ("at this point in time", "now"),
    ("on a regular basis", "regularly"),
    ("use this as a reference and", "ref:"),
    ("use this as reference and", "ref:"),
    ("use this reference and", "ref:"),
    ("using this as a reference", "ref:"),
    ("using this reference", "ref:"),
    ("could you please", ""),
    ("would you please", ""),
    ("can you please", ""),
    ("i would like you to", ""),
    ("i want you to", ""),
    ("i need you to", ""),
    ("do not hesitate to", ""),
    ("for the purpose of", "for"),
    ("for the sake of", "for"),
    ("in accordance with", "per"),
    ("on the other hand", "conversely"),
    ("at the same time", "simultaneously"),
    ("as soon as possible", "ASAP"),
    ("make sure that you", "ensure"),
    ("please make sure", "ensure"),
    ("make sure that", "ensure"),
    ("make sure", "ensure"),
    ("be sure to", "ensure"),
    ("it should give you", "gives"),
    ("it should give u", "gives"),
    ("should give you", "gives"),
    ("should give u", "gives"),
    ("should be in", "in"),
    ("should be at", "at"),
    ("should be on", "on"),
    ("should be under", "under"),
    ("good and perfect", "perfect"),
    ("nice and clean", "clean"),
    ("good and clean", "clean"),
    ("simple and easy", "simple"),
    ("fast and quick", "fast"),
    ("exact and accurate", "exact"),
    ("clear and concise", "concise"),
    ("is not equal to", "!="),
    ("not equal to", "!="),
    ("is converted into", "->"),
    ("converted into", "->"),
    ("convert into", "->"),
    ("which results in", "->"),
    ("that results in", "->"),
    ("which the user provides", "user-provided"),
    ("given by the user", "user-given"),
    ("given by the use", "user-given"),
    ("provided by the user", "user-provided"),
    ("the user provides", "user-provided"),
    ("with respect to", "re:"),
    ("with regard to", "re:"),
    ("in addition to", "plus"),
    ("according to the", "per"),
    ("based on the", "from"),
    ("whether or not", "if"),
    ("there should be", "require"),
    ("there must be", "require"),
    ("please note that", ""),
    ("please help me to", ""),
    ("please help me", ""),
    ("help me to", ""),
    ("and then should", "->"),
    ("and then", "->"),
    ("in order for", "for"),
    ("in order to", "to"),
    ("so that we can", "to"),
    ("so that it can", "to"),
    ("so that", "to"),
    ("in such a way that", "so"),
    ("all of the", "all"),
    ("each of the", "each"),
    ("some of the", "some"),
    ("most of the", "most"),
    ("none of the", "no"),
    ("every single", "every"),
    ("a lot of", "many"),
    ("lots of", "many"),
    ("a number of", "several"),
    ("as well as", "&"),
    ("without any", "without"),
    ("the following", ""),
    ("for example", "e.g."),
    ("and so on", "etc."),
    ("step by step", "stepwise"),
    ("is able to", "can"),
    ("are able to", "can"),
    ("is unable to", "cannot"),
    ("are unable to", "cannot"),
    ("is designed to", "to"),
    ("is used to", "to"),
    ("are used to", "to"),
    ("needs to", "must"),
    ("need to", "must"),
    ("has to", "must"),
    ("have to", "must"),
    ("going to", "will"),
    ("prior to", "before"),
    ("subsequent to", "after"),
    ("equal to", "="),
    ("should first", "first"),
    ("in which it", "where"),
    ("in which", "where"),
    ("for you to", ""),
)

_REPLICATE_RE = re.compile(
    r"\b(?:create|make|build|generate)[ \t]+(?:an?[ \t]+)?exact[ \t]+([A-Za-z]+)[ \t]+like[ \t]+this\b",
    flags=re.IGNORECASE,
)
_LIKE_THIS_RE = re.compile(
    r"\b(?:create|make|build|generate)[ \t]+(?:an?[ \t]+)?([A-Za-z]+)[ \t]+like[ \t]+this\b",
    flags=re.IGNORECASE,
)
_SHOULD_COPULA_RE = re.compile(
    r"\bshould[ \t]+(?:be|look|feel|sound)[ \t]+(?=(?:good|great|clean|smooth|perfect|fast|short|concise|clear|exact|valid|safe|high|highest|low|lowest|responsive|accurate|simple|minimal)\b)",
    flags=re.IGNORECASE,
)
_HIGHEST_QUALITY_RE = re.compile(
    r"\b([A-Za-z]+)[ \t]+in[ \t]+(?:the[ \t]+)?highest[ \t]+qual(?:it|ti)y\b",
    flags=re.IGNORECASE,
)
_TYPO_FIXES: tuple[tuple[str, str], ...] = (
    ("qualtiy", "quality"),
    ("undersdanbale", "understandable"),
)

_FILLER_RE = re.compile(
    r"\b(?:please|basically|actually|simply|kindly)\b[ \t]*", flags=re.IGNORECASE
)
_DUP_WORD_RE = re.compile(r"\b([A-Za-z]+)[ \t]+\1\b", flags=re.IGNORECASE)
_KEEP_PHRASES_RE = re.compile(
    r"\b(the same|a few|a lot|a bit|at least|at most)\b", flags=re.IGNORECASE
)
_FOLLOWED_NON_NOUN = (
    r"(?:in|to|of|on|at|by|for|from|with|and|or|is|are|was|were|be|as|if|then|else|not|no)\b"
)
_ARTICLE_RE = re.compile(
    rf"(?<![A-Za-z0-9_=(\[,])(?:(?:the|an|The|An)|(?:a)|(?:^A))[ \t]+(?!{_FOLLOWED_NON_NOUN})(?=[A-Za-z\x00])"
)
# Compact clause-joining 'and' before imperative/clause nouns without introducing ambiguity.
_CLAUSE_AND_RE = re.compile(
    r"(?<=[A-Za-z0-9\x00])[ \t]+and[ \t]+(?=(?:transitions|video|audio|output|input|result|ensure|use|make|return|verify|check)\b)",
    flags=re.IGNORECASE,
)

_CRITICAL_WORDS = (
    "not",
    "no",
    "never",
    "none",
    "without",
    "unless",
    "except",
    "only",
    "must",
    "exact",
    "exactly",
    "all",
    "every",
)


@dataclass(frozen=True)
class SemResult:
    text: str
    verified: bool
    protected_count: int


def _is_pure_json(text: str) -> bool:
    stripped = text.strip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        json.loads(stripped)
        return True
    except Exception:
        return False


def _compact_line(line: str) -> str:
    if not line.strip() or _CODE_LINE_RE.match(line):
        return line

    work = line
    for _ in range(2):
        work = _DUP_WORD_RE.sub(r"\1", work)

    for typo, fixed in _TYPO_FIXES:
        work = re.sub(rf"\b{typo}\b", fixed, work, flags=re.IGNORECASE)

    work = _REPLICATE_RE.sub(r"replicate exact \1", work)
    work = _LIKE_THIS_RE.sub(r"match \1", work)

    for src_phrase, dst_phrase in _PHRASE_REWRITES:
        pat = re.compile(
            r"(?<![A-Za-z0-9_\x00])" + re.escape(src_phrase) + r"(?![A-Za-z0-9_\x00])",
            flags=re.IGNORECASE,
        )
        work = pat.sub(dst_phrase, work)

    work = _SHOULD_COPULA_RE.sub("", work)
    work = _HIGHEST_QUALITY_RE.sub(r"max quality \1", work)
    work = _FILLER_RE.sub("", work)
    work = _ARTICLE_RE.sub("", work)
    work = _CLAUSE_AND_RE.sub(", ", work)
    work = re.sub(r"\b(?:which|that)[ \t]+(?=->)", "", work, flags=re.IGNORECASE)
    work = re.sub(r"\b(?:and|but)[ \t]+(?=->)", "", work, flags=re.IGNORECASE)
    work = re.sub(r"\bis[ \t]+(?=->)", "", work, flags=re.IGNORECASE)
    work = re.sub(r"[ \t]{2,}", " ", work).strip()
    work = re.sub(r"[ \t]+([,.;:?!])", r"\1", work)
    return work


def sem_pack(text: str) -> SemResult:
    """Compact natural language into concise AI-DSL while guarding meaning, code & constraints."""
    if not text or not text.strip() or _is_pure_json(text):
        return SemResult(text, True, 0)

    protected: list[str] = []

    def _mask(match: re.Match[str]) -> str:
        idx = len(protected)
        protected.append(match.group(0))
        return f"\x00P{idx}\x00"

    masked = _PROTECTED_RE.sub(_mask, text)
    masked = _KEEP_PHRASES_RE.sub(_mask, masked)

    work = "\n".join(_compact_line(line) for line in masked.splitlines())
    work = re.sub(r"\n{3,}", "\n\n", work).strip()
    if text.endswith("\n") and not work.endswith("\n"):
        work += "\n"

    for idx, val in enumerate(protected):
        work = work.replace(f"\x00P{idx}\x00", val)

    verified = all(val in work for val in protected)
    if verified:
        orig_lower = text.lower()
        work_lower = work.lower()
        for kw in _CRITICAL_WORDS:
            if re.search(rf"\b{kw}\b", orig_lower):
                if kw == "not" and ("!=" in work_lower or "no " in work_lower or "cannot" in work_lower):
                    continue
                if not re.search(rf"\b{kw}\b", work_lower):
                    verified = False
                    break

    return SemResult(
        text=work if verified else text,
        verified=verified,
        protected_count=len(protected),
    )
