"""Zap codec: meaning-lossless & byte-lossless AI-understandable prompt compression."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from .lexicon import (
    SHORT_PAIR_LEXICON,
    SHORT_SYMBOL_TO_PHRASE,
    STATIC_LEXICON,
    SYMBOL_TO_PHRASE,
    LexiconRule,
)
from .semantic import sem_pack
from .tokenizer import tok, tok_info

_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "exact": "exact",
    "uni": "uni",
    "universal": "uni",
    "ail": "ail",
    "short": "short",
    "short_lossless": "short",
    "sem": "sem",
    "semantic": "sem",
    "ultra": "ultra",
    "raw": "raw",
    "passthrough": "raw",
}

_HEADER_PREFIX = "@ZAP1["
_SHORT_PREFIX = "¤"
_CANDIDATE_SIGILS = ("§", "¦", "¨", "°", "¤")
_SINGLE_KEYS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

_IDENT_PATH_RE = re.compile(r"[A-Za-z0-9_./:\\-]{6,}")
_QUOTED_RE = re.compile(r'"[^"\n]{4,120}"|\'[^\'\n]{4,120}\'')
_TOKEN_CHUNK_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]+|\s+")
_INDENT_RUN_RE = re.compile(r"\n[ \t]{8,}")


@dataclass(frozen=True)
class PackResult:
    out: str
    src: str
    src_tok: int
    out_tok: int
    saved: int
    pct: float
    src_bytes: int
    out_bytes: int
    sha256: str
    byte_ok: bool
    sem_ok: bool
    mode: str
    aliases: int
    static_n: int
    fold: str | None
    tok_backend: str

    def to_dict(self) -> dict:
        return {
            "out": self.out,
            "src_tok": self.src_tok,
            "out_tok": self.out_tok,
            "saved": self.saved,
            "pct": round(self.pct, 2),
            "src_bytes": self.src_bytes,
            "out_bytes": self.out_bytes,
            "sha256": self.sha256,
            "byte_ok": self.byte_ok,
            "sem_ok": self.sem_ok,
            "mode": self.mode,
            "aliases": self.aliases,
            "static_n": self.static_n,
            "fold": self.fold,
            "tok_backend": self.tok_backend,
        }


@dataclass(frozen=True)
class UnpackResult:
    out: str
    src: str
    was_packed: bool
    sha256: str
    bytes_len: int

    def to_dict(self) -> dict:
        return {
            "out": self.out,
            "was_packed": self.was_packed,
            "sha256": self.sha256,
            "bytes": self.bytes_len,
        }


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    src_sha256: str
    out_sha256: str
    src_tok: int
    out_tok: int
    saved: int
    pct: float
    out: str
    err: str | None = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "src_sha256": self.src_sha256,
            "out_sha256": self.out_sha256,
            "src_tok": self.src_tok,
            "out_tok": self.out_tok,
            "saved": self.saved,
            "pct": round(self.pct, 2),
            "out": self.out,
            "err": self.err,
        }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm_mode(mode: str) -> str:
    norm = _MODE_ALIASES.get(mode)
    if norm is None:
        raise ValueError(f"Unknown mode: {mode}")
    return norm


def _needs_raw_wrap(text: str) -> bool:
    return text.startswith((_HEADER_PREFIX, _SHORT_PREFIX))


def _idx_key(idx: int) -> str:
    if idx < len(_SINGLE_KEYS):
        return _SINGLE_KEYS[idx]
    rem = idx - len(_SINGLE_KEYS)
    base = len(_SINGLE_KEYS)
    if rem >= base * base:
        raise ValueError("Dictionary capacity exceeded")
    return "_" + _SINGLE_KEYS[rem // base] + _SINGLE_KEYS[rem % base]


def _esc_hdr(val: str) -> str:
    return (
        val.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("]", "\\]")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _unesc_hdr(val: str) -> str:
    out: list[str] = []
    i = 0
    n = len(val)
    while i < n:
        ch = val[i]
        if ch == "\\" and i + 1 < n:
            nxt = val[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == "r":
                out.append("\r")
            elif nxt in ("\\", "|", "]"):
                out.append(nxt)
            else:
                out.append("\\" + nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _fold_json(text: str) -> tuple[str, str | None, str | None]:
    if not text.lstrip().startswith(("{", "[")):
        return text, None, None
    trailing = ""
    core = text
    if text.endswith("\r\n"):
        trailing, core = "\r\n", text[:-2]
    elif text.endswith("\n"):
        trailing, core = "\n", text[:-1]
    if "\n" not in core:
        return text, None, None
    try:
        parsed = json.loads(core)
    except Exception:
        return text, None, None
    for indent in (2, 4):
        for ensure_ascii in (False, True):
            try:
                reformatted = json.dumps(parsed, indent=indent, ensure_ascii=ensure_ascii)
            except Exception:
                continue
            if reformatted == core:
                minified = json.dumps(parsed, separators=(",", ":"), ensure_ascii=ensure_ascii)
                tag = f"J{indent}{'' if ensure_ascii else 'u'}"
                nl = "Nr" if trailing == "\r\n" else ("N" if trailing == "\n" else None)
                return minified, tag, nl
    return text, None, None


def _unfold_json(text: str, tag: str, nl: str | None) -> str:
    ensure_ascii = not tag.endswith("u")
    indent = int(tag[1])
    restored = json.dumps(json.loads(text), indent=indent, ensure_ascii=ensure_ascii)
    if nl == "Nr":
        restored += "\r\n"
    elif nl == "N":
        restored += "\n"
    return restored


def _pick_sigil(text: str) -> tuple[str, bool]:
    for sigil in _CANDIDATE_SIGILS:
        if sigil not in text:
            return sigil, False
    return _CANDIDATE_SIGILS[0], True


def _apply_lex(
    text: str,
    rules: tuple[LexiconRule, ...],
    counter: Callable[[str], int] | None,
) -> tuple[str, int, str]:
    disabled: list[str] = []
    allow_title = "^" not in text
    if not allow_title:
        disabled.append("^")
    used = 0
    cur = text

    for rule in rules:
        if rule.symbol in cur:
            disabled.append(rule.symbol)
            continue
        title_p = rule.phrase[0].upper() + rule.phrase[1:]
        variants: list[tuple[str, str]] = []
        if allow_title and title_p in cur:
            variants.append((title_p, "^" + rule.symbol))
        if rule.phrase in cur:
            variants.append((rule.phrase, rule.symbol))
        for p_var, sym in variants:
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(p_var)}(?![A-Za-z0-9_])")
            if not pat.search(cur):
                continue
            rep = pat.sub(sym, cur)
            if tok(rep, counter) < tok(cur, counter):
                cur = rep
                used += 1

    return cur, used, "".join(disabled)


def _mine(text: str, sigil: str, forbid_sigil: bool) -> list[str]:
    counts: Counter[str] = Counter()

    def add(sub: str) -> None:
        if len(sub) < 6 or (forbid_sigil and sigil in sub):
            return
        counts[sub] += 1

    for line in text.splitlines(keepends=True):
        if len(line) >= 8:
            add(line)
        s = line.strip()
        if len(s) >= 8:
            add(s)

    for rx in (_INDENT_RUN_RE, _IDENT_PATH_RE, _QUOTED_RE):
        for m in rx.finditer(text):
            add(m.group(0))

    chunks = _TOKEN_CHUNK_RE.findall(text)
    if len(chunks) >= 2:
        max_n = min(14, len(chunks))
        for start in range(len(chunks)):
            if chunks[start].isspace():
                continue
            acc = chunks[start]
            if len(acc) >= 6:
                add(acc)
            for length in range(2, max_n + 1):
                if start + length > len(chunks):
                    break
                acc += chunks[start + length - 1]
                if len(acc) > 220:
                    break
                if not acc[-1].isspace():
                    add(acc)

    n = len(text)
    if n >= 24:
        for win in (12, 18, 28, 44, 68):
            if win > n // 2:
                continue
            step = 1 if n <= 4000 else max(1, win // 4)
            for i in range(0, n - win + 1, step):
                add(text[i : i + win])

    scored = [
        ((text.count(sub) - 1) * len(sub), sub)
        for sub, cnt in counts.items()
        if cnt >= 2 and text.count(sub) >= 2
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [sub for _score, sub in scored[:400]]


def _safe_spans(text: str, sub: str, sigil: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    sub_len = len(sub)
    n = len(text)
    while start <= n - sub_len:
        idx = text.find(sub, start)
        if idx == -1:
            break
        end = idx + sub_len
        bad = (
            (idx >= 1 and text[idx - 1] == sigil)
            or (idx >= 2 and text[idx - 2] == sigil and text[idx - 1] == "_")
            or (idx >= 3 and text[idx - 3] == sigil and text[idx - 2] == "_")
            or (text[end - 1] == sigil)
            or (end >= 2 and text[end - 2] == sigil and text[end - 1] == "_")
            or (end >= 3 and text[end - 3] == sigil and text[end - 2] == "_")
        )
        if not bad:
            spans.append((idx, end))
            start = end
        else:
            start = idx + 1
    return spans


def _sub_spans(text: str, spans: list[tuple[int, int]], rep: str) -> str:
    if not spans:
        return text
    out: list[str] = []
    prev = 0
    for s, e in spans:
        out.append(text[prev:s])
        out.append(rep)
        prev = e
    out.append(text[prev:])
    return "".join(out)


def _apply_dict(
    text: str,
    sigil: str,
    escaped_sigil: bool,
    counter: Callable[[str], int] | None,
    max_entries: int = 128,
) -> tuple[str, list[tuple[str, str]]]:
    cur = text
    bindings: list[tuple[str, str]] = []
    for idx in range(max_entries):
        cands = _mine(cur, sigil, forbid_sigil=escaped_sigil)
        if not cands:
            break
        key = _idx_key(idx)
        alias = f"{sigil}{key}"
        alias_tok = tok(alias, counter)
        best_sub: str | None = None
        best_spans: list[tuple[int, int]] = []
        best_gain = 0

        for sub in cands:
            if escaped_sigil and sigil in sub:
                continue
            spans = _safe_spans(cur, sub, sigil)
            occ = len(spans)
            if occ < 2:
                continue
            gain = (occ * tok(sub, counter)) - (
                occ * alias_tok + tok(f"|{alias}={_esc_hdr(sub)}", counter)
            )
            if gain > best_gain:
                best_gain, best_sub, best_spans = gain, sub, spans

        if best_sub is None or best_gain <= 0:
            break
        cand_body = _sub_spans(cur, best_spans, alias)
        if tok(cand_body, counter) + tok(f"|{alias}={_esc_hdr(best_sub)}", counter) >= tok(cur, counter):
            break
        cur = cand_body
        bindings.append((key, best_sub))
    return cur, bindings


def _mk_hdr(
    sigil: str,
    esc: bool,
    json_tag: str | None,
    nl: str | None,
    use_s: bool,
    use_c: bool,
    disabled: str,
    bindings: list[tuple[str, str]],
) -> str:
    items: list[str] = []
    if json_tag:
        items.append(json_tag)
    if nl:
        items.append(nl)
    if use_s or use_c:
        flag = ("S" if use_s else "") + ("C" if use_c else "")
        items.append(f"{flag}!{_esc_hdr(disabled)}" if disabled else flag)
    if sigil != _CANDIDATE_SIGILS[0]:
        items.append("G" + _esc_hdr(sigil))
    if esc:
        items.append("E")
    for k, v in bindings:
        items.append(f"{sigil}{k}={_esc_hdr(v)}")
    return f"{_HEADER_PREFIX}{'|'.join(items)}]\n"


def _parse_hdr(text: str) -> tuple[list[str], str] | None:
    if not text.startswith(_HEADER_PREFIX):
        return None
    i = len(_HEADER_PREFIX)
    n = len(text)
    items: list[str] = []
    buf: list[str] = []
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            buf.extend((ch, text[i + 1]))
            i += 2
        elif ch == "|":
            items.append("".join(buf))
            buf.clear()
            i += 1
        elif ch == "]":
            if i + 1 < n and text[i + 1] == "\n":
                items.append("".join(buf))
                return items, text[i + 2 :]
            return None
        elif ch == "\n":
            return None
        else:
            buf.append(ch)
            i += 1
    return None


def _run_exact_profiles(
    text: str,
    profiles: list[tuple[str, bool, bool]],
    counter: Callable[[str], int] | None,
) -> tuple[str | None, int, tuple[str, int, int, str | None]]:
    best_out: str | None = None
    best_tok = tok(text, counter)
    best_meta: tuple[str, int, int, str | None] = ("raw", 0, 0, None)

    for pname, en_s, en_c in profiles:
        work, j_tag, nl = _fold_json(text)
        sigil, needs_esc = _pick_sigil(work)
        if needs_esc:
            work = work.replace(sigil, sigil + sigil)

        s_n = 0
        c_n = 0
        disabled = ""
        if en_s:
            rules = STATIC_LEXICON + SHORT_PAIR_LEXICON if en_c else STATIC_LEXICON
            work, used, disabled = _apply_lex(work, rules, counter)
            s_n = used
            c_n = used if en_c else 0

        work, bindings = _apply_dict(work, sigil=sigil, escaped_sigil=needs_esc, counter=counter)
        if not j_tag and s_n == 0 and c_n == 0 and not bindings:
            continue

        cands: list[str] = []
        if (
            en_c
            and not j_tag
            and not bindings
            and not disabled
            and not needs_esc
            and _SHORT_PREFIX not in text
            and not _needs_raw_wrap(text)
        ):
            cands.append(_SHORT_PREFIX + work)

        hdr = _mk_hdr(
            sigil=sigil,
            esc=needs_esc,
            json_tag=j_tag,
            nl=nl,
            use_s=(s_n > 0),
            use_c=(c_n > 0),
            disabled=disabled,
            bindings=bindings,
        )
        cands.append(hdr + work)

        for cand in cands:
            c_tok = tok(cand, counter)
            if c_tok < best_tok:
                try:
                    rt = unpack(cand).out
                except Exception:
                    continue
                if rt == text:
                    best_out, best_tok = cand, c_tok
                    best_meta = (pname, len(bindings), s_n, j_tag)

    return best_out, best_tok, best_meta


def pack(
    text: str,
    mode: str = "auto",
    counter: Callable[[str], int] | None = None,
) -> PackResult:
    """Compress text into AI-understandable low-token form preserving meaning (or bytes in exact modes)."""
    m = _norm_mode(mode)
    sha = _sha256(text)
    s_tok = tok(text, counter)
    s_bytes = len(text.encode("utf-8"))
    t_name = tok_info()

    if m == "raw" or not text:
        out_t = f"{_HEADER_PREFIX}R]\n{text}" if _needs_raw_wrap(text) else text
        o_tok = tok(out_t, counter)
        saved = s_tok - o_tok
        return PackResult(
            out=out_t,
            src=text,
            src_tok=s_tok,
            out_tok=o_tok,
            saved=saved,
            pct=(saved / s_tok * 100.0) if s_tok else 0.0,
            src_bytes=s_bytes,
            out_bytes=len(out_t.encode("utf-8")),
            sha256=sha,
            byte_ok=(unpack(out_t).out == text),
            sem_ok=True,
            mode="raw",
            aliases=0,
            static_n=0,
            fold=None,
            tok_backend=t_name,
        )

    if m in ("auto", "sem", "ultra"):
        f_out = f"{_HEADER_PREFIX}R]\n{text}" if _needs_raw_wrap(text) else text
        f_tok = s_tok
        f_mode = "raw"
        aliases = 0
        static_n = 0
        fold: str | None = None

        if m == "auto":
            u_out, u_tok, u_meta = _run_exact_profiles(text, [("uni", False, False)], counter)
            if u_out is not None and u_tok < f_tok:
                f_out, f_tok = u_out, u_tok
                f_mode, aliases, static_n, fold = u_meta

        sem = sem_pack(text)
        sem_tok = tok(sem.text, counter)
        if sem.verified and sem_tok < f_tok:
            f_out, f_tok, f_mode = sem.text, sem_tok, "sem"
            aliases, static_n, fold = 0, 0, None

        if m in ("ultra", "auto"):
            base = sem.text if sem.verified else text
            profs = (
                [("uni", False, False)]
                if m == "auto"
                else [("ail", True, False), ("uni", False, False)]
            )
            a_out, a_tok, a_meta = _run_exact_profiles(base, profs, counter)
            if a_out is not None and a_tok < f_tok:
                f_out, f_tok = a_out, a_tok
                f_mode = "ultra" if base != text else a_meta[0]
                aliases, static_n, fold = a_meta[1], a_meta[2], a_meta[3]

        try:
            b_ok = unpack(f_out).out == text
        except Exception:
            b_ok = False
        saved = s_tok - f_tok
        return PackResult(
            out=f_out,
            src=text,
            src_tok=s_tok,
            out_tok=f_tok,
            saved=saved,
            pct=(saved / s_tok * 100.0) if s_tok else 0.0,
            src_bytes=s_bytes,
            out_bytes=len(f_out.encode("utf-8")),
            sha256=sha,
            byte_ok=b_ok,
            sem_ok=sem.verified,
            mode=f_mode,
            aliases=aliases,
            static_n=static_n,
            fold=fold,
            tok_backend=t_name,
        )

    if m == "uni":
        profs = [("uni", False, False)]
    elif m == "ail":
        profs = [("ail", True, False)]
    elif m == "short":
        profs = [("short", True, True)]
    else:  # "exact"
        profs = [("uni", False, False), ("ail", True, False), ("short", True, True)]

    b_out, b_tok, b_meta = _run_exact_profiles(text, profs, counter)
    if b_out is None:
        f_out = f"{_HEADER_PREFIX}R]\n{text}" if _needs_raw_wrap(text) else text
        f_tok = tok(f_out, counter)
        f_mode, aliases, static_n, fold = "raw", 0, 0, None
    else:
        f_out, f_tok = b_out, b_tok
        f_mode, aliases, static_n, fold = b_meta

    b_ok = unpack(f_out).out == text
    saved = s_tok - f_tok
    return PackResult(
        out=f_out,
        src=text,
        src_tok=s_tok,
        out_tok=f_tok,
        saved=saved,
        pct=(saved / s_tok * 100.0) if s_tok else 0.0,
        src_bytes=s_bytes,
        out_bytes=len(f_out.encode("utf-8")),
        sha256=sha,
        byte_ok=b_ok,
        sem_ok=True,
        mode=f_mode,
        aliases=aliases,
        static_n=static_n,
        fold=fold,
        tok_backend=t_name,
    )


def _rev_lex(text: str, mapping: dict[str, str], disabled: set[str]) -> str:
    cur = text
    if "^" not in disabled:
        for sym, phrase in mapping.items():
            if sym not in disabled and ("^" + sym) in cur:
                cur = cur.replace("^" + sym, phrase[0].upper() + phrase[1:])
    for sym, phrase in mapping.items():
        if sym not in disabled and sym in cur:
            cur = cur.replace(sym, phrase)
    return cur


def unpack(text: str) -> UnpackResult:
    """Reconstruct exact byte-for-byte original text from @ZAP1[...] or ¤ packed text."""
    if text.startswith(_SHORT_PREFIX):
        cur = _rev_lex(text[1:], SHORT_SYMBOL_TO_PHRASE, set())
        cur = _rev_lex(cur, SYMBOL_TO_PHRASE, set())
        return UnpackResult(cur, text, True, _sha256(cur), len(cur.encode("utf-8")))

    parsed = _parse_hdr(text)
    if parsed is None:
        return UnpackResult(text, text, False, _sha256(text), len(text.encode("utf-8")))

    items, body = parsed
    if items == ["R"]:
        return UnpackResult(body, text, True, _sha256(body), len(body.encode("utf-8")))

    sigil = _CANDIDATE_SIGILS[0]
    esc = False
    j_tag: str | None = None
    nl: str | None = None
    use_s = False
    use_c = False
    disabled: set[str] = set()
    bindings: list[tuple[str, str]] = []

    for item in items:
        if item in ("J2", "J4", "J2u", "J4u"):
            j_tag = item
        elif item in ("N", "Nr"):
            nl = item
        elif item in ("S", "C", "SC"):
            use_s, use_c = "S" in item, "C" in item
        elif item.startswith(("S!", "C!", "SC!")):
            fp, ep = item.split("!", 1)
            use_s, use_c = "S" in fp, "C" in fp
            disabled = set(_unesc_hdr(ep))
        elif item.startswith("G") and len(item) >= 2:
            sigil = _unesc_hdr(item[1:])
        elif item == "E":
            esc = True
        elif "=" in item:
            lhs, rhs = item.split("=", 1)
            bindings.append((lhs, _unesc_hdr(rhs)))

    cur = body
    for alias, val in reversed(bindings):
        cur = cur.replace(alias, val)
    if use_c:
        cur = _rev_lex(cur, SHORT_SYMBOL_TO_PHRASE, disabled)
    if use_s:
        cur = _rev_lex(cur, SYMBOL_TO_PHRASE, disabled)
    if esc:
        cur = cur.replace(sigil + sigil, sigil)
    if j_tag is not None:
        cur = _unfold_json(cur, j_tag, nl)

    return UnpackResult(cur, text, True, _sha256(cur), len(cur.encode("utf-8")))


def check(
    text: str,
    mode: str = "exact",
    counter: Callable[[str], int] | None = None,
) -> CheckResult:
    """Pack, unpack, and verify exact SHA-256 byte-for-byte round-trip match."""
    try:
        p = pack(text, mode=mode, counter=counter)
        u = unpack(p.out)
        ok = u.out == text and u.sha256 == p.sha256
        return CheckResult(
            ok=ok,
            src_sha256=p.sha256,
            out_sha256=u.sha256,
            src_tok=p.src_tok,
            out_tok=p.out_tok,
            saved=p.saved,
            pct=p.pct,
            out=p.out,
            err=None if ok else "Round-trip text mismatch",
        )
    except Exception as exc:
        return CheckResult(
            ok=False,
            src_sha256=_sha256(text),
            out_sha256="",
            src_tok=tok(text, counter),
            out_tok=0,
            saved=0,
            pct=0.0,
            out="",
            err=str(exc),
        )


def cmp(text: str, counter: Callable[[str], int] | None = None) -> dict[str, dict]:
    """Compare all compression modes side-by-side."""
    return {
        m: pack(text, mode=m, counter=counter).to_dict()
        for m in ("auto", "exact", "uni", "ail", "short", "sem", "ultra")
    }
