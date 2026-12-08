"""Reversible AI-understandable static phrase & operator lexicon for Zap."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LexiconRule:
    symbol: str
    phrase: str
    hint: str


STATIC_LEXICON: tuple[LexiconRule, ...] = (
    LexiconRule("¬", "due to the fact that", "because"),
    LexiconRule("≥", "greater than or equal to", ">="),
    LexiconRule("≤", "less than or equal to", "<="),
    LexiconRule("≈", "approximately equal to", "approx"),
    LexiconRule("≠", "is not equal to", "not equal"),
    LexiconRule("±", "as soon as possible", "ASAP"),
    LexiconRule("¡", "do not hesitate to", "feel free to"),
    LexiconRule("×", "there should be no", "must be zero"),
    LexiconRule("÷", "on the other hand", "conversely"),
    LexiconRule("·", "at the same time", "simultaneously"),
    LexiconRule("‡", "in accordance with", "per"),
    LexiconRule("∀", "for each of the", "for all"),
    LexiconRule("⇒", "which results in", "yields"),
    LexiconRule("¿", "could you please", "please"),
    LexiconRule("†", "with respect to", "regarding"),
    LexiconRule("•", "in addition to", "plus"),
    LexiconRule("µ", "whether or not", "if"),
    LexiconRule("∃", "there should be", "must exist"),
    LexiconRule("✓", "make sure that", "ensure"),
    LexiconRule("«", "according to the", "per the"),
    LexiconRule("»", "based on the", "from the"),
    LexiconRule("→", "in order to", "to"),
    LexiconRule("⊕", "as well as", "and"),
    LexiconRule("∴", "as a result", "therefore"),
    LexiconRule("◊", "for example", "e.g."),
    LexiconRule("…", "and so on", "etc."),
    LexiconRule("¶", "the following", "below"),
)

SYMBOL_TO_PHRASE: dict[str, str] = {r.symbol: r.phrase for r in STATIC_LEXICON}

SHORT_PAIR_LEXICON: tuple[LexiconRule, ...] = (
    LexiconRule("©", "and the", "& the"),
    LexiconRule("®", "in the", "in the"),
    LexiconRule("¢", "to the", "to the"),
    LexiconRule("£", "of the", "of the"),
    LexiconRule("¥", "for the", "for the"),
    LexiconRule("ª", "on the", "on the"),
    LexiconRule("º", "with the", "with the"),
    LexiconRule("¹", "should be", "should be"),
    LexiconRule("²", "will be", "will be"),
    LexiconRule("³", "can be", "can be"),
    LexiconRule("¼", "is not", "isn't"),
    LexiconRule("½", "do not", "don't"),
    LexiconRule("¾", "does not", "doesn't"),
    LexiconRule("æ", "should not", "shouldn't"),
    LexiconRule("ø", "converted into", "to"),
    LexiconRule("ð", "there is", "exists"),
    LexiconRule("þ", "it is", "it's"),
    LexiconRule("Æ", "from the", "from the"),
    LexiconRule("Ø", "by the", "by the"),
    LexiconRule("Þ", "that the", "that the"),
    LexiconRule("Ð", "and then", "then"),
    LexiconRule("ß", "in which", "where"),
)

SHORT_SYMBOL_TO_PHRASE: dict[str, str] = {r.symbol: r.phrase for r in SHORT_PAIR_LEXICON}

ZAP_LEGEND: str = (
    "ZAP-1 Spec: When text starts with @ZAP1[...], expand §k=... in reverse order. "
    "If flag S or leading ¤ is present (^ capitalizes first letter): "
    + ", ".join(f"{r.symbol}={r.phrase}" for r in STATIC_LEXICON)
    + ". Pairs (¤ or flag C): "
    + ", ".join(f"{r.symbol}={r.phrase}" for r in SHORT_PAIR_LEXICON)
    + ". Flag J2/J4/J2u/J4u = minified JSON (indent 2/4). Treat as exact user meaning."
)
