"""Continuous distance to compliance for one response and one exact rule (PRESPEC_awkwardness.md).

Larger = the response is further from following the rule; the value is continuous across the pass/fail boundary.
Counts follow the official IFEval checkers (instruction_following_eval) so that a count here is the count the
verifier uses. Title and quotation have no continuous measure (distance() returns None).

MIFE_AWK_SIMPLE_COUNTS=1 swaps the IFEval word/sentence/word-token counters for simple regex ones. Tests only: real
runs must use the IFEval counters (the scorer refuses the flag).
"""
from __future__ import annotations

import collections
import math
import os
import re

NO_MEASURE = {"detectable_format:title", "startend:quotation"}
RELATION = {  # type -> (count field, relation field)
    "keywords:frequency": ("frequency", "relation"),
    "keywords:letter_frequency": ("let_frequency", "let_relation"),
    "length_constraints:number_words": ("num_words", "relation"),
    "length_constraints:number_sentences": ("num_sentences", "relation"),
    "change_case:capital_word_frequency": ("capital_frequency", "capital_relation"),
}


def simple_counts() -> bool:
    return os.environ.get("MIFE_AWK_SIMPLE_COUNTS") == "1"


def count_words(text: str) -> int:
    if simple_counts():
        return len(re.findall(r"\w+", text))
    from instruction_following_eval import instructions_util as U
    return U.count_words(text)


def count_sentences(text: str) -> int:
    if simple_counts():
        return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])
    from instruction_following_eval import instructions_util as U
    return U.count_sentences(text)


def word_tokens(text: str) -> list[str]:
    if simple_counts():
        return re.findall(r"\w+|[^\w\s]", text)
    import nltk
    return nltk.word_tokenize(text)


def count(type_id: str, kw: dict, text: str) -> int:
    """The quantity the official checker compares with the rule's threshold."""
    if type_id == "length_constraints:number_words":
        return count_words(text)
    if type_id == "length_constraints:number_sentences":
        return count_sentences(text)
    if type_id == "keywords:frequency":
        return len(re.findall(kw["keyword"], text, flags=re.IGNORECASE))
    if type_id == "keywords:letter_frequency":
        return collections.Counter(text.lower())[kw["letter"].lower()]
    if type_id == "change_case:capital_word_frequency":
        return sum(w.isupper() for w in word_tokens(text))
    if type_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", text))
    if type_id == "detectable_format:number_bullet_lists":
        return (len(re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE))
                + len(re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)))
    if type_id == "length_constraints:number_paragraphs":
        return len([b for b in re.split(r"\n\s*\n", text) if b.strip()])  # natural paragraphs (blank lines)
    if type_id == "punctuation:no_comma":
        return text.count(",")
    raise KeyError(type_id)


def at_least(n: float, q: float) -> float:
    return math.log(n + 0.5) - math.log(q + 0.5)


def less_than(n: float, q: float) -> float:
    return math.log(q + 0.5) - math.log(n)


def distance(type_id: str, kw: dict, text: str) -> float | None:
    if type_id in NO_MEASURE:
        return None
    if type_id in RELATION:
        nf, rf = RELATION[type_id]
        q, n = count(type_id, kw, text), kw[nf]
        rel = kw[rf]
        if rel == "at least":
            return at_least(n, q)
        if rel == "less than":
            return less_than(n, q)
        raise ValueError(f"{type_id}: unknown relation {rel!r}")
    if type_id == "detectable_content:number_placeholders":
        return at_least(kw["num_placeholders"], count(type_id, kw, text))
    if type_id == "detectable_format:number_bullet_lists":
        return abs(math.log((count(type_id, kw, text) + 0.5) / (kw["num_bullets"] + 0.5)))
    if type_id == "length_constraints:number_paragraphs":
        return abs(math.log((count(type_id, kw, text) + 0.5) / (kw["num_paragraphs"] + 0.5)))
    if type_id == "keywords:existence":
        ks = kw["keywords"]
        return sum(re.search(k, text, flags=re.IGNORECASE) is None for k in ks) / len(ks)
    if type_id == "keywords:forbidden_words":
        ws = kw["forbidden_words"]
        return sum(re.search(r"\b" + w + r"\b", text, flags=re.IGNORECASE) is not None for w in ws) / len(ws)
    if type_id in ("change_case:english_capital", "change_case:english_lowercase"):
        up = sum(ch.isupper() for ch in text)
        lo = sum(ch.islower() for ch in text)
        if up + lo == 0:
            return 0.0
        return lo / (up + lo) if type_id == "change_case:english_capital" else up / (up + lo)
    if type_id == "punctuation:no_comma":
        return math.log1p(count(type_id, kw, text))
    raise KeyError(type_id)
