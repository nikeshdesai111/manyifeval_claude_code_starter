"""Continuous distance to compliance for one response and one exact difficulty rule (draft TEST pre-spec, 9.3).

Larger = further from following the rule; d <= 0 exactly when the frozen checker (difficulty-checkers-v1) passes.
Every quantity is computed with the checker's own text functions and constants (mife.difficulty.text, .checkers),
so a count here is the count the checker uses. The frozen checker files are not modified.

    count rules (q >= n):  d = log(n + 0.5) - log(q + 0.5)
    longest_word (q <= n): d = log(q + 0.5) - log(n + 0.5)
    scope rules:           d = share of the scope that breaks the rule (0 = compliant)
"""
from __future__ import annotations

import math
import re

from mife.difficulty import checkers as C
from mife.difficulty import text as T

AT_LEAST = ("unique_words", "conjunctions", "distinct_emoji", "exclamations", "questions", "semicolons",
            "parentheticals", "markdown_table", "postscript")
TYPES = AT_LEAST + ("longest_word", "no_consecutive_initial", "divider_lines")


def quantity(type_id: str, text: str, kw: dict) -> float:
    """The quantity the checker compares with its threshold (or the share breaking a scope rule)."""
    if type_id == "unique_words":
        return len(set(T.words(text)))
    if type_id == "conjunctions":
        return len(set(T.words(text)) & set(C.CONJUNCTIONS))
    if type_id == "distinct_emoji":
        return len({e["emoji"] for e in T._emoji.emoji_list(T.normalize(text))})
    if type_id == "exclamations":
        return sum(T.sentence_core_end(x).endswith("!") for x in T.sentences(text))
    if type_id == "questions":
        return sum(T.sentence_core_end(s).endswith("?") for s in T.sentences(text))
    if type_id == "semicolons":
        return sum(";" in x for x in T.sentences(text))
    if type_id == "parentheticals":
        t, k, prev = T.normalize(text), 0, None
        while prev != t:
            prev = t
            k += len([m for m in re.finditer(r"\([^()\n]*\)", t) if T.words(m.group(0))])
            t = re.sub(r"\([^()\n]*\)", " ", t)
        return k
    if type_id == "markdown_table":
        lines, best = T.normalize(text).split("\n"), 0
        for i in range(1, len(lines)):
            if C._TABLE_SEP.match(lines[i]) and lines[i - 1].count("|") >= 1:
                rows = 0
                for ln in lines[i + 1:]:
                    if ln.count("|") >= 1 and len([c for c in ln.strip().strip("|").split("|")]) >= 2 and ln.strip():
                        rows += 1
                    else:
                        break
                best = max(best, rows)
        return best
    if type_id == "postscript":
        ps = T.paragraphs(text)
        if not ps or not C.PS_RE.match(ps[-1]):
            return 0
        return len(T.words(C.PS_RE.sub("", ps[-1], count=1)))
    if type_id == "longest_word":
        ws = T.words(text)
        return max((T.letters_in(w) for w in ws), default=0)
    if type_id == "no_consecutive_initial":
        ws = T.words(C._scope_text(text, kw["scope"]))
        if not ws:
            return 1.0
        pairs = list(zip(ws, ws[1:]))
        return sum(a[0] == b[0] for a, b in pairs) / len(pairs) if pairs else 0.0
    if type_id == "divider_lines":
        return divider_missing_share(text, kw["scope"])
    raise KeyError(type_id)


def divider_missing_share(text: str, scope: str) -> float:
    """Share of the required paragraph gaps without a divider line; the gap parsing is the checker's own loop."""
    paras, gaps, cur, div_in_gap = [], [], [], False
    for kind, ln in C._blocks(text):
        if kind == "text":
            if not cur and paras:
                gaps.append(div_in_gap)
            cur.append(ln)
            div_in_gap = False
        else:
            if cur:
                paras.append("\n".join(cur))
                cur = []
            div_in_gap = div_in_gap or kind == "div"
    if cur:
        paras.append("\n".join(cur))
    if len(paras) < 2:
        return 1.0
    need = {"first_gap": gaps[:1], "first_two_gaps": gaps[:2], "first_three_gaps": gaps[:3], "every_paragraph": gaps}[scope]
    return sum(not g for g in need) / len(need)


def at_floor(type_id: str, q: float) -> float:
    """1.0 if the response shows none of the feature (count rules: q = 0; dividers: no required gap has one), 0.0 if
    it shows some, NaN for types with no floor (longest_word, no_consecutive_initial). Descriptive (sign-off F3)."""
    if type_id in AT_LEAST:
        return float(q == 0)
    if type_id == "divider_lines":
        return float(q == 1.0)
    return float("nan")


def distance(type_id: str, text: str, kw: dict) -> float:
    q = quantity(type_id, text, kw)
    if type_id in AT_LEAST:
        return math.log(kw["n"] + 0.5) - math.log(q + 0.5)
    if type_id == "longest_word":
        return math.log(q + 0.5) - math.log(kw["n"] + 0.5)
    return float(q)
