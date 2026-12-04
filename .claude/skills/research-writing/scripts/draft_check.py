#!/usr/bin/env python3
"""Mechanical checks for a paper draft (.tex or .md). Generates a checklist; it does not judge.

Usage:
  python3 draft_check.py style   DRAFT
  python3 draft_check.py numbers DRAFT
  python3 draft_check.py cites   DRAFT --bib refs.bib
  python3 draft_check.py all     DRAFT [--bib refs.bib]

style   flags generic AI-academic prose, intensifiers, stacked hedges, mentalistic or causal verbs near probe
        language, unqualified "strong" baselines, "significant" with no statistical context, internal project
        labels, and very long sentences.
numbers lists every number with its line so each can be ticked off against the claim ledger.
cites   lists citation keys used in the draft that are missing from the .bib, and TODO citations.
Every flag needs a human (or model) reading in context; many are fine.
"""
import argparse
import re
import sys
from pathlib import Path

AI_PROSE = [
    r"\bdelve[sd]?\b", r"\bleverag(e|es|ed|ing)\b", r"\bharness(es|ed|ing)?\b", r"\bunlock(s|ed|ing)?\b",
    r"\bunderscore[sd]?\b", r"\bshowcase[sd]?\b", r"\bpave[sd]? the way\b", r"\bshed(s|ding)? light\b",
    r"\ba testament to\b", r"\blandscape\b", r"\brealm\b", r"\btapestry\b", r"\bholistic\b", r"\bparadigm\b",
    r"\bit is worth noting\b", r"\bit is important to note\b", r"\bin this section,? we\b", r"\blet us\b",
    r"\bin summary\b", r"\bin conclusion\b", r"\bnot only\b.*\bbut also\b", r"\bremarkable\b",
    r"\bplays? a (crucial|pivotal|key|vital) role\b", r"\bgame[- ]chang", r"\bcutting[- ]edge\b",
    r"\bnuanced\b", r"\bseamless(ly)?\b", r"\brobust(ly)? (and|,)", r"\bcomprehensive\b", r"\bnovel\b",
    r"\bto the best of our knowledge\b", r"\bwide range of\b", r"\bunderexplored\b", r"\bgroundbreaking\b",
]
INTENSIFIERS = [
    r"\bvery\b", r"\bhighly\b", r"\bextremely\b", r"\bsubstantially\b", r"\bdramatically\b", r"\bclearly\b",
    r"\bnotably\b", r"\bcrucially\b", r"\bstrikingly\b", r"\bsignificantly\b", r"\bvastly\b", r"\bessentially\b",
    r"\bbasically\b", r"\bactually\b", r"\breally\b", r"\bquite\b",
]
HEDGES = [r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bpossibly\b", r"\bpotentially\b", r"\bperhaps\b",
          r"\bsuggests?\b", r"\bappears? to\b", r"\bseems? to\b", r"\blikely\b", r"\barguably\b"]
PROBE_WORDS = r"\b(probe|probes|hidden state|hidden states|H1|H2|internal|representation|representations|activation|activations)\b"
MENTAL_CAUSAL = (r"\b(knows?|knowing|knowledge|understands?|aware|anticipates?|plans? to|planning|decides?|intends?|"
                 r"believes?|uses? (this|the|its)|causes?|caused|drives?|driven by|mechanism|introspect\w*)\b")
STAT_CONTEXT = r"(interval|CI\b|p\s*[<=]|p-value|test|Holm|BH|bootstrap|jackknife|permutation|q\s*<)"
INTERNAL_LABELS = [r"\bS3\b", r"\bK10\b", r"\bcard [A-D]\b", r"\bFactor E\b", r"\bN[1-4]\b", r"\bRCAP\b",
                   r"\bC[12] swaps?\b", r"#\d\b", r"\bB0\d\d\b", r"PRESPEC", r"\bOOF\b", r"\bgroup_table\b",
                   r"\bEvaluation [12]\b"]


def load_text(path):
    raw = Path(path).read_text(encoding="utf-8")
    lines = raw.splitlines()
    if str(path).endswith(".tex"):
        # keep line numbers, blank out the preamble and anything after \end{document}
        try:
            b = next(i for i, l in enumerate(lines) if "\\begin{document}" in l)
        except StopIteration:
            b = -1
        e = next((i for i, l in enumerate(lines) if "\\end{document}" in l), len(lines))
        lines = ["" if (i <= b or i >= e) else l for i, l in enumerate(lines)]
        cleaned = []
        for ln in lines:
            ln = re.sub(r"(?<!\\)%.*$", "", ln)   # strip LaTeX comments, keep \%
            cleaned.append(ln)
        lines = cleaned
    return lines


def find(patterns, line):
    hits = []
    for p in patterns:
        for m in re.finditer(p, line, flags=re.IGNORECASE):
            hits.append(m.group(0))
    return hits


def check_style(lines):
    out = []
    for i, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        for h in find(AI_PROSE, ln):
            out.append((i, "ai-prose", h))
        for h in find(INTENSIFIERS, ln):
            if h.lower() == "significantly" and re.search(STAT_CONTEXT, ln, re.IGNORECASE):
                continue
            out.append((i, "intensifier", h))
        hedges = find(HEDGES, ln)
        if len(hedges) >= 2:
            out.append((i, "stacked-hedge", ", ".join(hedges)))
        if re.search(PROBE_WORDS, ln, re.IGNORECASE):
            for h in find([MENTAL_CAUSAL], ln):
                out.append((i, "mentalistic/causal near probe", h))
        if re.search(r"\bstrong(er)? (text )?baselines?\b", ln, re.IGNORECASE):
            out.append((i, "unqualified 'strong baseline'", "say what it reads; earn 'strong'"))
        if re.search(r"\bsignifican(t|ce)\b", ln, re.IGNORECASE) and not re.search(STAT_CONTEXT, ln, re.IGNORECASE):
            out.append((i, "'significant' without test nearby", "check it is statistical and the test is named"))
        if re.search(r"\b(no|zero) effect\b|\bunchanged\b|\bthe same as\b", ln, re.IGNORECASE):
            out.append((i, "absence claim", "equivalence test or 'not detected (interval)'"))
        for h in [m.group(0) for p in INTERNAL_LABELS for m in re.finditer(p, ln)]:
            out.append((i, "internal label", h))
        if re.search(r"\bidentical\b", ln, re.IGNORECASE) and re.search(PROBE_WORDS + r"|\b(predictors?|baselines?|B[12]|heads?|tuning|features)\b", ln, re.IGNORECASE):
            out.append((i, "'identical' near predictors", "say what is shared; list what differs"))
        if re.search(r"\bdiffer(s)? only in\b|\bonly differ\b", ln, re.IGNORECASE):
            out.append((i, "'differ only' claim", "list what is shared and what is not"))
    # long sentences (joined text)
    text = " ".join(lines)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", text)
    for s in re.split(r"(?<=[.!?])\s+", text):
        n = len(s.split())
        if n > 45:
            out.append((0, f"long sentence ({n} words)", s[:90] + "..."))
    return out


def check_numbers(lines):
    out = []
    num = re.compile(r"(?<![\w.])[-−+]?\d[\d,]*(\.\d+)?\s*(%|pts|nats)?")
    for i, ln in enumerate(lines, 1):
        if re.match(r"\s*\\(label|ref|includegraphics|usepackage|documentclass|setlength|vspace|hspace)", ln):
            continue
        body = re.sub(r"\\(ref|cref|Cref|label|cite[pt]?|citep|citet|eqref)\{[^}]*\}", "", ln)
        found = [m.group(0).strip() for m in num.finditer(body)]
        found = [f for f in found if f not in {"1", "2", "3"} or "%" in f]
        if found:
            out.append((i, ", ".join(found), ln.strip()[:100]))
    return out


def check_cites(lines, bib):
    keys_used = {}
    for i, ln in enumerate(lines, 1):
        for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", ln):
            for k in m.group(1).split(","):
                keys_used.setdefault(k.strip(), []).append(i)
        for m in re.finditer(r"\[@([\w:-]+)", ln):        # pandoc-style markdown
            keys_used.setdefault(m.group(1), []).append(i)
    bib_keys = set()
    if bib:
        bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", Path(bib).read_text(encoding="utf-8")))
    out = []
    for k, ls in sorted(keys_used.items()):
        if k.upper().startswith("TODO") or "verify" in k.lower():
            out.append((ls[0], "TODO citation", k))
        elif bib and k not in bib_keys:
            out.append((ls[0], "missing from bib", k))
    return out, len(keys_used)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["style", "numbers", "cites", "all"])
    ap.add_argument("draft")
    ap.add_argument("--bib")
    a = ap.parse_args()
    lines = load_text(a.draft)
    if a.mode in ("style", "all"):
        res = check_style(lines)
        print(f"== style: {len(res)} flags")
        for i, kind, h in res:
            print(f"  L{i:<5} {kind:<34} {h}")
    if a.mode in ("numbers", "all"):
        res = check_numbers(lines)
        print(f"== numbers: {len(res)} lines with numbers (tick each against the claim ledger)")
        for i, nums, ctx in res:
            print(f"  L{i:<5} [{nums}]  {ctx}")
    if a.mode in ("cites", "all"):
        res, n = check_cites(lines, a.bib)
        print(f"== cites: {n} keys used; {len(res)} problems" + ("" if a.bib else " (no --bib given: only TODOs checked)"))
        for i, kind, k in res:
            print(f"  L{i:<5} {kind:<20} {k}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
