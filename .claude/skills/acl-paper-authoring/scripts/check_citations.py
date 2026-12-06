#!/usr/bin/env python3
"""Check that every BibTeX entry exists and matches a public record (ACL Anthology, Crossref, arXiv).

    python check_citations.py WORKSPACE/latex/refs.bib [--offline] [--used WORKSPACE/latex]

For each entry: an ACL Anthology URL is checked against the Anthology's own BibTeX; else a DOI against
Crossref; else an arXiv id against the arXiv API. Title (similarity >= 0.90) and year must agree. Entries with
no identifier are UNVERIFIABLE and must gain one or be checked by hand and noted. --offline does the structural
checks only. --used DIR also reports keys cited in the .tex files but missing from the .bib.

Only titles and identifiers of published work are sent, to aclanthology.org, api.crossref.org and
export.arxiv.org. This verifies existence and metadata. It cannot verify that a paper says what it is cited
for: that needs the source to be read, and is recorded in the claim ledger.
"""
import argparse
import json
import re
import sys
import time
import urllib.parse
from difflib import SequenceMatcher
from pathlib import Path

import requests

UA = {"User-Agent": "bib-check/1.0"}


def parse_bib(text):
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        if m.group(1).lower() in ("comment", "string", "preamble"):
            continue
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[m.end():i - 1]
        fields = {k.lower(): re.sub(r"\s+", " ", v.strip().strip(",").strip().strip('{}"')).strip()
                  for k, v in re.findall(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", body)}
        entries.append({"type": m.group(1).lower(), "key": m.group(2), **fields})
    return entries


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\\[a-zA-Z]+|[{}$]", "", s or "").lower()).strip()


def get(url):
    r = requests.get(url, headers=UA, timeout=30)   # requests ships its own CA bundle (certifi)
    r.raise_for_status()
    return r.content.decode("utf-8", "replace")


def lookup(e):
    url, doi = e.get("url", ""), e.get("doi", "").replace("https://doi.org/", "")
    m = re.search(r"aclanthology\.org/([A-Za-z0-9.\-]+?)/?(?:\.pdf)?$", url) or \
        (re.match(r"10\.18653/v1/(.+)", doi) if doi else None)
    if m:
        rec = parse_bib(get(f"https://aclanthology.org/{m.group(1)}.bib"))
        if rec:
            return "ACL Anthology", rec[0].get("title", ""), rec[0].get("year", "")
    if doi:
        w = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
        year = str((w.get("issued", {}).get("date-parts") or [[""]])[0][0])
        return "Crossref", (w.get("title") or [""])[0], year
    m = re.search(r"(\d{4}\.\d{4,5})", " ".join(e.get(k, "") for k in ("eprint", "url", "journal", "note")))
    if m:
        x = get(f"https://export.arxiv.org/api/query?id_list={m.group(1)}")
        t = re.search(r"<entry>.*?<title>(.*?)</title>", x, re.S)
        y = re.search(r"<published>(\d{4})", x)
        if t:
            return "arXiv", re.sub(r"\s+", " ", t.group(1)), y.group(1) if y else ""
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bib", type=Path)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--used", type=Path)
    a = ap.parse_args()
    entries = parse_bib(a.bib.read_text(encoding="utf-8"))
    problems = 0
    keys = [e["key"] for e in entries]
    for k in sorted({k for k in keys if keys.count(k) > 1}):
        problems += 1
        print(f"FAIL  {k}: duplicate key")
    for e in entries:
        k = e["key"]
        miss = [f for f in ("title", "author", "year") if not e.get(f)]
        if miss:
            problems += 1
            print(f"FAIL  {k}: missing {', '.join(miss)}")
        if not (e.get("doi") or e.get("url")):
            print(f"WARN  {k}: no DOI or URL (ACL asks for a DOI, or an Anthology link, where one exists)")
        if e.get("author") and re.search(r"(^| and )[^,]*\b[A-Z]\.( [A-Z]\.)* [A-Z][a-z]+", e["author"]):
            print(f"WARN  {k}: author given names look abbreviated (ACL asks for full names)")
        if a.offline:
            continue
        try:
            rec = lookup(e)
        except Exception as ex:
            problems += 1
            print(f"FAIL  {k}: lookup error ({str(ex)[:80]})")
            continue
        finally:
            time.sleep(1.0)
        if rec is None:
            problems += 1
            print(f"FAIL  {k}: UNVERIFIABLE, no Anthology URL, DOI or arXiv id")
            continue
        src, title, year = rec
        sim = SequenceMatcher(None, norm(e.get("title")), norm(title)).ratio()
        ok = sim >= 0.90 and (not year or not e.get("year") or abs(int(year) - int(e["year"])) <= 1)
        problems += not ok
        note = "; preprint only: cite the refereed version if one exists" if src == "arXiv" else ""
        print(f"{'ok   ' if ok else 'FAIL '} {k}: {src}, title similarity {sim:.2f}, year {year or '?'} vs {e.get('year', '?')}{note}")
        if not ok:
            print(f"        bib:    {e.get('title', '')[:100]}\n        record: {title[:100]}")
    if a.used:
        cited = set()
        for f in a.used.rglob("*.tex"):
            for grp in re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", f.read_text(errors="replace")):
                cited.update(x.strip() for x in grp.split(","))
        for k in sorted(cited - set(keys)):
            problems += 1
            print(f"FAIL  cited but not in bib: {k}")
        for k in sorted(set(keys) - cited):
            print(f"note  in bib but never cited: {k}")
    print(f"{len(entries)} entries, {problems} problems. Existence is checked here; whether each source supports "
          f"the sentence citing it must be checked by reading it.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
