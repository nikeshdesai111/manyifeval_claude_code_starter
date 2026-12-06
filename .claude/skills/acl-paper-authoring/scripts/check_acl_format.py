#!/usr/bin/env python3
"""PDF-level checks against the ACL / ARR formatting rules. Heuristic: it supports, never replaces, looking at
the rendered pages, and it is not the official checker (run ACL pubcheck as well when available).

    python check_acl_format.py WORKSPACE/latex/main.pdf --type long [--final]

Checks: A4 pages; fonts embedded and no Type 3; text and images inside the 2.5 cm margins; content length up
to the Limitations heading (8 pages long, 4 short; +1 with --final); Limitations present, before References, and
free of figure or table captions; References before appendices; review ruler present (or absent with --final);
abstract length; very small text; white or near-invisible text; identifying PDF metadata; risky links.
"""
import argparse
import re
import sys
from pathlib import Path

import pymupdf

A4 = (595.276, 841.890)
MARGIN = 2.5 / 2.54 * 72          # 70.87 pt
TOL = 3.0


def body_lines(page):
    """Text lines inside the text block (drops the review ruler, page numbers and margin material)."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            txt = "".join(s["text"] for s in l["spans"]).strip()
            if not txt:
                continue
            x0, y0, x1, y1 = l["bbox"]
            size = max(s["size"] for s in l["spans"])
            in_margin = x1 < MARGIN - 1 or x0 > A4[0] - MARGIN + 1 or y0 > A4[1] - MARGIN + 1
            out.append(dict(text=txt, bbox=l["bbox"], size=size, margin=in_margin, spans=l["spans"],
                            col=0 if (x0 + x1) / 2 < A4[0] / 2 else 1))
    return out


def reading_order(lines):
    return sorted((l for l in lines if not l["margin"]), key=lambda l: (l["col"], l["bbox"][1]))


def find_heading(doc, pattern, start=0):
    for i in range(start, doc.page_count):
        for l in reading_order(body_lines(doc[i])):
            if re.fullmatch(pattern, l["text"]) and l["size"] >= 11.5 and any("Bold" in s["font"] or s["flags"] & 16 for s in l["spans"]):
                return i, l
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--type", choices=["long", "short"], default="long")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    doc = pymupdf.open(a.pdf)
    fails, warns, info = [], [], []
    limit = {"long": 8, "short": 4}[a.type] + (1 if a.final else 0)

    for i, page in enumerate(doc, 1):
        w, h = page.rect.width, page.rect.height
        if abs(w - A4[0]) > 1.5 or abs(h - A4[1]) > 1.5:
            fails.append(f"page {i}: {w:.0f} x {h:.0f} pt is not A4 (595 x 842)")

    fonts = {}
    for i in range(doc.page_count):
        for xref, ext, ftype, base, *_ in doc.get_page_fonts(i):
            fonts[base] = (ftype, ext)
    for base, (ftype, ext) in sorted(fonts.items()):
        if ftype == "Type3":
            fails.append(f"Type 3 font: {base} (re-export the figure with TrueType/Type 1 fonts)")
        elif ext == "n/a":
            fails.append(f"font not embedded: {base}")
    info.append(f"{len(fonts)} fonts, all embedded" if not any("font" in f for f in fails) else f"{len(fonts)} fonts")

    ruler = 0
    small, hidden, outside = [], [], []
    for i, page in enumerate(doc, 1):
        for l in body_lines(page):
            x0, y0, x1, y1 = l["bbox"]
            if l["margin"]:
                ruler += bool(re.fullmatch(r"\d{3}", l["text"]))
                continue
            if x0 < MARGIN - TOL or x1 > A4[0] - MARGIN + TOL or y0 < MARGIN - TOL - 12 or y1 > A4[1] - MARGIN + TOL + 6:   # +6: descenders of the last line
                outside.append(f"page {i}: text outside margins: {l['text'][:40]!r}")
            for s in l["spans"]:
                if not s["text"].strip():
                    continue
                if s["size"] < 6.5:
                    small.append((i, s["size"], s["text"][:30]))
                if s["color"] == 0xFFFFFF or s["size"] < 2 or s.get("alpha", 255) == 0:
                    hidden.append(f"page {i}: invisible or white text: {s['text'][:40]!r}")
        for img in page.get_image_info():
            x0, y0, x1, y1 = img["bbox"]
            if x0 < MARGIN - TOL or x1 > A4[0] - MARGIN + TOL or y1 > A4[1] - MARGIN + TOL:
                outside.append(f"page {i}: image outside margins")
        for d in page.get_drawings():
            r = d["rect"]
            if r.width > 5 and r.height > 5 and (r.x0 < MARGIN - TOL - 2 or r.x1 > A4[0] - MARGIN + TOL + 2):
                outside.append(f"page {i}: vector graphic outside margins")
                break
    fails += outside[:12] + hidden[:12]
    if small:
        pages = sorted({p for p, _, _ in small})
        fails.append(f"{len(small)} text spans below 6.5 pt (smallest {min(s for _, s, _ in small):.1f} pt) on pages {pages}: "
                     f"e.g. {small[0][2]!r}. Figure and table text must be readable on printed A4")
    if a.final and ruler:
        fails.append("line-number ruler present in a final version")
    if not a.final and ruler < 20:
        fails.append("no review ruler found: compile with \\usepackage[review]{acl}")

    lim = find_heading(doc, r"Limitations")
    ref = find_heading(doc, r"References")
    if not lim:
        fails.append('no "Limitations" section heading found (required; desk rejection without it)')
    if not ref:
        fails.append('no "References" heading found')
    if lim:
        p, hl = lim
        before = [l for l in reading_order(body_lines(doc[p])) if (l["col"], l["bbox"][1]) < (hl["col"], hl["bbox"][1])
                  and not re.fullmatch(r"\d+", l["text"])]
        frac = (hl["col"] + (hl["bbox"][1] - MARGIN) / (A4[1] - 2 * MARGIN)) / 2 if before else 0.0
        used = p + frac
        info.append(f"content ends on page {p + 1 if before else p} (about {used:.2f} pages used; limit {limit})")
        if used > limit + 1e-6:
            fails.append(f"content runs to {used:.2f} pages; the limit for a {a.type} paper is {limit}")
        elif used > limit - 0.05:
            warns.append("content fills the limit exactly; any change may push it over")
        if ref and (ref[0], ref[1]["col"], ref[1]["bbox"][1]) < (p, hl["col"], hl["bbox"][1]):
            fails.append("Limitations must come before References")
        if ref:
            caps = []
            for i in range(p, ref[0] + 1):
                for l in reading_order(body_lines(doc[i])):
                    pos = (i, l["col"], l["bbox"][1])
                    if (p, hl["col"], hl["bbox"][1]) < pos < (ref[0], ref[1]["col"], ref[1]["bbox"][1]) and re.match(r"(Figure|Table) \d+:", l["text"]):
                        caps.append(l["text"][:30])
            if caps:
                fails.append(f"figure or table between Limitations and References ({caps[0]!r}): not allowed in Limitations or ethics sections")

    first = reading_order(body_lines(doc[0]))
    try:
        s = next(k for k, l in enumerate(first) if l["text"] == "Abstract")
        e = next(k for k, l in enumerate(first) if k > s and re.match(r"1(\s+\S.*)?$", l["text"]) and l["size"] >= 11.5)
        n = len(" ".join(l["text"] for l in first[s + 1:e]).split())
        info.append(f"abstract about {n} words")
        if n > 200:
            fails.append(f"abstract is about {n} words (limit 200)")
    except StopIteration:
        warns.append("could not locate the abstract on page 1")

    meta = doc.metadata or {}
    if not a.final and (meta.get("author") or "").strip():
        fails.append(f"PDF metadata has an author field: {meta['author']!r} (anonymity)")
    links = [l.get("uri", "") for page in doc for l in page.get_links() if l.get("uri")]
    for u in sorted(set(links)):
        if re.search(r"dropbox|drive\.google|onedrive|1drv\.ms", u):
            fails.append(f"link to a tracking file host: {u}")
        elif not a.final and re.search(r"github\.com/(?!anonymous)|gitlab\.com|huggingface\.co/(?!docs)", u):
            warns.append(f"link may identify the authors: {u}")

    for x in info:
        print("info ", x)
    for x in warns:
        print("WARN ", x)
    for x in fails:
        print("FAIL ", x)
    print(f"check_acl_format: {doc.page_count} pages, {len(fails)} failures, {len(warns)} warnings. "
          "Not checked here: two-column appendices, float placement, readability in print. Inspect the rendered pages.")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
