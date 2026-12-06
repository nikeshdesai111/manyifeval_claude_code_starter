#!/usr/bin/env python3
"""Compile the manuscript with tectonic and report what a human should look at.

    python build_paper.py WORKSPACE/latex [--main main.tex]

Reports: compile errors, undefined references and citations, multiply defined labels, overfull boxes wider
than 1 pt, BibTeX warnings, page count. Exit 1 on a failed compile or any undefined reference or citation.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("latex_dir", type=Path)
    ap.add_argument("--main", default="main.tex")
    a = ap.parse_args()
    if not shutil.which("tectonic"):
        sys.exit("tectonic not found (brew install tectonic)")
    r = subprocess.run(["tectonic", "--keep-logs", "--keep-intermediates", a.main], cwd=a.latex_dir,
                       capture_output=True, text=True)
    stem = a.latex_dir / Path(a.main).stem
    log = stem.with_suffix(".log").read_text(errors="replace") if stem.with_suffix(".log").exists() else ""
    blg = stem.with_suffix(".blg").read_text(errors="replace") if stem.with_suffix(".blg").exists() else ""
    flat = re.sub(r"(?m)^(.{79})\n", r"\1", log)   # TeX wraps log lines at 79 characters
    bad = False
    if r.returncode != 0:
        bad = True
        print("COMPILE FAILED")
        print("\n".join(l for l in (r.stderr + r.stdout).splitlines() if l.startswith(("error", "!")) or "error:" in l)[:3000])
    undefined = sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)' on page \d+ undefined", flat)))
    multiply = sorted(set(re.findall(r"Label `([^']+)' multiply defined", flat)))
    overfull = [(float(m.group(1)), m.group(2)) for m in
                re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\) (.*)", flat) if float(m.group(1)) > 1.0]
    float_big = re.findall(r"Float too large for page by ([\d.]+)pt", flat)
    bibwarn = [l for l in blg.splitlines() if l.startswith("Warning--")]
    for name, items in (("undefined references/citations", undefined), ("multiply defined labels", multiply)):
        if items:
            bad = True
            print(f"ERROR {name}: {', '.join(items)}")
    for w, where in sorted(overfull, reverse=True)[:15]:
        print(f"WARN  overfull hbox {w:.1f} pt {where[:70]}")
    for f in float_big:
        print(f"WARN  float too large for page by {f} pt")
    for l in bibwarn[:20]:
        print(f"WARN  bibtex: {l[9:]}")
    pdf = stem.with_suffix(".pdf")
    if pdf.exists() and r.returncode == 0:
        try:
            import pymupdf
            n = pymupdf.open(pdf).page_count
        except Exception:
            n = "?"
        print(f"built {pdf} ({n} pages); {len(overfull)} overfull boxes > 1 pt, {len(bibwarn)} bibtex warnings")
    for ext in (".aux", ".bbl", ".out", ".xdv"):
        p = stem.with_suffix(ext)
        if p.exists():
            p.unlink()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
