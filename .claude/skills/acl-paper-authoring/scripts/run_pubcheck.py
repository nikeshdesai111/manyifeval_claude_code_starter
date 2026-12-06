#!/usr/bin/env python3
"""Run the official ACL pubcheck tool safely on the manuscript.

    python run_pubcheck.py WORKSPACE/latex --type long [--out WORKSPACE/build/pubcheck]

Two things this wrapper does that a bare `aclpubcheck` call does not:

1. It ALWAYS passes --disable_name_check. Pubcheck's reference-name check uploads the whole PDF to a third-party
   service (ref.scholarcy.com). An unpublished, anonymous manuscript must not be sent there. Reference metadata
   is checked instead by check_citations.py, which sends only titles and identifiers of published work.
2. Pubcheck is written for the camera-ready layout and reports spurious margin errors on the review version's
   line-number ruler. The wrapper compiles a temporary copy with the `final` option (same text block, no ruler),
   checks that copy, and deletes it. The submission PDF itself is still built with `review`.

Reports (JSON, and PNGs of flagged pages) go to --out. Exit 1 if pubcheck reports errors. Pubcheck allows the
camera-ready page count, so the review page limit is still enforced by check_acl_format.py.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("latex_dir", type=Path)
    ap.add_argument("--type", choices=["long", "short"], default="long")
    ap.add_argument("--main", default="main.tex")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    try:
        import aclpubcheck  # noqa: F401
    except ImportError:
        sys.exit("aclpubcheck is not installed in this environment: sh scripts/setup_env.sh")
    out = (a.out or a.latex_dir.parent / "build" / "pubcheck").resolve()
    out.mkdir(parents=True, exist_ok=True)
    for stale in list(out.glob("errors-*.json")) + list(out.glob("errors-*.png")):
        stale.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "latex"
        shutil.copytree(a.latex_dir, work, ignore=shutil.ignore_patterns("*.pdf", "*.log", "*.aux", "*.blg", "*.bbl"))
        m = work / a.main
        src = m.read_text(encoding="utf-8")
        new, n = re.subn(r"\\usepackage\[[^\]]*\]\{acl\}", r"\\usepackage[final]{acl}", src, count=1)
        if n == 0 and "\\usepackage{acl}" not in src:
            sys.exit("could not find \\usepackage[...]{acl} in the main file")
        m.write_text(new, encoding="utf-8")
        r = subprocess.run(["tectonic", a.main], cwd=work, capture_output=True, text=True)
        pdf = work / (Path(a.main).stem + ".pdf")
        if r.returncode != 0 or not pdf.exists():
            sys.exit("could not compile the ruler-free copy:\n" + (r.stderr or r.stdout)[-1500:])
        check = Path(tmp) / "pubcheck_copy.pdf"
        shutil.copy2(pdf, check)
        r = subprocess.run([sys.executable, "-m", "aclpubcheck", "--paper_type", a.type, "--disable_name_check",
                            "--output-dir", str(out), str(check)], capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    print(text)
    (out / "pubcheck_report.txt").write_text(text + "\n")
    found = {}
    for j in out.glob("errors-*.json"):
        found.update(json.loads(j.read_text() or "{}"))
    errors = any(k.startswith("Error") for k in found)
    print(f"\nrun_pubcheck: reports in {out}/ (name check disabled: nothing was uploaded). "
          f"{'ERRORS reported above' if errors else 'no errors reported'}; read the warnings too.")
    sys.exit(1 if errors or r.returncode != 0 else 0)


if __name__ == "__main__":
    main()
