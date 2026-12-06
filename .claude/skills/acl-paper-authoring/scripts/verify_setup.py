#!/usr/bin/env python3
"""Check that the authoring environment is complete. Stage 0 of the workflow; safe to run at any time.

    python verify_setup.py [--smoke]

Checks tools, Python packages, the four supporting skills, the bundled official template (hashes), the files
SKILL.md points to, and how old the venue snapshot is. --smoke also builds a synthetic two-number paper in a
temporary directory (workspace, ledger, numbers, table, compile, source and PDF checks, page render). The smoke
test uses synthetic data only and writes nothing into the repository.
"""
import argparse
import hashlib
import importlib
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
SKILLS = SKILL.parent
PY = sys.executable
ok = True


def report(good, msg, warn=False):
    global ok
    if not good and not warn:
        ok = False
    print(("ok   " if good else ("WARN " if warn else "FAIL ")) + msg)


def run(args, cwd):
    r = subprocess.run([PY, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        s = SKILL / "scripts"
        (tmp / "data").mkdir()
        (tmp / "data/syn.csv").write_text("model,rate,lo,hi\nalpha,0.2467,0.221,0.272\nbeta,0.1398,0.117,0.163\n")
        code, out = run([s / "new_paper.py", "ws"], tmp)
        report(code == 0, "smoke: workspace created")
        (tmp / "ws/CLAIM_LEDGER.csv").write_text(
            "id,macro,claim,value,unit,source_file,row_filter,column,scale,evidence_type,status,scope,verified,where_used,note\n"
            "S01,SynAlpha,SYNTHETIC,24.7,%,data/syn.csv,model=alpha,rate,100,descriptive,descriptive,synthetic,,results,\n")
        code, out = run([s / "make_numbers.py", "ws"], tmp)
        report(code == 0 and "\\SynAlpha" in (tmp / "ws/latex/numbers.tex").read_text(), "smoke: ledger verified, numbers.tex written")
        (tmp / "ws/CLAIM_LEDGER.csv").write_text((tmp / "ws/CLAIM_LEDGER.csv").read_text().replace(",24.7,", ",42.0,"))
        code, out = run([s / "make_numbers.py", "ws", "--check"], tmp)
        report(code == 1, "smoke: a ledger value that disagrees with its source is rejected")
        code, out = run([s / "table_from_csv.py", "data/syn.csv", "--out", "ws/latex/tables/syn.tex", "--columns", "model,rate,lo,hi",
                         "--headers", "Model,Rate (\\%),,", "--decimals", "rate=1,lo=1,hi=1", "--scale", "rate=100,lo=100,hi=100",
                         "--ci", "rate:lo:hi"], tmp)
        report(code == 0, "smoke: table generated from CSV")
        sec = tmp / "ws/latex/sections"
        fill = "Synthetic filler sentence for the toolchain smoke test. " * 30
        for f in sec.glob("*.tex"):
            f.write_text(re.sub(r"\\todo\{[^}]*\}", "Synthetic text.", f.read_text()))
        sec.joinpath("04_results.tex").write_text(
            "\\section{Results}\nThe synthetic rate is \\SynAlpha\\% (Table~\\ref{tab:syn}). " + fill +
            "\n\\begin{table}[t]\\centering\\small\\input{tables/syn}\\caption{Synthetic rates.}\\label{tab:syn}\\end{table}\n")
        m = tmp / "ws/latex/main.tex"
        m.write_text(m.read_text().replace("\\title{\\todo{Title in Title Case}}", "\\title{Synthetic Smoke Test}")
                     .replace("\\bibliography{refs}", "\\nocite{*}\\bibliography{refs}"))
        (tmp / "ws/latex/refs.bib").write_text("@misc{synthetic, title={Synthetic entry}, author={Test, Synthetic}, year={2026}, note={smoke test}}\n")
        if not shutil.which("tectonic"):
            report(False, "smoke: tectonic missing, cannot compile")
            return
        code, out = run([s / "build_paper.py", "ws/latex"], tmp)
        report(code == 0, "smoke: compiled with the official ACL style" + ("" if code == 0 else f"\n{out[-600:]}"))
        code, out = run([s / "check_tex.py", "ws/latex"], tmp)
        report(code == 0, "smoke: source checks pass" + ("" if code == 0 else f"\n{out[-600:]}"))
        code, out = run([s / "check_acl_format.py", "ws/latex/main.pdf"], tmp)
        report(code == 0, "smoke: PDF format checks pass" + ("" if code == 0 else f"\n{out[-600:]}"))
        code, out = run([s / "run_pubcheck.py", "ws/latex"], tmp)
        report(code == 0 and "nothing was uploaded" in out, "smoke: official ACL pubcheck passes (name check disabled)" + ("" if code == 0 else f"\n{out[-600:]}"))
        code, out = run([s / "render_pages.py", "ws/latex/main.pdf", "--out", "ws/build/pages", "--gray"], tmp)
        report(code == 0 and (tmp / "ws/build/pages/contact_sheet.png").exists(), "smoke: pages rendered")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    report(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]} (>= 3.11 needed; use .venv-paper/bin/python)")
    for mod in ("pymupdf", "matplotlib", "numpy", "yaml", "PIL", "requests", "aclpubcheck"):
        try:
            importlib.import_module(mod)
            report(True, f"package {mod}")
        except Exception:
            report(False, f"package {mod} missing: sh {SKILL / 'scripts/setup_env.sh'}")
    report(bool(shutil.which("tectonic")), "tectonic (LaTeX engine)")
    report(bool(shutil.which("pandoc")), "pandoc (optional; only for converting author notes)", warn=True)
    need = {"research-writing": ["SKILL.md", "WRITING_STYLE.md", "references/sections.md", "references/statistical_reporting.md", "scripts/draft_check.py"],
            "scientific-figures": ["SKILL.md", "FIGURE_DESIGN.md", "FIGURE_STATISTICS.md", "assets/figkit.py", "scripts/palette_audit.py"],
            "peer-review": ["SKILL.md", "UPSTREAM.md", "scripts/validate_claim_evidence.py", "assets/claim_evidence_matrix_template.csv"],
            "citation-management": ["SKILL.md", "UPSTREAM.md", "scripts/doi_to_bibtex.py", "scripts/validate_citations.py"]}
    for sk, files in need.items():
        missing = [f for f in files if not (SKILLS / sk / f).exists()]
        report(not missing, f"skill {sk}" + (f": missing {missing}" if missing else ""))
    sums = dict(reversed(l.split()) for l in (SKILL / "templates/acl/SHA256SUMS").read_text().splitlines())
    for f, h in sums.items():
        report(hashlib.sha256((SKILL / "templates/acl" / f).read_bytes()).hexdigest() == h, f"official template file {f} unmodified")
    text = (SKILL / "SKILL.md").read_text()
    fm = text.split("---")[1]
    report("name: acl-paper-authoring" in fm and "disable-model-invocation: true" in fm and "description:" in fm, "SKILL.md front matter")
    report(len(text.splitlines()) <= 150, f"SKILL.md is concise ({len(text.splitlines())} lines)")
    for ref in sorted(set(re.findall(r"`((?:references|scripts|templates)/[\w./-]+|ATTRIBUTION\.md)`", text))):
        report((SKILL / ref).exists(), f"SKILL.md points to {ref}")
    for sc in sorted(set(re.findall(r"^\| `(\w+\.py)", text, re.M))):
        report((SKILL / "scripts" / sc).exists(), f"script {sc}")
    for md in (SKILL / "references").glob("*.md"):
        for ref in re.findall(r"`(references/[\w.-]+\.md|scripts/[\w.-]+\.(?:py|sh))`", md.read_text()):
            report((SKILL / ref).exists(), f"{md.name} points to {ref}") if not (SKILL / ref).exists() else None
    sk = text
    report("pre-authorized" in sk and "never ask the" in sk, "SKILL.md authorizes supporting skills and review subagents")
    rp = (SKILL / "scripts/run_pubcheck.py").read_text()
    report('"--disable_name_check"' in rp, "run_pubcheck.py always disables the PDF-uploading name check")
    m = re.search(r"snapshot: (\d{4})-(\d{2})-(\d{2})", (SKILL / "references/venue_requirements.md").read_text())
    age = (date.today() - date(*map(int, m.groups()))).days
    report(age <= 30, f"venue snapshot is {age} days old" + ("" if age <= 30 else ": re-verify before relying on it"), warn=True)
    print("note  always re-verify venue rules against the live pages when manuscript work starts (workflow stage 0)")
    if a.smoke:
        smoke()
    print("SETUP OK" if ok else "SETUP INCOMPLETE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
