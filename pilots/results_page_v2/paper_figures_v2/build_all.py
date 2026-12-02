"""Rebuild every v2 paper figure from saved tables, in order, and stop on the first failure.
Usage (from the repository root): .venv/bin/python pilots/results_page_v2/paper_figures_v2/build_all.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = sorted(HERE.glob("fig0*.py")) + sorted(HERE.glob("fig1*.py")) + sorted(HERE.glob("figA*.py"))
for s in SCRIPTS:
    r = subprocess.run([sys.executable, s.name], cwd=HERE, capture_output=True, text=True)
    ok = [l for l in r.stdout.splitlines() if l.startswith(("OK", "FAIL"))]
    print(f"{s.name:34s}", " | ".join(l.split()[0] for l in ok) or "no output")
    if r.returncode or any(l.startswith("FAIL") for l in ok):
        print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(1)
print(f"{len(SCRIPTS)} scripts, all checks passed")
