"""Regression test: the corrected first-decomposition tables and their superseded rows (reads saved tables only)."""
import subprocess, sys
from pathlib import Path


def test_corrected_tables_reproduce():
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "paper_acl/tools/check_reproducibility.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
