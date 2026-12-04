"""Run an existing analysis script unchanged on the table-augmented pair (PRESPEC_table_throughout_ADDENDUM + extension).

  MIFE_EXPLAIN_BASE=table MIFE_K10_SPLIT=<train|test> MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/results_page_v2 \
      .venv/bin/python pilots/results_page_v2/run_tbl.py <script.py>
"B2" and "H2" in the script's output are B2+T and H2+T (explain_base.py). Every CSV the script writes is redirected to
<name>_tbl.csv, and any other write into a tracked results location is refused, so no original file can be overwritten.
"""
import hashlib, runpy, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_base as XB
assert XB.TABLE, "set MIFE_EXPLAIN_BASE=table"
from mife.k10paper.ev.paths import SPLIT
if SPLIT == "test":
    spec, sha = HERE / "PRESPEC_table_throughout_EXTENSION.md", HERE / "PRESPEC_table_throughout_EXTENSION.sha256"
    if not (spec.exists() and sha.exists()) or hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit("TEST refused: PRESPEC_table_throughout_EXTENSION.md is not hashed or has changed")
XB.install()
_to_csv = pd.DataFrame.to_csv
def to_csv(self, path=None, *a, **k):
    if path is not None:
        p = Path(path)
        if not p.stem.endswith("_tbl"):
            p = p.with_name(p.stem + "_tbl" + p.suffix)
        print("write", p.name, flush=True)
        path = p
    return _to_csv(self, path, *a, **k)
pd.DataFrame.to_csv = to_csv
_read_csv = pd.read_csv
def read_csv(path, *a, **k):
    p = Path(path) if isinstance(path, (str, Path)) else None
    if p is not None and p.parent == HERE / "tables" and p.with_name(p.stem + "_tbl" + p.suffix).exists():
        path = p.with_name(p.stem + "_tbl" + p.suffix)
        print("read", Path(path).name, flush=True)
    return _read_csv(path, *a, **k)
pd.read_csv = read_csv
_wt = Path.write_text
def write_text(self, *a, **k):
    if "scratch" not in str(self) and not self.stem.endswith("_tbl"):
        self = self.with_name(self.stem + "_tbl" + self.suffix)
    return _wt(self, *a, **k)
Path.write_text = write_text
script = HERE / sys.argv[1]
sys.argv = [str(script)] + sys.argv[2:]
runpy.run_path(str(script), run_name="__main__")
