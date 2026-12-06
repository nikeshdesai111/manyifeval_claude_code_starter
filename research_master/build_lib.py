"""Shared loader for the research_master documents: resolves every claim value from its table."""
from pathlib import Path
import pandas as pd, yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ALIAS = {"P": ROOT / "pilots/results_page_v2/tables", "T": ROOT / "pilots/results_page_v2/tables", "RT": ROOT / "results/k10_paper/test/tables",
         "RB": ROOT / "results/k10_paper/explain/registered_tbl/test/tables",
         "BF": ROOT / "pilots/behaviour_factors/tables"}
GENS = ["llama", "gemma2b", "gemma9b"]
NAMES = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
_cache = {}

def path(f):
    a, _, rest = f.partition("/")
    return ALIAS[a] / rest if a in ALIAS else ROOT / f

def table(f):
    if f not in _cache:
        _cache[f] = pd.read_csv(path(f))
    return _cache[f]

def resolve(v):
    """-> {gen: (est, lo, hi)}; lo/hi None when the table has no interval. Raises if a model has no unique row."""
    d = table(v["file"])
    for c, val in v.get("where", {}).items():
        col = d[c]
        d = d[col.astype(str).str.lower() == str(val).lower()] if col.dtype == bool or isinstance(val, bool) else d[col.astype(str) == str(val)]
    by, cols, sc = v.get("by", "generator"), v.get("cols", ["est", "lo", "hi"]), v.get("scale", 1)
    out = {}
    for g in GENS:
        r = d[d[by] == g]
        if len(r) != 1:
            raise LookupError(f"{v['file']} {v.get('where')} {g}: {len(r)} rows")
        r = r.iloc[0]
        out[g] = tuple(float(r[c]) * sc if i < len(cols) else None for i, c in enumerate(cols + [None] * (3 - len(cols)))) if len(cols) == 3 else (float(r[cols[0]]) * sc, None, None)
        if v.get("one_minus"):  # complement of a share: 1 - x, interval ends swapped (exact for a two-part split)
            e, lo, hi = out[g]
            out[g] = (1 - e, None if hi is None else 1 - hi, None if lo is None else 1 - lo)
    return out

def fmt(v, res, ci=True):
    dp = v.get("dp", 2)
    def one(t):
        s = f"{t[0]:.{dp}f}"
        return s + (f" [{t[1]:.{dp}f}, {t[2]:.{dp}f}]" if ci and t[1] is not None else "")
    return " / ".join(one(res[g]) for g in GENS)

def load():
    E = yaml.safe_load((HERE / "experiments.yaml").read_text())
    C = yaml.safe_load((HERE / "claims.yaml").read_text())["claims"]
    return E, C
