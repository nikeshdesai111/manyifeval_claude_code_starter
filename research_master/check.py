"""Consistency check: every claim pointer resolves to exactly one row per model; every experiment's tables exist;
every claim names a registered experiment. Exit code 1 on any failure.   .venv/bin/python research_master/check.py"""
import glob, sys
import build_lib as L
E, C = L.load()
ids = {e["id"]: e for e in E["experiments"]}
bad = 0
for c in C:
    if c["experiment"] not in ids:
        print("UNKNOWN EXPERIMENT", c["id"], c["experiment"]); bad += 1
    for v in c.get("values") or []:
        try:
            L.resolve(v)
        except Exception as ex:
            print("UNRESOLVED", c["id"], "|", v["label"], "|", ex); bad += 1
import collections
for name, items in (("CLAIM", [c["id"] for c in C]), ("EXPERIMENT", [e["id"] for e in E["experiments"]])):
    for k, n in collections.Counter(items).items():
        if n > 1:
            print("DUPLICATE", name, "ID", k); bad += 1
for e in E["experiments"]:
    for t in e.get("tables", []):
        if e["status"] in ("completed",) and not glob.glob(str(L.path(t))):
            print("MISSING TABLE", e["id"], t); bad += 1
print(f"{len(C)} claims, {sum(len(c.get('values') or []) for c in C)} values, {len(ids)} experiments, {bad} problems")
sys.exit(1 if bad else 0)
