"""Check every number in placement.py notes against the page: first in the cited block (and its rows), then in the
same page section, then anywhere on the page (including the header). Prints numbers not found in the cited block for
manual review; exits non-zero if any number appears nowhere on the page."""
import json, re, sys
from placement import B, R
HERE = __import__("pathlib").Path(__file__).resolve().parent
bl = json.loads((HERE / "outline.json").read_text()); by = {b["id"]: b for b in bl}
rows = {r["id"]: (b, r) for b in bl for r in b.get("rows", [])}
page = (HERE.parent / "page" / "index.html").read_text()
norm = lambda t: t.replace("−", "-").replace("–", "-").replace(" ", " ")
nums = lambda t: set(re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"\bB\d{3}(r\d{2})?\b", " ", norm(t))))
txt = lambda b: norm(b["text"] + " " + " ".join(" ".join(r["cells"]) for r in b.get("rows", [])))
sect = {}
for b in bl: sect.setdefault(b["section"], []).append(txt(b))
allpage = nums(re.sub(r"<[^>]+>", " ", page))
IGN = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "15", "22", "50", "45", "12", "0", "2026", "02", "11", "100"}
bad = 0
for k, (c, s_, n) in list(B.items()) + list(R.items()):
    if k == "HERO":
        src = allpage; secn = allpage
    elif k in by:
        src = nums(txt(by[k])); secn = nums(" ".join(sect[by[k]["section"]]))
    else:
        b, r = rows[k]; src = nums(" ".join(r["cells"]) ); secn = nums(" ".join(sect[b["section"]]))
    for x in sorted(nums(n) - IGN):
        if x in src: continue
        where = "same section" if x in secn else ("elsewhere on page" if x in allpage else "NOT ON PAGE")
        if where == "NOT ON PAGE": bad += 1
        print(f"{k:8s} {x:>10s}  {where}")
sys.exit(1 if bad else 0)
