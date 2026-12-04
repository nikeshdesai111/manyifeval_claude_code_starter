"""Renumber placement.py block and row ids after the results page changes.

Usage: python remap_ids.py OLD_OUTLINE.json   (run outline.py first so outline.json is the new page)
Matches every old block to the new block with the same kind, section and text (rows by position within a matched
table), rewrites the ids in placement.py (keys and 'block Bxxx' references), and lists new blocks that still need a
decision. Fails if an old block with a decision has no exact match."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
old = json.loads(Path(sys.argv[1]).read_text())
new = json.loads((HERE / "outline.json").read_text())
key = lambda b: (b["kind"], b["section"], b["text"])
pool = {}
for b in new:
    pool.setdefault(key(b), []).append(b)
mp = {}
for b in old:
    c = pool.get(key(b))
    if c:
        nb = c.pop(0)
        mp[b["id"]] = nb["id"]
        for ro, rn in zip(b.get("rows", []), nb.get("rows", [])):
            mp[ro["id"]] = rn["id"]
src = (HERE / "placement.py").read_text()
used = set(re.findall(r'"(B\d{3}(?:r\d{2})?)"', src))
missing = sorted(u for u in used if u not in mp)
assert not missing, f"no match for: {missing}"
out = re.sub(r"\bB\d{3}(?:r\d{2})?\b", lambda m: mp.get(m.group(0), m.group(0)), src)
(HERE / "placement.py").write_text(out)
changed = sum(1 for k, v in mp.items() if k != v and k in used)
fresh = [b["id"] + " " + b["kind"] + " " + b["text"][:80] for b in new if b["id"] not in set(mp.values())]
print(f"remapped {changed} ids; new blocks without a decision:")
print("\n".join(fresh))
