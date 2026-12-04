"""[Lead sentence: what the figure shows.] [Encoding guide: filled = H2, open = B2; bars = 95% intervals; dashed line = ...]
[Statistics: estimand and unit; 95% percentile intervals from 10,000 paired bootstrap resamples of the 22 test pools;
multiplicity family or "pointwise"; pre-specified / exploratory (train replication shown as ...).]
[Takeaway with the number printed by this script.]

Plan (filled in before any code; SKILL.md §3 step 2)
- Question:
- Finding:
- Reader's comparisons:
- Context needed (references, uncertainty, n, held fixed, exceptions):
- Status: pre-specified | exploratory (spec: <file>, sha256 <hash>) | descriptive
- Concepts considered and why this one (SKILL.md §3 steps 3-5):

Sources: <paths to saved tables>        Width: full | half | three_quarter
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SKILL = Path("<repo>/.claude/skills/scientific-figures")   # set once
sys.path.insert(0, str(SKILL / "assets"))
import figkit as fk  # noqa: E402

fk.apply_style()
ROOT = Path("<repo>")
OUT = ROOT / "<paper>/figures/outputs"

# ---------------------------------------------------------------- 1. data (saved tables only) and verification
df = pd.read_csv(ROOT / "<table>.csv")
assert set(fk.MODELS) <= set(df.generator), "missing model"
assert ((df.lo <= df.est) & (df.est <= df.hi)).all(), "point estimate outside its interval"

# ---------------------------------------------------------------- 2. takeaway: computed, printed, asserted
take = df.groupby("generator").est.min()
print("takeaway:", take.round(3).to_dict())
assert (take > 0).all(), "takeaway does not hold: tell the user, do not draw around it"

# ---------------------------------------------------------------- 3. draw
fig, ax = fk.new_figure("half", height="s")
rows = df.rename(columns={"generator": "model", "<category column>": "category"})
fk.forest(ax, rows, sig=None)
ax.set_xlabel("<quantity> (<unit>)")
fk.model_legend(fig, short=True)

# ---------------------------------------------------------------- 4. export and check (then look at the PNG at print size)
info = fk.save(fig, OUT / "fig<N>_<slug>")
print(info)
# python <skill>/scripts/check_figure.py <OUT>/fig<N>_<slug>.pdf --width half
