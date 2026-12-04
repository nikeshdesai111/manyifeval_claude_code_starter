"""Review step 13 (2026-12-02): correct the truncation numbers on the page, from tables/trunc_rates_{split}.csv.

The failure-card note called 0.54% / 0.37% / 0.01% "of test responses"; those are shares of response x rule checks
(prompts with more rules count more and are truncated more often). The share of responses is 0.45% / 0.34% / 0.01%,
which the robustness row already gave without a saved source. Both sentences are rewritten with the saved values.
Applies once after insert_task_extras.py; refuses to run twice.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAGE = HERE / "page" / "index.html"
MARK = "<!-- truncation v42 -->"
G = ["llama", "gemma2b", "gemma9b"]

s = PAGE.read_text()
assert "<!-- task extras v41 -->" in s, "apply insert_task_extras.py first"
assert MARK not in s, "fix_truncation_text.py already applied"
T = pd.concat([pd.read_csv(HERE / "tables" / f"trunc_rates_{x}.csv", dtype={"k": str}) for x in ("train", "test")])


def v(split, unit, k="all", g=None):
    r = T[(T.split == split) & (T.unit == unit) & (T.k == k)]
    return r.set_index("generator").pct if g is None else float(r[r.generator == g].pct.iloc[0])


def trip(series):
    return " / ".join(f"{series[g]:.2f}%" for g in G)


old1 = "0.54% / 0.37% / 0.01% of test responses hit the 2,048-token limit (Llama / Gemma-2B / Gemma-9B)."
new1 = (f"{trip(v('test', 'response'))} of test responses hit the 2,048-token limit (Llama / Gemma-2B / Gemma-9B; "
        f"{trip(v('test', 'response_x_rule'))} of response × rule checks, since prompts with more rules are truncated more often).")
old2 = ("Responses hitting the token limit: 0.45% / 0.34% / 0.01% overall. The rate rises with k (Llama 1.9% at k = 10), "
        "which can slightly affect the length rules.")
new2 = (f"Responses hitting the token limit: {trip(v('test', 'response'))} on test ({trip(v('train', 'response'))} on train). "
        f"The rate rises with k (Llama {v('test', 'response', '1', 'llama'):.2f}% at k = 1, {v('test', 'response', '10', 'llama'):.1f}% at k = 10), "
        "which can slightly affect the length rules.")
for old, new in ((old1, new1), (old2, new2)):
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
s = s.replace("<!-- task extras v41 -->", "<!-- task extras v41 -->" + MARK, 1)
PAGE.write_text(s)
print(new1)
print(new2)
