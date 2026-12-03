"""Review step 12 (2026-12-02): two K10 task results in the task card (exploratory).

One box after the awkwardness box: (B) is the probe's task edge in the part of the task effect shared by all rules, or
the rule-specific part? (A) can awkwardness be read off the hidden state better than off the text ("test c")?
Every number is read from tables/partA_*.csv and tables/partB_*.csv (copies of pilots/k10_task_extras/tables; see
tables/task_extras_SOURCE.txt). Applies once after insert_awkwardness.py; refuses to run twice.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAGE = HERE / "page" / "index.html"
T = HERE / "tables"
MARK = "<!-- task extras v41 -->"
G = ["llama", "gemma2b", "gemma9b"]

s = PAGE.read_text()
assert "<!-- awkwardness v40 -->" in s, "apply insert_awkwardness.py first"
assert MARK not in s, "insert_task_extras.py already applied"

B = pd.concat([pd.read_csv(T / f"partB_task_edge_{x}.csv") for x in ("train", "test")])
A = pd.concat([pd.read_csv(T / f"partA_decode_awk_{x}.csv") for x in ("train", "test")])
ref = pd.read_csv(T / "comp_errorcut_test.csv")
for g in G:  # the rule-specific row must equal the task card's interaction row
    got = B[(B.split == "test") & (B.generator == g) & (B.part == "rule_specific")].nc_pct.iloc[0]
    want = ref[(ref.generator == g) & (ref.factor == "task_interaction_k3plus")].nc_pct.iloc[0]
    assert abs(got - want) < 1e-6, (g, got, want)


def m(v):
    return f"{v:+.1f}".replace("-", "−")


def m2(v):
    t = f"{v:+.3f}" if 0 < abs(v) < 0.005 else f"{v:+.2f}"
    return t.replace("-", "−")


def b_cell(g, part):
    te = B[(B.split == "test") & (B.generator == g) & (B.part == part)].iloc[0]
    tr = B[(B.split == "train") & (B.generator == g) & (B.part == part)].iloc[0]
    cls = "pos" if te.nc_lo > 0 else ("neg" if te.nc_hi < 0 else "")
    ctr = "pos" if tr.nc_lo > 0 else ("neg" if tr.nc_hi < 0 else "")
    return (f'<td class=n><span class="{cls}">{m(te.nc_pct)}%</span> <span class="iv">[{m(te.nc_lo)}, {m(te.nc_hi)}]</span><br>'
            f'<span class="iv">train </span><span class="{ctr}">{m(tr.nc_pct)}%</span> <span class="iv">[{m(tr.nc_lo)}, {m(tr.nc_hi)}]</span></td>')


def a_cell(g, metric):
    te = A[(A.split == "test") & (A.generator == g) & (A.metric == metric)].iloc[0]
    tr = A[(A.split == "train") & (A.generator == g) & (A.metric == metric)].iloc[0]
    cls = "pos" if te.lo > 0 else ("neg" if te.hi < 0 else "")
    ctr = "pos" if tr.lo > 0 else ("neg" if tr.hi < 0 else "")
    return (f'<td class=n><span class="{cls}">{m2(te.est)}</span> <span class="iv">[{m2(te.lo)}, {m2(te.hi)}]</span><br>'
            f'<span class="iv">train </span><span class="{ctr}">{m2(tr.est)}</span> <span class="iv">[{m2(tr.lo)}, {m2(tr.hi)}]</span></td>')


rowsB = [("Part shared by all rules: how much harder one task is than the configuration's other tasks, for every rule", "shared"),
         ("Rule-specific part: the task × rule interaction (the same value as the interaction row earlier in this card)", "rule_specific"),
         ("Both parts together: the raw task effect", "raw_task_effect")]
tabB = ('<div class="scroll"><table class="e2 why"><thead><tr><th>Noise-free error removed, H2 vs B2, k ≥ 3 (test; train below)</th>'
        '<th class=n>Llama</th><th class=n>Gemma-2B</th><th class=n>Gemma-9B</th></tr></thead><tbody>'
        + "".join(f"<tr><td>{lab}</td>" + "".join(b_cell(g, p) for g in G) + "</tr>" for lab, p in rowsB) + "</tbody></table></div>")
rowsA = [("R² from the text embeddings (prompt + rule)", "r2_text"),
         ("R² from the hidden state (H2's layer) + rule embedding", "r2_hidden"),
         ("<b>Hidden − text</b>", "r2_hidden_minus_text")]
tabA = ('<div class="scroll"><table class="e2 why"><thead><tr><th>Decoding the rule-specific part of awkwardness (test; train below)</th>'
        '<th class=n>Llama</th><th class=n>Gemma-2B</th><th class=n>Gemma-9B</th></tr></thead><tbody>'
        + "".join(f"<tr><td>{lab}</td>" + "".join(a_cell(g, k) for g in G) + "</tr>" for lab, k in rowsA) + "</tbody></table></div>")

sh = {g: B[(B.split == "test") & (B.generator == g) & (B.part == "shared")].nc_pct.iloc[0] for g in G}
rs = {g: B[(B.split == "test") & (B.generator == g) & (B.part == "rule_specific")].nc_pct.iloc[0] for g in G}
dd = {g: A[(A.split == "test") & (A.generator == g) & (A.metric == "r2_hidden_minus_text")].iloc[0] for g in G}
assert all(B[(B.split == "test") & (B.generator == g) & (B.part == "shared")].nc_lo.iloc[0] > 0 for g in G)
trip = lambda d, f: " / ".join(f(d[g]) for g in G)

say = ('<div class="say"><b>The probe predicts both parts of the task effect.</b> A task changes a rule\'s risk in two ways: it can be harder for every rule (the part shared by all rules) and it can hurt some rules more than others (the rule-specific part, the interaction above). '
       f"The probe removes about as much of the baseline's noise-free error on the shared part ({trip(sh, lambda v: f'{v:.0f}%')}) as on the rule-specific part ({trip(rs, lambda v: f'{v:.0f}%')}; Llama / Gemma-2B / Gemma-9B), with every interval above 0. "
       "So the probe also knows, before generating, how much harder a task is overall. Here that shared part is measured from outcomes, not designed, so it is not a claim about difficulty; the difficulty-controlled dataset tests designed difficulty.</div>")
say2 = ('<div class="say"><b>The hidden state carries more awkwardness than the text.</b> Decoding the rule-specific part of awkwardness '
        f"(see the box above) from the hidden state explains more of it than decoding it from the text embeddings in every model (R² difference {trip(dd, lambda r: m2(r.est))} on test). "
        "The difference is above 0 for Llama and, just, Gemma-2B, and for all three on train; both decode only a little in absolute terms (R² 0.03–0.11). "
        "This fits the box above: the probe shares a modest part of its task edge with awkwardness.</div>")
note = ('<p class="note">Cells: (pool, configuration, task, rule), configurations under all 3 tasks, k ≥ 3, as the interaction row above. Shared part = the task\'s mean over the configuration\'s rules minus the configuration mean; raw task effect = value minus the rule\'s mean over the 3 tasks; binomial noise removed exactly for each part (the rule-specific row uses this card\'s formula and reproduces it). '
        "Decoding: ridge regression per rule type on a seeded 20% of configurations; hidden state reduced to 1,024 dimensions by a fixed random projection; penalty by pooled out-of-fold R² on TRAIN; the TRAIN fit applied unchanged to TEST. "
        "The pre-specified penalty grid (up to 10⁵) was too narrow and was widened to 10⁹ before the TEST run (logged deviation). Paired pool bootstrap, pointwise. "
        "Exploratory: spec <code>pilots/k10_task_extras/PRESPEC_task_extras.md</code>; results <code>pilots/k10_task_extras/RESULTS.md</code>.</p>")
box = (f'{MARK}<div class="keybox"><div class="keylabel">Exploratory</div><h3>Is the probe\'s task edge about how hard a task is, or which rules it hurts?</h3>'
       f"{say}{tabB}{say2}{tabA}{note}</div>")
anchor = '<div class="say"><b>What this dataset cannot tell us yet.</b>'
assert s.count(anchor) == 1
s = s.replace(anchor, box + anchor)
PAGE.write_text(s)
print("task extras box added")
