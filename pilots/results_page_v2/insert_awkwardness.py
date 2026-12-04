"""Review step 11 (2026-12-02): add the awkwardness result to the task card (exploratory).

Inserts one box after "Where and why do probes beat baselines on task?": does rule–task awkwardness (how far a rule is
from what the model writes for that task with no rules) account for the probe's advantage on the task × rule
interaction? Every number is read from tables/awk_*.csv (copies of pilots/awkwardness/tables; see
tables/awkwardness_SOURCE.txt). Reports the overlap share from PRESPEC_awkwardness_overlap.md as the size, and the
original pre-registered share labelled as what it is. Applies once after insert_figures_v2.py; refuses to run twice.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAGE = HERE / "page" / "index.html"
T = HERE / "tables"
MARK = "<!-- awkwardness v40 -->"
G = ["llama", "gemma2b", "gemma9b"]

s = PAGE.read_text()
assert "<!-- figures v36 -->" in s, "apply insert_figures_v2.py first"
assert MARK not in s, "insert_awkwardness.py already applied"

ov = pd.concat([pd.read_csv(T / f"awk_overlap_{x}.csv") for x in ("train", "test")])
sc = pd.concat([pd.read_csv(T / f"awk_scores_{x}.csv") for x in ("train", "test")])
rel = pd.read_csv(T / "awk_reliability_train.csv")


def get(df, split, gen, variant, metric):
    r = df[(df.split == split) & (df.generator == gen) & (df.variant == variant) & (df.metric == metric)]
    assert len(r) == 1, (split, gen, variant, metric)
    return r.iloc[0]


def fmt(v, pct, signed):
    x = 100 * v if pct else v
    t = f"{x:+.0f}" if (signed and pct) else (f"{x:.0f}" if pct else (f"{x:+.2f}" if signed else f"{x:.2f}"))
    return t.replace("-", "−")


def cell(df, gen, variant, metric, pct=True, signed=False):
    te, tr = get(df, "test", gen, variant, metric), get(df, "train", gen, variant, metric)
    unit = "%" if pct else ""
    cls = "pos" if te.lo > 0 else ("neg" if te.hi < 0 else "")
    ctr = "pos" if tr.lo > 0 else ("neg" if tr.hi < 0 else "")
    return (f'<td class=n><span class="{cls}">{fmt(te.est, pct, signed)}{unit}</span> '
            f'<span class="iv">[{fmt(te.lo, pct, signed)}, {fmt(te.hi, pct, signed)}]</span><br>'
            f'<span class="iv">train </span><span class="{ctr}">{fmt(tr.est, pct, signed)}{unit}</span> '
            f'<span class="iv">[{fmt(tr.lo, pct, signed)}, {fmt(tr.hi, pct, signed)}]</span></td>')


ROWS = [
    ("<b>Share of the probe's edge that awkwardness accounts for</b> (overlap: awkwardness added to both B2 and H2), all types", ov, "primary", "overlap_share", True, False),
    ("Same, only the 13 types with a measure (no title, quotation)", ov, "continuous", "overlap_share", True, False),
    ("Same, awkwardness measured from the other two models", ov, "cross", "overlap_share", True, False),
    ("Awkwardness's own value beyond the probe (MSE ×10⁻³ removed when added to H2)", ov, "primary", "A_beyond_H2_x1e3", False, True),
    ("Correlation of awkwardness with the observed task × rule interaction", sc, "primary", "a_corr_A_obs", False, False),
    ("For reference, the pre-registered share: gap closed by adding awkwardness to B2 only (includes awkwardness's own value; not the share explained)", sc, "primary", "b_share_explained", True, False),
]
body = "".join(f"<tr><td>{lab}</td>" + "".join(cell(df, g, v, m, p, sg) for g in G) + "</tr>" for lab, df, v, m, p, sg in ROWS)
table = ('<div class="scroll"><table class="e2 why"><thead><tr><th>Awkwardness and the probe\'s task edge (test; train below)</th>'
         '<th class=n>Llama</th><th class=n>Gemma-2B</th><th class=n>Gemma-9B</th></tr></thead><tbody>' + body + "</tbody></table></div>")

o = {g: get(ov, "test", g, "primary", "overlap_share").est for g in G}
oc = {g: get(ov, "test", g, "cross", "overlap_share") for g in G}
orig = {g: get(sc, "test", g, "primary", "b_share_explained").est for g in G}
relall = rel[(rel.type_id == "ALL") & (rel.variant == "primary")].set_index("generator").spearman_brown
pct = lambda d: " / ".join(f"{100 * d[g]:.0f}%" for g in G)
assert all(r.lo > 0 for r in oc.values()), "cross-model overlap no longer excludes 0 in every model"
assert all(get(ov, "test", g, "primary", "overlap_share").hi < 0.5 for g in G), "an upper bound reached 50%"

say = (f'<div class="say"><b>What about the task helps the probe? Partly awkwardness.</b> A rule is <i>awkward</i> for a task when following it is far from what the model writes for that task anyway (measured from 20 responses per task with no rules, by the same verifiers and a continuous distance to compliance; split-half reliability {relall["llama"]:.2f} / {relall["gemma2b"]:.2f} / {relall["gemma9b"]:.2f}). '
       f'Adding awkwardness to both the baseline and the probe removes {pct(o)} of the probe\'s advantage on the task × rule interaction (Llama / Gemma-2B / Gemma-9B; {pct({g: oc[g].est for g in G})} when awkwardness is measured from the other two models, the only version whose interval excludes 0 in all three models). '
       "So awkwardness accounts for a modest part of the probe's task edge, and most of the edge is something else (every upper bound is below 50%). "
       "Quotation, a large part of the edge, is not covered: rule-free responses almost never wrap the text in quotes. "
       "Awkwardness also predicts the interaction beyond the probe, so the probe does not fully encode it. "
       f"The pre-registered share ({pct(orig)}) closed the gap by adding awkwardness to the baseline only, which also counts awkwardness's own predictive value; it is not the share explained.</div>")
note = ('<p class="note">Awkwardness A depends only on (model, task, exact rule) and uses no rule-bearing response or label. Within each pool and configuration, A, the observed rates and each predictor are double-centred '
        "(task and rule averages removed), so difficulty of a task or a rule plays no part here. Stacked predictors per rule type: TRAIN out of fold with the 5 CV folds; TEST with TRAIN coefficients applied unchanged. "
        "Overlap share = 1 − [MSE(B2+A) − MSE(H2+A)] / [MSE(B2) − MSE(H2)], components averaged over k first; paired pool bootstrap (22 test / 50 train pools, 10,000 draws). "
        "Per type (test): the overlap is largest for sentence counts (0.87 / 0.54 / 0.55) and placeholders (0.26 / 0.22 / 0.16) and about 0 for quotation (within ±0.01). Exploratory: specs <code>PRESPEC_awkwardness.md</code> and <code>PRESPEC_awkwardness_overlap.md</code> (written after the task results were seen; hashed before each run); "
        "results <code>pilots/awkwardness/RESULTS_overlap.md</code>. Whether awkwardness can be read off the hidden state (test c) was not run.</p>")
# per-type numbers in the note are checked against the by-type table
bt = pd.read_csv(T / "awk_overlap_by_type_test.csv")
b = bt[bt.variant == "primary"].set_index(["type_id", "generator"]).overlap_share
assert [round(b[("length_constraints:number_sentences", g)], 2) for g in G] == [0.87, 0.54, 0.55]
assert [round(b[("detectable_content:number_placeholders", g)], 2) for g in G] == [0.26, 0.22, 0.16]
assert all(abs(b[("startend:quotation", g)]) < 0.01 for g in G)

box = (f'{MARK}<div class="keybox"><div class="keylabel">Exploratory</div><h3>What about the task helps the probe? (awkwardness)</h3>'
       f"{say}{table}{note}</div>")
anchor = '<div class="say"><b>What this dataset cannot tell us yet.</b>'
assert s.count(anchor) == 1
s = s.replace(anchor, box + anchor)
PAGE.write_text(s)
print("awkwardness box added")
