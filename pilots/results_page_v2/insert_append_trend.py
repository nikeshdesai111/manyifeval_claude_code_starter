"""Page update for the frozen append shape test (PRESPEC_append_trend.md)."""
import re, pandas as pd
from pathlib import Path
D = Path(__file__).parent
G = ["llama", "gemma2b", "gemma9b"]
S = {s: pd.read_csv(D / f"tables/append_trend_shape_{s}.csv").set_index(["generator", "quantity"]) for s in ("train", "test")}
St = {s: pd.read_csv(D / f"tables/append_trend_steps_{s}.csv") for s in ("train", "test")}
H = D / "page/index.html"
h = H.read_text()
assert "frozen shape test" not in h, "already applied"

def v(s, g, q, f="{:+.2f}"): return f.format(S[s].loc[(g, q)].est)
def cell(g, q, f="{:+.2f}", holm=True):
    out = []
    for s in ("test", "train"):
        r = S[s].loc[(g, q)]
        p = r.p_holm if (holm and pd.notna(r.p_holm)) else r.p_boot
        sig = (p < 0.05)
        c = ("pos" if r.est > 0 else "neg") if sig else ""
        ps = "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}"
        lab = "Holm " if (holm and pd.notna(r.p_holm)) else ""
        x = f'<span class="{c}">{f.format(r.est)}</span> <span class="iv">[{f.format(r.lo)}, {f.format(r.hi)}] {lab}{ps}</span>'
        out.append(x if s == "test" else f'<span class="iv">train </span>{x}')
    return "<td class=n>" + "<br>".join(out) + "</td>"

allpos = all((St[s].lo > 0).all() for s in St)
n_int = sum(len(St[s]) for s in St)
table = ('<div class="scroll"><table class="e2 why"><thead><tr><th>Frozen shape test, subset append, middle slots, steps 3→4 … 9→10</th>'
         '<th class=n>Llama (test; train below)</th><th class=n>Gemma-2B (test; train below)</th><th class=n>Gemma-9B (test; train below)</th></tr></thead><tbody>'
         f'<tr><td>a: mean cost per added rule (pts)</td>{"".join(cell(g, "mean_cost_a", holm=False) for g in G)}</tr>'
         f'<tr><td>b: linear trend (pts per step; &gt; 0 = cost grows with k)</td>{"".join(cell(g, "linear_b") for g in G)}</tr>'
         f'<tr><td>c: curvature (pts per step²; &lt; 0 = bends down at higher k)</td>{"".join(cell(g, "curvature_c", "{:+.3f}") for g in G)}</tr>'
         '</tbody></table></div>')

say2 = ('<div class="say"><b>Primary measure and the one shape test.</b> This measure compares whole rule sets (k rules vs the same rules plus one), '
        'averaging each rule\'s risk only over orderings that put it in a middle slot, so no end effect enters and every step from 3 → 4 to 9 → 10 '
        f'exists in both splits. Every one of the {n_int} step × model × split intervals is above zero. Its shape is tested once per model and split, '
        'fixed before the run: the per-step costs are split into a mean (a), a linear trend (b) and a curvature (c), with Holm correction across the six '
        f'trend and curvature tests in each split. <b>Llama</b>: the cost per added rule grows with k (b {v("test","llama","linear_b")} pts per step, train '
        f'{v("train","llama","linear_b")}, both significant). <b>Gemma-2B</b>: it shrinks with k (b {v("test","gemma2b","linear_b")}, train {v("train","gemma2b","linear_b")}, both significant). '
        f'<b>Gemma-9B</b>: no clear trend on test (b {v("test","gemma9b","linear_b")}, n.s.); it shrinks on train ({v("train","gemma9b","linear_b")}). '
        f'<b>Curvature</b> is negative on test in all three models (c {v("test","llama","curvature_c","{:+.3f}")} / {v("test","gemma2b","curvature_c","{:+.3f}")} / {v("test","gemma9b","curvature_c","{:+.3f}")}, '
        'all significant after Holm): Llama\'s growth slows slightly at higher k and the Gemmas\' cost falls faster at the end. '
        'Train does not confirm the curvature (all three near 0, n.s.), so it is test-only. What is robust: every added rule raises the others\' risk, '
        'the cost grows with k for Llama and shrinks for Gemma-2B, and there is no rise followed by a plateau in any model.</div>')

# 1. main finding text
i = h.find("On the clean load curve"); s = h.rfind('<div class="say">', 0, i); e = h.find("</div>", i) + 6
h = h[:s] + ('<div class="say"><b>Main finding: adding a rule raises the risk of the rules already in the prompt at every step, in every model.</b> '
             'On the clean load curve (the rules already there, excluding the one that was last), all 21 of 21 step × model intervals are above zero, and '
             f'on the position-balanced primary measure below all {n_int} step × model × split intervals are. <b>The size per added rule depends on the model:</b> '
             f'about {v("test","llama","mean_cost_a","{:+.1f}")} / {v("test","gemma2b","mean_cost_a","{:+.1f}")} / {v("test","gemma9b","mean_cost_a","{:+.1f}")} pts on average (Llama / Gemma-2B / Gemma-9B, '
             'primary measure, steps 3 → 4 to 9 → 10). Its shape is tested once on the primary measure (below): it grows with k for Llama and shrinks for Gemma-2B '
             '(both splits), with no clear trend for Gemma-9B on test. <b>There is no general "rise, then level off".</b> The old curve (grey) rose early '
             'mainly because it averaged in the rule that was last: that rule loses the last-slot penalty when a rule is appended, and it is a large share '
             'of the retained rules at small k (all of them at 1 → 2, half at 2 → 3).</div>') + h[e:]
# 2. remove the strict-curve slope table
i = h.find("Change in the per-rule cost per step (pts), clean curve"); s = h.rfind('<div class="scroll">', 0, i); e = h.find("</table></div>", i) + len("</table></div>")
h = h[:s] + h[e:]
# 3. strict-curve note: drop slope sentences
old = ("Slopes are OLS over the steps, fitted to the same 22-pool bootstrap replicates (10,000); two-sided p-values. Train (50 pools) has no strict 5 → 6 or 6 → 7 pairs: "
       "the k = 6 orderings (stacked Williams squares, since no exact COA exists at k = 6) never extend a k = 5 ordering, so the train slopes use fewer steps. "
       "A position-balanced check covering every step in train follows below.")
assert old in h
h = h.replace(old, "This curve is descriptive (no shape tests): it still mixes in position from the end, and train (50 pools) has no strict 5 → 6 or 6 → 7 "
              "pairs because the k = 6 orderings (stacked Williams squares, since no exact COA exists at k = 6) never extend a k = 5 ordering. "
              "The shape is tested on the position-balanced primary measure below.")
# 4. second-measure heading, text and table
h = h.replace("<h3>Second measure: every step including 9 → 10, test and train</h3>", "<h3>Primary measure: every step including 9 → 10, with one frozen shape test</h3>", 1)
i = h.find("<b>Train confirms it at every step.</b>"); s = h.rfind('<div class="say">', 0, i); e = h.find("</div>", i) + 6
h = h[:s] + say2 + h[e:]
i = h.find("Change in per-rule cost per step (pts), subset append, middle slots"); s = h.rfind('<div class="scroll">', 0, i); e = h.find("</table></div>", i) + len("</table></div>")
h = h[:s] + table + h[e:]
old = "An all-orderings version (in the tables) agrees but includes a small artificial early rise from diluted end effects. Exploratory robustness check; spec <code>PRESPEC_subset_append.md</code>."
assert old in h
h = h.replace(old, "An all-orderings version (in the tables) agrees but includes a small artificial early rise from diluted end effects. Shape test: "
              "orthogonal polynomial decomposition of the 7 per-step means (equal weight per step), a = mean, b = linear, c = quadratic, on the same "
              "10,000 pool-bootstrap replicates; two-sided bootstrap p, Holm across the 6 b and c tests per split; the early / late window slopes used "
              "before are dropped. Exploratory; specs <code>PRESPEC_subset_append.md</code> and <code>PRESPEC_append_trend.md</code> (frozen before the "
              "shape test was run).")
# 5. verdict
old = ("Llama's cost per rule grows (+0.8 &rarr; +2.4 pts), Gemma-2B's is about +2.8 and shrinks slightly at high k, Gemma-9B's is about +1.9 and roughly flat "
       "(a slight levelling-off on test is not seen on train). The exact shape of Llama's growth differs between test and train; only the direction is robust. No general rise-then-plateau")
assert old in h
h = h.replace(old, f"about {v('test','llama','mean_cost_a','{:+.1f}')} / {v('test','gemma2b','mean_cost_a','{:+.1f}')} / {v('test','gemma9b','mean_cost_a','{:+.1f}')} pts per added rule. "
              "One frozen shape test: the cost grows with k for Llama and shrinks for Gemma-2B (both splits); no clear trend for Gemma-9B on test (it shrinks on train). "
              "A slight downward bend at high k appears on test in all three but not on train. No general rise-then-plateau")
# 6. robustness row
anchor = "were dropped.</td></tr>"
assert anchor in h
h = h.replace(anchor, anchor + "<tr><td>Append shape (2026-12-02)</td><td>The early / late / overall slopes on the strict curve (windows chosen after looking, "
              "36 uncorrected tests, two train steps missing) are replaced by one frozen shape test (mean, linear trend, curvature with Holm) on the "
              "position-balanced subset measure. Trend directions are train-confirmed for Llama (grows) and Gemma-2B (shrinks); the curvature is test-only.</td></tr>", 1)
H.write_text(h)
print("ok", allpos, n_int)
