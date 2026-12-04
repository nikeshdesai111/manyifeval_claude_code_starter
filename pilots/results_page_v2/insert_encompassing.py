"""Insert the encompassing-regression tables (PRESPEC_encompassing.md) into the four 'why' boxes of page/index.html.
Numbers are read from tables/encompassing_{test,train}.csv. Idempotent: refuses to run twice."""
import re, pandas as pd
from pathlib import Path
H = Path(__file__).parent / "page/index.html"
T = {s: pd.read_csv(Path(__file__).parent / f"tables/encompassing_{s}.csv").set_index(["generator", "factor", "control", "quantity"]) for s in ("test", "train")}
G = ["llama", "gemma2b", "gemma9b"]

def g(s, gen, f, c, q): return T[s].loc[(gen, f, c, q)]

def cls(r, ref=0.0):
    return "pos" if r.lo > ref else ("neg" if r.hi < ref else "")

def cell(f, c, q, fmt="{:.2f}", ref=0.0, sign=False):
    out = []
    for gen in G:
        parts = []
        for s in ("test", "train"):
            r = g(s, gen, f, c, q)
            f2 = ("{:+.2f}" if sign else fmt)
            v = f'<span class="{cls(r, ref)}">{f2.format(r.est)}</span> <span class="iv">[{f2.format(r.lo)}, {f2.format(r.hi)}]</span>'
            parts.append(v if s == "test" else f'<span class="iv">train </span>{v}')
        out.append(f'<td class=n>{"<br>".join(parts)}</td>')
    return "".join(out)

def r2cell(f, c):
    out = []
    for gen in G:
        parts = []
        for s in ("test", "train"):
            b, h2, gn = (g(s, gen, f, c, q) for q in ("r2true_within_B2", "r2true_within_H2", "r2true_within_gain_#2"))
            v = f'{100*b.est:.0f}% → {100*h2.est:.0f}% <span class="iv">(gain </span><span class="{cls(gn)}">{100*gn.est:+.0f}</span> <span class="iv">[{100*gn.lo:+.0f}, {100*gn.hi:+.0f}])</span>'
            parts.append(v if s == "test" else f'<span class="iv">train </span>{v}')
        out.append(f'<td class=n>{"<br>".join(parts)}</td>')
    return "".join(out)

def table(f, extra):
    rows = [("Weight on the probe's predicted shift, baseline in the same model (β, H2 over B2)", cell(f, "type_risk", "beta_cand_#2"))]
    rows += extra
    rows += [("Share of noise-free variation explained, baseline B2 → probe H2 (R²<sub>true</sub>)", r2cell(f, "type_risk")),
             ("Probe's calibration slope (1 = predicted shifts the right size)", cell(f, "type_risk", "calib_slope_H2")),
             ("Attention probe over the baseline (β, A2 over B2)", cell(f, "type_risk", "beta_cand_#3")),
             ("Attention probe over the hidden-state probe (β, A2 over H2)", cell(f, "type_risk", "beta_cand_#4"))]
    body = "".join(f"<tr><td>{a}</td>{b}</tr>" for a, b in rows)
    return (f'<div class="scroll"><table class="e2 why"><thead><tr><th>Primary test: encompassing regression, same rule type, cell and predicted risk (test; train below)</th>'
            f'<th class=n>Llama</th><th class=n>Gemma-2B</th><th class=n>Gemma-9B</th></tr></thead><tbody>{body}</tbody></table></div>')

NOTE = ('<p class="note">Encompassing regression: weighted least squares of each observed shift on the predicted shifts, with fixed '
        'effects for the cell ({cell}) crossed with tenths of the <i>B2-predicted</i> risk of the two prompts (predictions, '
        'not outcomes, so the control cannot use the answer). β = weight on one predictor\'s shift with the other\'s in the '
        'same regression; β &gt; 0 = it adds information. R²<sub>true</sub> = 1 − (MSE − noise)/(variance − noise) within '
        'cells, i.e. the share of the variation that is not binomial sampling noise. Same weights as Evaluation 2; paired '
        'pool bootstrap (22 test / 50 train pools, 10,000 draws, fixed effects re-estimated each draw). Green = interval '
        'above 0 (calibration: above 0). Reading rule fixed before the run: the "beyond type and risk" claim is kept if β '
        '(H2 over B2) has its test interval above 0 and is positive on train: <b>kept in all three models</b>. Spec '
        '<code>pilots/results_page_v2/PRESPEC_encompassing.md</code> (sha256 dead1914…), code <code>encompassing.py</code>.{extra}</p>'
        '<p class="note"><b>Earlier version</b> (demean-then-correlate, observed-risk bins; kept for reference, superseded by the table above):</p>')

def say(f, c="type_risk"):
    b = [g("test", x, f, c, "beta_cand_#2") for x in G]
    return " / ".join(f"{r.est:.2f}" for r in b)
def pct(f, q, c="type_risk"): return " / ".join(f"{100*g('test', x, f, c, q).est:.0f}%" for x in G)
def num(f, q, c="type_risk"): return " / ".join(f"{g('test', x, f, c, q).est:.2f}" for x in G)

BOX = {
 "Why do probes beat baselines on position?": dict(
   cell="rule type, k, slot pair",
   extra=[("Same, matched pairs only (only the target moves, k = 3–7)", cell("position_matched", "type_risk", "beta_cand_#2"))],
   say=(f'<b>Primary test (encompassing regression, rule fixed before it was run):</b> with the baseline\'s own predicted shift in the same regression, and comparing only moves of the same rule type, k and slot pair at the same predicted risk, the probe\'s predicted shift keeps a weight of {say("position")} (Llama / Gemma-2B / Gemma-9B; all intervals above 0, same on train; {say("position_matched")} on matched pairs). Under this control the baseline explains essentially none of the noise-free variation in shifts ({pct("position","r2true_within_B2")}), the probe {pct("position","r2true_within_H2")}, and its shifts are about the right size (calibration slope {num("position","calib_slope_H2")}). The earlier checks below point the same way. '),
   note=""),
 "why do probes beat baselines on append?": dict(
   cell="retained rule type, step, slot",
   extra=[("Same, also holding the appended rule's type fixed", cell("append", "strict", "beta_cand_#2")),
          ("Share explained under that control, B2 → H2", r2cell("append", "strict")),
          ("Probe's calibration slope under that control", cell("append", "strict", "calib_slope_H2"))],
   say=(f'<b>Primary test (encompassing regression, rule fixed before it was run):</b> at the same rule type, step, slot and predicted risk, the probe keeps a weight of {say("append")} beyond the baseline (all above 0, same on train) and explains {pct("append","r2true_within_H2")} of the noise-free variation against {pct("append","r2true_within_B2")}. Holding the appended type fixed too, its weight stays positive ({say("append","strict")}, all above 0) but little is left to explain: probe {pct("append","r2true_within_H2","strict")}, baseline about 0. Its predicted shifts there are too large (slope {num("append","calib_slope_H2","strict")}), which is why the earlier error comparison came out slightly negative. '),
   note=""),
 "why do probes beat baselines on companion swaps?": dict(
   cell="target type, k, target slot, replacement slot",
   extra=[],
   say=(f'<b>Primary test (encompassing regression, rule fixed before it was run):</b> at the same target type, k, slots and predicted risk, the probe keeps a weight of {say("companion")} beyond the baseline (all above 0, same on train) and explains {pct("companion","r2true_within_H2")} of the noise-free variation against {pct("companion","r2true_within_B2")}; its shifts are somewhat too large (slope {num("companion","calib_slope_H2")}). '),
   note=" The stricter control with the two swapped companion types is not shown: with that many small cells its bootstrap intervals are unreliable (some point estimates fall outside their own interval); its point estimates are similar (β 0.69 / 0.72 / 0.73)."),
 "why do probes beat baselines on task?": dict(
   cell="rule type, k, slot",
   extra=[("Same, also holding the pair of task families fixed", cell("task", "strict", "beta_cand_#2")),
          ("Share explained under that control, B2 → H2", r2cell("task", "strict"))],
   say=(f'<b>Primary test (encompassing regression, rule fixed before it was run):</b> at the same rule type, k, slot and predicted risk, the probe keeps a weight of {say("task")} beyond the baseline (all above 0, same on train; {say("task","strict")} also holding the task families fixed) and explains {pct("task","r2true_within_H2")} of the noise-free variation against {pct("task","r2true_within_B2")}. The attention probe adds information beyond the hidden-state probe here too (β {num("task","beta_cand_#4")}). '),
   note=""),
}

h = H.read_text()
assert "Primary test: encompassing regression" not in h, "already inserted"
for key, d in BOX.items():
    i = h.find(key); assert i > 0, key
    s = h.find('<div class="say">', i); hdr = h.find("</b>", s) + 4
    h = h[:hdr] + " " + d["say"] + h[hdr:]
    e = h.find("</div>", s) + 6
    ins = table(key.split()[-1].rstrip("?") if False else None, []) if False else None
    f = {"position?": "position", "append?": "append", "swaps?": "companion", "task?": "task"}[key.split()[-1]]
    block = table(f, d["extra"]) + NOTE.format(cell=d["cell"], extra=d["note"])
    h = h[:e] + block + h[e:]
H.write_text(h)
print("inserted")
