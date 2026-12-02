"""Add the N1-N4 section (PRESPEC_new_claims_N1_N4.md) to the page."""
import pandas as pd, numpy as np
from pathlib import Path
D = Path(__file__).parent
G = ["llama", "gemma2b", "gemma9b"]
H = D / "page/index.html"
h = H.read_text()
assert 'id="more"' not in h
def load(n):
    out = {}
    for s in ("test", "train"):
        x = pd.read_csv(D / f"tables/{n}_{s}.csv")
        x = x[x.k.astype(str) == "all"].copy()
        out[s] = x.set_index(["generator", "part", "quantity"])
    return out
N1, N2, N3 = load("n1_order_choice"), load("n2_clustering"), load("n3_arrangement")

def cell(T, part, q, fmt="{:+.1f}", ref=0.0, mult=1.0):
    out = []
    for gen in G:
        parts = []
        for s in ("test", "train"):
            r = T[s].loc[(gen, part, q)]
            e, lo, hi = mult * r.est, mult * r.lo, mult * r.hi
            c = "pos" if lo > ref else ("neg" if hi < ref else "")
            v = f'<span class="{c}">{fmt.format(e)}</span> <span class="iv">[{fmt.format(lo)}, {fmt.format(hi)}]</span>'
            parts.append(v if s == "test" else f'<span class="iv">train </span>{v}')
        out.append("<td class=n>" + "<br>".join(parts) + "</td>")
    return "".join(out)
def plain(T, part, q, fmt="{:.1f}", mult=1.0):
    return "<td class=n>" + "".join("") + "</td>"
def tab(title, rows):
    body = "".join(f"<tr><td>{a}</td>{b}</tr>" for a, b in rows)
    return (f'<div class="scroll"><table class="e2 why"><thead><tr><th>{title} (test; train below)</th><th class=n>Llama</th>'
            f'<th class=n>Gemma-2B</th><th class=n>Gemma-9B</th></tr></thead><tbody>{body}</tbody></table></div>')
v = lambda T, q, p="N1", f="{:+.1f}", m=1.0, s="test": " / ".join(f.format(m * T[s].loc[(g, p, q)].est) for g in G)

n1 = ('<div class="keybox"><div class="keylabel">Exploratory · train-confirmed</div><h3>N1. Choosing the rule order with the probe lowers violations</h3>'
      '<div class="say"><b>The probe is useful, not only predictive.</b> Every rule set was answered under several orderings, so choosing an ordering can be '
      'evaluated exactly on the observed outcomes, with no simulation. For each rule set (pool, task, exact rules; k = 2–10), pick the ordering with the lowest '
      'predicted mean risk and compare its observed violation rate with a random ordering. The hidden-state probe\'s choice cuts the violation rate by '
      f'{v(N1,"gain_H2_pp")} pts per rule (Llama / Gemma-2B / Gemma-9B), against {v(N1,"gain_B2_pp")} for the text baseline\'s choice: '
      f'{v(N1,"gain_H2_minus_B2_pp")} pts better, all above 0 on test and train. It raises the share of responses that follow every rule by '
      f'{v(N1,"allfollow_gain_H2_pp")} pts. An oracle that knew the outcomes (fitted on 4 responses, scored on the 5th) would gain {v(N1,"gain_oracle_loo_pp")}; '
      f'the probe captures {v(N1,"share_of_oracle_H2","N1","{:.0%}")} of that, the baseline {v(N1,"share_of_oracle_B2","N1","{:.0%}")}.</div>'
      + tab("Choosing the ordering, gain over a random ordering", [
          ("Violation rate cut, probe H2 (pts per rule)", cell(N1, "N1", "gain_H2_pp")),
          ("Violation rate cut, baseline B2", cell(N1, "N1", "gain_B2_pp")),
          ("Probe minus baseline", cell(N1, "N1", "gain_H2_minus_B2_pp")),
          ("Attention probe A2 minus baseline", cell(N1, "N1", "gain_A2_minus_B2_pp")),
          ("All rules followed, gain with H2 (pts of responses)", cell(N1, "N1", "allfollow_gain_H2_pp")),
          ("Oracle gain (leave-one-response-out)", cell(N1, "N1", "gain_oracle_loo_pp")),
          ("Share of the oracle gain, H2", cell(N1, "N1", "share_of_oracle_H2", "{:.2f}")),
          ("Share of the oracle gain, B2", cell(N1, "N1", "share_of_oracle_B2", "{:.2f}"))])
      + '<p class="note">Order set = pool, task and exact rule set with at least 2 observed orderings (66,858 on test). Chosen ordering = argmin of the mean '
        'predicted per-rule risk (ties averaged); gain = mean observed violation rate over the set\'s orderings minus the rate at the chosen one. Equal weight per '
        'k, then pool, task, set; paired pool bootstrap (22 test / 50 train pools, 10,000 draws). Test uses the frozen refits, train out-of-fold predictions. '
        'Spec <code>PRESPEC_new_claims_N1_N4.md</code>, code <code>new_claims.py</code>.</p></div>')

n2 = ('<div class="keybox"><div class="keylabel">Exploratory · train-confirmed</div><h3>N2. Do failures cluster within a response?</h3>'
      '<div class="say"><b>Hardly: given the prompt, a response\'s rule failures are close to independent.</b> If some responses were simply &ldquo;bad&rdquo;, '
      'the number of rules a response breaks would vary across a prompt\'s 5 responses more than the rules\' own variances add up to. The ratio is '
      f'{v(N2,"variance_ratio","N2","{:.2f}")} (1 = independent): a small excess for Llama (both splits), none for the Gemmas (Gemma-2B slightly below 1). '
      'The share of responses that follow every rule matches the independence prediction from the per-rule rates almost exactly (difference '
      f'{v(N2,"allfollow_obs_minus_pred_pp","N2","{:+.2f}")} pts). So the collapse of &ldquo;all rules followed&rdquo; as k grows is the per-rule risks multiplying, '
      'not a few broken responses.</div>'
      + tab("Within-response clustering", [
          ("Variance ratio (1 = independent)", cell(N2, "N2", "variance_ratio", "{:.3f}", ref=1.0)),
          ("All rules followed, observed (% of responses)", cell(N2, "N2", "allfollow_obs_pp", "{:.1f}", ref=-1e9)),
          ("All rules followed, independence prediction", cell(N2, "N2", "allfollow_indep_pred_pp", "{:.1f}", ref=-1e9)),
          ("Observed minus prediction (pts)", cell(N2, "N2", "allfollow_obs_minus_pred_pp", "{:+.2f}"))])
      + '<p class="note">Prompts with k ≥ 2. Variance ratio = sample variance of the number of rules violated across the 5 responses over the sum of the rules\' '
        'own sample variances (both unbiased; equal under independence). Independence prediction for response j = product of (1 − each rule\'s rate in the other 4 '
        'responses). Equal weight per k, then pool, task, prompt; pool bootstrap. Green / red = interval above / below 1 (ratio) or 0 (difference).</p></div>')

n3 = ('<div class="keybox"><div class="keylabel">Exploratory · train-confirmed</div><h3>N3. The order of the other rules matters more than the rule\'s own slot</h3>'
      '<div class="say"><b>Arrangement is a factor of its own.</b> Keep the rule set, the task, the target rule and its slot fixed, and change only the order of '
      f'the other rules: the target\'s risk moves by a noise-adjusted RMS of {v(N3,"arrangement_rms_pp","size","{:.1f}")} pts, more than moving the rule '
      'itself between slots (6.7 / 10.5 / 7.6, card A). Part of it is who sits next to the target: in the rare pairs that keep both neighbours (0.2% of pairs) the '
      f'RMS is {v(N3,"rms_same_neighbours_pp","adjacency","{:.1f}")} pts against {v(N3,"rms_changed_neighbours_pp","adjacency","{:.1f}")} when a neighbour changes '
      '(difference significant in every model, both splits), but most of it remains. <b>The probe predicts it and the baseline almost does not:</b> in the '
      f'encompassing regression (same rule type, k, slot and predicted risk) the probe\'s weight is {v(N3,"beta_cand_#2","encompassing_type_risk","{:.2f}")} and it '
      f'explains {v(N3,"r2true_within_H2","encompassing_type_risk","{:.0%}")} of the noise-free variation, the baseline {v(N3,"r2true_within_B2","encompassing_type_risk","{:.0%}")}.</div>'
      + tab("Arrangement of the other rules (target fixed in its slot, k ≥ 3)", [
          ("Noise-adjusted RMS change (pts)", cell(N3, "size", "arrangement_rms_pp", "{:.1f}")),
          ("RMS, both neighbours kept", cell(N3, "adjacency", "rms_same_neighbours_pp", "{:.1f}")),
          ("RMS, a neighbour changed", cell(N3, "adjacency", "rms_changed_neighbours_pp", "{:.1f}")),
          ("Probe weight beyond the baseline (β, H2 over B2)", cell(N3, "encompassing_type_risk", "beta_cand_#2", "{:.2f}")),
          ("Noise-free variation explained, baseline B2", cell(N3, "encompassing_type_risk", "r2true_within_B2", "{:.2f}")),
          ("Noise-free variation explained, probe H2", cell(N3, "encompassing_type_risk", "r2true_within_H2", "{:.2f}"))])
      + '<p class="note">Pairs = two orderings of the same position context with the target in the same slot (5.1 million on test). Shift = target\'s rate under '
        'ordering b minus under a; RMS = √(mean(shift² − binomial noise)). Neighbour comparison: same-neighbour pairs exist mostly at large k, so the comparison '
        'mixes k; read it as indicative. Encompassing regression as in the &ldquo;why&rdquo; boxes (cells = rule type, k, slot, tenths of B2-predicted risk).</p></div>')

R = pd.read_csv(D / "tables/n4_r2true_summary.csv")
rows = []
FAC = [("position", "Position (ordering-averaged)"), ("position_matched", "Position (matched pairs)"), ("append", "Increasing k (append)"),
       ("companion", "Companion"), ("task", "Task")]
for f, lab in FAC:
    for p, pl in (("B2", "baseline B2"), ("H2", "probe H2"), ("RCAP", "attention A2")):
        cells = []
        for g in G:
            t = R[(R.split == "test") & (R.factor == f) & (R.pred == p) & (R.generator == g)].iloc[0]
            r = R[(R.split == "train") & (R.factor == f) & (R.pred == p) & (R.generator == g)].iloc[0]
            cells.append(f'<td class=n>{100*t.est:.0f}% <span class="iv">[{100*t.lo:.0f}, {100*t.hi:.0f}]; train {100*r.est:.0f}%</span></td>')
        rows.append(f"<tr><td>{lab}: {pl}</td>{''.join(cells)}</tr>")
n4 = ('<div class="keybox plain"><div class="keylabel">Exploratory</div><h3>N4. How much of the real variation in risk shifts each predictor explains</h3>'
      '<div class="say"><b>One number per factor.</b> R²<sub>true</sub> is the share of the variation in observed shifts that is not binomial sampling noise and that a '
      'predictor\'s predicted shifts explain, with no controls. The probe explains the most for every factor and model; the gap is widest for task and position.</div>'
      '<div class="scroll"><table class=""><thead><tr><th>Noise-free variation explained (test [95%]; train)</th><th class=n>Llama</th><th class=n>Gemma-2B</th>'
      f'<th class=n>Gemma-9B</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
      '<p class="note">R²<sub>true</sub> = 1 − (MSE − noise)/(variance − noise), from the encompassing tables (no fixed effects). Negative = worse than predicting no '
      'shift.</p></div>')

sec = ('<section id="more"><div class="wrap"><h2>What else the data show (2026-12-02)</h2><p class="note">Four exploratory analyses written down and hashed before '
       'they were run (<code>PRESPEC_new_claims_N1_N4.md</code>), on test and replicated on the training groups.</p>' + n1 + n3 + n2 + n4 + '</div></section>\n')
i = h.find('<section id="robust"')
h = h[:i] + sec + h[i:]
h = h.replace('<a href="#robust">Robustness</a>', '<a href="#more">More findings</a><a href="#robust">Robustness</a>', 1)
H.write_text(h)
print("ok")
