"""Page update for PRESPEC_completion.md part B (F2 variance split, F5 Evaluation 1 additions, F6 leave-type-out,
F7 truncation, F8 decoding caveat), robustness rows, and the paper-readiness ledger section."""
import re, html, pandas as pd, numpy as np
from pathlib import Path
from ledger import LEDGER
D = Path(__file__).parent
H = D / "page/index.html"
h = H.read_text()
assert 'id="ledger"' not in h, "already applied"
G = ["llama", "gemma2b", "gemma9b"]; GL = {"llama": "Llama", "gemma2b": "Gemma-2B", "gemma9b": "Gemma-9B"}
rd = lambda n, s: pd.read_csv(D / f"tables/comp_{n}_{s}.csv")
def rep(old, new):
    global h
    assert old in h, old[:90]
    h = h.replace(old, new, 1)
# F6 leave-type-out
L = {s: rd("loto", s).set_index(["generator", "quantity"]) for s in ("test", "train")}
def lo_txt(s, k):
    return " / ".join(f"{L[s].loc[(g, f'equal_type_last_minus_middle_drop_top{k}')].est_pp:+.1f} [{L[s].loc[(g, f'equal_type_last_minus_middle_drop_top{k}')].lo:+.1f}, {L[s].loc[(g, f'equal_type_last_minus_middle_drop_top{k}')].hi:+.1f}]" for g in G)
d1 = " / ".join(L["test"].loc[(g, "equal_type_last_minus_middle_drop_top1")].dropped.split(":")[1].replace("_", " ") for g in G)
rep("Averaging the types with equal weight, the effect stays positive after dropping the largest one, <code>capital word frequency</code> (+1.4 / +2.3 / +1.4 pts), and after dropping the two largest (+0.9 / +1.4 / +0.8 pts).",
    f"Averaging the types with equal weight (test), the effect stays positive after dropping each model's largest type ({d1}): {lo_txt('test', 1)} pts, "
    f"and after dropping the two largest: {lo_txt('test', 2)} pts, all intervals above 0. On train it survives dropping one type in every model, but after "
    f"dropping two it is no longer detectable for Llama and Gemma-9B ({lo_txt('train', 2)}).")
# F2 variance split: interaction table rows
V = {s: rd("varsplit", s).set_index(["generator", "part", "quantity"]) for s in ("test", "train")}
def vcell(part, q):
    out = []
    for g in G:
        a = V["test"].loc[(g, part, q)]; b = V["train"].loc[(g, part, q)]
        out.append(f'<td class=n><span class="pos">{a.sd_pp:.1f}</span> <span class="iv">[{a.sd_lo:.1f}, {a.sd_hi:.1f}]</span><br>'
                   f'<span class="iv">train </span>{b.sd_pp:.1f} <span class="iv">[{b.sd_lo:.1f}, {b.sd_hi:.1f}]</span></td>')
    return "".join(out)
i = h.find("<tr><td>Interaction, rules with mean rate 10–90% (pts)</td>"); assert i > 0
e = h.find("</tr>", i) + 5
h = h[:i] + f"<tr><td>Interaction, rules with mean rate 10–90%, chosen on responses 1–2 and measured on 3–5 (pts)</td>{vcell('crossfit_10to90', 'interaction_var')}</tr>" + h[e:]
i = h.find("<tr><td>For scale: task effect on a single rule (pts)</td>"); assert i > 0
h = h[:i] + (f"<tr><td>Interaction, configurations with k ≥ 3 (pts)</td>{vcell('varsplit_k3plus', 'interaction_var')}</tr>"
             f"<tr><td>Main task effect (task means over all of a configuration's rules), k ≥ 3 (pts)</td>{vcell('varsplit_k3plus', 'main_task_var')}</tr>") + h[i:]
mt = " / ".join(f"{V['test'].loc[(g, 'varsplit_k3plus', 'main_task_var')].sd_pp:.0f}" for g in G)
it = " / ".join(f"{V['test'].loc[(g, 'varsplit_k3plus', 'interaction_var')].sd_pp:.0f}" for g in G)
rep("It is about as large as the task effect on a single rule itself (19 / 22 / 21 pts).",
    f"It is about as large as the task effect on a single rule itself (19 / 22 / 21 pts). Estimated directly (k ≥ 3), the part shared by all of a "
    f"configuration's rules, the main task effect, is only {mt} pts against {it} pts for the rule-specific part, on test and train.")
rep("when only rules away from 0% and 100% are kept.", "when only rules away from 0% and 100% are kept (chosen on two responses and measured on the other three, so the selection does not use the measured outcomes).")
# F5 Evaluation 1 additions
X = {s: rd("eval1_extra", s).set_index(["generator", "quantity"]) for s in ("test", "train")}
def ecell(q, s_list=("test", "train")):
    out = []
    for g in G:
        parts = []
        for s in s_list:
            if (g, q) not in X[s].index:
                continue
            r = X[s].loc[(g, q)]
            c = "pos" if r.lo > 0 else ("neg" if r.hi < 0 else "")
            v = f'<span class="{c}">{r.est:+.3f}</span> <span class="iv">[{r.lo:+.3f}, {r.hi:+.3f}]</span>'
            parts.append(v if s == "test" else f'<span class="iv">train </span>{v}')
        out.append("<td class=n>" + "<br>".join(parts) + "</td>")
    return "".join(out)
rows = "".join(f"<tr><td>Macro NLL reduction (equal weight per type), {c}</td>{ecell('macro_nll_reduction_' + c.split()[0])}</tr>" for c in ("#1 B1 → H1", "#2 B2 → H2", "#3 B2 → A2", "#4 H2 → A2"))
rows += "".join(f"<tr><td>NLL reduction after recalibrating every predictor (test), {c}</td>{ecell('recalibrated_nll_reduction_' + c.split()[0], ('test',))}</tr>" for c in ("#1 B1 → H1", "#2 B2 → H2", "#3 B2 → A2", "#4 H2 → A2"))
tbl = ('<h3>Robustness: is the gain calibration or a few frequent types?</h3><div class="say"><b>Neither.</b> Averaging the NLL reduction with equal '
       'weight per rule type keeps every primary gain of the hidden-state and attention probes over the baselines (#1–#3) above 0 in every model, on test and '
       'train. Recalibrating every predictor on the training groups (a logistic map of its predicted probability, fitted on out-of-fold predictions and applied '
       'to test) leaves the gains essentially unchanged, so they come from ranking which rules will break, not from better calibration.</div>'
       '<div class="scroll"><table class="e2 why"><thead><tr><th>Evaluation 1 additions (test; train below)</th><th class=n>Llama</th><th class=n>Gemma-2B</th>'
       f'<th class=n>Gemma-9B</th></tr></thead><tbody>{rows}</tbody></table></div><p class="note">NLL per response-rule outcome; positive = candidate better. '
       'Paired 22 test / 50 train pool bootstrap, pointwise 95% intervals. Recalibration: intercept + slope on the logit, fitted per predictor and model on train '
       'out-of-fold predictions. Spec <code>PRESPEC_completion.md</code> F5.</p>')
i = h.find("<h3>Evaluation 2: does the predictor forecast"); assert i > 0
h = h[:i] + tbl + h[i:]
# F7 truncation + F8 decoding: failure section note
T = {s: rd("trunc", s).set_index(["generator", "quantity", "version"]) for s in ("test",)}
lm = lambda g, v: T["test"].loc[(g, "last_minus_middle_pp", v)].est
sh = " / ".join(f"{T['test'].loc[(g, 'share_truncated_responses_pct', '-')].est:.2f}%" for g in G)
rep("A: per-rule violation by k. B: responses that follow every rule. C: each rule type alone (open) vs among 10 rules (filled). 95% pool-bootstrap bands.</figcaption></figure>",
    "A: per-rule violation by k. B: responses that follow every rule. C: each rule type alone (open) vs among 10 rules (filled). 95% pool-bootstrap bands.</figcaption></figure>"
    f'<p class="note"><b>Truncation and decoding.</b> {sh} of test responses hit the 2,048-token limit (Llama / Gemma-2B / Gemma-9B). Treating them as missing changes '
    f'no result: per-rule violation at k = 10 moves by at most 0.14 pts, the length-rule k10 − k1 changes by at most 0.4 pts, and last − middle stays '
    f'{" / ".join(f"{lm(g, chr(116)+chr(114)+chr(117)+chr(110)+chr(99)+chr(97)+chr(116)+chr(101)+chr(100)+chr(95)+chr(101)+chr(120)+chr(99)+chr(108)+chr(117)+chr(100)+chr(101)+chr(100)):+.2f}" for g in G)} pts (all {" / ".join(f"{lm(g, chr(97)+chr(108)+chr(108)):+.2f}" for g in G)}). '
    'All three models were sampled with temperature 0.6, top-p 0.9 (Llama\'s official defaults; Gemma has none, so the same values were used), 5 responses '
    'per prompt; model differences on this page are differences under these settings. Spec <code>PRESPEC_completion.md</code> F7–F8.</p>')
# robustness rows
anchor = "Other tables stay pointwise.</td></tr>"
rep(anchor, anchor + "<tr><td>Completion pass (2026-12-02)</td><td>Every &ldquo;where the probe wins&rdquo; row now reports the share of the baseline's "
    "<i>noise-free</i> error the probe removes (the raw share left binomial noise in the denominator, which understated the probe and biased subset comparisons); "
    "subset differences are tested on test as well as train. Consequences: on weak companion pairs the probe is slightly worse than the baseline; for task, the "
    "high − low concentration holds on test only for Gemma-9B. Per-type sizes use jackknife-t intervals with BH (fewer types are called detectable than by the "
    "conditional permutation test). Evaluation 1 and 2 report Holm and BH sensitivity next to the pre-specified pointwise reading. The task × rule interaction "
    "uses k ≥ 3, its 10–90% subset is chosen on separate responses, and the main task effect is estimated directly. Evaluation 1 gains survive per-type "
    "averaging and recalibration. Truncated responses change nothing. Spec <code>PRESPEC_completion.md</code>.</td></tr>")
# ledger section
rows = []
for sec, ex, claim, test, ivl, mult, spec, splits, src in LEDGER:
    rows.append("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in (sec, ex, claim, test, ivl, mult, spec, splits)) + f"<td><code>{html.escape(src)}</code></td></tr>")
ledger = ('<section id="ledger"><div class="wrap"><h2>Paper-readiness ledger</h2><div class="say">Every exhibit on this page, what it claims, how it is tested, '
          'how its intervals and multiplicity are handled, which frozen specification it follows, which splits it uses, and the table every number comes from '
          '(paths relative to <code>pilots/results_page_v2/</code> unless they start with <code>results/</code>). Status: <i>Pre-specified</i> = fixed in the '
          '2026-11-27 test pre-specification; <i>Exploratory</i> = chosen after the test set was opened, specification hashed before the run, reported with its '
          'training-group replication; <i>Descriptive</i> = no test. Known limits for the paper: 22 test pools (per-type estimates for 6–8-pool types are wide); '
          'exploratory claims await the frozen confirmation on the difficulty dataset; one decoding setting per model.</div>'
          '<div class="scroll"><table class="ledger"><thead><tr><th>Section</th><th>Exhibit</th><th>Claim</th><th>Test</th><th>Intervals</th><th>Multiplicity</th>'
          f'<th>Status / spec</th><th>Splits</th><th>Source</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
          '<style>table.ledger td{white-space:normal;min-width:110px;font-size:12.5px;vertical-align:top}table.ledger td code{font-size:11px;word-break:break-all}</style>'
          '</div></section>\n')
i = h.find('<section id="robust"')
h = h[:i] + ledger + h[i:]
h = h.replace('<a href="#robust">Robustness</a>', '<a href="#ledger">Ledger</a><a href="#robust">Robustness</a>', 1)
H.write_text(h)
print("ok")
