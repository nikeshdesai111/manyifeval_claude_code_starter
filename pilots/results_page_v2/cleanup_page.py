"""Final cleanup (review Part 4, step 8): remove superseded content from page/index.html."""
import re
from pathlib import Path
H = Path(__file__).parent / "page/index.html"
h = H.read_text()
assert "will be removed in the final cleanup" in h, "already cleaned"

def box(key):
    i = h.find(key); s = h.rfind('<div class="keybox', 0, i); d = 0
    for m in re.finditer(r"<div\b|</div>", h[s:]):
        d += 1 if m.group() != "</div>" else -1
        if d == 0:
            return s, s + m.end()

SAY = {
"Why do probes beat baselines on position?": (
 "<b>Why does the hidden-state probe beat the baseline on position?</b> <b>Primary test (encompassing regression, rule fixed before it was run):</b> "
 "with the baseline's own predicted shift in the same regression, and comparing only moves of the same rule type, k and slot pair at the same predicted "
 "risk, the probe's predicted shift keeps a weight of 0.96 / 1.03 / 0.89 (Llama / Gemma-2B / Gemma-9B; all intervals above 0, same on train; "
 "1.01 / 1.06 / 0.94 on matched pairs, where only the target moves). Under this control the baseline explains essentially none of the noise-free "
 "variation in shifts (0% / 1% / 1%), the probe 13% / 12% / 14%, and its shifts are about the right size (calibration slope 0.95 / 1.02 / 0.89). "
 "<b>It is not the last slot:</b> the probe cuts the baseline's error by about the same amount on slot pairs that involve the last slot as on pairs "
 "that don't (table below). <b>Reading:</b> before generating, the model's hidden state carries information about how a specific rule's risk changes "
 "when it is moved within the same prompt, beyond the rule's type and beyond its risk level."),
"why do probes beat baselines on append?": (
 "<b>Where and why do probes beat baselines on append?</b> <b>Primary test (encompassing regression, rule fixed before it was run):</b> at the same rule "
 "type, step, slot and predicted risk, the probe keeps a weight of 0.82 / 0.69 / 0.80 beyond the baseline (all above 0, same on train) and explains "
 "30% / 17% / 29% of the noise-free variation against 22% / 13% / 19%. Holding the appended rule's type fixed too, its weight stays positive "
 "(0.76 / 0.56 / 0.56, all above 0) but little is left to explain (probe 8% / 1% / 2%, baseline about 0), and its predicted shifts there are too large "
 "(slope 0.77 / 0.56 / 0.56). <b>Where:</b> the hidden-state probe cuts the baseline's error by 4.5% / 2.6% / 6.1% on the other rules "
 "(Llama / Gemma-2B / Gemma-9B; position: 9–12%), about the same on the rule that was last, and on early and late steps. <b>Reading:</b> how much "
 "an added rule hurts the others depends mostly on what kind of rule is added to what kind of rule; the probe's advantage on append is real but "
 "modest, and much of the predictable part is visible in the text."),
"why do probes beat baselines on companion swaps?": (
 "<b>Where and why do probes beat baselines on companion swaps?</b> <b>Primary test (encompassing regression, rule fixed before it was run):</b> at "
 "the same target type, k, slots and predicted risk, the probe keeps a weight of 0.73 / 0.74 / 0.75 beyond the baseline (all above 0, same on train) "
 "and explains 35% / 27% / 20% of the noise-free variation against 28% / 20% / 12%; its shifts are somewhat too large (slope 0.88 / 0.84 / 0.82). "
 "<b>Where the companion matters.</b> &ldquo;Strong&rdquo; pairs were picked on the training data, so the test set never chose them (the train column "
 "is cross-fitted). On swaps involving a strong pair the hidden-state probe cuts the baseline's error by 7.0% / 8.1% / 10.5%; on swaps involving only "
 "weak pairs no gain is detected (&minus;0.7% / &minus;0.8% / &minus;0.4%): for Llama it is within &plusmn;2% (equivalence test), for the Gemmas at "
 "most 2.0% / 2.3% either way, because there is little to predict there. <b>Attention:</b> on strong pairs the attention probe also beats the baseline "
 "for Gemma-9B (+11.2%), about as much as the hidden-state probe. <b>Reading:</b> the probe's advantage on companions is concentrated in the rule "
 "combinations that genuinely interact, and part of it is prompt-specific information the text baseline does not have."),
"why do probes beat baselines on task?": (
 "<b>Where and why do probes beat baselines on task?</b> <b>Primary test (encompassing regression, rule fixed before it was run):</b> at the same rule "
 "type, k, slot and predicted risk, the probe keeps a weight of 0.87 / 0.89 / 0.84 beyond the baseline (all above 0, same on train; 0.85 / 0.74 / 0.81 "
 "also holding the task families fixed) and explains 26% / 15% / 20% of the noise-free variation against 8% / 5% / 2%. The attention probe adds "
 "information beyond the hidden-state probe here too (β 0.48 / 0.27 / 0.39). <b>Where:</b> the hidden-state probe cuts the baseline's error on task "
 "swaps by 14.8% / 8.5% / 13.0% (Llama / Gemma-2B / Gemma-9B), most on the rule types whose risk depends most on the task (types picked on the "
 "training data, train column cross-fitted): 16.5% / 13.3% / 19.5%. <b>The interaction:</b> the probe also predicts the rule-specific part of the task "
 "effect, which tasks hurt which rules, better than the baseline in every model (error cut 14.7% / 10.0% / 14.1%, all above 0, same on train). "
 "<b>Reading:</b> before generating, the model's state already carries which of the rules in a prompt this particular task puts at risk, information "
 "the text embeddings of the prompt and the rule only partly have."),
}
NOTE_LABEL = ('<p class="note"><b>Where the probe wins.</b> Error cut = percent reduction of the baseline\'s mean squared error of predicted vs '
              'observed shifts, by subset. Companion and task train subset rows are cross-fitted (the strong pairs or high types were chosen on 4 '
              'train folds and scored on the 5th; <code>PRESPEC_crossfit_splits.md</code>).</p>')
LAST_NOTE = {
 "Why do probes beat baselines on position?": '<p class="note">Evaluation 2 position pairs (k ≥ 3), probe H2 vs baseline B2; paired pool bootstrap, pointwise 95% intervals. Exploratory; spec <code>PRESPEC_position_decomposition.md</code>.</p>',
 "why do probes beat baselines on append?": '<p class="note">Strict append pairs, retained rules; paired pool bootstrap, pointwise 95% intervals. Exploratory; spec <code>PRESPEC_append_decomposition.md</code>.</p>',
 "why do probes beat baselines on companion swaps?": '<p class="note">Strict one-companion swaps (same task, k, target, slot and other rules); paired pool bootstrap, pointwise 95% intervals. Strong-pair share of swaps: about 52% / 57% / 38%. Exploratory; specs <code>PRESPEC_companion_decomposition.md</code>, <code>PRESPEC_crossfit_splits.md</code>.</p>',
 "why do probes beat baselines on task?": '<p class="note">Task swaps: the same exact ordered rules under two of the pool\'s tasks. High vs low = the 15 types split per model at the median of the training-run permutation excess (cross-fitted on train). Interaction = double-centred residuals of the 3 tasks x k rules table, observed vs each predictor. Paired pool bootstrap, pointwise 95% intervals. Exploratory; specs <code>PRESPEC_task_decomposition.md</code>, <code>PRESPEC_crossfit_splits.md</code>.</p>',
}
OLD_LABEL = re.compile(r'<p class="note"><b>Earlier tables\.</b>.*?</p>', re.S)
for key, say in SAY.items():
    s, e = box(key)
    seg = h[s:e]
    seg = re.sub(r'<div class="say">.*?</div>', lambda m: f'<div class="say">{say}</div>', seg, count=1, flags=re.S)
    seg = OLD_LABEL.sub(NOTE_LABEL, seg, count=1)
    tables = list(re.finditer(r'<div class="scroll"><table.*?</table></div>', seg, re.S))
    assert len(tables) == 3, (key, len(tables))
    t1, t2 = tables[1], tables[2]
    def keep(row):
        lab = re.sub(r"<[^>]+>", "", re.match(r"<tr><td>(.*?)</td>", row).group(1))
        if lab.startswith("(a)"):
            return True
        return "interaction" in lab and key.endswith("task?")
    new_t1 = re.sub(r"<tr><td>.*?</tr>", lambda m: m.group(0) if keep(m.group(0)) else "", t1.group(0), flags=re.S)
    after_t2 = seg[t2.end():]
    nm = re.match(r'\s*<p class="note">.*?</p>', after_t2, re.S)
    assert nm, key
    seg = seg[:t1.start()] + new_t1 + LAST_NOTE[key] + after_t2[nm.end():]
    h = h[:s] + seg + h[e:]

# card B appendix with the original curve and its old shape test
i = h.find("Appendix: the original curve (all rules already there) and its shape test")
d = h.rfind("<details", 0, i); de = h.find("</details>", i) + len("</details>")
h = h[:d] + h[de:]
# companion note wording
h = h.replace("correlate 0.91 / 0.92 / 0.94 with θ but are superseded.", "correlate 0.91 / 0.92 / 0.94 with θ and are no longer shown.")
h = re.sub(r"correlate ([0-9. /]+) with θ but are superseded\.", r"correlate \1 with θ and are no longer shown.", h)
# card A heatmap caption: pointwise
h = h.replace("Bold: 95% pool-bootstrap interval excludes zero; grey: not significant.",
              "Bold: pointwise 95% pool-bootstrap interval excludes zero (not adjusted; the per-type tests with jackknife-t and BH are in the text above); grey: not.")
assert "will be removed in the final cleanup" not in h
H.write_text(h)
print("ok")
