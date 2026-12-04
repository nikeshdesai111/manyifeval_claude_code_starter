"""Remove every attention analysis (A2, comparisons #3 B2->A2, #4 H2->A2, #7 B2->B2+A, #8 B2+H->B2+H+A) and any
Objective 2 mention from page/index.html (owner decision 2026-12-02). Multiplicity notes are recomputed for the
narrowed families (#1, #2 primary; #5, #6 secondary) from tables/comp_multiplicity_noattn.csv."""
import re, pandas as pd
from pathlib import Path
D = Path(__file__).parent
H = D / "page/index.html"
h = H.read_text()
assert "Attention probe over the baseline" in h or "#3 B2 → A2" in h, "already applied"
PAT = re.compile(r"#3|#4|#7|#8|\bA2\b|B2\+H\+A|B2 \+ A\b|B2\+A|[Aa]ttention|RCAP|Objective 2", re.I)
n = 0
def drop_row(m):
    global n
    first = re.match(r"<tr>\s*<t[dh][^>]*>(.*?)</t[dh]>", m.group(0), re.S)
    if first and PAT.search(re.sub(r"<[^>]+>", "", first.group(1))):
        n += 1
        return ""
    return m.group(0)
h = re.sub(r"<tr>.*?</tr>", drop_row, h, flags=re.S)
def rep(old, new):
    global h
    assert old in h, old[:100]
    h = h.replace(old, new, 1)
rep("(its hidden state, or its attention to each rule)", "(its hidden state)")
rep("<b>Yes for the hidden-state probe, in every model; attention only for Gemma-9B.</b>", "<b>Yes for the hidden-state probe, in every model.</b>")
rep(" The attention probe beats B2 (#3) only for Gemma-9B on both splits, and against H2 (#4) it is worse for Llama, Gemma-2B on both splits (not different for Gemma-9B).", "")
rep("No comparison is significant in opposite directions on train and test; the only primary result that is significant on one split and not the other is Gemma-2B B2 → A2 (train +0.42, test n.s.).",
    "No comparison is significant in opposite directions on train and test.")
rep(" <b>Attention:</b> on strong pairs the attention probe also beats the baseline for Gemma-9B (+11.2%), about as much as the hidden-state probe.", "")
rep(" The attention probe adds information beyond the hidden-state probe here too (β 0.48 / 0.27 / 0.39).", "")
rep("Hidden-state and attention probes beat the embedding baselines on every comparison that adds model internals (#1–3 and #5–8: Llama 7 of 7 with the interval above 0; Gemma-2B 7 of 7 with the interval above 0; Gemma-9B 7 of 7 with the interval above 0). Adding attention on top of the hidden state (#4) helps only a little: Llama +0.008 [+0.001, +0.014]; Gemma-2B +0.001 [-0.008, +0.011]; Gemma-9B +0.015 [+0.006, +0.026]. The best predictor reaches AUROC 0.886 / 0.879 / 0.890 against 0.814 / 0.794 / 0.814 for B1 (Llama / Gemma-2B / Gemma-9B).",
    "The hidden-state probe beats the embedding baselines on every comparison that adds model internals (#1, #2, #5, #6: 4 of 4 in every model, all intervals above 0). The hidden-state probe H2 reaches AUROC 0.879 / 0.866 / 0.878 against 0.852 / 0.844 / 0.845 for its matched text baseline B2 (Llama / Gemma-2B / Gemma-9B).")
rep("keeps every primary gain of the hidden-state and attention probes over the baselines (#1–#3) above 0", "keeps every primary gain of the hidden-state probe over the baselines (#1, #2) above 0")
old = re.search(r" The attention probe does not: A2 tracks the shifts worse than H2 \(#4\).*?when one thing about the prompt changes\.", h, re.S).group(0)
h = h.replace(old, " Adding the hidden state to B2 (#6) also helps on all four factors in all three models.", 1)
M = pd.read_csv(D / "tables/comp_multiplicity_noattn.csv")
e1, e2 = M[M.table == "eval1"], M[M.table == "eval2"]
old = re.search(r"<b>Multiplicity:</b> pointwise as pre-specified; as a sensitivity check, .*?survive Benjamini–Hochberg\.", h, re.S).group(0)
h = h.replace(old, f"<b>Multiplicity:</b> pointwise as pre-specified; as a sensitivity check (jackknife-t p-values), all {int((e1.primary & e1.pw).sum())} primary NLL contrasts "
              f"(#1, #2 x 3 models) survive Holm, and all {int(e1.pw.sum())} of the {len(e1)} contrasts shown (#1, #2, #5, #6) survive Benjamini–Hochberg.", 1)
old = re.search(r"<b>Multiplicity:</b> the frozen pre-specification reads these intervals pointwise\..*?</p>", h, re.S).group(0)
h = h.replace(old, f"<b>Multiplicity:</b> the frozen pre-specification reads these intervals pointwise. As a sensitivity check (jackknife-t p-values): all {int(e2.pw.sum())} "
              f"pointwise-significant cells of the {len(e2)} shown (#1, #2, #5, #6 x 4 factors x 3 models) survive Benjamini–Hochberg, and all {int((e2.primary & e2.pw).sum())} "
              f"significant primary cells (#1, #2) survive Holm across the {int(e2.primary.sum())} primary cells.</p>", 1)
# leftover checks
body = re.sub(r"<style>.*?</style>", "", h[h.find("<body"):], flags=re.S)
left = [re.sub(r"<[^>]+>", " ", body[max(0, m.start() - 120):m.end() + 80]) for m in PAT.finditer(re.sub(r'(src|href|alt)="[^"]*"', "", body))]
H.write_text(h)
print("rows removed", n, "leftover mentions", len(left))
for l in left: print("  ..", " ".join(l.split()))
