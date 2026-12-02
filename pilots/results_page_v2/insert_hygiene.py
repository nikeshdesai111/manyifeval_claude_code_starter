"""Page update for PRESPEC_inference_hygiene.md: per-type claims by jackknife-t + BH, between-model claims by paired
tests, 'no effect' claims by TOST."""
import re, pandas as pd, numpy as np
from pathlib import Path
D = Path(__file__).parent
H = D / "page/index.html"
h = H.read_text()
assert "jackknife-t, BH" not in h, "already applied"
G = ["llama", "gemma2b", "gemma9b"]
te, tr = pd.read_csv(D / "tables/hyg_pertype_test.csv"), pd.read_csv(D / "tables/hyg_pertype_train.csv")
M = te.merge(tr[["table", "generator", "type_id", "est_pp", "q_bh"]], on=["table", "generator", "type_id"], suffixes=("", "_tr"))
M["short"] = M.type_id.str.split(":").str[1].str.replace("_", " ")
M["sig"] = M.q_bh < 0.05
M["conf"] = M.sig & (M.q_bh_tr < 0.05) & (M.est_pp * M.est_pp_tr > 0)
Bt = pd.read_csv(D / "tables/hyg_between_test.csv")
TO = pd.read_csv(D / "tables/hyg_tost.csv").set_index("claim")
def rep(old, new, count=1):
    global h
    assert old in h, old[:80]
    h = h.replace(old, new, count)

def lst(tab, gen, sign):
    x = M[(M.table == tab) & (M.generator == gen) & M.sig & (np.sign(M.est_pp) == sign)].sort_values("est_pp", ascending=sign < 0)
    return ", ".join(f"{r.short} ({r.est_pp:+.1f}{'' if r.conf else ', test only'})" for r in x.itertuples()) or "none"
def cnt(tab, gen, sign): return int((M[(M.table == tab) & (M.generator == gen)].pipe(lambda x: x.sig & (np.sign(x.est_pp) == sign))).sum())
def all3(tab, sign):
    out = []
    for t, x in M[M.table == tab].groupby("short"):
        if len(x) == 3 and x.sig.all() and (np.sign(x.est_pp) == sign).all():
            out.append(f"<code>{t}</code> " + " / ".join(f"{v:+.1f}" for v in x.set_index("generator").loc[G].est_pp))
    return out

# 1. card A per-type paragraph
i = h.find("<b>No: it is broad, with a few rule types pulling the other way.</b>"); s = h.rfind('<div class="say">', 0, i); e = h.find("</div>", i) + 6
a3 = all3("H1a_last_mid", 1)
para = ('<div class="say"><b>No: it is broad, with a few rule types pulling the other way.</b> Per type, last − middle pooled over k = 3–10, '
        'with jackknife-t intervals on the pools and Benjamini–Hochberg across the 45 type × model tests: significantly riskier last for '
        f'{cnt("H1a_last_mid","llama",1)} / {cnt("H1a_last_mid","gemma2b",1)} / {cnt("H1a_last_mid","gemma9b",1)} of 15 types, significantly safer last for '
        f'{cnt("H1a_last_mid","llama",-1)} / {cnt("H1a_last_mid","gemma2b",-1)} / {cnt("H1a_last_mid","gemma9b",-1)} (Llama / Gemma-2B / Gemma-9B). '
        f'Riskier last in all three models: {"; ".join(a3) if a3 else "none"}. Safer last: Llama: {lst("H1a_last_mid","llama",-1)}; '
        f'Gemma-2B: {lst("H1a_last_mid","gemma2b",-1)}; Gemma-9B: {lst("H1a_last_mid","gemma9b",-1)}. Capital word frequency is large in every model '
        '(+12.6 / +12.2 / +19.9) but rests on 6 test pools and is significant for Llama and Gemma-9B only, and not on train. '
        '&ldquo;test only&rdquo; = not significant with the same sign on the training groups. Partially pooled estimates (shrinking each type '
        'toward the model\'s mean by its noise) are in <code>tables/hyg_pertype_test.csv</code> and change no conclusion.')
nx = h.find("</div>", e - 6)
rest_start = h.find("The mean over k is positive", s)
tail = h[rest_start:e - 6] if 0 < rest_start < e else ""
h = h[:s] + para + (" " + tail if tail else "") + "</div>" + h[e:]

# 2. verdict position 'which rules'
old_v = re.search(r"A real per-type effect \(permutation test, BH q &lt; 0\.05\) for 13 / 13 / 11 of 15 types\..*?Per-type values rest on 6&ndash;22 test pools \(6 for uppercase-word count and word count\)", h, re.S).group(0)
q = Bt[(Bt.table == "H1b_last_first")].set_index(["pair", "type_id"])
def dq(p, t): r = q.loc[(p, t)]; return r.q_bh < 0.05
ok = all([dq("llama-gemma2b", "startend:quotation"), dq("llama-gemma9b", "startend:quotation"), dq("llama-gemma2b", "detectable_format:title"),
          dq("llama-gemma9b", "detectable_format:title"), dq("llama-gemma2b", "punctuation:no_comma"), dq("llama-gemma9b", "punctuation:no_comma")])
lf = all3("H1b_last_first", 1)
new_v = ("A real per-type effect (permutation test, BH q &lt; 0.05) for 13 / 13 / 11 of 15 types. Per type, last &minus; first pooled over k "
         f"(jackknife-t, BH across 45 tests): riskier last in all three models for {', '.join(lf)} pts. "
         "Model-specific, confirmed by paired between-model tests (BH, all train-confirmed): quotation riskier last for Llama (+14) but safer last for "
         "both Gemmas (&minus;30, &minus;37); title much safer last for Llama (&minus;32), within &plusmn;1 pt for Gemma-9B; no comma riskier last for "
         "Gemma-2B (+33) and Gemma-9B (+7), within &plusmn;1 pt for Llama on test. Uppercase-word count is large in all three (+19 / +19 / +22) but rests on "
         "6 test pools (significant for Llama and Gemma-9B only). Forbidden words and letter frequency show no last &minus; first difference above about "
         "1&ndash;2 pts; sentence and paragraph counts are too noisy to say (intervals up to &plusmn;15 pts). Per-type values rest on 6&ndash;22 test pools")
assert ok
h = h.replace(old_v, new_v, 1)

# 3. verdict increasing k 'which rules' + k1->10 table
up = {g: cnt("H2_k10_k1", g, 1) for g in G}; dn = {g: cnt("H2_k10_k1", g, -1) for g in G}
rep("Most types: significantly higher among 10 rules than alone for 7 / 9 / 9 of 15 types; significantly lower only for Gemma-2B english lowercase and title (table under the failure figure)",
    f"Significantly higher among 10 rules than alone for {up['llama']} / {up['gemma2b']} / {up['gemma9b']} of 15 types after jackknife-t and BH across 45 tests "
    f"(quotation and number placeholders in all three); none significantly lower (table under the failure figure)")
i = h.find("<h3>Rule by rule: alone vs among 10</h3>"); e = h.find("</table></div>", i)
seg = h[i:e]
H2 = M[M.table == "H2_k10_k1"].set_index(["generator", "short"])
def fix_row(m):
    row = m.group(0)
    t = re.search(r"<code>(.*?)</code>", row).group(1)
    tds = re.findall(r"<td class=n>.*?</td>", row)
    for j, g in zip((1, 3, 5), G):
        r = H2.loc[(g, t)]
        c = ("neg" if r.est_pp > 0 else "posg") if r.sig else "ns"
        new = (f'<td class=n><span class="{c}">{r.est_pp:+.0f}</span> <span class="iv">[{r.lo:+.0f}, {r.hi:+.0f}]</span>'
               + ('' if not r.sig else (' <span class="iv">✓ train</span>' if r.conf else ' <span class="iv">test only</span>')) + "</td>")
        row = row.replace(tds[j], new, 1)
    return row
seg2 = re.sub(r"<tr><td><code>.*?</tr>", fix_row, seg, flags=re.S)
seg2 = seg2.replace("Δ pts [95% CI]", "Δ pts [95% jackknife-t]")
h = h[:i] + seg2 + h[e:]
old_note = re.search(r"<p class=\"note\">Δ = paired change for the same exact rules.*?Exploratory \(computed 2026-12-01\)\.</p>", h, re.S).group(0)
h = h.replace(old_note, '<p class="note">Δ = paired change for the same exact rules (each rule\'s rate alone vs among 10, averaged over its pool\'s tasks and '
              'orderings; equal weight per rule, then per pool). Intervals: delete-one-pool jackknife-t (pools − 1 degrees of freedom), which is honest '
              'with 6–8 pools where the percentile bootstrap is too narrow. Coloured = significant after Benjamini–Hochberg across the 45 type × model tests; '
              f'grey = not. Significantly worse among 10 for {up["llama"]} / {up["gemma2b"]} / {up["gemma9b"]} of 15 types (Llama / Gemma-2B / Gemma-9B); '
              'none significantly better (the earlier pointwise reading flagged Gemma-2B english lowercase and title, which do not survive). '
              '✓ train = also significant with the same sign on the training groups. Spec <code>PRESPEC_inference_hygiene.md</code>.</p>', 1)

# 4. task family (verdict + card D)
rep("most family averages are within &plusmn;2 pts; the clearest exceptions are analytical tasks (+8 Gemma-2B, +4 Gemma-9B) and persuasive tasks (&minus;6, &minus;5)",
    "no family average can be shown to be within &plusmn;2 pts (intervals &plusmn;3&ndash;5 pts), and the ones that differ from zero are analytical "
    "(+8 Gemma-2B, +4 Gemma-9B), persuasive (&minus;6, &minus;5), transform (&minus;4 Llama) and info (&minus;2 Llama); the task-to-task spread within a family "
    "(25&ndash;32 pts RMS) is far larger")
rep("most family averages are within a few pts of zero; the intervals that exclude zero are",
    "family averages are small next to the task effect, but none is shown to be negligible (equivalence within &plusmn;2 pts fails for all 18: intervals &plusmn;3&ndash;5 pts); the intervals that exclude zero are")

# 5. companion side
r1 = TO.loc["llama companion later_minus_earlier (test)"]; r2 = TO.loc["llama companion k8_minus_k2 (test)"]
assert r1.equivalent and not r2.equivalent
rep("matters a little more for both Gemmas and equally for Llama.", "matters a little more for both Gemmas; for Llama the two sides are equal within &plusmn;1 pt (equivalence test).")
rep("not for Llama (-0.5 [-1.9, +1.0])", f"while for Llama no change is detected (-0.5 [-1.9, +1.0]; at most {r2.at_most:.1f} pts, so not shown to be zero)")

# 6. rule that was last
fl = TO[TO.index.str.startswith("llama rule that was last")]
steps_ok = [c.split(", ")[1].split(" ")[0] for c in fl[fl.equivalent].index]
rep("Llama: about 0 at every step.", f"Llama: within &plusmn;1 pt of 0 at every step from {steps_ok[0]} to {steps_ok[-1]} (equivalence test); 1 → 2 and 8 → 9 are too noisy to say.")

# 7. weak pairs
w = {g: TO.loc[f"{g} probe error cut on weak companion pairs (test)"] for g in G}
rep("on swaps involving only weak pairs there is no gain (-0.7% / -0.8% / -0.4%, none significant), because there is little to predict there.",
    f"on swaps involving only weak pairs no gain is detected (-0.7% / -0.8% / -0.4%): for Llama it is within &plusmn;2% (equivalence test), for the Gemmas "
    f"at most {w['gemma2b'].at_most:.1f}% / {w['gemma9b'].at_most:.1f}% either way, because there is little to predict there.")

# 8. robustness table: replace interval row text + add hygiene row
anchor = "the curvature is test-only.</td></tr>"
rep(anchor, anchor + "<tr><td>Per-type, between-model and &ldquo;no effect&rdquo; claims (2026-12-02)</td><td>Per-type tables now use delete-one-pool jackknife-t "
    "intervals and Benjamini–Hochberg within each table (45 tests), with partially pooled estimates as a check; the &ldquo;significant at 5 of 8 k&rdquo; "
    "count is dropped. Claims that a type differs between models rest on paired between-model tests. &ldquo;No effect&rdquo;, &ldquo;equal&rdquo; and "
    "&ldquo;flat&rdquo; are used only where an equivalence test (±1 pt for risk, ±2% for skill, ±0.1 pt per step for trends) passes; otherwise the page "
    "says &ldquo;not detected, at most X&rdquo;. Fewer types are called significant than before (for example 3 / 5 / 5 instead of 7 / 9 / 9 worse among "
    "10 rules). Other tables stay pointwise.</td></tr>")
H.write_text(h)
print("ok", up, dn, steps_ok)
