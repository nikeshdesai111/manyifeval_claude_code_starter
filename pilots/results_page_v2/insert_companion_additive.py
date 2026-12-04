"""Page update for the additive companion model (PRESPEC_companion_additive.md): new heatmaps from theta (test),
replace the 'Which companion pairs matter' box, update the heatmap caption, add a robustness row."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
D = Path(__file__).parent
G = ["llama", "gemma2b", "gemma9b"]
LAB = {"llama": "Llama-3.1-8B-Instruct", "gemma2b": "Gemma-2-2B-it", "gemma9b": "Gemma-2-9B-it"}
st = lambda t: t.split(":")[1]
T = {s: pd.read_csv(D / f"tables/companion_additive_theta_{s}.csv") for s in ("train", "test")}
A = {s: pd.read_csv(D / f"tables/companion_additive_additivity_{s}.csv").set_index(["generator", "quantity"]) for s in ("train", "test")}
C = {s: pd.read_csv(D / f"tables/companion_additive_compare_{s}.csv").set_index("generator") for s in ("train", "test")}

# ---- heatmaps
F = T["test"]
types = sorted(set(F.target_type) | set(F.companion_type))
vmax = 25
for g in G:
    x = F[F.generator == g]
    V, Q, N = (x.pivot(index="target_type", columns="companion_type", values=v).reindex(index=types, columns=types)
               for v in ("theta_vs_median_pp", "q_bh", "n_pools"))
    fig, ax = plt.subplots(figsize=(11.5, 9.6), constrained_layout=True)
    im = ax.imshow(np.clip(V.values, -vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for i in range(len(types)):
        for j in range(len(types)):
            v = V.values[i, j]
            if np.isnan(v):
                continue
            low = N.values[i, j] < 6
            sig = (not low) and Q.values[i, j] < 0.05
            if low:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor="#e5e5e5", edgecolor="none"))
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8, fontweight="bold" if sig else "normal",
                    color="white" if (abs(v) > .6 * vmax and not low) else ("#111" if sig else "#8a8a8a"))
    ax.set_xticks(range(len(types)), [st(t) for t in types], rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(types)), [st(t) for t in types], fontsize=9)
    ax.set_xlabel("companion rule present (vs the median companion for that target, additive model)")
    ax.set_ylabel("target rule whose risk is measured")
    ax.set_title(f"{LAB[g]}: target's violation risk with this companion vs a typical one (pts, test)", loc="left", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=.7).set_label("pts (positive = riskier than with a typical companion)")
    fig.savefig(D / f"figures/C_heat_{g}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

# ---- all-3 lists
def all3(s):
    w = T[s].pivot_table(index=["target_type", "companion_type"], columns="generator", values=["theta_vs_median_pp", "q_bh"])
    out = {}
    for idx, r in w.iterrows():
        qs = [r.get(("q_bh", g)) for g in G]
        es = [r.get(("theta_vs_median_pp", g)) for g in G]
        if all(pd.notna(q) and q < .05 for q in qs) and (all(e > 0 for e in es) or all(e < 0 for e in es)):
            out[idx] = es
    return out
te, tr = all3("test"), all3("train")
rows = []
for (t, c), es in sorted(te.items(), key=lambda kv: -abs(np.mean(kv[1]))):
    cls = "pos" if es[0] > 0 else "neg"
    cells = "".join(f'<td class=n><span class="{cls}">{e:+.1f}</span></td>' for e in es)
    rows.append(f'<tr><td><code>{st(t).replace("_", " ")}</code></td><td class=n><code>{st(c).replace("_", " ")}</code></td>'
                f'<td class=n>{"riskier" if es[0] > 0 else "safer"}</td>{cells}<td class=n>{"yes" if (t, c) in tr else "no"}</td></tr>')
n_both = sum((k in tr) for k in te)
ne = {g: int(((T["test"].generator == g) & (T["test"].q_bh < .05)).sum()) for g in G}
nel = int(T["test"][T["test"].generator == "llama"].eligible.sum())
sh = lambda s: " / ".join(f'{100*A[s].loc[(g, "share_additive")].est:.0f}%' for g in G)
na = lambda s: " / ".join(f'{A[s].loc[(g, "nonadditive_rms_pp")].est:.1f}' for g in G)
pm = lambda s: " / ".join(f'{A[s].loc[(g, "pair_mean_rms_pp")].est:.1f}' for g in G)
oc = " / ".join(f'{C["test"].loc[g, "old_negative_sig_still_negative_sig"]} of {C["test"].loc[g, "old_negative_sig"]}' for g in G)
lf = T["test"][(T["test"].target_type == "startend:quotation") & (T["test"].companion_type == "keywords:letter_frequency")].set_index("generator")
lfs = " / ".join(f'{lf.loc[g, "theta_vs_median_pp"]:+.1f}' for g in G)

box = (f'<div class="keybox plain"><div class="keylabel">Exploratory · train-confirmed</div><h3>Which companion pairs matter in every model?</h3>'
       f'<div class="say"><b>Specific companions that make a target riskier or safer than a typical companion, in every model.</b> '
       f'An additive model fitted to every strict swap gives each companion one effect per target rule, measured against the '
       f'<b>median companion</b> for that target, so one very harmful companion no longer makes the others look protective. '
       f'{ne["llama"]} / {ne["gemma2b"]} / {ne["gemma9b"]} of about {nel} target × companion cells with at least 6 pools are significant '
       f'(Llama / Gemma-2B / Gemma-9B; bootstrap p, Benjamini–Hochberg within each model). <b>{len(te)} cells are significant in all three '
       f'models with the same sign</b>, and {n_both} of them are also significant in all three on train. By far the largest: a '
       f'<code>title</code> rule makes a <code>quotation</code> rule much more likely to break ({", ".join(f"{e:+.0f}" for e in te[("startend:quotation", "detectable_format:title")]).replace(", ", " / ")} pts). '
       f'Several earlier &ldquo;lowers&rdquo; claims were only the mirror image of such a strong companion: for example '
       f'<code>letter frequency</code> &ldquo;lowering&rdquo; <code>quotation</code> (&minus;9 / &minus;12 / &minus;6 before) is {lfs} pts against a typical '
       f'companion. Of the earlier significant &ldquo;lowers&rdquo; cells, {oc} remain significantly safer. Companion effects are '
       f'mostly additive: {sh("test")} of the noise-free variation in pair shifts is explained by one effect per companion '
       f'(train {sh("train")}).</div><div class="scroll"><table class="e2"><thead><tr><th>Target rule</th><th class=n>Companion present</th>'
       f'<th class=n>vs a typical companion</th><th class=n>Llama (pts)</th><th class=n>Gemma-2B (pts)</th><th class=n>Gemma-9B (pts)</th>'
       f'<th class=n>Also in all 3 models on train?</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
       f'<p class="note">Additive model per model and target type: shift (companion X &rarr; Y) = θ<sub>Y</sub> &minus; θ<sub>X</sub>, weighted least squares '
       f'over all strict one-companion swaps (same task, k, target, slot and other rules) with the Evaluation 2 weights. Values = θ minus the median θ '
       f'for that target (test, pts). In a fixed-k design a companion effect only exists relative to another companion; the median companion '
       f'is the fixed yardstick. Paired pool bootstrap (22 test / 50 train pools, 10,000 draws, refitted each draw); BH over cells with ≥ 6 pools. '
       f'Additivity: noise-corrected RMS of the pair-level departures from the additive fit {na("test")} pts vs pair-shift RMS {pm("test")} pts (test); '
       f'pool resampling inflates the departures, so their bootstrap intervals are conservative. Spec <code>PRESPEC_companion_additive.md</code> '
       f'(sha256 c56ca1c1…), code <code>companion_additive.py</code>. The earlier relative effects (named companion vs the other eligible companions in '
       f'the slot) correlate {", ".join(f"{C["test"].loc[g, "corr"]:.2f}" for g in G).replace(", ", " / ")} with θ but are superseded.</p></div>')

h = (D / "page/index.html").read_text()
assert "median companion" not in h, "already applied"
i = h.find("Which companion pairs matter in every model?")
s = h.rfind('<div class="keybox', 0, i)
import re
depth = 0
for m in re.finditer(r"<div\b|</div>", h[s:]):
    depth += 1 if m.group() != "</div>" else -1
    if depth == 0:
        e = s + m.end()
        break
h = h[:s] + box + h[e:]
oldcap_s = h.find('<p class="note">Each cell: how much the target rule (row)')
oldcap_e = h.find("</p>", oldcap_s) + 4
assert oldcap_s > 0
h = h[:oldcap_s] + ('<p class="note">Each cell: how much more (red) or less (blue) likely the target rule (row) is to break with the named '
                    'companion (column) than with the median companion for that target, from the additive model (test, pts). Bold = '
                    'significant within the model (bootstrap p, Benjamini–Hochberg over cells with ≥ 6 pools). Grey cell = fewer than 6 pools. '
                    'Blank = the two rules never appear together (exclusive families). Colours clipped at ±25 pts; numbers are exact.</p>') + h[oldcap_e:]
anchor = "all intervals above 0).</td></tr>"
assert anchor in h
h = h.replace(anchor, anchor + '<tr><td>Companion pair effects (2026-12-02)</td><td>Replaced the relative effect (named companion vs the other '
              'eligible companions in the slot, whose reference set changed by context) with an additive model measured against the median '
              f'companion. {len(te)} cells are significant in all three models with the same sign ({n_both} also on train). Earlier '
              '&ldquo;lowers&rdquo; claims that only mirrored a strong companion (e.g. letter frequency for quotation) were dropped.</td></tr>', 1)
(D / "page/index.html").write_text(h)
print("ok", len(te), n_both, ne, oc, lfs)
