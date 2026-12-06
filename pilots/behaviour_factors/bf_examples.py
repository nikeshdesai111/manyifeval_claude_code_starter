"""Slot-fixed examples of ordered type relationships (TRAIN, exploratory). For a target type A and a companion type B in
the same list (3+ instructions): within every cell (pool, instruction set, target instruction, TARGET SLOT) the k-1
orderings differ only in where the companions sit. Value = mean over orderings with B before the target minus mean over
orderings with B after it, computed inside each cell that has both and averaged over cells; observed and each predictor. Mean over pools, pool
bootstrap. Because the target's slot is fixed inside every cell, this is not an effect of absolute placement.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bf_lib as L
PAIRS = [("startend:quotation", "detectable_format:title"), ("length_constraints:number_words", "detectable_format:number_bullet_lists"),
         ("punctuation:no_comma", "change_case:english_lowercase"), ("detectable_format:title", "startend:quotation")]
COL = {"llama": "#2a78d6", "gemma2b": "#eb6834", "gemma9b": "#1baf7a"}
LAB = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
INK, MUT, GR = "#0b0b0b", "#52514e", "#b9b7af"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c8c2",
                     "xtick.color": MUT, "ytick.color": MUT, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
out = []
for gen in L.GENS:
    d = L.load(gen); d = d[d.k >= 3].reset_index(drop=True)
    for A, B in PAIRS:
        e = d[(d.type_id == A) & d.types.str.contains(B, regex=False)].reset_index(drop=True)
        cell = pd.factorize(pd.MultiIndex.from_frame(e[["pool", "subset_id", "rule_id", "position"]]))[0]
        bp = e.types.map(lambda s: s.split("|").index(B) + 1).values
        before = bp < e.position.values
        v = {"observed": (0.4 * L.cols3(e, "ya") + 0.6 * L.cols3(e, "yb")).mean(1)}
        for p in L.PREDS: v[p] = L.cols3(e, p).mean(1)
        rate = {k: x.copy() for k, x in v.items()}
        diff = {}
        for k, x in v.items():   # within-cell difference, cells that contain both sides only (interior target slots)
            g = pd.DataFrame({"cell": cell, "pool": e.pool, "b": before, "x": x}).groupby(["pool", "cell", "b"]).x.mean().unstack("b").dropna()
            diff[k] = 100 * (g[True] - g[False]).groupby(level=0).mean()
        b = L.boot_mean(pd.DataFrame(diff)); b["generator"], b["target"], b["companion"] = gen, L.SHORT[A], L.SHORT[B]
        b["rate_before"], b["rate_after"] = 100 * rate["observed"][before].mean(), 100 * rate["observed"][~before].mean()
        out.append(b)
o = pd.concat(out); o.to_csv(L.TB / "examples_slot_fixed_train.csv", index=False)
fig, axes = plt.subplots(len(PAIRS), 3, figsize=(7.6, 7.6), gridspec_kw={"wspace": 0.28, "hspace": 0.75})
names = ["obs.", "text", "probe", "text\n+table", "probe\n+table"]
for i, (A, B) in enumerate(PAIRS):
    for j, g in enumerate(L.GENS):
        ax = axes[i, j]; x = o[(o.generator == g) & (o.target == L.SHORT[A]) & (o.companion == L.SHORT[B])]
        cols = [INK, GR, COL[g], GR, COL[g]]
        for q, (_, r) in enumerate(x.iterrows()):
            ax.bar(q, r.est, width=0.62, color=cols[q]); ax.plot([q, q], [r.lo, r.hi], color=MUT if q == 0 else INK, lw=0.9)
        ax.axhline(0, color="#c9c8c2", lw=0.8); ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=7); ax.tick_params(length=0)
        ax.yaxis.grid(True, color="#eceae4", lw=0.6); ax.set_axisbelow(True)
        if i == 0: ax.set_title(LAB[g], fontsize=9, color=INK, pad=16)
        if j == 0: ax.text(0, 1.08, f"Target: {L.SHORT[A]}.  Companion: {L.SHORT[B]}  (target slot fixed)", transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=INK)
fig.text(0.04, 0.5, "target's violation rate: companion before minus companion after (points)", rotation=90, va="center", color=MUT, fontsize=8.5)
fig.savefig(L.FG / "examples_slot_fixed.png", dpi=180, bbox_inches="tight")
o["v"] = o.est.round(1).astype(str) + " [" + o.lo.round(1).astype(str) + "," + o.hi.round(1).astype(str) + "]"
pd.set_option("display.width", 250)
print(o.pivot(index=["target", "companion", "quantity"], columns="generator", values="v")[L.GENS].to_string())
print(o.drop_duplicates(["generator", "target", "companion"])[["generator", "target", "companion", "n_pools", "rate_before", "rate_after"]].round(1).to_string(index=False))
