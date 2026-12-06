"""Figures for the behaviour-of-factors investigation (TRAIN, exploratory)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bf_lib as L
COL = {"llama": "#2a78d6", "gemma2b": "#eb6834", "gemma9b": "#1baf7a"}
LAB = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
INK, MUT = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c8c2",
                     "xtick.color": MUT, "ytick.color": INK, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
r = pd.concat([pd.read_csv(L.TB / "position_components_train.csv"), pd.read_csv(L.TB / "swap_components_train.csv")])
ROWS = [("placement", "Moving the target (averaged over orderings)", [("boundary (first, last)", "first / last slot"), ("absolute slot (linear)", "slot number (linear)"), ("boundary + relative x companion types", "first / last + which companion\ntypes end up before the target")]),
        ("arrangement", "Reordering the companions (target slot fixed)", [("side (each companion type before/after)", "each companion type\nbefore or after the target"), ("both neighbours' types", "types of the two neighbours"), ("side + neighbours + last-slot type", "side + neighbours\n+ type in the last slot")]),
        ("append shift", "Appending an instruction", [("1 common burden (level, count)", "common burden"), ("3 + added type", "+ target type + added type"), ("4 + target x added type", "+ target x added type pair"), ("alone: former-last role", "former-last role (alone)")]),
        ("swap shift", "Swapping one companion", [("1 general disruptiveness of the companion type", "general disruptiveness"), ("2 + target x companion type", "+ target x companion type pair"), ("3 + side (companion before/after)", "+ pair by side (before / after)"), ("4 + adjacency", "+ adjacency")])]
fig, axes = plt.subplots(4, 2, figsize=(7.4, 8.6), gridspec_kw={"height_ratios": [3, 3, 4, 4], "wspace": 0.08, "hspace": 0.55})
for i, (tg, title, props) in enumerate(ROWS):
    for j, (q, xl) in enumerate([("share_of_general_signal", "share of task-general behaviour\nthe property accounts for"), ("share_of_general_adv|orig", "share of the probe's task-general\nadvantage that sits on the property")]):
        ax = axes[i, j]
        for pi, (d, lab) in enumerate(props):
            for gi, g in enumerate(L.GENS):
                x = r[(r.target == tg) & (r.generator == g) & (r.quantity == f"{d}||{q}")].iloc[0]
                y = pi + (gi - 1) * 0.25
                ax.barh(y, x.est, height=0.2, color=COL[g], label=LAB[g] if pi == 0 else None)
                ax.plot([x.lo, x.hi], [y, y], color=INK, lw=0.8)
        ax.set_yticks(range(len(props))); ax.set_yticklabels([p[1] for p in props] if j == 0 else [])
        ax.invert_yaxis(); ax.set_xlim(-0.05, 1.0); ax.axvline(0, color="#c9c8c2", lw=0.8)
        ax.xaxis.grid(True, color="#eceae4", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
        if j == 0: ax.set_title(title, loc="left", fontsize=9, color=INK, fontweight="bold")
        if i == 3: ax.set_xlabel(xl, color=MUT)
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.945))
fig.savefig(L.FG / "property_summary.png", dpi=200, bbox_inches="tight")

# example: the quotation instruction, by whether the title instruction comes before or after it (lists of 3+)
fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.6), sharey=True, gridspec_kw={"wspace": 0.1})
out = []
for ax, g in zip(axes, L.GENS):
    d = L.load(g); d = d[(d.k >= 3) & (d.type_id == "startend:quotation") & d.types.str.contains("detectable_format:title")]
    tp = d.types.map(lambda s: s.split("|").index("detectable_format:title") + 1).values
    d = d.assign(side=np.where(tp < d.position.values, "title before", "title after"))
    d["observed"] = (0.4 * L.cols3(d, "ya") + 0.6 * L.cols3(d, "yb")).mean(1)
    for p in ("B2", "H2", "B2T", "H2T"): d[p] = L.cols3(d, p).mean(1)
    pp = d.groupby(["pool", "side"])[["observed", "B2", "H2", "B2T", "H2T"]].mean().unstack("side")
    diff = pd.DataFrame({c: pp[c]["title before"] - pp[c]["title after"] for c in ["observed", "B2", "H2", "B2T", "H2T"]})
    b = L.boot_mean(100 * diff); b["generator"] = g; out.append(b)
    names = ["obs.", "text", "probe", "text\n+table", "probe\n+table"]
    cols = [INK, "#b9b7af", COL[g], "#b9b7af", COL[g]]
    for i_, (_, x) in enumerate(b.iterrows()):
        ax.bar(i_, x.est, width=0.62, color=cols[i_]); ax.plot([i_, i_], [x.lo, x.hi], color=MUT if i_ == 0 else INK, lw=0.9)
    ax.axhline(0, color="#c9c8c2", lw=0.8); ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=7.5); ax.tick_params(length=0)
    ax.set_title(f"{LAB[g]}  ({len(diff)} pools)", loc="left", fontsize=9, color=INK)
    ax.yaxis.grid(True, color="#eceae4", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("quotation violation rate:\ntitle before minus title after (points)", color=MUT)
fig.savefig(L.FG / "example_quotation_title.png", dpi=200, bbox_inches="tight")
pd.concat(out).to_csv(L.TB / "example_quotation_title_train.csv", index=False)
print(pd.concat(out).round(1).to_string())
