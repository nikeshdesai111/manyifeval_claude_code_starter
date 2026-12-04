"""NeurIPS-style main-text figures for the K10 paper, from the saved tables only (no recomputation).
Run: PYTHONPATH=src .venv/bin/python pilots/results_page_v2/paper_figures/make_figures.py
Writes paper_figures/fig{1..6}_*.pdf and .png (vector PDF for the paper, PNG for review)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PV2 = HERE.parent
TT = PV2.parents[1] / "results/k10_paper/test/tables"
TB = PV2 / "tables"
G = ["llama", "gemma2b", "gemma9b"]
LAB = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
COL = {"llama": "#2563EB", "gemma2b": "#0E9F8E", "gemma9b": "#7C3AED"}
FIXED = ["change_case:english_capital", "change_case:english_lowercase", "detectable_format:title", "punctuation:no_comma", "startend:quotation"]
FULL, HALF = 5.5, 2.65
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "savefig.dpi": 300})
OFF = {"llama": -0.18, "gemma2b": 0.0, "gemma9b": 0.18}


def types_order(ts):
    ts = sorted(set(ts))
    return [t for t in FIXED if t in ts] + [t for t in ts if t not in FIXED]


def short(t):
    return t.split(":")[1].replace("_", " ")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def legend_models(ax, **kw):
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=COL[g], marker="o", lw=1.2) for g in G], [LAB[g] for g in G], frameon=False, **kw)


# ---------------------------------------------------------------- shared legend
def top_legend(fig, y=1.02):
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=COL[g], marker="o", lw=1.2) for g in G], [LAB[g] for g in G], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, y), handlelength=1.6, columnspacing=1.4)


def type_dots(ax, H, xlabel, note="filled: BH q < 0.05 (jackknife-t)"):
    types = types_order(H.type_id); y = np.arange(len(types))
    for g in G:
        s = H[H.generator == g].set_index("type_id").reindex(types)
        sig = (s.q_bh < 0.05).values
        ax.errorbar(s.est_pp, y + OFF[g], xerr=[s.est_pp - s.lo, s.hi - s.est_pp], fmt="none", ecolor=COL[g], elinewidth=0.8)
        ax.scatter(s.est_pp[sig], (y + OFF[g])[sig], s=9, color=COL[g], zorder=3)
        ax.scatter(s.est_pp[~sig], (y + OFF[g])[~sig], s=9, facecolor="white", edgecolor=COL[g], zorder=3, lw=0.7)
    ax.axvline(0, color="#6B7280", lw=0.6); ax.axhline(len(FIXED) - 0.5, color="#D1D5DB", lw=0.6, ls="--")
    ax.set_yticks(y, [short(t) for t in types]); ax.invert_yaxis(); ax.set_ylim(len(types) - 0.4, -0.6)
    ax.set_xlabel(xlabel + "\n" + note, linespacing=1.5)


# ---------------------------------------------------------------- Figure 1: design schematic
def fig1():
    fig, ax = plt.subplots(figsize=(FULL, 2.55))
    ax.set_xlim(-0.5, 113.5); ax.set_ylim(0, 50); ax.axis("off")
    def box(x, y, w, h, fc="#FFFFFF", ec="#9CA3AF", lw=0.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    T = lambda x, y, t, **k: ax.text(x, y, t, va="center", **{"fontsize": 5.8, **k})
    T(0, 48, "Prompt", fontsize=7, fontweight="bold")
    box(0, 38.5, 27, 6, fc="#EEF2FF", ec="#6366F1"); T(1, 41.5, "Task: write a story\nabout a lost key.")
    rules = ["1  All lowercase.", "2  No commas.", "3  Wrap it in quotes.", "4  Three bullet points."]
    for i, r in enumerate(rules):
        tgt = i == 2
        box(0, 31 - i * 6.2, 27, 4.8, fc="#FEF3C7" if tgt else "#FFFFFF", ec="#D97706" if tgt else "#9CA3AF"); T(1, 33.4 - i * 6.2, r)
    T(0, 5.5, "target (orange): outcome = its\nviolation rate over 5 responses", fontsize=5.6, color="#92400E")
    T(31, 48, "Matched contrasts", fontsize=7, fontweight="bold")
    C = [("A  Position", "move the target\nto another slot", "12[3]4 → 124[3]"),
         ("B  Increasing k", "append a rule; score\nthe rules already there", "1234 → 12345"),
         ("C  Companion", "swap one other rule\n(target, slot fixed)", "1[2]34 → 1[6]34"),
         ("D  Task", "same ordered rules,\nanother of 3 tasks", "story → email")]
    for i, (t, d, ex) in enumerate(C):
        x, y = 31 + (i % 2) * 25, 25.5 - (i // 2) * 21
        box(x, y, 23.5, 18)
        T(x + 1, y + 15.2, t, fontsize=6.6, fontweight="bold"); T(x + 1, y + 9.6, d); T(x + 1, y + 3.2, ex, fontsize=5.6, family="DejaVu Sans Mono", color="#374151")
    T(85, 48, "Predictors", fontsize=7, fontweight="bold")
    box(85, 35, 27.5, 9.5, fc="#F9FAFB"); T(86, 39.7, "B2  text baseline:\nprompt + rule emb.\n+ structure")
    box(85, 21.5, 27.5, 10.5, fc="#ECFDF5", ec="#059669"); T(86, 26.7, "H2  hidden-state probe:\nfinal prompt-token state\n+ rule emb. + structure")
    box(85, 2.5, 27.5, 16); T(86, 10.5, "Evaluated on\n1  who breaks which rule\n2  how risk shifts (A–D)\n3  choosing the rule order")
    for (x0, x1) in ((27.6, 30.6), (80.4, 84.4)):
        ax.annotate("", xy=(x1, 25), xytext=(x0, 25), arrowprops=dict(arrowstyle="->", lw=0.8, color="#6B7280"))
    save(fig, "fig1_design")


# ---------------------------------------------------------------- Figure 2: failure with k
def fig2():
    f = pd.read_csv(TT / "failure_by_k.csv")
    H = pd.read_csv(TB / "hyg_pertype_test.csv"); H = H[H.table == "H2_k10_k1"]
    fig = plt.figure(figsize=(FULL, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=1.75)
    for j, (q, title, yl) in enumerate((("rule_violation_rate", "A  Per-rule violation", "% of rule checks violated"),
                                         ("all_rules_followed", "B  All rules followed", "% of responses"))):
        ax = fig.add_subplot(gs[j])
        for g in G:
            x = f[(f.generator == g) & (f.quantity == q)].sort_values("k")
            ax.fill_between(x.k, x.lo, x.hi, color=COL[g], alpha=0.15, lw=0)
            ax.plot(x.k, x.pct, color=COL[g], marker="o")
        ax.set_xticks([1, 4, 7, 10]); ax.set_xlabel("rules in the prompt (k)"); ax.set_ylabel(yl); ax.set_title(title)
        ax.grid(axis="y", lw=0.4, color="#E5E7EB")
    ax = fig.add_subplot(gs[2]); type_dots(ax, H, "violation change, k = 1 → 10 (pts)"); ax.set_title("C  Per type, alone → among 10")
    top_legend(fig, 1.0)
    save(fig, "fig2_failure")


# ---------------------------------------------------------------- Figure 3: position
def fig3():
    d = pd.read_csv(TT / "pos2_slot_deviation.csv")
    e = pd.read_csv(TT / "pos2_ends_by_k.csv")
    H = pd.read_csv(TB / "hyg_pertype_test.csv"); H = H[H.table == "H1a_last_mid"]
    fig = plt.figure(figsize=(FULL, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=1.75)
    ax = fig.add_subplot(gs[0])
    for g in G:
        x = d[(d.generator == g) & (d.k == 10)].sort_values("slot")
        ax.errorbar(x.slot + OFF[g] * 0.8, x.dev_pp, yerr=[x.dev_pp - x.lo, x.hi - x.dev_pp], color=COL[g], marker="o", ms=2.5, lw=1, elinewidth=0.6)
    ax.axhline(0, color="#6B7280", lw=0.6); ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel("slot (k = 10)"); ax.set_ylabel("risk − context mean (pts)"); ax.set_title("A  Risk by slot")
    ax = fig.add_subplot(gs[1])
    for g in G:
        x = e[(e.generator == g) & (e.contrast == "last_mid")].sort_values("k")
        ax.errorbar(x.k + OFF[g], x.pp, yerr=[x.pp - x.lo, x.hi - x.pp], color=COL[g], marker="o", ms=2.5, lw=1, elinewidth=0.6)
    ax.axhline(0, color="#6B7280", lw=0.6); ax.set_xticks([3, 5, 7, 9]); ax.set_ylim(bottom=-0.2)
    ax.set_xlabel("rules in the prompt (k)"); ax.set_ylabel("last − middle (pts)"); ax.set_title("B  Last vs middle")
    ax = fig.add_subplot(gs[2]); type_dots(ax, H, "last − middle, pooled over k (pts)"); ax.set_title("C  Per rule type")
    top_legend(fig, 1.0)
    save(fig, "fig3_position")


# ---------------------------------------------------------------- Figure 4: increasing k
def fig4():
    st = {s: pd.read_csv(TB / f"append_trend_steps_{s}.csv") for s in ("test", "train")}
    sh = pd.read_csv(TB / "append_trend_shape_test.csv").set_index(["generator", "quantity"])
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.85), sharey=True, gridspec_kw=dict(wspace=0.15))
    for ax, g in zip(axs, G):
        for s, ls in (("test", "-"), ("train", "--")):
            x = st[s][st[s].generator == g].copy()
            x["kb"] = x.transition.str.split("->").str[0].astype(int)
            x = x.sort_values("kb")
            if s == "test":
                ax.fill_between(x.kb, x.lo, x.hi, color=COL[g], alpha=0.15, lw=0)
            ax.plot(x.kb, x.effect_pp, color=COL[g], ls=ls, marker="o" if s == "test" else None)
        b = sh.loc[(g, "linear_b")]
        ax.text(0.04, 0.06, f"trend {b.est:+.2f} pts/step\n[{b.lo:+.2f}, {b.hi:+.2f}]", transform=ax.transAxes, fontsize=5.8, color="#374151")
        ax.set_xticks(range(3, 10)); ax.set_title(LAB[g], color=COL[g])
        ax.axhline(0, color="#6B7280", lw=0.6); ax.grid(axis="y", lw=0.4, color="#E5E7EB"); ax.set_ylim(0, 3.6)
    axs[0].set_ylabel("Δ risk of the rules\nalready there (pts)")
    from matplotlib.lines import Line2D
    axs[2].legend([Line2D([], [], color="#374151", ls="-", marker="o"), Line2D([], [], color="#374151", ls="--")], ["test (95% band)", "train"], frameon=False, loc="upper right")
    fig.supxlabel("rules before the added one (step k → k + 1)", fontsize=7, y=-0.08)
    save(fig, "fig4_increasing_k")


# ---------------------------------------------------------------- Figure 5: probe headline
def fig5():
    c = pd.read_csv(TT / "eval1_contrasts.csv")
    ec = pd.read_csv(TB / "comp_errorcut_test.csv")
    en = pd.read_csv(TB / "encompassing_test.csv"); en = en[en.control == "type_risk"]
    FAC = [("position", "Position", "all"), ("append", "Increasing k", "other_rules"), ("companion", "Companion", "all"), ("task", "Task", "all")]
    fig, axs = plt.subplots(1, 4, figsize=(FULL + 0.4, 2.15), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1], wspace=0.7))
    ax = axs[0]
    comps = [("#2", "B2 → H2"), ("#6", "B2 → B2+H"), ("#1", "B1 → H1"), ("#5", "B1 → B1+H")]
    y = np.arange(len(comps))
    for g in G:
        s = c[c.generator == g].set_index("comparison").reindex([k for k, _ in comps])
        ax.errorbar(s.nll_reduction, y + OFF[g], xerr=[s.nll_reduction - s.nll_reduction_lo, s.nll_reduction_hi - s.nll_reduction], fmt="o", color=COL[g], ms=2.8, elinewidth=0.8)
    ax.set_yticks(y, [l for _, l in comps]); ax.set_ylim(len(comps) - 0.5, -0.5); ax.set_xlim(0, 0.08)
    ax.set_xlabel("NLL reduction"); ax.set_title("A  Who breaks\nwhich rule", loc="left")
    y = np.arange(len(FAC))
    ax = axs[1]
    for g in G:
        s = ec[ec.generator == g].set_index(["factor", "subset"]).reindex([(f, sb) for f, _, sb in FAC])
        ax.errorbar(s.nc_pct.values, y + OFF[g], xerr=[(s.nc_pct - s.nc_lo).values, (s.nc_hi - s.nc_pct).values], fmt="o", color=COL[g], ms=2.8, elinewidth=0.8)
    ax.set_yticks(y, [l for _, l, _ in FAC]); ax.set_ylim(len(FAC) - 0.5, -0.5); ax.set_xlim(0, 30)
    ax.set_xlabel("noise-free error\nremoved, H2 vs B2 (%)"); ax.set_title("B  How risk shifts\n(A–D)", loc="left")
    ax = axs[2]
    for g in G:
        s = en[(en.generator == g) & (en.quantity == "beta_cand_#2")].set_index("factor").reindex([f for f, _, _ in FAC])
        ax.errorbar(s.est, y + OFF[g], xerr=[s.est - s.lo, s.hi - s.est], fmt="o", color=COL[g], ms=2.8, elinewidth=0.8)
    ax.set_yticks(y, [""] * len(FAC)); ax.set_ylim(len(FAC) - 0.5, -0.5); ax.axvline(1, color="#D1D5DB", lw=0.6, ls="--")
    ax.set_xlim(0, 1.25); ax.set_xlabel("weight on H2 given B2\n(β, same type and risk)"); ax.set_title("C  Beyond type\nand risk", loc="left")
    ax = axs[3]
    for g in G:
        sb = en[(en.generator == g) & (en.quantity == "r2true_within_B2")].set_index("factor").reindex([f for f, _, _ in FAC])
        s2 = en[(en.generator == g) & (en.quantity == "r2true_within_H2")].set_index("factor").reindex([f for f, _, _ in FAC])
        for i in range(len(FAC)):
            ax.plot([100 * sb.est.iloc[i], 100 * s2.est.iloc[i]], [i + OFF[g]] * 2, color=COL[g], lw=0.9)
        ax.scatter(100 * sb.est, y + OFF[g], s=10, facecolor="white", edgecolor=COL[g], zorder=3, lw=0.8)
        ax.scatter(100 * s2.est, y + OFF[g], s=10, color=COL[g], zorder=3)
    ax.set_yticks(y, [""] * len(FAC)); ax.set_ylim(len(FAC) - 0.5, -0.5); ax.set_xlim(0, 40)
    ax.set_xlabel("noise-free variance\nexplained (%)"); ax.set_title("D  B2 (open) → H2\n(filled)", loc="left")
    top_legend(fig, 1.02)
    save(fig, "fig5_probes")


# ---------------------------------------------------------------- Figure 6: choosing the order
def fig6():
    n = pd.read_csv(TB / "n1_order_choice_test.csv"); n = n[n.k.astype(str) == "all"].set_index(["generator", "quantity"])
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.85), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.4))
    ax = axs[0]
    bars = [("gain_B2_pp", "text baseline B2", 0.4, None), ("gain_H2_pp", "hidden-state probe H2", 1.0, None), ("gain_oracle_loo_pp", "oracle (held-out response)", 0.18, "////")]
    w = 0.26
    for j, (q, lab, a, ht) in enumerate(bars):
        for i, g in enumerate(G):
            r = n.loc[(g, q)]
            ax.bar(i + (j - 1) * w, r.est, w * 0.92, color=COL[g], alpha=a, edgecolor=COL[g], lw=0.6, hatch=ht)
            ax.errorbar(i + (j - 1) * w, r.est, yerr=[[r.est - r.lo], [r.hi - r.est]], color="#111827", elinewidth=0.6, capsize=0)
    ax.set_xticks(range(3), [LAB[g] for g in G]); ax.set_ylabel("fewer violations than a\nrandom order (pts per rule)")
    ax.set_title("A  Choosing the rule order"); ax.set_ylim(0, 7)
    from matplotlib.patches import Patch
    fig.legend([Patch(fc="#6B7280", alpha=a, hatch=ht, ec="#6B7280") for _, _, a, ht in bars], [l for _, l, _, _ in bars], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.2, handlelength=1.6, columnspacing=1.4)
    ax = axs[1]
    for i, g in enumerate(G):
        for q, filled in (("share_of_oracle_B2", False), ("share_of_oracle_H2", True)):
            r = n.loc[(g, q)]
            ax.errorbar(i + (0.12 if filled else -0.12), 100 * r.est, yerr=[[100 * (r.est - r.lo)], [100 * (r.hi - r.est)]], fmt="o", ms=3.5, color=COL[g], mfc=COL[g] if filled else "white", elinewidth=0.8)
    ax.set_xticks(range(3), ["Llama", "Gemma\n2B", "Gemma\n9B"]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, 100); ax.set_ylabel("% of the oracle gain")
    ax.set_title("B  Share of the oracle gain"); ax.text(0.04, 0.05, "open: B2    filled: H2", transform=ax.transAxes, fontsize=6, color="#4B5563")
    save(fig, "fig6_order_choice")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f(); print(f.__name__, "ok")
