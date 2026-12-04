"""Every added instruction raises the violation risk of the instructions already in the prompt, at every step and in every model;
the size of that cost grows with k for Llama and shrinks for Gemma-2B.
Change in an instruction's violation risk when one instruction is added to its set (k → k + 1), averaging each instruction's risk over the
orderings that put it in a middle slot (position-balanced; no end effects). Solid with band: test, 95% interval;
dashed: the 50 training pools. Annotation: mean cost a and linear trend b from the one pre-registered shape test
(orthogonal polynomials over the seven steps; Holm across the six trend and curvature tests per split).
Statistics: 10,000 bootstrap resamples of the 22 test pools. Exploratory (PRESPEC_subset_append.md,
PRESPEC_append_trend.md); every one of the 42 step × model × split intervals is above zero.
Takeaway: mean cost {a} pts per added instruction; trend {b} pts per step.

Sources: tables/append_trend_steps_{test,train}.csv, append_trend_shape_{test,train}.csv
"""
from common import C, G, fk, read, assert_ci, save

st = {s: read(f"append_trend_steps_{s}.csv") for s in ("test", "train")}
sh = {s: read(f"append_trend_shape_{s}.csv").set_index(["generator", "quantity"]) for s in ("test", "train")}
for s in st:
    assert_ci(st[s], "effect_pp", "lo", "hi", s); assert (st[s].lo > 0).all()
a = {g: sh["test"].loc[(g, "mean_cost_a")].est for g in G}
b = {g: sh["test"].loc[(g, "linear_b")] for g in G}
print("a:", {g: round(v, 2) for g, v in a.items()}, "b:", {g: (round(r.est, 3), round(r.p_holm, 4)) for g, r in b.items()})
assert b["llama"].est > 0 and b["llama"].p_holm < .05 and b["gemma2b"].est < 0 and b["gemma2b"].p_holm < .05

fig, axs = fk.new_figure("full", ncols=3, height="s", extra_h_in=0.62, sharey=True)
for ax, g in zip(axs, G):
    for s in ("train", "test"):
        x = st[s][st[s].generator == g].copy()
        x["kb"] = x.transition.str.split("->").str[0].astype(int)
        x = x.sort_values("kb")
        fk.band(ax, x.kb, x.effect_pp, x.lo, x.hi, model=g, split=s)
    bt, bb = b[g], sh["train"].loc[(g, "linear_b")]
    sig = "trend" if bt.p_holm < .05 else "no clear trend"
    ax.text(0.98, 0.97, f"mean {a[g]:.1f} pts per instruction\n{sig}: {bt.est:+.2f} pts/step\n[{bt.lo:+.2f}, {bt.hi:+.2f}]; train {bb.est:+.2f}".replace("-", "−"),
            transform=ax.transAxes, fontsize=5.8, color=C["muted"], va="top", ha="right")
    ax.set_title(fk.MODEL_SHORT[g], color=fk.model_color(g, text=True))
    ax.set_xticks(range(3, 10)); ax.set_xlim(2.6, 9.4); ax.set_ylim(0, 4.4)
    ax.grid(axis="y"); fk.ref_line(ax, 0, "h")
    ax.set_xlabel("Instructions before the addition, $k$")
axs[0].set_ylabel("Δ risk of the instructions\nalready there (pts)")
for i, ax in enumerate(axs):
    fk.panel_label(ax, "ABC"[i])
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=C["ink"], marker="o", ms=2.8), Line2D([], [], color=C["ink"], ls="--")],
           ["test (95% band)", "training pools"], loc="outside upper center", ncol=2)
save(fig, "increasing_k")
