"""Appendix Figures A1, A2 and A7 (descriptive detail behind Figures 4 and A6). Labels come from figure_registry.py.

Figure A1 (last minus middle by rule type and k). Cell colour: target's violation risk in the last slot minus its mean over
the middle slots (pts), test pools. Dot: pointwise 95% pool-bootstrap interval excludes 0 (10,000 resamples; no
multiplicity correction, descriptive). Types with 6–8 pools are noisy.
Source: results/k10_paper/test/tables/pos2_ends_type_k.csv (contrast last_mid).

Figure A7 (companion effects, every cell). For every target × companion type cell: the target's violation risk with that companion present
relative to the median companion (pts; additive model). Dot: significant after BH within the model (cells with ≥ 6
pools); dark grey: not tested (fewer than 6 pools, the same type, or never in the same prompt). Colour scale capped at ±20 pts (a few cells exceed it, up to 52 pts;
arrows on the colour bar). Source: tables/companion_additive_theta_test.csv.

Figure A2 (slot profiles at every k): target's violation risk at each slot minus its mean over all slots (pts), test pools, 95%
pool-bootstrap bands. Source: results/k10_paper/test/tables/pos2_slot_deviation.csv.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from common import C, G, fk, read, save

CMAP = plt.get_cmap(fk.T["colors"]["diverging"] if "colors" in fk.T and "diverging" in fk.T["colors"] else "RdBu_r")
CMAP = CMAP.with_extremes(bad="#BFC4CB")

# ---------------------------------------------------------------- A2
tk = read("pos2_ends_type_k.csv", "tt").query("contrast == 'last_mid'")
order = fk.type_order(tk.type_id)
ks = sorted(tk.k.unique())
vmax = float(np.ceil(np.nanmax(np.abs(tk.pp)) / 5) * 5)
fig, axs = fk.new_figure("full", ncols=3, height=2.45, extra_h_in=0.55, sharey=True)
for ax, g in zip(axs, G):
    d = tk[tk.generator == g]
    M = d.pivot(index="type_id", columns="k", values="pp").reindex(index=order, columns=ks)
    S = d.assign(s=(d.lo > 0) | (d.hi < 0)).pivot(index="type_id", columns="k", values="s").reindex(index=order, columns=ks)
    im = ax.imshow(M.values, cmap=CMAP, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    yy, xx = np.where(S.fillna(False).values.astype(bool))
    ax.scatter(xx, yy, s=2.2, color=C["ink"], lw=0)
    ax.set_xticks(range(len(ks)), ks); ax.set_xlabel("$k$")
    ax.set_title(fk.MODEL_SHORT[g], color=fk.model_color(g, text=True))
    ax.axhline(sum(t in fk.FIXED_TYPES for t in order) - 0.5, color="white", lw=1.2)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
axs[0].set_yticks(range(len(order)), [fk.short_type(t) for t in order])
cb = fig.colorbar(im, ax=list(axs), shrink=0.8, pad=0.02, aspect=30)
cb.set_label("Last − middle slots (pts)"); cb.outline.set_visible(False)
assert (tk.groupby("generator").pp.mean() > 0).all()
save(fig, "last_mid_type_k")

# ---------------------------------------------------------------- A3
th = read("companion_additive_theta_test.csv")
types = fk.type_order(set(th.target_type) | set(th.companion_type))
CAP = 20
fig, axs = fk.new_figure("full", ncols=3, height=1.55, extra_h_in=0.95, sharey=True)
for ax, g in zip(axs, G):
    d = th[th.generator == g]
    M = d[d.eligible].pivot(index="target_type", columns="companion_type", values="theta_vs_median_pp").reindex(index=types, columns=types)
    S = d[d.eligible & (d.q_bh < .05)]
    im = ax.imshow(np.ma.masked_invalid(M.values), cmap=CMAP, norm=TwoSlopeNorm(0, -CAP, CAP), aspect="equal")
    ax.scatter([types.index(c) for c in S.companion_type], [types.index(t) for t in S.target_type], s=1.6, color=C["ink"], lw=0)
    ax.set_xticks(range(len(types)), [fk.short_type(t) for t in types], rotation=90, fontsize=5.5)
    ax.set_title(f"{fk.MODEL_SHORT[g]} ({len(S)} of {int(d.eligible.sum())})", color=fk.model_color(g, text=True))
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
axs[0].set_yticks(range(len(types)), [fk.short_type(t) for t in types], fontsize=5.5); axs[0].set_ylabel("Target rule")
cb = fig.colorbar(im, ax=list(axs), shrink=0.7, pad=0.02, aspect=30, extend="both")
fig.supxlabel("Companion present", fontsize=6.5, y=0.0); cb.set_label("vs median companion (pts)"); cb.outline.set_visible(False)
save(fig, "companion_heatmaps")

# ---------------------------------------------------------------- A4
dv = read("pos2_slot_deviation.csv", "tt")
ks = sorted(dv.k.unique())
fig, axs = fk.new_figure("full", nrows=3, ncols=3, height=0.95, extra_h_in=0.7, sharey=True)
lim = max(abs(dv.lo.min()), dv.hi.max()) * 1.05
for ax, k in zip(axs.ravel(), ks):
    for g in G:
        d = dv[(dv.generator == g) & (dv.k == k)].sort_values("slot")
        fk.band(ax, d.slot, d.dev_pp, d.lo, d.hi, model=g, split="test")
    fk.ref_line(ax, 0, "h")
    ax.set_xticks(range(1, k + 1)); ax.set_xlim(0.6, k + 0.4); ax.set_ylim(-lim, lim); ax.grid(axis="y")
    ax.text(0.03, 0.95, f"$k$ = {k}", transform=ax.transAxes, va="top", fontsize=6, fontweight="bold")
for ax in axs[:, 0]:
    ax.set_ylabel("Δ risk (pts)")
for ax in axs[-1]:
    ax.set_xlabel("Slot")
fk.model_legend(fig, short=True)
save(fig, "slot_profiles")
