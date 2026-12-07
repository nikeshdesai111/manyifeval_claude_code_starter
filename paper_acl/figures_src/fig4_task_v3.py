"""Figure 4 (proposal v3, 2026-12-07): task-instruction relationships.

A  top: equal-model mean of the real task-instruction effect (= 100% within each model) and of what the text baseline
   and the probe, both with the structure table, forecast of it, split into the context-averaged and the
   context-dependent part (whisker: synchronized 95% interval of the total captured share).
   bottom, on a DIFFERENT denominator: for each model, the share of the probe's additional advantage that is
   context-averaged (95% interval at the boundary). Observed decomposition (primary); the centring sensitivity
   analysis is in the appendix.
B  per model: share of the context-averaged advantage that disappears when both predictors receive the natural-response
   properties jointly, the further share with single-instruction compliance, and the remainder; line = 95% interval of
   the total. Corrected scaling (post hoc); the frozen outcome is reported in the caption and appendix.
Sources: paper_acl/derived/avg/tables/model_average.csv; pilots/results_page_v2/tables/explain_b2_test_tbl.csv;
pilots/results_page_v2/tables/explain_g_test_corrected_tbl.csv.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import v2
from v2 import FS, FS_S, GENS, NAME, P, PAL, af, bare, row

pass  # approved 2026-12-07: written to paper_acl/latex/figures
MA = v2.ROOT / "paper_acl/derived/avg/tables/model_average.csv"
qa = lambda comp, quantity, g="mean": row(MA, source="b2", scope=comp, quantity=quantity, generator=g)
fig = plt.figure(figsize=(af.FULL_IN, 2.5))
T = dict(fontweight="bold", color=PAL["ink"], va="center")
fig.text(0.005, 0.958, "A", fontsize=10, **T); fig.text(0.03, 0.958, "Where the task advantage lies", fontsize=9, **T)
fig.text(0.525, 0.958, "B", fontsize=10, **T); fig.text(0.55, 0.958, "What overlaps with the averaged advantage", fontsize=9, **T)

# ---------------------------------------------------------------- A top: equal-model mean, share of the real effect
a = fig.add_axes([0.125, 0.61, 0.345, 0.245])
ca, cd = 100 * qa("persistent", "share_of_signal")[0], 100 * qa("context_dependent", "share_of_signal")[0]
assert abs(ca + cd - 100) < 1e-6
a.barh(0, ca, color=PAL["gen"], height=0.62, zorder=2); a.barh(0, cd, left=ca, color=PAL["spec"], height=0.62, zorder=2)
a.text(ca / 2, 0, f"{ca:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"]); a.text(ca + cd / 2, 0, f"{cd:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"])
cap = {}
for r, p in enumerate(("B2", "H2"), start=1):
    pa, pd_ = 100 * qa("persistent", f"captured_{p}_of_total")[0], 100 * qa("context_dependent", f"captured_{p}_of_total")[0]
    e, lo, hi = (100 * v for v in qa("total", f"captured_{p}_of_total"))
    assert abs(pa + pd_ - e) < 1e-6 and pa > 0 and pd_ > 0
    a.barh(r, pa, color=PAL["gen"], height=0.62, zorder=2); a.barh(r, pd_, left=pa, color=PAL["spec"], height=0.62, zorder=2)
    a.barh(r, 100 - e, left=e, color=PAL["none"], height=0.62, zorder=2)
    a.text(pa / 2, r, f"{pa:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"])
    a.text(97, r, f"{100 - e:.0f}", ha="right", va="center", fontsize=FS_S, color=PAL["mute"])
    a.plot([lo, hi], [r + 0.43, r + 0.43], color=PAL["ink"], lw=0.9, zorder=4); a.plot([e, e], [r + 0.35, r + 0.51], color=PAL["ink"], lw=0.9, zorder=4)
    cap[p] = (pa, pd_)
assert cap["H2"][0] > cap["B2"][0] > cap["B2"][1]            # both capture mainly the context-averaged part; the probe more
a.set_xlim(0, 100); a.set_ylim(2.62, -0.42); a.set_xticks([0, 50, 100]); bare(a, guides=False); a.tick_params(axis="x", pad=1)
a.set_yticks(range(3), ["Real effect", "Text + T", "Probe + T"])
a.set_xlabel("% of each model's real effect, equal-model mean", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)

# ---------------------------------------------------------------- A bottom: per model, share of the advantage
B2T = P / "explain_b2_test_tbl.csv"
a2 = fig.add_axes([0.125, 0.135, 0.345, 0.225])
for r, g in enumerate(GENS):
    e, lo, hi = (100 * v for v in row(B2T, generator=g, component="persistent", quantity="share_of_edge"))
    assert lo > 50 or g == "llama"
    a2.barh(r, e, color=PAL["gen"], height=0.62, zorder=2); a2.barh(r, 100 - e, left=e, color=PAL["spec"], height=0.62, zorder=2)
    a2.plot([lo, hi], [r, r], color=PAL["ink"], lw=1.0, zorder=4)
    for x in (lo, hi):
        a2.plot([x, x], [r - 0.16, r + 0.16], color=PAL["ink"], lw=1.0, zorder=4)
    a2.text(min(lo, e) / 2, r, f"{e:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"])
a2.set_xlim(0, 100); a2.set_ylim(2.5, -0.5); a2.set_xticks([0, 50, 100]); bare(a2, guides=False); a2.tick_params(axis="x", pad=1)
a2.set_yticks(range(3), [NAME[g] for g in GENS])
a2.set_xlabel("% of the probe's additional advantage, each model", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
fig.legend([Rectangle((0, 0), 1, 1, fc=PAL[k]) for k in ("gen", "spec", "none")], ["context-averaged", "context-dependent", "not captured"], loc="center left",
           bbox_to_anchor=(0.03, 0.895), ncol=3, frameon=False, fontsize=FS_S, handlelength=0.9, handletextpad=0.35, columnspacing=0.9, borderaxespad=0)

# ---------------------------------------------------------------- B: sequential behavioural references, per model
G = P / "explain_g_test_corrected_tbl.csv"
b = fig.add_axes([0.63, 0.135, 0.345, 0.62])
for r, g in enumerate(GENS):
    nat = 100 * row(G, generator=g, component="persistent", block="L+F+N", quantity="share_of_edge")[0]
    inc = 100 * row(G, generator=g, component="persistent", block="S_beyond_other_three", quantity="share_of_edge_increment")[0]
    al, lo, hi = (100 * v for v in row(G, generator=g, component="persistent", block="L+F+N+S", quantity="share_of_edge"))
    assert abs(nat + inc - al) < 0.6 and inc > 0 and lo > 0, (g, nat, inc, al)
    b.barh(r, nat, color=PAL["natural"], height=0.62, zorder=2); b.barh(r, inc, left=nat, color=PAL["incr"], height=0.62, zorder=2)
    b.barh(r, 100 - al, left=al, color=PAL["none"], height=0.62, zorder=2)
    b.text(nat / 2, r, f"{nat:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"])
    b.text(nat + inc / 2, r, f"{inc:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["ink"])
    b.text((al + 100) / 2, r, f"{100 - al:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["mute"])
    yy = r + 0.44
    b.plot([lo, min(hi, 100)], [yy, yy], color=PAL["ink"], lw=1.0, zorder=4); b.plot([al, al], [yy - 0.09, yy + 0.09], color=PAL["ink"], lw=1.0, zorder=4)
    assert hi <= 100.5, (g, hi)
b.set_xlim(0, 100); b.set_ylim(2.75, -0.5); b.set_xticks([0, 50, 100]); bare(b, guides=False); b.tick_params(axis="x", pad=1)
b.set_yticks(range(3), [NAME[g] for g in GENS])
b.set_xlabel("% of context-averaged advantage", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
b.legend([Rectangle((0, 0), 1, 1, fc=PAL[k]) for k in ("natural", "incr", "none")], ["natural responses", "+ compliance alone", "remaining"], loc="lower left",
         bbox_to_anchor=(-0.22, 1.03), ncol=3, frameon=False, fontsize=FS_S, handlelength=0.9, handletextpad=0.35, columnspacing=0.8, borderaxespad=0)
v2.save(fig, "fig4_task_main")
