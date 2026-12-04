"""Per instruction type: alone versus among ten (appendix; the per-type panel moved from Figure 1).
Change in each instruction type's violation rate from alone (k = 1) to among ten instructions, same exact
instructions; filled = significant after Benjamini–Hochberg across the 45 type × model tests; open = interval includes
0 after correction (few pools for some types), not "no change". Thin lines: median over types.
Statistics: delete-one-pool jackknife-t 95% intervals over the 22 test pools (pools − 1 df); exploratory
(PRESPEC_inference_hygiene.md), replicated on the 50 training pools.
Takeaway: {pos} of 45 estimates are positive and {ns} significant; none significantly negative.

Sources: pilots/results_page_v2/tables/hyg_pertype_test.csv (table H2_k10_k1)
"""
from common import C, G, fk, read, assert_ci, type_rows, type_summary, save

H = read("hyg_pertype_test.csv"); H = H[H.table == "H2_k10_k1"]
assert_ci(H, "est_pp", "lo", "hi", "k10-k1")
H = H.assign(sig=H.q_bh < 0.05)
assert not ((H.est_pp < 0) & H.sig).any(), "a type is significantly safer among ten"
fig, ax = fk.new_figure("three_quarter", height=2.6, extra_h_in=0.55, layout="constrained")
type_rows(ax, H, "est_pp", "lo", "hi", sig="sig", xlabel="Violation change, $k$ = 1 → 10 (pts)")
pos, n, ns = type_summary(ax, H, "est_pp", "sig"); print("counts:", pos, n, ns)
ax.set_title("Per instruction type, alone → among ten")
fk.model_legend(fig, short=True, extra=fk.sig_keys("significant (BH)", "not significant"))
save(fig, "apx_k10_k1", width="three_quarter")
