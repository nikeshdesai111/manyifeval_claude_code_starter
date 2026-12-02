"""Card A panel: per-type position RMS with the between-ordering variance removed (2026-12-01 correction).
Reads results/k10_paper/test/tables/position_rms_ordercorr_placebo.csv (variant 'observed') and pos2_perm_test.csv.
Writes figures/A_position_sensitivity_sig.png and page/figures/ (same name, so the page path is unchanged).
Run: MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/fig_position_ordercorr.py
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2 as V  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

r = pd.read_csv(V.T / "position_rms_ordercorr_placebo.csv")
r = r[r.variant == "observed"].merge(V.rd("pos2_perm_test")[["generator", "type_id", "q_bh"]], on=["generator", "type_id"])
r["sig"] = r.q_bh < 0.05
fig, ax = plt.subplots(figsize=(8, 6.6), constrained_layout=True)
V.sens_plot(ax, r, "sig", "Position sensitivity by rule type (filled: permutation test BH q < 0.05; open: not)",
            "RMS change over all slot pairs, sampling and ordering noise removed (pts)")
ax.legend(loc="lower right", fontsize=8)
V.save(fig, "A_position_sensitivity_sig")
shutil.copy(V.FIG / "A_position_sensitivity_sig.png", V.PAGE / "figures" / "A_position_sensitivity_sig.png")
print("ok")
