"""Results page v2 (Nicky's 2026-11-29 15:00 ET notes): trims and extends cards A-D of the K10 observed-effects page.

Inputs: results/k10_paper/test/tables/*.csv (saved TEST tables, read-only) and the exported live page
artifacts_export/results_page/index.html (everything outside cards A-D is kept verbatim).
Outputs (this folder): figures/*.png, tables/*.csv (derived, exploratory), page/index.html + page/figures/.
Exploratory additions (not in the frozen TEST prespec): companion-pair BH-FDR list, task distribution summary,
append former-last split. Significance for companion/task per-type RMS uses the saved pool-bootstrap interval of the
noise-corrected squared effect (lower bound > 0); no permutation test was saved for those two factors.
Run: MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src python3 pilots/results_page_v2/build_v2.py
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

os.environ.setdefault("MIFE_K10_GENS", "llama,gemma2b,gemma9b")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from mife.k10paper.ev import build_html as B  # noqa: E402
from mife.k10paper.ev.common import GEN_LABEL, short_type  # noqa: E402
from mife.k10paper.ev.figures import BASE, COL, GRID, INK2, MUTED  # noqa: E402
from mife.k10paper.ev.matches import FIXED_TYPES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results/k10_paper/test/tables"
OLDFIG = ROOT / "results/k10_paper/test/figures"
SRC_PAGE = ROOT / "artifacts_export/results_page/index.html"
HERE = Path(__file__).resolve().parent
FIG, TAB, PAGE = HERE / "figures", HERE / "tables", HERE / "page"
G = ("llama", "gemma2b", "gemma9b")
GS = B.GS
for d in (FIG, TAB, PAGE / "figures"):
    d.mkdir(parents=True, exist_ok=True)


def rd(n):
    return pd.read_csv(T / f"{n}.csv")


def types_of(df):
    ts = sorted(df.type_id.unique())
    return [t for t in ts if t in FIXED_TYPES] + [t for t in ts if t not in FIXED_TYPES]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def pstr(p):
    return "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}"


# ---------------------------------------------------------------- shared: per-type sensitivity dot plot
def sens_plot(ax, rms, sigcol, title, xlabel):
    types = types_of(rms)
    y = np.arange(len(types))
    for i, g in enumerate(G):
        s = rms[rms.generator == g].set_index("type_id").reindex(types)
        sig = s[sigcol].astype(bool).values
        off = (i - 1) * 0.26
        ax.errorbar(s.rms_pp, y + off, xerr=[s.rms_pp - s.rms_lo, s.rms_hi - s.rms_pp], fmt="none", ecolor=COL[g], elinewidth=1.3)
        ax.scatter(s.rms_pp[sig], (y + off)[sig], s=30, color=COL[g], zorder=3, label=GEN_LABEL[g])
        ax.scatter(s.rms_pp[~sig], (y + off)[~sig], s=30, facecolor="white", edgecolor=COL[g], zorder=3)
    ax.set_yticks(y, [short_type(t) for t in types])
    ax.invert_yaxis()
    ax.axhline(sum(t in FIXED_TYPES for t in types) - 0.5, color="#0b0b0b", lw=1.2)
    ax.set_xlim(left=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# ---------------------------------------------------------------- A: position

def last_mid_heat():
    """Heatmaps of last − middle by rule type x k (TEST, pos2_ends_type_k.csv); bold = 95% interval excludes 0."""
    d = rd("pos2_ends_type_k")
    d = d[d.contrast == "last_mid"].copy()
    d["sig"] = (d.lo > 0).astype(int) - (d.hi < 0).astype(int)
    types = types_of(d)
    ks = sorted(d.k.unique())
    summ = []
    for g in G:
        for t in types:
            x = d[(d.generator == g) & (d.type_id == t)]
            summ.append(dict(generator=g, type_id=t, mean_pp=x.pp.mean(), k_sig_pos=int((x.sig > 0).sum()),
                             k_sig_neg=int((x.sig < 0).sum()), n_k=len(x)))
    S = pd.DataFrame(summ)
    S["class"] = np.where(S.k_sig_pos >= 5, "riskier last", np.where(S.k_sig_neg >= 5, "safer last", "mixed / none"))
    S.to_csv(TAB / "A_last_mid_by_type_summary.csv", index=False)
    vmax = 15
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.4), constrained_layout=True)
    for ax, g in zip(axs, G):
        x = d[d.generator == g]
        V = x.pivot(index="type_id", columns="k", values="pp").reindex(index=types, columns=ks)
        Z = x.pivot(index="type_id", columns="k", values="sig").reindex(index=types, columns=ks)
        mean = V.mean(axis=1)
        M = np.column_stack([V.values, mean.values])
        im = ax.imshow(np.clip(M, -vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    continue
                sig = j < len(ks) and Z.values[i, j] != 0
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.6,
                        color="white" if abs(v) > 0.6 * vmax else ("#111" if (sig or j == len(ks)) else "#8a8a8a"),
                        fontweight="bold" if (sig or j == len(ks)) else "normal")
        ax.axvline(len(ks) - 0.5, color="white", lw=4)
        ax.axhline(sum(t in FIXED_TYPES for t in types) - 0.5, color="#0b0b0b", lw=1.4)
        ax.set_xticks(range(len(ks) + 1), [f"k={k}" for k in ks] + ["mean"], rotation=90, fontsize=8.5)
        ax.set_yticks(range(len(types)), [short_type(t) for t in types] if g == G[0] else [""] * len(types), fontsize=9)
        ax.set_title(f"last − middle, {GEN_LABEL[g]}", loc="left", fontsize=10.5)
    cb = fig.colorbar(im, ax=axs, shrink=0.75, pad=0.01)
    cb.set_label("pts (positive = riskier when last)")
    save(fig, "A_last_mid_type_k_heat")
    return S

def position():
    rms = rd("eval2_position_rms_by_type").merge(rd("pos2_perm_test")[["generator", "type_id", "q_bh"]], on=["generator", "type_id"])
    rms["sig"] = rms.q_bh < 0.05
    fig, ax = plt.subplots(figsize=(8, 6.6), constrained_layout=True)
    sens_plot(ax, rms, "sig", "Position sensitivity by rule type (filled: permutation test BH q < 0.05; open: not)",
              "noise-adjusted RMS change over all slot pairs (pts)")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "A_position_sensitivity_sig")
    shutil.copy(OLDFIG / "pos2_ends.png", FIG / "A_pos2_ends.png")

    K2, SP, PT = rd("pos2_ends_by_k"), rd("sig_position_pooled"), rd("pos2_perm_test")
    LM = {sp: pd.read_csv(TAB / f"sig_position_last_mid_{sp}.csv") for sp in ("train", "test")}
    HK = pd.read_csv(TAB / "A_last_mid_by_k_holm.csv")

    def pfmt(p):
        return "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}"

    def lmcell(sp, g, cn):
        x = LM[sp][(LM[sp].generator == g) & (LM[sp].contrast == cn)].iloc[0]
        return B.ci(x.pp, x.lo, x.hi, d=2) + f'<br><span class="iv">{pfmt(x.p_holm)}; {int(x.pools_positive)}/{int(x.pools)} pools &gt; 0</span>'
    head_rows = [["<b>last − middle</b><br>test, 22 pools"] + [lmcell("test", g, "last_mid") for g in G],
                 ["last − middle<br>train, 50 pools"] + [lmcell("train", g, "last_mid") for g in G],
                 ["first − middle<br>test"] + [lmcell("test", g, "first_mid") for g in G],
                 ["first − middle<br>train"] + [lmcell("train", g, "first_mid") for g in G]]
    headtab = B.table(["Pooled over k = 3–10"] + [GS[g] for g in G], head_rows)
    lab = {"ends_mid": "ends − middle (k = 3–10)", "last_others": "last − mean of all other slots (k = 2–10)",
           "last_prev": "last − second-to-last (k = 2–10)"}
    rows = []
    for cn in lab:
        row = [lab[cn]]
        for g in G:
            x = SP[(SP.generator == g) & (SP.contrast == cn)].iloc[0]
            row.append(B.ci(x.pp, x.lo, x.hi, d=2) + f' <span class="iv">{pstr(x.p_holm)}; {int(x.pools_positive)}/{int(x.pools)} pools &gt; 0</span>')
        rows.append(row)
    pooled = B.table(["Other contrasts, test, pooled over k"] + [GS[g] for g in G], rows)
    CN = [("last_mid", "last − middle"), ("ends_mid", "ends − middle"), ("last_others", "last − all others"),
          ("last_prev", "last − second-to-last")]
    cnt = []
    for cn, l in CN:
        row = [l]
        for g in G:
            s_ = K2[(K2.generator == g) & (K2.contrast == cn)]
            row.append(f"{int((s_.lo > 0).sum())} of {len(s_)}")
        cnt.append(row)
    cnttab = B.table(["Test: k values with interval above 0"] + [GS[g] for g in G], cnt)
    per = ""
    for g in G:
        pr = []
        for k in range(2, 11):
            row = [k]
            for cn, _ in CN:
                x = K2[(K2.generator == g) & (K2.contrast == cn) & (K2.k == k)]
                row.append(B.ci(x.pp.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) if len(x) else "–")
            pr.append(row)
        per += f"<h4>{B.GL[g]}</h4>" + B.table(["k"] + [l + " (pts)" for _, l in CN], pr)
    prms = rd("eval2_position_rms_by_type")
    perm = []
    for t in types_of(PT):
        row = [f"<code>{B.short(t)}</code>"]
        for g in G:
            x = PT[(PT.generator == g) & (PT.type_id == t)].iloc[0]
            rr = prms[(prms.generator == g) & (prms.type_id == t)].iloc[0]
            row.append(f'<span class="{"sig" if x.q_bh < 0.05 else "ns"}">{rr.rms_pp:.1f}</span> <span class="iv">p={x.p_perm:.3f}, q={x.q_bh:.3f}</span>')
        perm.append(row)
    permtab = B.table(["Rule type"] + [f"{GS[g]}: RMS (pts), perm. p, BH q" for g in G], perm)
    nsig = {g: int((PT[PT.generator == g].q_bh < 0.05).sum()) for g in G}
    ns_types = {g: [B.short(t) for t in PT[(PT.generator == g) & (PT.q_bh >= 0.05)].type_id] for g in G}

    HS = last_mid_heat()

    def cls(g, c):
        x = HS[(HS.generator == g) & (HS["class"] == c)].sort_values("mean_pp", ascending=c != "riskier last")
        return [f"{B.short(t)} ({m:+.1f})" for t, m in zip(x.type_id, x.mean_pp)]
    shared = [t for t in types_of(HS) if all(((HS.generator == g) & (HS.type_id == t) & (HS["class"] == "riskier last")).any() for g in G)]
    heat_say = ('<div class="say"><b>No: it is broad, with a few rule types pulling the other way.</b> Counting a type as '
                '"riskier last" when last − middle is significantly positive at 5 or more of the 8 values of k: '
                + "; ".join(f"{GS[g]} {len(cls(g, 'riskier last'))} of 15 types" for g in G)
                + '. Riskier last in all three models (mean over k, Llama / Gemma-2B / Gemma-9B): ' + ", ".join(f"<code>{B.short(t)}</code> " + " / ".join(f"{HS[(HS.generator == g) & (HS.type_id == t)].mean_pp.iloc[0]:+.1f}" for g in G) for t in shared) + '. '
                'Significantly <i>safer</i> last (5+ of 8 k; mean over k in brackets): ' + "; ".join(f"{GS[g]}: {', '.join(cls(g, 'safer last')) or 'none'}" for g in G)
                + '. The mean over k is positive for ' + " / ".join(f"{int((HS[HS.generator == g].mean_pp > 0).sum())}" for g in G)
                + ' of 15 types. Averaging the types with equal weight, the effect stays positive after dropping the largest one, '
                '<code>capital word frequency</code> (' + " / ".join(f"{HS[(HS.generator == g) & (HS.type_id != 'change_case:capital_word_frequency')].mean_pp.mean():+.1f}" for g in G)
                + ' pts), and after dropping the two largest (' + " / ".join(f"{HS[HS.generator == g].sort_values('mean_pp').iloc[:-2].mean_pp.mean():+.1f}" for g in G)
                + ' pts). So the average last-slot penalty is not one rule type; it is spread across most types, and it holds even though '
                '<code>quotation</code> (both Gemmas) and <code>title</code> (Llama) work strongly against it. <code>quotation</code> '
                'is the clearest model-specific type: riskier last for Llama, much safer last for both Gemmas.</div>')

    def lm(sp, g, cn="last_mid", c="pp"):
        return LM[sp][(LM[sp].generator == g) & (LM[sp].contrast == cn)][c].iloc[0]
    say = ('<div class="say"><b>Main finding: the last rule in the list is the riskiest, in every model.</b> Averaged over k = 3–10, '
           'a rule placed last is more likely to be broken than the same rule in the middle slots by '
           + " / ".join(f"{lm('test', g):+.1f}" for g in G) + ' pts on the test groups (Llama / Gemma-2B / Gemma-9B; '
           'sign-flip permutation test on the pools, Holm-adjusted across models: ' + ", ".join(pfmt(lm('test', g, c='p_holm')) for g in G)
           + '). The same holds on the 50 training groups (' + " / ".join(f"{lm('train', g):+.1f}" for g in G)
           + ' pts, ' + ", ".join(pfmt(lm('train', g, c='p_holm')) for g in G) + '), and at every single k from 3 to 10 in all '
           f'three models (24 of 24 intervals above zero; after Holm correction across all 24, the largest p is {HK.p_holm_24.max():.3f}). '
           '<b>The first slot is model-specific:</b> riskier than the middle for Llama and Gemma-9B, slightly safer for Gemma-2B '
           f"(test {lm('test', 'gemma2b', 'first_mid'):+.2f}, {pfmt(lm('test', 'gemma2b', 'first_mid', 'p_holm'))}; train not significant). "
           'So "the ends are riskier" is true on average, but only the last-slot part is general. <b>Size:</b> 1–2 pts overall; '
           'per rule type, position effects are much larger (RMS 5–30 pts) and can flip direction between models (below).</div>')
    how = ('<div class="say"><b>How the test works.</b> Each test pool gives one number: last − middle, averaged over k. If position '
           'did not matter, each pool\'s number would be equally likely to be positive or negative. We flip the signs of the pool '
           'values at random 100,000 times and count how often the average is at least as large as the observed one; that '
           'fraction is the p-value. It needs no distributional assumption and treats the pool, the unit held out, as independent, '
           'not the prompts inside it. The 95% interval comes from resampling the pools (10,000 draws). Contrast chosen after the '
           'test results were seen; the training-group run, which agrees, shows the choice does not depend on the test set.</div>')
    defn = ('<p class="note"><b>Definitions.</b> For a rule list of length k: last = slot k; middle = the average of slots 2 to k−1 '
            '(the first and the last slot are both excluded); first = slot 1. Each slot\'s risk averages the orders that put the '
            'target rule there, so the same rule, task and companions are compared. Needs k ≥ 3.</p>')
    shutil.copy(OLDFIG / "e2_posA_slot_curves.png", FIG / "A_slot_curves.png")
    curves = B.fig("A_slot_curves", "Violation risk at every slot, k = 2–10, for each model (95% pool-bootstrap intervals). The "
                   "last point is above the middle points in every panel from k = 3 on; the first point is high for Gemma-9B and, at larger k, Llama, "
                   "but not for Gemma-2B. Each panel's footnote is last − first; the main test below is last − middle.")
    body = ('<div class="keybox"><div class="keylabel">Main finding</div>' + curves + say + headtab + defn + '</div>' + how
            + "<h3>Is last − middle driven by a few rule types?</h3>" + heat_say
            + B.fig("A_last_mid_type_k_heat", "last − middle by rule type and k, per model (test). Bold: 95% pool-bootstrap interval excludes zero; grey: not significant. Last column: mean over k. Colours clipped at ±15 pts; numbers are exact.")
            + B.fig("A_pos2_ends", "A: ends − middle by k for each model. B–D: which end, per model (first − middle dashed, last − middle solid). 95% pool-bootstrap intervals.")
            + "<h3>By k, per model (test)</h3><p class=\"note\">Pointwise 95% pool-bootstrap intervals; coloured = interval excludes zero. "
              "Middle = slots 2 to k−1 (k ≥ 3). All others = every slot except the last, averaged. Second-to-last = slot k−1.</p>"
            + cnttab + per
            + "<h3>Other end contrasts</h3><p class=\"note\">Also significant in all three models, but each mixes the shared last-slot effect "
              "with something model-specific: ends − middle includes the first slot; last − all others counts the risky first slot among "
              "the others (weakest for Gemma-9B); last − second-to-last is inflated by a dip just before the last slot (Gemma-9B at k = 10: "
              "slot 9 is 2.4 pts below its k average).</p>" + pooled
            + "<h3>Which rule types does position move?</h3>"
            + '<div class="keybox"><div class="keylabel">Main finding</div>'
            + B.fig("A_position_sensitivity_sig", "Position sensitivity by rule type: noise-adjusted RMS change over all slot pairs (95% interval). Filled: a real position effect (permutation test, Benjamini–Hochberg q &lt; 0.05); open: not significant.")
            + f'<p class="note">Permutation test per rule type and model: slot labels are shuffled among each context\'s prompts 1,000 times and the between-slot variance recomputed; q = Benjamini–Hochberg across all {len(PT)} tests. '
              f'Significant: {", ".join(f"{GS[g]} {nsig[g]} of 15" for g in G)}. Not significant: '
              + "; ".join(f"{GS[g]}: {', '.join(ns_types[g])}" for g in G) + ".</p></div>"
            + permtab + last_slot_section() + why_section())
    return B.factor("A", "Position: move the target rule, keep everything else",
                    "Task, k, the exact target rule, the exact set of companion rules.",
                    "Only the order. Risk at slot j averages the orders that put the target in slot j, so where the other rules sit is balanced.",
                    "337,260 contexts (task × subset × target), k = 2–10; 4,561,920 slot-pair contrasts.",
                    "Last − middle (main contrast; pooled test on test and train, and by k); first − middle and the other end contrasts; which rule types are position-sensitive.",
                    body)



def last_slot_section():
    """Bottom of card A: do probes predict the last-slot shift? (exploratory; PRESPEC_last_slot_shift.md)."""
    R = {sp: pd.read_csv(TAB / f"last_slot_shift_{sp}.csv") for sp in ("test", "train")}
    lab = {"#1": "#1 B1 → H1", "#2": "#2 B2 → H2", "#3": "#3 B2 → A2", "#4": "#4 H2 → A2", "#5": "#5 B1 → B1+H",
           "#6": "#6 B2 → B2+H", "#7": "#7 B2 → B2+A", "#8": "#8 B2+H → B2+H+A"}

    def x(sp, g, c):
        return R[sp][(R[sp].generator == g) & (R[sp].comparison == c)].iloc[0]
    rows = []
    for c in lab:
        row = [f"<b>{lab[c]}</b>" if c in ("#1", "#2", "#3", "#4") else lab[c]]
        for g in G:
            a, b = x("test", g, c), x("train", g, c)
            row.append(B.ci(a.dmse_x1e3, a.lo_x1e3, a.hi_x1e3, d=2)
                       + f'<br><span class="iv">train </span>' + B.ci(b.dmse_x1e3, b.lo_x1e3, b.hi_x1e3, d=2))
        rows.append(row)
    tab = B.table(["Comparison"] + [f"{GS[g]}: Δ-MSE ×10⁻³ (test; train below)" for g in G], rows, "e2")

    def sig(sp, c, sign):
        return [GS[g] for g in G if (x(sp, g, c).lo_x1e3 > 0 if sign > 0 else x(sp, g, c).hi_x1e3 < 0)]

    def both(c, sign):
        return [m for m in sig("test", c, sign) if m in sig("train", c, sign)]
    obs = " / ".join(f"{x('test', g, '#1').obs_shift_pp:+.1f}" for g in G)
    say = ('<div class="say"><b>Yes for the hidden-state probe, in every model; attention only for Gemma-9B.</b> '
           f'The observed last-slot shift these predictors try to track is {obs} pts on test (Llama / Gemma-2B / Gemma-9B; '
           'the same numbers as the main finding above). '
           f'H2 predicts the shift better than B2 (#2) in {", ".join(both("#2", 1))} on both test and train, and adding the hidden '
           f'state to B2 (#6) helps in {", ".join(both("#6", 1))} on both. The attention probe beats B2 (#3) only for '
           f'{", ".join(both("#3", 1)) or "no model"} on both splits, and against H2 (#4) it is worse for {", ".join(both("#4", -1))} '
           'on both splits (not different for Gemma-9B). This is the same pattern as Evaluation 2 for position as a whole, now on the '
           'one shift we call the main position finding. No comparison is significant in opposite directions on train and test; the '
           'only primary result that is significant on one split and not the other is Gemma-2B B2 → A2 (train +0.42, test n.s.).</div>')
    note = ('<p class="note">For each context (pool, task, rule subset, target rule; k = 3–10): shift = risk with the target last − '
            'mean risk in slots 2 to k−1, observed and from each predictor\'s predictions. Δ-MSE = comparator\'s mean squared error '
            'of the predicted shift minus the candidate\'s (×10⁻³); positive = candidate tracks the shift better. Equal weight per k, '
            'then pool, task, context; paired pool bootstrap (22 test / 50 train pools, 10,000 draws). Test uses the frozen refits; '
            'train uses out-of-fold predictions. Green = significantly better, red = significantly worse. Exploratory: written down '
            'and hashed before it was run (<code>pilots/results_page_v2/PRESPEC_last_slot_shift.md</code>), logged in '
            '<code>CHANGES.md</code>.</p>')
    css = "<style>table.e2 td.n{white-space:normal;min-width:190px}table.e2 .pos{color:var(--ok)}table.e2 td .neg{color:#dc2626}</style>"
    return css + "<h3>Do the probes predict the last-slot shift better than the baselines?</h3>" + say + tab + note


def why_section():
    """Bottom of card A: why the hidden-state probe beats the baseline on position (tests a, b, b + risk control)."""
    Dc = {sp: pd.read_csv(TAB / f"position_decomposition_{sp}_printed.csv") for sp in ("test", "train")}
    Rc = {sp: pd.read_csv(TAB / f"position_risk_control_{sp}_printed.csv") for sp in ("test", "train")}

    def dv(sp, g, version, subset, metric):
        x = Dc[sp]
        return x[(x.generator == g) & (x.version == version) & (x.subset == subset) & (x.comparison == "#2") & (x.metric == metric)].iloc[0]

    def rv(sp, g, version, metric, c="#2"):
        x = Rc[sp]
        return x[(x.generator == g) & (x.version == version) & (x.comparison == c) & (x.metric == metric)].iloc[0]

    def cell(a, b, d=1, unit=""):
        return (B.ci(a.est, a.lo, a.hi, d=d) + unit + f'<br><span class="iv">train </span>' + B.ci(b.est, b.lo, b.hi, d=d) + unit)
    rows = [
        ["(a) Error cut on pairs <b>with</b> the last slot"] + [cell(dv("test", g, "raw", "last", "pct_error_reduction"), dv("train", g, "raw", "last", "pct_error_reduction"), unit="%") for g in G],
        ["(a) Error cut on pairs <b>without</b> the last slot"] + [cell(dv("test", g, "raw", "other", "pct_error_reduction"), dv("train", g, "raw", "other", "pct_error_reduction"), unit="%") for g in G],
        ["(b) Correlation gain, after removing each rule type's usual shift"] + [cell(rv("test", g, "type", "corr_diff"), rv("train", g, "type", "corr_diff"), d=2) for g in G],
        ["(b) Same, comparing only prompts of similar risk"] + [cell(rv("test", g, "type_risk", "corr_diff"), rv("train", g, "type_risk", "corr_diff"), d=2) for g in G],
    ]
    tab = B.table(["H2 vs B2 (test; train below)"] + [GS[g] for g in G], rows, "e2 why")
    cc = [["Baseline B2: correlation, type removed → also risk"] + [f'{rv("test", g, "type", "corr_comparator").est:.2f} → {rv("test", g, "type_risk", "corr_comparator").est:.2f}' for g in G],
          ["Probe H2: correlation, type removed → also risk"] + [f'{rv("test", g, "type", "corr_candidate").est:.2f} → {rv("test", g, "type_risk", "corr_candidate").est:.2f}' for g in G]]
    ctab = B.table(["How well predicted shifts follow observed shifts (test)"] + [GS[g] for g in G], cc)
    say = ('<div class="say"><b>Why does the hidden-state probe beat the baseline on position?</b> Three checks, all pre-specified '
           'before they were run. <b>(a) It is not the last slot:</b> the probe cuts the baseline\'s error by about the same amount on '
           'slot pairs that involve the last slot as on pairs that don\'t. <b>(b) It knows prompt-specific position effects:</b> after '
           'removing each rule type\'s usual shift, the probe\'s predicted shifts still follow the observed ones better than the '
           'baseline\'s. <b>And this is not just knowing how risky the rule is:</b> comparing only prompts where the rule is similarly '
           'risky, the probe\'s advantage stays as large or grows (' + " / ".join(f"{rv('test', g, 'type_risk', 'corr_diff').est:+.2f}" for g in G)
           + ' correlation, Llama / Gemma-2B / Gemma-9B, all intervals above 0, same on train). Under that control the baseline\'s '
           'correlation nearly vanishes (' + " / ".join(f"{rv('test', g, 'type_risk', 'corr_comparator').est:.2f}" for g in G)
           + '), so what the baseline knew about position was mostly risk level; the probe keeps ' + " / ".join(f"{rv('test', g, 'type_risk', 'corr_candidate').est:.2f}" for g in G)
           + '. <b>Reading:</b> before generating, the model\'s hidden state carries information about how a specific rule in a '
           'specific prompt will react to where it is placed, beyond the rule\'s type and beyond its risk level.</div>')
    note = ('<p class="note">Evaluation 2 position pairs (k ≥ 3), probe H2 vs baseline B2. Error cut = % reduction of the baseline\'s '
            'mean squared error of predicted vs observed shifts. Correlation gain = probe\'s minus baseline\'s correlation between '
            'predicted and observed shifts after removing each rule type\'s average shift for that k and slot pair, and in the last row '
            'also the average within tenths of the prompt\'s observed risk (6–8 bins after ties at zero; the same for every predictor). '
            'Coarse bins can leave some risk-level information; a probe that only knew risk levels would lose about half its gain '
            '(synthetic check), whereas here the gain does not drop. Attention probe: under the risk control it is no better than the '
            'hidden-state probe for Llama and Gemma-2B and slightly better for Gemma-9B. Exploratory; specs '
            '<code>PRESPEC_position_decomposition.md</code> and <code>PRESPEC_position_risk_control.md</code>, logged in '
            '<code>CHANGES.md</code>.</p>')
    css = ("<style>table.why td:first-child{white-space:normal;min-width:170px;max-width:240px}"
           "table.why td.n{min-width:130px}</style>")
    return (css + '<div class="keybox"><div class="keylabel">Main finding</div><h3>Why do probes beat baselines on position?</h3>'
            + say + tab + ctab + note + '</div>')

# ---------------------------------------------------------------- B: append

def subset_append_section():
    """Card B robustness: subset append (position-balanced, middle slots), every step in TRAIN and TEST."""
    C = pd.read_csv(TAB / "subset_append_curve.csv")
    S = pd.read_csv(TAB / "subset_append_slopes.csv")
    M = C[C.version == "middle_slots"].copy()
    M["kb"] = M.transition.str.split("->").str[0].astype(int)
    trs = [f"{k}->{k + 1}" for k in range(3, 10)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True, constrained_layout=True)
    for ax, g in zip(axs, G):
        for sp, ls, al in (("test", "-", 0.15), ("train", "--", 0.08)):
            x = M[(M.generator == g) & (M.split == sp)].sort_values("kb")
            xi = [trs.index(t) for t in x.transition]
            ax.plot(xi, x.effect_pp, ls=ls, marker="o", ms=4, color=COL[g], lw=2.2 if sp == "test" else 1.6, label=sp)
            ax.fill_between(xi, x.lo, x.hi, color=COL[g], alpha=al, lw=0)
        ax.axhline(0, color=BASE, lw=1)
        ax.set_xticks(range(len(trs)), [t.replace("->", "→") for t in trs])
        ax.set_title(GEN_LABEL[g], loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axs[0].set_ylabel("Δ violation risk, rule in a middle slot (pts)")
    axs[0].legend(fontsize=8, loc="lower left")
    save(fig, "B_subset_curve")
    qs = [("overall_slope_1to10", "overall, 3→4 … 9→10"), ("early_slope_2to6", "early, 3→4 … 5→6"),
          ("late_slope_5to9", "late, 5→6 … 8→9")]

    def q(sp, g, qq, c="pp_per_step"):
        x = S[(S.version == "middle_slots") & (S.split == sp) & (S.generator == g) & (S.quantity == qq)]
        return x[c].iloc[0]
    rows = []
    for qq, l in qs:
        row = [l]
        for g in G:
            row.append(B.ci(q("test", g, qq), q("test", g, qq, "lo"), q("test", g, qq, "hi"), d=2)
                       + f' <span class="iv">{pstr(q("test", g, qq, "p_boot"))}</span><br><span class="iv">train </span>'
                       + B.ci(q("train", g, qq), q("train", g, qq, "lo"), q("train", g, qq, "hi"), d=2)
                       + f' <span class="iv">{pstr(q("train", g, qq, "p_boot"))}</span>')
        rows.append(row)
    tab = B.table(["Change in per-rule cost per step (pts), subset append, middle slots"] + [f"{GS[g]} (test; train below)" for g in G], rows, "e2 why")

    def e(sp, g, t):
        return M[(M.split == sp) & (M.generator == g) & (M.transition == t)].effect_pp.iloc[0]
    say = ('<div class="say"><b>Train confirms it at every step.</b> This check compares whole rule sets (k rules vs the same rules plus one), '
           'averaging each rule\'s risk only over orderings that put it in a middle slot, so no end effect enters and every step from 3 → 4 to '
           f'9 → 10 exists in both splits. Every one of the {len(M)} step × model × split intervals is above zero. Shapes: <b>Llama</b> keeps '
           f'growing (test {e("test", "llama", "3->4"):+.1f} → {e("test", "llama", "9->10"):+.1f} pts; overall slope '
           f'{q("test", "llama", "overall_slope_1to10"):+.2f}, train {q("train", "llama", "overall_slope_1to10"):+.2f}, both {pstr(q("train", "llama", "overall_slope_1to10", "p_boot"))}), '
           'rising faster early than late but still rising late. <b>Gemma-2B</b>\'s per-rule cost shrinks at higher k (test '
           f'{e("test", "gemma2b", "3->4"):+.1f} → {e("test", "gemma2b", "9->10"):+.1f}; slope {q("test", "gemma2b", "overall_slope_1to10"):+.2f}, '
           f'train {q("train", "gemma2b", "overall_slope_1to10"):+.2f}, both significant). <b>Gemma-9B</b> is roughly constant on test '
           f'(slope {q("test", "gemma9b", "overall_slope_1to10"):+.2f}, n.s.) and declines slightly on train ({q("train", "gemma9b", "overall_slope_1to10"):+.2f}, '
           f'{pstr(q("train", "gemma9b", "overall_slope_1to10", "p_boot"))}). These match the strict clean curve above: growing cost for Llama, constant-to-'
           'shrinking cost for the Gemmas, and no early rise followed by a plateau in any model.</div>')
    note = ('<p class="note">Subset append: for each pool, task and rule set S, a rule\'s risk is averaged over all prompts with exactly those rules '
            'whose ordering puts it in slots 2 … k−1 (orderings are balanced, so this is position-matched); shift = risk with S plus one rule − '
            'risk with S, for every rule in S. Equal weight per pool, task and set pair; 22 test / 50 train pools, 10,000 bootstrap draws. '
            'An all-orderings version (in the tables) agrees but includes a small artificial early rise from diluted end effects. Exploratory '
            'robustness check; spec <code>PRESPEC_subset_append.md</code>.</p>')
    return '<h3>Second measure: every step including 9 → 10, test and train</h3>' + say + B.fig("B_subset_curve", "Subset append, middle slots: change in a rule\'s violation risk when one rule is added to its set, test (solid) and train (dashed), 95% bands.") + tab + note


def append():
    """Card B (v2, 2026-11-29): clean load curve (rest = retained rules other than the former-last), former-last rule,
    slopes; probes vs baselines. Inputs: tables parsed from the Mac run of append_decomposition.py (TEST + TRAIN)."""
    Cv = {sp: pd.read_csv(TAB / f"append_curve_{sp}.csv") for sp in ("test", "train")}
    Sl = {sp: pd.read_csv(TAB / f"append_slopes_{sp}.csv") for sp in ("test", "train")}
    Pr = {sp: pd.read_csv(TAB / f"append_probe_{sp}_printed.csv") for sp in ("test", "train")}
    trs = [f"{k}->{k + 1}" for k in range(1, 9)]
    C = Cv["test"]

    # figure: per model, rest (solid + band), former-last (dashed), all retained (dotted grey)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True, constrained_layout=True)
    X = {t: i for i, t in enumerate(trs)}
    for ax, g in zip(axs, G):
        for sub, sty in (("all", dict(color="#9a9a9a", ls=":", lw=1.6, label="all rules already there (old curve)")),
                         ("former_last", dict(color="#c2410c", ls="--", lw=1.8, label="the rule that was last")),
                         ("rest", dict(color=COL[g], ls="-", lw=2.4, label="the other rules (clean load curve)"))):
            x = C[(C.generator == g) & (C.subset == sub)].copy()
            x["i"] = x.transition.map(X)
            x = x.sort_values("i")
            ax.plot(x.i, x.effect_pp, marker="o", ms=4, **sty)
            if sub != "all":
                ax.fill_between(x.i, x.lo, x.hi, color=sty["color"], alpha=0.14 if sub == "rest" else 0.08, lw=0)
        ax.axhline(0, color=BASE, lw=1)
        ax.set_xticks(range(len(trs)), [t.replace("->", "→") for t in trs])
        ax.set_title(GEN_LABEL[g], loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axs[0].set_ylabel("Δ violation risk of rules already there (pts)")
    axs[0].legend(fontsize=7.6, loc="lower right")
    save(fig, "B_load_curve")

    def sl(sp, g, q, c="pp_per_step"):
        x = Sl[sp]
        return x[(x.generator == g) & (x.quantity == q)][c].iloc[0]
    qlab = [("overall_slope_2to9", "overall, 2→3 … 8→9"), ("early_slope_2to6", "early, 2→3 … 5→6"),
            ("late_slope_5to9", "late, 5→6 … 8→9"), ("early_minus_late", "early − late (levelling off)")]
    srows = []
    for q, l in qlab:
        row = [l]
        for g in G:
            row.append(B.ci(sl("test", g, q), sl("test", g, q, "lo"), sl("test", g, q, "hi"), d=2)
                       + f' <span class="iv">{pstr(sl("test", g, q, "p_boot"))}</span><br><span class="iv">train </span>'
                       + B.ci(sl("train", g, q), sl("train", g, q, "lo"), sl("train", g, q, "hi"), d=2))
        srows.append(row)
    stab = B.table(["Change in the per-rule cost per step (pts), clean curve"] + [f"{GS[g]} (test; train below)" for g in G], srows, "e2 why")

    rows = []
    for tr in trs[1:]:
        row = [tr.replace("->", " → ")]
        for g in G:
            x = C[(C.generator == g) & (C.subset == "rest") & (C.transition == tr)].iloc[0]
            row.append(B.ci(x.effect_pp, x.lo, x.hi))
        rows.append(row)
    rtab = B.table(["Step"] + [f"{GS[g]}: Δ risk of the other rules (pts)" for g in G], rows)
    rest = C[C.subset == "rest"]
    nsig = int((rest.lo > 0).sum())

    def r(g, tr, sub="rest"):
        return C[(C.generator == g) & (C.subset == sub) & (C.transition == tr)].effect_pp.iloc[0]
    say = ('<div class="say"><b>Main finding: adding a rule raises the risk of the rules already in the prompt at every step, in every '
           f'model.</b> On the clean load curve (the rules already there, excluding the one that was last), all {nsig} of {len(rest)} '
           'step × model intervals are above zero. <b>The size per added rule depends on the model:</b> Gemma-2B about '
           f'+{r("gemma2b", "2->3"):.1f} pts, flat until a slight decline at the end (late slope {sl("test", "gemma2b", "late_slope_5to9"):+.2f}, '
           f'{pstr(sl("test", "gemma2b", "late_slope_5to9", "p_boot"))}); Gemma-9B about +{r("gemma9b", "4->5"):.1f} pts, constant (overall slope '
           f'{sl("test", "gemma9b", "overall_slope_2to9"):+.2f}, {pstr(sl("test", "gemma9b", "overall_slope_2to9", "p_boot"))}); Llama growing from '
           f'+{r("llama", "2->3"):.1f} to +{r("llama", "8->9"):.1f} pts (overall slope +{sl("test", "llama", "overall_slope_2to9"):.2f} per step, '
           f'{pstr(sl("test", "llama", "overall_slope_2to9", "p_boot"))}; train +{sl("train", "llama", "overall_slope_2to9"):.2f}, '
           f'{pstr(sl("train", "llama", "overall_slope_2to9", "p_boot"))}). <b>There is no general "rise, then level off".</b> The old curve '
           '(grey) rose early mainly because it averaged in the rule that was last: that rule loses the last-slot penalty when a rule is '
           'appended, and it is a large share of the retained rules at small k (all of them at 1 → 2, half at 2 → 3). A second measure '
           '(below) covers every step including 9 → 10, in test and train, and agrees.</div>')
    fl = C[C.subset == "former_last"]
    flsay = ('<div class="say"><b>The rule pushed out of last place does not get riskier.</b> Llama: about 0 at every step. Gemma-2B: '
             f'{r("gemma2b", "2->3", "former_last"):+.1f} at 2 → 3 down to {r("gemma2b", "8->9", "former_last"):+.1f} at 8 → 9. Gemma-9B: '
             f'significantly <i>safer</i> from 5 → 6 to 7 → 8 (down to {r("gemma9b", "7->8", "former_last"):+.1f}). Moving off the last slot removes '
             'the last-slot penalty (card A), which cancels or outweighs the extra load.</div>')
    trainnote = ('<p class="note">Clean curve = mean change in violation risk of the retained rules in slots 1 … k−1 when a rule is appended '
                 'at slot k+1 (strict prefix pairs). Slopes are OLS over the steps, fitted to the same 22-pool bootstrap replicates (10,000); '
                 'two-sided p-values. Train (50 pools) has no strict 5 → 6 or 6 → 7 pairs: the k = 6 orderings (stacked Williams squares, '
                 'since no exact COA exists at k = 6) never extend a k = 5 ordering, so the train slopes use fewer steps. A position-balanced '
                 'check covering every step in train follows below. Test 8 → 9 has only 1,320 prompt pairs. '
                 'Exploratory; spec <code>PRESPEC_append_decomposition.md</code>, logged in <code>CHANGES.md</code>.</p>')

    def pv(sp, g, part, sub, ver, met, c="#2"):
        x = Pr[sp]
        return x[(x.generator == g) & (x.part == part) & (x.subset == sub) & (x.version == ver) & (x.comparison == c) & (x.metric == met)].iloc[0]

    def cell(a_, b_, d=1, unit=""):
        return B.ci(a_.est, a_.lo, a_.hi, d=d) + unit + '<br><span class="iv">train </span>' + B.ci(b_.est, b_.lo, b_.hi, d=d) + unit
    prow = [("(a) Error cut, the other rules", "where", "rest", "raw", "pct_error_reduction", 1, "%"),
            ("(a) Error cut, the rule that was last", "where", "former_last", "raw", "pct_error_reduction", 1, "%"),
            ("(a) Error cut, other rules, early steps (2→3 … 5→6)", "where", "rest_early", "raw", "pct_error_reduction", 1, "%"),
            ("(a) Error cut, other rules, late steps (5→6 … 8→9)", "where", "rest_late", "raw", "pct_error_reduction", 1, "%"),
            ("(b) Correlation gain, same rule type, step, slot and similar risk", "beyond", "rest", "type_risk", "corr_diff", 2, ""),
            ("(c) Same, and the same type of rule appended", "beyond", "rest", "type_added_risk", "corr_diff", 2, ""),
            ("(c) Error cut under that same control", "beyond", "rest", "type_added_risk", "pct_error_reduction", 1, "%")]
    ptab = B.table(["H2 vs B2 (test; train below)"] + [GS[g] for g in G],
                   [[l] + [cell(pv("test", g, pt, sb, vr, mt), pv("train", g, pt, sb, vr, mt), d, u) for g in G] for l, pt, sb, vr, mt, d, u in prow], "e2 why")
    cc = []
    for who, met in (("Baseline B2", "corr_comparator"), ("Probe H2", "corr_candidate")):
        cc.append([f"{who}: type → + risk → + appended type"]
                  + [" → ".join(f"{pv('test', g, 'beyond', 'rest', v, met).est:.2f}" for v in ("type", "type_risk", "type_added_risk")) for g in G])
    ctab = B.table(["How well predicted shifts follow observed shifts (test)"] + [GS[g] for g in G], cc)
    e = {g: pv("test", g, "where", "rest", "raw", "pct_error_reduction").est for g in G}
    b_ = {g: pv("test", g, "beyond", "rest", "type_risk", "corr_diff").est for g in G}
    c_ = {g: pv("test", g, "beyond", "rest", "type_added_risk", "corr_diff").est for g in G}
    bc = {g: pv("test", g, "beyond", "rest", "type_risk", "corr_comparator").est for g in G}
    ce = {g: pv("test", g, "beyond", "rest", "type_added_risk", "pct_error_reduction").est for g in G}
    psay = ('<div class="say"><b>Where and why do probes beat baselines on append?</b> <b>(a) Everywhere, but by less than for position:</b> '
            'the hidden-state probe cuts the baseline\'s error by ' + " / ".join(f"{e[g]:.1f}%" for g in G) + ' on the other rules '
            '(Llama / Gemma-2B / Gemma-9B; position: 9–12%), about the same on the rule that was last, and on early and late steps. '
            '<b>(b) Beyond rule type, step, slot and risk level it still ranks better</b> which rules an append hurts more (correlation gain '
            + " / ".join(f"{b_[g]:+.2f}" for g in G) + ', all above 0, same on train). But unlike position, the baseline keeps much of its own '
            'correlation here (' + " / ".join(f"{bc[g]:.2f}" for g in G) + '): text already reveals a lot about which rules an append will '
            'hurt. <b>(c) Most of that is which type of rule is added.</b> Holding the appended type fixed as well, both predictors\' '
            'correlations fall to near zero; the probe keeps a small ranking edge (' + " / ".join(f"{c_[g]:+.2f}" for g in G)
            + ') but its error there is slightly worse than the baseline\'s (' + " / ".join(f"{ce[g]:+.1f}%" for g in G) + '), so this residual '
            'signal is weak. <b>Reading:</b> how much an added rule hurts the others depends mostly on what kind of rule is added to what kind of '
            'rule; the probe\'s advantage on append is real but modest, and much of the predictable part is visible in the text.</div>')
    pnote = ('<p class="note">Strict append pairs, retained rules. Error cut = % reduction of the baseline\'s mean squared error of predicted vs '
             'observed changes. Correlation gain = probe minus baseline correlation of predicted vs observed changes after removing averages '
             'within (retained rule type, step, slot) and the rule\'s risk decile (4–5 bins after ties at zero), and in (c) also the appended '
             'rule\'s type. Exploratory; spec <code>PRESPEC_append_decomposition.md</code>.</p>')
    # appendix: old all-retained per-step table and old shape test
    ap, AS = rd("eval2_append_by_transition"), rd("sig_append_shape")
    orows = []
    for tr in trs:
        row = [tr.replace("->", " → ")]
        for g in G:
            x = ap[(ap.generator == g) & (ap.transition == tr)].iloc[0]
            row.append(B.ci(x.effect_pp, x.lo, x.hi))
        orows.append(row)
    otab = B.table(["Step"] + [f"{GS[g]}: Δ risk, all rules already there (pts)" for g in G], orows)
    qlab_old = {"early_slope_1to5": "early slope, 1→2 … 4→5", "late_slope_4to9": "late slope, 4→5 … 8→9", "early_minus_late": "early − late"}
    osrows = [[l] + [B.ci(AS[(AS.generator == g) & (AS.quantity == q)].pp_per_step.iloc[0], AS[(AS.generator == g) & (AS.quantity == q)].lo.iloc[0],
                          AS[(AS.generator == g) & (AS.quantity == q)].hi.iloc[0], d=2)
                          + f' <span class="iv">{pstr(AS[(AS.generator == g) & (AS.quantity == q)].p_boot.iloc[0])}</span>' for g in G]
              for q, l in qlab_old.items()]
    ostab = B.table(["Old shape test, all rules already there"] + [GS[g] for g in G], osrows)
    appendix = ('<details><summary>Appendix: the original curve (all rules already there) and its shape test</summary>'
                '<p class="note">Kept for reference. This curve averages in the rule that was last, whose share of the retained rules is 1/k, so its '
                'early rise (and Gemma-2B\'s significant rise then plateau) reflects that mix rather than load.</p>'
                + B.fig("B_append_by_transition", "Original card B figure: change in risk of all rules already there, by step (95% intervals).")
                + otab + ostab + '</details>')
    css = "<style>table.why td:first-child{white-space:normal;min-width:170px;max-width:260px}table.why td.n{min-width:130px}</style>"
    body = (css + '<div class="keybox"><div class="keylabel">Main finding</div>'
            + B.fig("B_load_curve", "Change in the violation risk of the rules already in the prompt when one rule is appended, by step (test, 95% "
                    "pool-bootstrap bands). Solid: the other rules (clean load curve). Dashed orange: the rule that was last before the append. "
                    "Dotted grey: all rules already there, the original card B curve. 9 → 10 cannot be measured this way (the 10-rule orderings never "
                    "start with a 9-rule ordering); the second figure below covers every step, including 9 → 10.")
            + say + stab + '</div>' + trainnote + subset_append_section()
            + "<h3>Per step, the other rules (test)</h3>" + rtab
            + "<h3>The rule that was last</h3>" + flsay
            + '<div class="keybox"><div class="keylabel">Main finding</div><h3>Where and why do probes beat baselines on append?</h3>'
            + psay + ptab + ctab + pnote + '</div>' + appendix)
    return B.factor("B", "Increasing k: add one more rule at the end",
                    "Task and the exact ordered prefix of k rules; the new rule itself is excluded from the score.",
                    "One rule appended (k → k+1).",
                    "625,680 strict prefix pairs; 2,750,880 retained-rule contrasts (test).",
                    "Change in risk of the rules already there, separating the rule that was last from the others; shape over k; probes vs baselines.",
                    body)


# ---------------------------------------------------------------- C: companion

def companion_heatmaps():
    """Appendix: full target x companion signed-effect heatmaps, one per model (TEST). Bold = BH q < 0.05 (approximate p
    from the bootstrap interval, pairs with >= 5 pools); grey = fewer than 5 pools; blank = pair never co-occurs."""
    F = pd.read_csv(TAB / "C_companion_pairs_fdr.csv")
    types = types_of(F.rename(columns={"target_type": "type_id"}))
    vmax = 25
    names = []
    for g in G:
        x = F[F.generator == g]
        V = x.pivot(index="target_type", columns="companion_type", values="effect_pp").reindex(index=types, columns=types)
        Q = x.pivot(index="target_type", columns="companion_type", values="q_bh").reindex(index=types, columns=types)
        N = x.pivot(index="target_type", columns="companion_type", values="n_pools").reindex(index=types, columns=types)
        fig, ax = plt.subplots(figsize=(11.5, 9.6), constrained_layout=True)
        im = ax.imshow(np.clip(V.values, -vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(len(types)):
            for j in range(len(types)):
                v = V.values[i, j]
                if np.isnan(v):
                    continue
                low = N.values[i, j] < 5
                sig = (not low) and Q.values[i, j] < 0.05
                if low:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#e5e5e5", edgecolor="none"))
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8,
                        color=("white" if (abs(v) > 0.6 * vmax and not low) else ("#111" if sig else "#8a8a8a")),
                        fontweight="bold" if sig else "normal")
        ax.set_xticks(range(len(types)), [short_type(t) for t in types], rotation=60, ha="right", fontsize=9)
        ax.set_yticks(range(len(types)), [short_type(t) for t in types], fontsize=9)
        ax.set_xlabel("companion rule present (named companion vs the other eligible companions)")
        ax.set_ylabel("target rule whose risk is measured")
        ax.set_title(f"{GEN_LABEL[g]}: change in target's violation risk (pts)", loc="left", fontsize=11)
        cb = fig.colorbar(im, ax=ax, shrink=0.7)
        cb.set_label("pts (positive = companion makes the target riskier)")
        name = f"C_heat_{g}"
        save(fig, name)
        names.append((g, name))
    return names


def companion():
    rms = rd("eval2_companion_rms_by_type")
    PMc = pd.read_csv(TAB / "companion_perm_printed.csv")
    PMt = PMc[PMc.split == "test"][["generator", "type_id", "q_bh"]]
    rms = rms.merge(PMt, on=["generator", "type_id"], how="left")
    rms["sig"] = rms.q_bh < 0.05
    fig, ax = plt.subplots(figsize=(8, 6.6), constrained_layout=True)
    sens_plot(ax, rms, "sig", "Companion sensitivity by rule type (filled: permutation test BH q < 0.05; open: not)",
              "noise-adjusted RMS change when one companion is swapped (pts)")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "C_companion_sensitivity_sig")
    nsig = {g: int(rms[rms.generator == g].sig.sum()) for g in G}

    m = rd("eval2_companion_signed_matrix").copy()
    se = (m.hi - m.lo) / (2 * 1.959964)
    m["p_approx"] = 2 * norm.sf(np.abs(m.effect_pp / se))
    m["eligible"] = m.n_pools >= 5
    m["q_bh"] = np.nan
    for g in G:
        idx = m.index[(m.generator == g) & m.eligible]
        p = m.loc[idx, "p_approx"].values
        o = np.argsort(p)
        qv = np.empty_like(p)
        qv[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        m.loc[idx, "q_bh"] = np.minimum(qv, 1)
    m.to_csv(TAB / "C_companion_pairs_fdr.csv", index=False)
    w = m.pivot_table(index=["target_type", "companion_type"], columns="generator", values=["effect_pp", "lo", "hi", "q_bh", "n_pools"])
    rows, keep = [], []
    for (tt, ct), r in w.iterrows():
        qs = [r[("q_bh", g)] for g in G]
        es = [r[("effect_pp", g)] for g in G]
        if all(pd.notna(q) and q < 0.05 for q in qs) and (all(e > 0 for e in es) or all(e < 0 for e in es)):
            keep.append(dict(target_type=tt, companion_type=ct, direction="raises" if es[0] > 0 else "lowers",
                             **{f"{g}_pp": r[("effect_pp", g)] for g in G}, **{f"{g}_lo": r[("lo", g)] for g in G},
                             **{f"{g}_hi": r[("hi", g)] for g in G}, **{f"{g}_q": r[("q_bh", g)] for g in G},
                             min_pools=int(min(r[("n_pools", g)] for g in G))))
    K = pd.DataFrame(keep)
    K["mean_abs"] = K[[f"{g}_pp" for g in G]].abs().mean(axis=1)
    K = K.sort_values(["direction", "mean_abs"], ascending=[False, False])
    K.to_csv(TAB / "C_companion_pairs_agree_all3.csv", index=False)
    n_elig = int(m[m.generator == "llama"].eligible.sum())
    n_sig = {g: int((m[(m.generator == g)].q_bh < 0.05).sum()) for g in G}
    for _, x in K.iterrows():
        rows.append([f"<code>{B.short(x.target_type)}</code>", f"<code>{B.short(x.companion_type)}</code>",
                     x.direction] + [B.ci(x[f"{g}_pp"], x[f"{g}_lo"], x[f"{g}_hi"]) for g in G])
    ptab = B.table(["Target rule", "Companion present", "Effect"] + [f"{GS[g]} (pts)" for g in G], rows)
    n_up, n_dn = int((K.direction == "raises").sum()), int((K.direction == "lowers").sum())
    TR = pd.read_csv(ROOT / "results/k10_paper/tables/eval2_companion_signed_matrix.csv").set_index(["generator", "target_type", "companion_type"])
    rep_ok = 0
    for _, x in K.iterrows():
        sg = [("+" if TR.loc[(gg, x.target_type, x.companion_type)].lo > 0 else "-" if TR.loc[(gg, x.target_type, x.companion_type)].hi < 0 else "0")
              for gg in ("llama", "gemma2b")]
        rep_ok += int(sg == (["+", "+"] if x.direction == "raises" else ["-", "-"]))
    co = rd("eval2_companion_rms_k_order")
    crows = []
    for k in [str(k) for k in range(2, 9)] + ["macro"]:
        row = [k if k != "macro" else "all k"]
        for g in G:
            for ro in ("earlier", "later"):
                x = co[(co.generator == g) & (co.k.astype(str) == k) & (co.relative_order == ro)]
                row.append(B.ci(x.rms_pp.iloc[0], x.lo.iloc[0], x.hi.iloc[0], signed=False) if len(x) else "–")
        crows.append(row)
    ctab = B.table(["k"] + [f"{GS[g]}: swap {o}" for g in G for o in ("earlier", "later")], crows)
    shutil.copy(OLDFIG / "e2_companion_figure.png", FIG / "C_companion_matrices.png")
    say = ('<div class="say"><b>Which neighbouring rules are present changes a rule\'s risk, for every rule type, in all three models.</b> '
           'Swapping a single companion moves the target\'s violation risk by a noise-adjusted RMS of about '
           + " / ".join(f"{rms[rms.generator == g].rms_pp.median():.0f}" for g in G)
           + ' pts (median over types, Llama / Gemma-2B / Gemma-9B). The effect is significant for '
           + ", ".join(f"{nsig[g]} of 15 types ({GS[g]})" for g in G) + '. It is about the same whether the swapped rule sits '
           'before or after the target, and at every k (table below).</div>')
    ntr = {g: int((PMc[(PMc.split == "train") & (PMc.generator == g)].q_bh < 0.05).sum()) for g in G}
    signote = ('<p class="note">Significance per type: a strict response-level permutation test. In each fixed context (same task, k, '
               'target, slot and other rules, differing only in the companion at one slot), if the companion did not matter the target\'s '
               'responses would be interchangeable across the context\'s prompts; they are reshuffled 1,000 times and the between-companion '
               'variance recomputed. q = Benjamini–Hochberg over 15 types × 3 models. Every type is significant in every model on test '
               '(p = 0.001, the smallest possible with 1,000 shuffles) and on train (' + " / ".join(str(ntr[g]) for g in G) + ' of 15). '
               'Exploratory; spec <code>PRESPEC_companion_decomposition.md</code>.</p>')
    AG = pd.read_csv(TAB / "companion_pairs_agree_printed.csv")
    NC = pd.read_csv(TAB / "companion_pair_counts_printed.csv")
    te, tr_ = AG[AG.split == "test"].copy(), AG[AG.split == "train"]
    trset = set(zip(tr_.target_type, tr_.companion_type))
    te["in_train"] = [(a_, b_) in trset for a_, b_ in zip(te.target_type, te.companion_type)]
    te["mean_abs"] = te[[f"{g}_pp" for g in G]].abs().mean(axis=1)
    te = te.sort_values("mean_abs", ascending=False)
    prow = [[f"<code>{B.short(x.target_type)}</code>", f"<code>{B.short(x.companion_type)}</code>",
             "raises" if x.llama_pp > 0 else "lowers"]
            + [f'<span class="{"pos" if x[f"{g}_pp"] > 0 else "neg"}">{x[f"{g}_pp"]:+.1f}</span>' for g in G]
            + ["yes" if x.in_train else "no"] for _, x in te.iterrows()]
    ptab = B.table(["Target rule", "Companion present", "Effect"] + [f"{GS[g]} (pts)" for g in G] + ["Also in all 3 models on train?"], prow, "e2")
    nc = {(r.split, r.generator): (r.n_sig_pairs, r.n_eligible) for r in NC.itertuples()}
    pairsay = ('<div class="say"><b>Specific pairs that matter in every model.</b> With exact p-values (a sign-flip test on the 22 test '
               'pools for each target × companion pair, Benjamini–Hochberg within each model), '
               + " / ".join(f"{nc[('test', g)][0]}" for g in G) + f' of the {nc[("test", "llama")][1]} pairs with enough data are significant '
               f'(Llama / Gemma-2B / Gemma-9B). <b>{len(te)} pairs are significant in all three models with the same sign</b>, and '
               f'{int(te.in_train.sum())} of them are also on the train list of pairs significant in all three models '
               f'({len(tr_)} pairs on train). By far the largest: a <code>title</code> rule makes a <code>quotation</code> rule much '
               'more likely to break (+52 / +53 / +29 pts). This exact test is stricter than the approximation used before, '
               'which listed 13 pairs.</div>')

    # probes: where and why
    PR = pd.read_csv(TAB / "companion_probe_printed.csv")

    def pv(sp, g, part, sub, ver, met, cc="#2"):
        x = PR[(PR.split == sp) & (PR.generator == g) & (PR.part == part) & (PR.subset == sub) & (PR.version == ver) & (PR.comparison == cc) & (PR.metric == met)]
        return x.iloc[0]

    def cell(a_, b_, d=1, unit=""):
        return B.ci(a_.est, a_.lo, a_.hi, d=d) + unit + '<br><span class="iv">train </span>' + B.ci(b_.est, b_.lo, b_.hi, d=d) + unit
    rows_p = [("(a) Error cut on swaps involving <b>strong</b> pairs", "where", "strong", "raw", "pct_error_reduction", 1, "%"),
              ("(a) Error cut on swaps involving only <b>weak</b> pairs", "where", "weak", "raw", "pct_error_reduction", 1, "%"),
              ("(b) Correlation gain, same target type, slots and k", "beyond", "all", "type", "corr_diff", 2, ""),
              ("(b) … and the same two companion types swapped", "beyond", "all", "type_swap", "corr_diff", 2, ""),
              ("(b) … and similar risk", "beyond", "all", "type_swap_risk", "corr_diff", 2, ""),
              ("(b) Error cut under that last control", "beyond", "all", "type_swap_risk", "pct_error_reduction", 1, "%")]
    qtab = B.table(["H2 vs B2 (test; train below)"] + [GS[g] for g in G],
                   [[l] + [cell(pv("test", g, pt, sb, vr, mt), pv("train", g, pt, sb, vr, mt), d, u) for g in G] for l, pt, sb, vr, mt, d, u in rows_p], "e2 why")
    cc_ = []
    for who, met in (("Baseline B2", "corr_comparator"), ("Probe H2", "corr_candidate")):
        cc_.append([f"{who}: type → + swap types → + risk"]
                   + [" → ".join(f"{pv('test', g, 'beyond', 'all', v, met).est:.2f}" for v in ("type", "type_swap", "type_swap_risk")) for g in G])
    ctab2 = B.table(["How well predicted changes follow observed changes (test)"] + [GS[g] for g in G], cc_)
    st = {g: pv("test", g, "where", "strong", "raw", "pct_error_reduction").est for g in G}
    wk = {g: pv("test", g, "where", "weak", "raw", "pct_error_reduction").est for g in G}
    tsr = {g: pv("test", g, "beyond", "all", "type_swap_risk", "corr_diff").est for g in G}
    bsw = {g: pv("test", g, "beyond", "all", "type_swap", "corr_comparator").est for g in G}
    psw = {g: pv("test", g, "beyond", "all", "type_swap_risk", "corr_candidate").est for g in G}
    ecut = {g: pv("test", g, "beyond", "all", "type_swap_risk", "pct_error_reduction").est for g in G}
    a9 = pv("test", "gemma9b", "where", "strong", "raw", "pct_error_reduction", "#3").est
    qsay = ('<div class="say"><b>Where and why do probes beat baselines on companion swaps?</b> <b>(a) Where the companion matters.</b> '
            '"Strong" pairs were picked on the training data (pairs significant in that model\'s train run), so the test set never chose them. '
            'On swaps involving a strong pair the hidden-state probe cuts the baseline\'s error by ' + " / ".join(f"{st[g]:.1f}%" for g in G)
            + ' (Llama / Gemma-2B / Gemma-9B); on swaps involving only weak pairs there is no gain (' + " / ".join(f"{wk[g]:+.1f}%" for g in G)
            + ', none significant), because there is little to predict there. <b>(b) Beyond the rule types involved.</b> Comparing only swaps of '
            'the same two companion types for the same target type, slot and k, the baseline\'s correlation with the observed changes falls to '
            + " / ".join(f"{bsw[g]:.2f}" for g in G) + ': text knows which kinds of rules clash, but not which specific prompts will be hit '
            'harder. The probe keeps more, and adding a risk control too it keeps ' + " / ".join(f"{psw[g]:.2f}" for g in G)
            + ' against about 0 for the baseline (gain ' + " / ".join(f"{tsr[g]:+.2f}" for g in G) + ', all above 0, same on train). '
            'Under that strictest control its squared error is slightly worse than the baseline\'s (' + " / ".join(f"{ecut[g]:+.1f}%" for g in G)
            + '): it ranks the prompts better but misjudges sizes. <b>Attention:</b> on strong pairs the attention probe also beats the baseline '
            f'for Gemma-9B ({a9:+.1f}%), about as much as the hidden-state probe. <b>Reading:</b> the probe\'s advantage on companions is '
            'concentrated in the rule combinations that genuinely interact, and part of it is prompt-specific information the text '
            'baseline does not have.</div>')
    qnote = ('<p class="note">Strict one-companion swaps (same task, k, target, slot and other rules). Error cut = % reduction of the '
             'baseline\'s mean squared error of predicted vs observed changes. Correlation gain = probe minus baseline correlation after '
             'removing averages within the stated groups (risk = mean of the two observed rates, 4–6 bins). Strong-pair share of swaps: '
             'about 52% / 57% / 38%. Exploratory; spec <code>PRESPEC_companion_decomposition.md</code>.</p>')
    body = ('<div class="keybox"><div class="keylabel">Main finding</div>' + say
            + B.fig("C_companion_sensitivity_sig", "Companion sensitivity by rule type: noise-adjusted RMS change when exactly one companion is replaced (95% interval). Filled: significant by the permutation test (BH q &lt; 0.05).")
            + signote + '</div>'
            + KP + "<h3>Which companion pairs matter in every model?</h3>" + pairsay + ptab
            + '<p class="note">Effect = the target\'s violation risk when the named companion is present minus its risk with the other eligible companions in the same slot, same task, k and other slots (test). Positive = the companion makes the target more likely to break. Sorted by average size.</p></div>'
            + '<div class="keybox"><div class="keylabel">Main finding</div><h3>Where and why do probes beat baselines on companion swaps?</h3>'
            + qsay + qtab + ctab2 + qnote + '</div>'
            + "<details><summary>Appendix: full target × companion heatmaps for each model, and RMS by k and side</summary>"
            + '<p class="note">Each cell: how much the target rule (row) is more (red) or less (blue) likely to break when the named companion rule (column) is present, compared with the other companions that could fill the same slot, same task, k and other rules (test, pts). Bold = significant within the model by an approximate test (Benjamini–Hochberg on p approximated from the pool-bootstrap interval, pairs with ≥ 5 pools); the exact-test list is in the table above. Grey cell = fewer than 5 pools. Blank = the two rules never appear together (exclusive families). Colours clipped at ±25 pts; numbers are exact.</p>'
            + "".join(B.fig(nm, f"{GEN_LABEL[g]}: target × companion effects (test).") for g, nm in companion_heatmaps())
            + ctab + "</details>")
    return B.factor("C", "Companion: swap one neighbouring rule",
                    "Task, k, the target rule and its slot, every other slot.",
                    "Exactly one companion rule (earlier or later than the target) is replaced by another.",
                    "11,857,560 retained-target contrasts at k = 2–8.",
                    "Which rule types are companion-sensitive (permutation test); the pairs significant in all three models (exact test); where and why probes beat baselines.",
                    body)


# ---------------------------------------------------------------- D: task

def _spread_sentence(D):
    def sp(t):
        return " / ".join(f"{D[(D.generator == g) & (D.type_id == t)].median_task_spread.iloc[0]:.0f}" for g in G)
    w = D.groupby("type_id").median_task_spread.mean().sort_values()
    big = list(w.index[-2:][::-1])
    return ("<b>Two kinds of spread.</b> Some types are spread out because the task matters: "
            + "; ".join(f"<code>{B.short(t)}</code> task spread {sp(t)} pts" for t in big)
            + " (Llama / Gemma-2B / Gemma-9B). Others are spread out because the exact rule matters: <code>letter frequency</code> "
            f"runs from 0% to 100% within each model, yet its task spread is only {sp('keywords:letter_frequency')} pts, so each "
            "exact letter-frequency rule is broken almost always or almost never whatever the task (its parameters decide). "
            f"<code>forbidden words</code> is near 0% with almost no task spread ({sp('keywords:forbidden_words')} pts).")



def task_dots():
    """Card D: each exact rule as a row, its violation rate under each of its pool's 3 tasks (controlled: every
    configuration in a pool appears with all 3 tasks). From task_rule_rates.csv (TEST)."""
    tr = rd("task_rule_rates")
    types = types_of(tr)
    fig, axs = plt.subplots(1, 3, figsize=(15, 13), sharey=True, constrained_layout=True)
    summ = []
    for ax, g in zip(axs, G):
        x = tr[tr.generator == g]
        agg = x.groupby(["type_id", "group_id", "rule_id"]).rate.agg(["min", "max", "mean"]).reset_index()
        agg["t"] = pd.Categorical(agg.type_id, types, ordered=True)
        agg = agg.sort_values(["t", "mean"]).reset_index(drop=True)
        ypos, y, centers = {}, 0, {}
        for t in types:
            a = agg[agg.type_id == t]
            for rid in a.rule_id:
                ypos[rid] = y
                y += 1
            centers[t] = y - len(a) / 2 - 0.5
            y += 2  # gap between types
        for _, r in agg.iterrows():
            yy = ypos[r.rule_id]
            ax.plot([r["min"], r["max"]], [yy, yy], color=COL[g], alpha=0.5, lw=1.2)
        pts = x.assign(y=x.rule_id.map(ypos))
        ax.scatter(pts.rate, pts.y, s=6, color=COL[g], zorder=3, lw=0)
        ax.set_xlim(-2, 102)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(GEN_LABEL[g], loc="left", fontsize=10)
        ax.set_xlabel("violation rate of one exact rule under each of its 3 tasks (%)")
        for sp_ in ("top", "right", "left"):
            ax.spines[sp_].set_visible(False)
        ax.tick_params(axis="y", length=0)
        rng_ = agg["max"] - agg["min"]
        summ.append(dict(generator=g, n_rules=len(agg), median_range=rng_.median(), share_range_ge_20=(rng_ >= 20).mean(),
                         share_range_ge_40=(rng_ >= 40).mean()))
    axs[0].set_yticks(list(centers.values()), [short_type(t) for t in centers])
    save(fig, "D_task_dots")
    S = pd.DataFrame(summ)
    S.to_csv(TAB / "D_task_dots_summary.csv", index=False)
    return S


def task_interaction():
    """Card D: task x rule interaction (difference in differences), from the Mac run of task_decomposition.py."""
    I = pd.read_csv(TAB / "task_interaction_printed.csv")

    def r(sp, g, sc):
        return I[(I.split == sp) & (I.generator == g) & (I.scale == sc)].iloc[0]
    rows = []
    for sc, lab, d, u in (("probability", "Interaction, all rules (pts)", 1, ""), ("probability_10to90", "Interaction, rules with mean rate 10–90% (pts)", 1, ""),
                          ("logit", "Interaction, logit scale (logit units)", 2, "")):
        rows.append([lab] + [B.ci(r("test", g, sc).interaction_rms, r("test", g, sc).interaction_lo, r("test", g, sc).interaction_hi, d=d)
                             + '<br><span class="iv">train </span>' + B.ci(r("train", g, sc).interaction_rms, r("train", g, sc).interaction_lo, r("train", g, sc).interaction_hi, d=d) for g in G])
    for sc, lab, d in (("probability", "For scale: task effect on a single rule (pts)", 1), ("logit", "For scale: task effect on a single rule (logit)", 2)):
        rows.append([lab] + [B.ci(r("test", g, sc).task_rms, r("test", g, sc).task_lo, r("test", g, sc).task_hi, d=d)
                             + '<br><span class="iv">train </span>' + B.ci(r("train", g, sc).task_rms, r("train", g, sc).task_lo, r("train", g, sc).task_hi, d=d) for g in G])
    tab = B.table(["Noise-corrected RMS (test; train below)"] + [GS[g] for g in G], rows)
    ip = {g: r("test", g, "probability").interaction_rms for g in G}
    tp = {g: r("test", g, "probability").task_rms for g in G}
    allpos = all(I.interaction_var_lo > 0)
    say = ('<div class="say"><b>Does the task effect differ between rules? Yes, strongly, in every model.</b> For each pool and rule '
           'configuration we take the 3 tasks × k rules table of violation rates and ask whether the difference between two tasks is '
           'the same for every rule (a difference in differences). It is not: the noise-corrected interaction is '
           + " / ".join(f"{ip[g]:.0f}" for g in G) + ' pts (RMS, Llama / Gemma-2B / Gemma-9B), with every interval far above zero, '
           + ('on test and train, on the logit scale and when only rules away from 0% and 100% are kept. ' if allpos else '')
           + 'It is about as large as the task effect on a single rule itself (' + " / ".join(f"{tp[g]:.0f}" for g in G)
           + ' pts). <b>Reading:</b> within one prompt, a task that raises one rule\'s risk does not raise the others\' by the same '
           'amount; most of the task effect is specific to the rule. A single "task difficulty" number per task cannot describe it. '
           'Why a task affects one rule and not another is the question for the difficulty-controlled dataset.</div>')
    note = ('<p class="note">Per pool × configuration (k ≥ 2): the 3 × k table of rates is double-centred (rate − task mean − rule mean '
            '+ grand mean); every difference in differences is a contrast of these residuals, and the interaction is zero exactly when all '
            'are zero. Binomial noise is removed exactly: E[Σr²] = (1 − 1/3)(1 − 1/k) Σσ², σ̂² = p(1 − p)/(n − 1); interaction variance = '
            '(Σr² − noise) / (2(k − 1)). Equal weight per k, pool and configuration; RMS = √variance; 95% pool-bootstrap intervals '
            '(22 test / 50 train pools, 10,000 draws). Logit: empirical logit with its exact binomial variance; with 5 responses it '
            'shrinks sizes, so read it as "exists or not". Task effect on a single rule = noise-corrected spread of one rule\'s rate '
            'across the 3 tasks, for scale only. Exploratory; spec <code>PRESPEC_task_decomposition.md</code>.</p>')
    return ('<div class="keybox"><div class="keylabel">Main finding</div><h3>Does the task effect differ between rules? (task × rule interaction)</h3>'
            + say + tab + note + '</div>')


def task_probe():
    """Card D: where and why probes beat baselines on task swaps and on the interaction."""
    PR = pd.read_csv(TAB / "task_probe_printed.csv")

    def pv(sp, g, part, sub, ver, met, cc="#2"):
        x = PR[(PR.split == sp) & (PR.generator == g) & (PR.part == part) & (PR.subset == sub) & (PR.version == ver) & (PR.comparison == cc) & (PR.metric == met)]
        return x.iloc[0]

    def cell(a_, b_, d=1, unit=""):
        return B.ci(a_.est, a_.lo, a_.hi, d=d) + unit + '<br><span class="iv">train </span>' + B.ci(b_.est, b_.lo, b_.hi, d=d) + unit
    rows_p = [("(a) Error cut, all task swaps", "where", "all", "raw", "pct_error_reduction", 1, "%"),
              ("(a) Error cut, <b>high</b> task-sensitivity rule types", "where", "high_task_sensitivity", "raw", "pct_error_reduction", 1, "%"),
              ("(a) Error cut, <b>low</b> task-sensitivity rule types", "where", "low_task_sensitivity", "raw", "pct_error_reduction", 1, "%"),
              ("(b) Correlation gain, same rule type, k and slot", "beyond", "all", "type", "corr_diff", 2, ""),
              ("(b) … and the same two task families and similar risk", "beyond", "all", "type_family_risk", "corr_diff", 2, ""),
              ("(b) Error cut under that control", "beyond", "all", "type_family_risk", "pct_error_reduction", 1, "%"),
              ("(c) Correlation gain on the interaction (rule-specific task effects)", "interaction", "all", "residual", "corr_diff", 2, ""),
              ("(c) Error cut on the interaction", "interaction", "all", "residual", "pct_error_reduction", 1, "%")]
    qtab = B.table(["H2 vs B2 (test; train below)"] + [GS[g] for g in G],
                   [[l] + [cell(pv("test", g, pt, sb, vr, mt), pv("train", g, pt, sb, vr, mt), d, u) for g in G] for l, pt, sb, vr, mt, d, u in rows_p], "e2 why")
    cc_ = []
    for who, met in (("Baseline B2", "corr_comparator"), ("Probe H2", "corr_candidate")):
        cc_.append([f"{who}: type → + families and risk; interaction"]
                   + [" → ".join(f"{pv('test', g, 'beyond', 'all', v, met).est:.2f}" for v in ("type", "type_family_risk"))
                      + f"; {pv('test', g, 'interaction', 'all', 'residual', met).est:.2f}" for g in G])
    ctab = B.table(["How well predicted changes follow observed changes (test)"] + [GS[g] for g in G], cc_)
    t = lambda part, sub, ver, met, cc="#2", sp="test": {g: pv(sp, g, part, sub, ver, met, cc) for g in G}
    al, hi, lo = t("where", "all", "raw", "pct_error_reduction"), t("where", "high_task_sensitivity", "raw", "pct_error_reduction"), t("where", "low_task_sensitivity", "raw", "pct_error_reduction")
    tfr, tfe = t("beyond", "all", "type_family_risk", "corr_diff"), t("beyond", "all", "type_family_risk", "pct_error_reduction")
    ia, ie = t("interaction", "all", "residual", "corr_diff"), t("interaction", "all", "residual", "pct_error_reduction")
    i4 = t("interaction", "all", "residual", "corr_diff", "#4")
    bb, pb = t("beyond", "all", "type_family_risk", "corr_comparator"), t("beyond", "all", "type_family_risk", "corr_candidate")
    sig = lambda x: x.lo > 0
    lo_sig = [GS[g] for g in G if sig(lo[g])]
    lo_sig_tr = [GS[g] for g in G if sig(pv("train", g, "where", "low_task_sensitivity", "raw", "pct_error_reduction"))]
    f = lambda D, d=1, u="%": " / ".join(f"{(0.0 if abs(D[g].est) < 0.5 * 10 ** -d else D[g].est):+.{d}f}{u}" for g in G)
    say = ('<div class="say"><b>Where and why do probes beat baselines on task?</b> <b>(a) Where.</b> The hidden-state probe cuts the '
           'baseline\'s error on task swaps by ' + f(al).replace("+", "") + ' (Llama / Gemma-2B / Gemma-9B). It is largest on the rule types whose risk depends most on the task (types picked on the training data): '
           + f(hi).replace("+", "") + ', versus ' + f(lo) + ' on the least task-sensitive types (significant only for '
           + (", ".join(lo_sig) if lo_sig else "none") + ' on test, ' + (", ".join(lo_sig_tr) if lo_sig_tr else "none") + ' on train). <b>(b) Beyond rule type, task family and risk.</b> Comparing only swaps of the '
           'same rule type, k, slot, pair of task families and risk level, the probe still follows the observed changes better (correlation '
           'gain ' + f(tfr, 2, "") + ', all above 0, same on train): the baseline keeps ' + " / ".join(f"{bb[g].est:.2f}" for g in G)
           + ', the probe ' + " / ".join(f"{pb[g].est:.2f}" for g in G) + '. Its error there is lower for Llama and Gemma-9B and about '
           'equal for Gemma-2B (' + f(tfe) + '). <b>(c) The interaction.</b> The probe predicts the rule-specific part of the task effect, '
           'which tasks hurt which rules, better than the baseline in every model (correlation gain ' + f(ia, 2, "") + ', error cut '
           + f(ie).replace("+", "") + ', all above 0, same on train). <b>Attention:</b> for task, unlike the other three effects, the '
           'attention probe does about as well as the hidden-state probe for Llama and Gemma-9B (A2 vs H2 on the interaction: '
           + f(i4, 2, "") + '); for Gemma-2B it is worse. <b>Reading:</b> before generating, the model\'s state already carries which of '
           'the rules in a prompt this particular task puts at risk, information the text embeddings of the prompt and the rule only '
           'partly have.</div>')
    note = ('<p class="note">Task swaps: the same exact ordered rules under two of the pool\'s tasks; shift = target rate under task b − under '
            'task a. Error cut = % reduction of the baseline\'s mean squared error of predicted vs observed shifts. High vs low = the 15 types '
            'split per model at the median of the training-run permutation excess (written by the train run, read by test). Correlation gain '
            '= probe minus baseline correlation after removing averages within the stated groups (risk = mean of the two observed rates, '
            'deciles). Interaction = the double-centred residuals above, observed vs each predictor\'s residuals from its own predictions. '
            'Exploratory; spec <code>PRESPEC_task_decomposition.md</code>.</p>')
    return ('<div class="keybox"><div class="keylabel">Main finding</div><h3>Where and why do probes beat baselines on task?</h3>'
            + say + qtab + ctab + note + '</div>')


def task():
    rms = rd("eval2_task_rms_by_type")
    PMt = pd.read_csv(TAB / "task_perm_printed.csv")
    PMt = PMt[PMt.split == "test"][["generator", "type_id", "q_bh"]]
    rms = rms.merge(PMt, on=["generator", "type_id"], how="left")
    assert rms.q_bh.notna().all()
    rms["sig"] = rms.q_bh < 0.05
    tf = rd("eval2_task_family")
    fams = sorted(tf.family.unique())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw=dict(width_ratios=[1.35, 1]), constrained_layout=True)
    sens_plot(a1, rms, "sig", "A. Task sensitivity by rule type (filled: permutation test BH q < 0.05; open: not)",
              "noise-adjusted RMS change, same exact rules, another task (pts)")
    y = np.arange(len(fams))
    for i, g in enumerate(G):
        s = tf[tf.generator == g].set_index("family").reindex(fams)
        sig = ((s.lo > 0) | (s.hi < 0)).values
        off = (i - 1) * 0.22
        a2.errorbar(s.effect_pp, y + off, xerr=[s.effect_pp - s.lo, s.hi - s.effect_pp], fmt="none", ecolor=COL[g], elinewidth=1.3)
        a2.scatter(s.effect_pp[sig], (y + off)[sig], s=30, color=COL[g], zorder=3, label=GEN_LABEL[g])
        a2.scatter(s.effect_pp[~sig], (y + off)[~sig], s=30, facecolor="white", edgecolor=COL[g], zorder=3)
    for j, fam in enumerate(fams):
        a2.text(1.01, j, f"{int(tf[tf.family == fam].n_pools.iloc[0])} pools", transform=a2.get_yaxis_transform(), fontsize=8, color=MUTED, va="center")
    a2.axvline(0, color=BASE, lw=1)
    a2.set_yticks(y, [f.title() for f in fams])
    a2.invert_yaxis()
    a2.grid(axis="x", color=GRID, lw=0.6)
    a2.set_xlabel("family task − mean of the other two matched tasks (pts)")
    a2.set_title("B. Task family (filled: interval excludes 0)", loc="left", fontsize=10)
    for sp in ("top", "right"):
        a2.spines[sp].set_visible(False)
    a1.legend(loc="lower right", fontsize=8)
    save(fig, "D_task_sensitivity_family")
    nsig = {g: int(rms[rms.generator == g].sig.sum()) for g in G}

    tr = rd("task_rule_rates")
    tr["pct"] = tr.rate  # already in percent (task_strip.py)
    rows = []
    for (g, t), s in tr.groupby(["generator", "type_id"]):
        spread = s.groupby("rule_id").pct.agg(lambda v: v.max() - v.min())
        rows.append(dict(generator=g, type_id=t, n_rule_task=len(s), n_pools=s.group_id.nunique(), median=s.pct.median(),
                         p10=s.pct.quantile(.1), q1=s.pct.quantile(.25), q3=s.pct.quantile(.75), p90=s.pct.quantile(.9),
                         min=s.pct.min(), max=s.pct.max(), median_task_spread=spread.median()))
    D = pd.DataFrame(rows)
    D.to_csv(TAB / "D_task_distribution_by_type.csv", index=False)
    types = types_of(tr)
    fig, axs = plt.subplots(1, 3, figsize=(14, 6.6), sharey=True, constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, g in zip(axs, G):
        s = tr[tr.generator == g]
        for j, t in enumerate(types):
            d = s[s.type_id == t].pct.values
            q1, med, q3 = np.percentile(d, [25, 50, 75])
            ax.add_patch(plt.Rectangle((q1, j - 0.3), q3 - q1, 0.6, facecolor=COL[g], alpha=0.18, edgecolor=COL[g], lw=1))
            ax.plot([d.min(), q1], [j, j], color=COL[g], lw=1)
            ax.plot([q3, d.max()], [j, j], color=COL[g], lw=1)
            ax.plot([med, med], [j - 0.3, j + 0.3], color=INK2, lw=1.8)
            ax.scatter(d, j + rng.uniform(-0.22, 0.22, len(d)), s=8, color=COL[g], alpha=0.55, lw=0, zorder=3)
        ax.set_yticks(range(len(types)), [short_type(t) for t in types])
        ax.axhline(sum(t in FIXED_TYPES for t in types) - 0.5, color="#0b0b0b", lw=1.2)
        ax.set_xlim(-2, 102)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(GEN_LABEL[g], loc="left", fontsize=10)
        ax.set_xlabel("violation rate of one exact rule under one task (%)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].invert_yaxis()
    save(fig, "D_task_distribution")
    drows = []
    for t in types:
        row = [f"<code>{B.short(t)}</code>"]
        for g in G:
            x = D[(D.generator == g) & (D.type_id == t)].iloc[0]
            row.append(f'{x["median"]:.0f}% <span class="iv">[{x.q1:.0f}–{x.q3:.0f}]; spread {x.median_task_spread:.0f}</span>')
        drows.append(row)
    dtab = B.table(["Rule type"] + [f"{GS[g]}: median [IQR]; task spread" for g in G], drows)
    tf_sig = [f"{f.title()} ({', '.join(f'{GS[g]} {tf[(tf.generator == g) & (tf.family == f)].effect_pp.iloc[0]:+.1f}' for g in G if (tf[(tf.generator == g) & (tf.family == f)].lo.iloc[0] > 0) or (tf[(tf.generator == g) & (tf.family == f)].hi.iloc[0] < 0))})"
              for f in fams if any((tf[(tf.generator == g) & (tf.family == f)].lo.iloc[0] > 0) or (tf[(tf.generator == g) & (tf.family == f)].hi.iloc[0] < 0) for g in G)]
    say = ('<div class="say"><b>Task is the largest factor.</b> Attaching the same exact rules to a different task moves a rule\'s '
           'violation risk by a noise-adjusted RMS of about ' + " / ".join(f"{rms[rms.generator == g].rms_pp.median():.0f}" for g in G)
           + ' pts (median over types, Llama / Gemma-2B / Gemma-9B), and the effect is significant for '
           + ", ".join(f"{nsig[g]} of 15 types ({GS[g]})" for g in G) + '. <b>Family explains little of it:</b> most family '
           'averages are within a few pts of zero; the intervals that exclude zero are '
           + "; ".join(tf_sig) + '. Family is confounded with the particular task texts (5–18 pools each), so read B as descriptive.</div>')
    distsay = ('<div class="say"><b>What the risk of one rule looks like across tasks.</b> Each dot is one exact rule (same wording and '
               'parameters) under one task, averaged over every test prompt that contains it. A wide spread inside a type means the '
               'task, not the rule type, decides whether that rule breaks. "Task spread" in the table is the median, over exact rules, '
               'of the gap between a rule\'s worst and best task in its pool. '
               + _spread_sentence(D) + '</div>')
    PMa = pd.read_csv(TAB / "task_perm_printed.csv")
    ntr = {g: int(((PMa.split == "train") & (PMa.generator == g) & (PMa.q_bh < 0.05)).sum()) for g in G}
    signote = ('<p class="note">Significance per type in A: a strict response-level permutation test. For each pool, rule '
               'configuration and target rule, the three prompts differ only in the task; if the task did not matter, the target\'s '
               'responses would be interchangeable across the three prompts. They are reshuffled 1,000 times and the between-task '
               'variance recomputed; q = Benjamini–Hochberg over 15 types × 3 models. Every type is significant in every model on '
               'test (p = 0.001, the smallest possible with 1,000 shuffles) and on train (' + " / ".join(f"{ntr[g]}" for g in G)
               + ' of 15). Exploratory; spec <code>PRESPEC_task_decomposition.md</code>.</p>')
    inter_html = task_interaction()
    probe_html = task_probe()
    TS = task_dots()
    _a = rd("task_rule_rates").groupby(["generator", "group_id", "rule_id"]).rate.agg(["min", "max"])
    flip = ((_a["min"] < 20) & (_a["max"] > 50)).groupby(level="generator").sum().to_dict()
    dots_say = ('<div class="say"><b>The same rule, a different task, a very different outcome.</b> Each line is one exact rule (same wording, '
                'parameters and companions); its three dots are its violation rate under each of its pool\'s three tasks, averaged over the '
                'same rule configurations, so only the task differs. Half of all exact rules move by at least '
                + " / ".join(f"{TS[TS.generator == g].median_range.iloc[0]:.0f}" for g in G) + ' pts between their best and worst task '
                '(Llama / Gemma-2B / Gemma-9B), and ' + " / ".join(f"{100 * TS[TS.generator == g].share_range_ge_40.iloc[0]:.0f}%" for g in G)
                + ' move by 40 pts or more. ' + " / ".join(str(flip[g]) for g in G) + ' exact rules go from under 20% under one task to over 50% '
                'under another.</div>')
    limit = ('<div class="say"><b>What this dataset cannot tell us yet.</b> Task clearly changes whether a rule is followed, and by '
             'different amounts for different rules (the interaction above). But these tasks and rules were not chosen to vary in difficulty, so we cannot say '
             '<i>why</i> a task makes a rule fail: the task may be hard overall, it may be hard for that particular rule, or the rule may '
             'simply be fragile. Separating these needs tasks and rules of known difficulty, which is what the next (difficulty-controlled) '
             'dataset is designed for.</div>')
    body = ('<div class="keybox"><div class="keylabel">Main finding</div>' + B.fig("D_task_dots", "Each row is one exact rule; dots are its violation rate under each of its pool's three tasks (test), joined by a line. Rules grouped by type, sorted by average rate.") + dots_say + '</div>'
            + KP + say + B.fig("D_task_sensitivity_family", "A: noise-adjusted RMS change when the same exact rule configuration is attached to another task, by rule type (95% interval; filled = significant). B: family task minus the mean of the other two matched tasks (95% interval; filled = excludes 0).")
            + signote + '</div>' + "<h3>Distribution of violation by rule type across tasks</h3>" + distsay
            + B.fig("D_task_distribution", "Violation rate of each exact rule under each of its pool's tasks (one dot per rule × task; box = interquartile range, dark tick = median, line = full range).")
            + dtab + inter_html + probe_html + limit)
    return B.factor("D", "Task: same rules, different task",
                    "The exact ordered rule configuration.",
                    "The task text (three tasks per pool, from three different families).",
                    "4,526,940 exact-rule task-pair contrasts.",
                    "Task sensitivity by rule type (with significance); family differences; the distribution of each rule type's violation rate across tasks.",
                    body)


# ---------------------------------------------------------------- predictors: Evaluation 1 and 2 (TEST)
COMPS = ["#1", "#2", "#3", "#4", "#5", "#6", "#7", "#8"]
CLAB = {"#1": "#1 B1 → H1", "#2": "#2 B2 → H2", "#3": "#3 B2 → A2", "#4": "#4 H2 → A2", "#5": "#5 B1 → B1+H",
        "#6": "#6 B2 → B2+H", "#7": "#7 B2 → B2+A", "#8": "#8 B2+H → B2+H+A"}


KP = '<div class="keybox plain"><div class="keylabel">Main finding</div>'


def predictors():
    C, M = rd("eval1_contrasts"), rd("eval1_a1_metrics")
    rows = []
    for c in COMPS:
        row = [f"<b>{CLAB[c]}</b>" if c in ("#1", "#2", "#3", "#4") else CLAB[c]]
        for g in G:
            x = C[(C.generator == g) & (C.comparison == c)].iloc[0]
            row.append(B.ci(x.nll_reduction, x.nll_reduction_lo, x.nll_reduction_hi, d=3)
                       + f'<br><span class="iv">AUROC {x.auroc_gain:+.3f} [{x.auroc_gain_lo:+.3f}, {x.auroc_gain_hi:+.3f}]; '
                         f'{int(x.types_improved)}/15 types</span>')
        rows.append(row)
    e1 = B.table(["Comparison"] + [f"{GS[g]}: NLL reduction [95% CI]" for g in G], rows, "e1")
    PL = [("REF_structure", "Structure only"), ("B1", "B1 = S+P (prompt embedding)"), ("B2", "B2 = S+P+R (+ rule embedding)"),
          ("H1", "H1 = S+H (hidden state in place of the prompt embedding)"), ("H2", "H2 = S+R+H (+ rule embedding)"), ("RCAP", "A2 = S+R+A (attention)"),
          ("B2+H1+A1", "B2+H+A (everything)")]
    mrows = []
    for pr, lab in PL:
        row = [lab]
        for g in G:
            x = M[(M.generator == g) & (M.predictor == pr)].iloc[0]
            row.append(f"{x.nll:.3f} / {x.auroc:.3f}")
        mrows.append(row)
    mtab = B.table(["Predictor (test)"] + [f"{GS[g]}: NLL / AUROC" for g in G], mrows)
    win = {g: [c for c in ("#1", "#2", "#3", "#5", "#6", "#7", "#8") if C[(C.generator == g) & (C.comparison == c)].nll_reduction_lo.iloc[0] > 0] for g in G}
    c4 = {g: C[(C.generator == g) & (C.comparison == "#4")].iloc[0] for g in G}
    best = {g: M[(M.generator == g) & (M.predictor == "B2+H1+A1")].iloc[0] for g in G}
    b1 = {g: M[(M.generator == g) & (M.predictor == "B1")].iloc[0] for g in G}
    say1 = ('<div class="say"><b>Yes: the model\'s own pre-generation state predicts which rules it will break, better than '
            'strong text embeddings, in every model.</b> Hidden-state and attention probes beat the embedding baselines on every '
            'comparison that adds model internals (#1–3 and #5–8: ' + "; ".join(f"{GS[g]} {len(win[g])} of 7 with the interval above 0" for g in G)
            + '). Adding attention on top of the hidden state (#4) helps only a little: '
            + "; ".join(f"{GS[g]} {c4[g].nll_reduction:+.3f} [{c4[g].nll_reduction_lo:+.3f}, {c4[g].nll_reduction_hi:+.3f}]" for g in G)
            + '. The best predictor reaches AUROC ' + " / ".join(f"{best[g].auroc:.3f}" for g in G) + ' against '
            + " / ".join(f"{b1[g].auroc:.3f}" for g in G) + ' for B1 (Llama / Gemma-2B / Gemma-9B).</div>')
    note1 = ('<p class="note">NLL reduction per response-rule outcome (positive = the candidate is better), with paired 95% intervals '
             'from resampling the 22 test pools (10,000 draws, seed 20261203), as in the frozen test pre-specification. Below each: '
             'AUROC gain and the number of the 15 rule types on which the candidate has lower NLL. Bold rows are the primary '
             'comparisons. Green = candidate significantly better; red = significantly worse. Predictors were selected on the 50 training groups and frozen before the test set was scored.</p>')

    FAC = [("position", "Position"), ("append", "Append"), ("companion", "Companion"), ("task", "Task")]
    SK = {f: rd(f"eval2_{f}_skill") for f, _ in FAC}
    rows2 = []
    for c in COMPS:
        row = [f"<b>{CLAB[c]}</b>" if c in ("#1", "#2", "#3", "#4") else CLAB[c]]
        for f, _ in FAC:
            S = SK[f]
            cell = []
            for g in G:
                x = S[(S.generator == g) & (S.stratum == "macro") & (S.quantity == f"dmse_{c}")].iloc[0]
                cell.append(f'<span class="iv">{GS[g]}</span> ' + B.ci(1e3 * x.est, 1e3 * x["lo"], 1e3 * x["hi"]))
            row.append("<br>".join(cell))
        rows2.append(row)
    e2 = B.table(["Comparison"] + [l + " (Δ-MSE ×10⁻³)" for _, l in FAC], rows2, "e2")

    def allpos(c, f):
        S = SK[f]
        return all(S[(S.generator == g) & (S.stratum == "macro") & (S.quantity == f"dmse_{c}")]["lo"].iloc[0] > 0 for g in G)

    def allneg(c, f):
        S = SK[f]
        return all(S[(S.generator == g) & (S.stratum == "macro") & (S.quantity == f"dmse_{c}")]["hi"].iloc[0] < 0 for g in G)
    def c3txt():
        better, worse = [], []
        for f, l in FAC:
            S = SK[f]
            x = S[(S.stratum == "macro") & (S.quantity == "dmse_#3")].set_index("generator")
            b = [GS[g] for g in G if x.loc[g, "lo"] > 0]
            w = [GS[g] for g in G if x.loc[g, "hi"] < 0]
            if b:
                better.append(f"{l.lower()} ({', '.join(b)})")
            if w:
                worse.append(f"{l.lower()} ({', '.join(w)})")
        return ("better on " + ("; ".join(better) or "nothing") + ", worse on " + ("; ".join(worse) or "nothing")
                + ", no clear difference elsewhere")
    h2 = [l for f, l in FAC if allpos("#2", f)]
    a4 = [l for f, l in FAC if allneg("#4", f)]
    say2 = ('<div class="say"><b>For forecasting how risk shifts between matched prompts, the hidden-state probe is the one that '
            'helps.</b> H2 beats B2 (#2) on ' + (", ".join(h2) if h2 else "no") + ' in all three models (every interval above 0). '
            'The attention probe does not: A2 tracks the shifts worse than H2 (#4) for ' + (", ".join(a4) if a4 else "no factor")
            + ' in all three models. A2 against B2 (#3): ' + c3txt() + '. So attention helps rank who will break which '
              'rule (Evaluation 1) but not how risk moves when one thing about the prompt changes.</div>')
    note2 = ('<p class="note">Δ-MSE skill on matched contrasts (cards A–D): the candidate\'s reduction in squared error between predicted '
             'and observed changes in violation risk, relative to the comparator, ×10⁻³; positive = the candidate tracks the observed '
             'changes better. Macro average with the paper\'s weights (equal per k or transition, then pool, task, context); paired '
             '22-pool bootstrap intervals. Green = candidate significantly better; red = significantly worse; grey = interval includes 0.</p>')
    css = ("<style>table.e1 td.n,table.e2 td.n{white-space:normal;min-width:190px}"
           "table.e1 .pos,table.e2 .pos{color:var(--ok)}table.e1 td .neg,table.e2 td .neg{color:#dc2626}</style>")
    return (f'<section id="pred"><div class="wrap">{css}'
            '<h2>Can a probe tell which rules will break?</h2>'
            '<h3>Evaluation 1: who will break which rule</h3>' + KP + say1 + e1 + note1 + '</div>' + mtab
            + '<h3>Evaluation 2: does the predictor forecast how risk changes under A–D?</h3>' + KP + say2 + e2 + note2 + '</div>'
            + '</div></section>')



def verdict_fix(page):
    """Update the verdict rows for more rules (k) and position to the v2 findings (numbers from saved tables)."""
    C = pd.read_csv(TAB / "append_curve_test.csv")
    LM = pd.read_csv(TAB / "sig_position_last_mid_test.csv")
    LMt = pd.read_csv(TAB / "sig_position_last_mid_train.csv")

    def c(g, tr):
        return C[(C.generator == g) & (C.subset == "rest") & (C.transition == tr)].effect_pp.iloc[0]

    def lm(D, g, col="pp"):
        return D[(D.generator == g) & (D.contrast == "last_mid")][col].iloc[0]
    old_k = ("Each appended rule adds about +1 to +2 pts to the rules already there (Gemma-9B a steady +1.2 to +1.4)")
    new_k = ("Each added rule raises the risk of the rules already there at every step in every model (card B): Llama's cost per rule "
             f"grows ({c('llama', '2->3'):+.1f} &rarr; {c('llama', '8->9'):+.1f} pts), Gemma-2B's is about {c('gemma2b', '3->4'):+.1f} and shrinks "
             f"slightly at high k, Gemma-9B's is about {c('gemma9b', '4->5'):+.1f} and constant. No general rise-then-plateau")
    assert old_k in page
    page = page.replace(old_k, new_k)
    old_p = ("Shared shape: both ends of the list are riskier than the middle in all three models (by 0.5&ndash;3 pts, growing with k for "
             "Llama and Gemma-9B); the dominant end differs (Llama both, Gemma-2B last, Gemma-9B first).")
    new_p = ("Shared shape: the last rule is riskier than the middle rules in every model ("
             + " / ".join(f"{lm(LM, g):+.1f}" for g in G) + " pts, pooled over k, all p &le; 0.001; the same on train); "
             "the first slot is model-specific (riskier for Llama and Gemma-9B, slightly safer for Gemma-2B).")
    assert old_p in page
    page = page.replace(old_p, new_p)
    old_t = "Every type except the ones a model almost never breaks (forbidden words; title for Gemma-9B)."
    new_t = ("All 15 types in every model (permutation test), though tiny for the ones a model almost never breaks (forbidden words; "
             "title for Gemma-9B). The task effect is mostly rule-specific: a task that raises one rule&rsquo;s risk does not raise the "
             "others&rsquo; equally (interaction about as large as the task effect itself).")
    assert old_t in page
    page = page.replace(old_t, new_t)
    return page



def four_effects(page):
    """Nicky 2026-11-29 22:20: only four tested effects (position, increasing k, companion, task); drop rule type (card E)."""
    import re as _re
    # remove card E section and its nav link
    page, n = _re.subn(r'\n<section id="type">.*?</section>\n', "\n", page, count=1, flags=_re.S)
    assert n == 1
    page = page.replace('<a href="#type">E Rule type</a>', "")
    page = page.replace('<a href="#app">B Append</a>', '<a href="#app">B Increasing k</a>')
    page = page.replace('<a href="#k">More rules</a>', '<a href="#k">Failure vs k</a>')
    # verdict: drop the rule-type row, rename and reorder rows to A-D
    page, n = _re.subn(r'<tr><td><b>Rule type</b>.*?</tr>', "", page, count=1, flags=_re.S)
    assert n == 1
    rows = {}
    for key in ("More rules (k)", "Position", "Companion rules", "Task"):
        m = _re.search(r'<tr><td><b>' + _re.escape(key) + r'</b>.*?</tr>', page, flags=_re.S)
        rows[key] = m.group(0)
    start = page.index(rows["More rules (k)"])
    end = page.index(rows["Task"]) + len(rows["Task"])
    k_row = rows["More rules (k)"].replace("<b>More rules (k)</b>", "<b>Increasing k</b>")
    page = page[:start] + rows["Position"] + "\n" + k_row + "\n" + rows["Companion rules"] + "\n" + rows["Task"] + page[end:]
    old = (" Forbidden-word rules are almost never broken and barely react to anything; counting and format rules (paragraphs, "
           "sentences, quotation marks, bullet lists, uppercase words, placeholders) react to everything.")
    assert old in page
    page = page.replace(old, "")
    page = page.replace("<h2>Verdict: which controlled factors change violation risk?</h2>",
                        "<h2>Verdict: the four tested effects (A position, B increasing k, C companion, D task)</h2>")
    return page


def main_boxes(page):
    """Red boxes for main-paper items that come from the base page: the verdict table and the failure figure."""
    import re as _re
    page, n = _re.subn(r'(<section id="verdict"><div class="wrap">\s*<h2>[^<]*</h2>)(.*?)(</div></section>)',
                       lambda m: m.group(1) + KP + m.group(2) + '</div>' + m.group(3), page, count=1, flags=_re.S)
    assert n == 1, "verdict"
    i = page.index('<section id="k">')
    j = page.index('<div class="chart">', i)
    f = page.index('<figure><img src="figures/f0_failure_by_k.png"', i)
    fe = page.index('</figure>', f) + len('</figure>')
    page = page[:j] + KP + page[j:fe] + '</div>' + page[fe:]
    return page


def main():
    page = SRC_PAGE.read_text()
    new = {"pos": position(), "app": append(), "comp": companion(), "task": task()}
    pat = re.compile(r'<section id="pred"><div class="wrap">.*?</div></section>', re.S)
    page, n = pat.subn(lambda _m: predictors(), page, count=1)
    assert n == 1, "pred"
    page = page.replace('href="#pred">Predictors (pending)', 'href="#pred">Predictors')
    page = page.replace("Which rules a probe could have flagged in advance comes next, once the predictors are fitted.",
                        "The last section shows how well probes on the model\'s own pre-generation state could have flagged, in advance, which rules would break.".replace("\\'", "'"))
    for sid, body in new.items():
        pat = re.compile(rf'<section id="{sid}"><div class="wrap">.*?</div></div></section>', re.S)
        page, n = pat.subn(lambda _m: f'<section id="{sid}"><div class="wrap">{body}</div></section>', page, count=1)
        assert n == 1, sid
    extra_css = ("h4{font-family:var(--display);font-size:15px;font-weight:600;margin:6px 0 0}"
                 "details{background:var(--sunk);border-radius:10px;padding:10px 14px;display:grid;gap:12px}"
                 "summary{cursor:pointer;font-weight:600;font-size:14px}"
                 ".keybox{border:2.5px solid #dc2626;border-radius:14px;padding:16px;display:grid;gap:12px;position:relative;margin-top:8px}"
                 ".keylabel{position:absolute;top:-11px;left:14px;background:#dc2626;color:#fff;font:600 11.5px/1 var(--body);"
                 "letter-spacing:.05em;text-transform:uppercase;padding:5px 9px;border-radius:6px}"
                 ".keybox td:first-child{white-space:nowrap}.keybox tbody tr:first-child td{background:#fef2f2}"
                 "@media (prefers-color-scheme: dark){.keybox tbody tr:first-child td{background:#3a1717}}"
                 ".keybox.plain tbody tr:first-child td{background:none}.keybox.plain td:first-child{white-space:normal}")
    page = page.replace("</style>", extra_css + "</style>", 1)
    page = page.replace("Generators: Llama-3.1-8B-Instruct and Gemma-2-2B-it, 5 responses per prompt.",
                        "Generators: Llama-3.1-8B-Instruct, Gemma-2-2B-it and Gemma-2-9B-it, 5 responses per prompt. Cards A–D revised 2026-11-29 (pilots/results_page_v2).")
    page = verdict_fix(page)
    page = four_effects(page)
    page = main_boxes(page)
    (PAGE / "index.html").write_text(page)
    for p in PAGE.joinpath("figures").glob("*.png"):
        p.unlink()
    used = set(re.findall(r'src="figures/([^"]+)"', page))
    for name in used:
        src = FIG / name if (FIG / name).exists() else OLDFIG / name
        shutil.copy(src, PAGE / "figures" / name)
    print("figures used:", sorted(used))


if __name__ == "__main__":
    main()
