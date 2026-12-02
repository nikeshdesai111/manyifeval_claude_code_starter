"""'Failure first' exhibit (difficulty TRAIN groups; TEST only after its prespec): violations rise with the number of rules.
Writes tables/failure_by_k.csv, tables/failure_type_k1_k10.csv and figures/f0_failure_by_k.png.
Pool-level means (equal weight per pool, then rule/prompt within pool); 95% intervals from the paired pool bootstrap
(10,000 draws, seed 20261203). The K10 LaTeX section writer is not carried over (difficulty text is written from tables)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import kdata  # noqa: E402
from .common import GEN_LABEL, GENS, short_type  # noqa: E402
from .figures import BASE, COL, GRID, INK2, _save, _types  # noqa: E402
from .paths import EVAL_DIR, SPLIT  # noqa: E402
from .stats import Boot  # noqa: E402

T = EVAL_DIR / "tables"


def _ci(tab: pd.DataFrame, boot: Boot):
    """tab: rows = strata, cols = pools (NaN = absent). Equal-weight pool mean per stratum with bootstrap interval."""
    X = tab.reindex(columns=boot.groups).to_numpy(float)
    S = ~np.isnan(X)
    out = []
    for W in (boot.one, boot.M):
        out.append((W @ np.nan_to_num(X).T) / (W @ S.T.astype(float)))
    pt, bt = out[0][0], out[1]
    return pt, np.nanquantile(bt, 0.025, axis=0), np.nanquantile(bt, 0.975, axis=0)


def run():
    rows, trows = [], []
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT).merge(kdata.prompts(SPLIT)[["prompt_id", "group_id", "k"]], on="prompt_id")
        boot = Boot(sorted(L.group_id.unique()))
        L["r"] = L.v / L.n
        rule = L.groupby(["k", "group_id", "rule_id"]).r.mean().groupby(["k", "group_id"]).mean().unstack("group_id")
        V = kdata._labels.__wrapped__(gen, SPLIT) if False else None  # noqa: F841
        if SPLIT != "train":
            kdata.check_test(gen)
        R = pd.read_parquet(kdata.VERIF / f"{gen}_{SPLIT}.parquet", columns=["response_id", "prompt_id", "passed"])
        R["violated"] = (~R.passed.astype(bool)).astype(int)
        allok = (R.groupby("response_id").violated.max() == 0).rename("ok").reset_index()
        allok["prompt_id"] = allok.response_id.str.split(":").str[1]
        pr = allok.groupby("prompt_id").ok.mean().reset_index().merge(kdata.prompts(SPLIT)[["prompt_id", "group_id", "k"]], on="prompt_id")
        allp = pr.groupby(["k", "group_id"]).ok.mean().unstack("group_id")
        for name, tab in (("rule_violation_rate", rule), ("all_rules_followed", allp)):
            pt, lo, hi = _ci(tab, boot)
            for k, a, b, c in zip(tab.index, pt, lo, hi):
                rows.append({"generator": gen, "quantity": name, "k": int(k), "pct": 100 * a, "lo": 100 * b, "hi": 100 * c,
                             "n_pools": int(tab.loc[k].notna().sum())})
        for t, x in L[L.k.isin([1, 10])].groupby("type_id"):
            tab = x.groupby(["k", "group_id"]).r.mean().unstack("group_id")
            pt, lo, hi = _ci(tab, boot)
            for k, a, b, c in zip(tab.index, pt, lo, hi):
                trows.append({"generator": gen, "type_id": t, "k": int(k), "pct": 100 * a, "lo": 100 * b, "hi": 100 * c})
    F, TT = pd.DataFrame(rows), pd.DataFrame(trows)
    T.mkdir(parents=True, exist_ok=True)
    F.to_csv(T / "failure_by_k.csv", index=False)
    TT.to_csv(T / "failure_type_k1_k10.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, q, lab in ((axes[0], "rule_violation_rate", "A. Each rule is violated more often as rules are added"),
                       (axes[1], "all_rules_followed", "B. Responses that follow every rule")):
        for i, gen in enumerate(GENS):
            s = F[(F.generator == gen) & (F.quantity == q)].sort_values("k")
            x = s.k + (i - 0.5) * 0.12
            ax.fill_between(s.k, s.lo, s.hi, color=COL[gen], alpha=0.15, lw=0)
            ax.plot(s.k, s.pct, "-o", color=COL[gen], lw=2.2, ms=5, label=GEN_LABEL[gen])
            e = s.set_index("k")
            dy = 0 if q == "rule_violation_rate" else (14 if i == 0 else 2)
            ax.annotate(f"{e.pct[1]:.0f}% → {e.pct[10]:.0f}%", (10, e.pct[10]), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=8.5, color=COL[gen])
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("number of rules in the prompt (k)")
        ax.set_ylabel("% of rule checks violated" if q == "rule_violation_rate" else "% of responses with zero violations")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlim(0.6, 11.4)
        ax.set_title(lab, loc="left")
        if q == "rule_violation_rate":
            ax.legend(loc="upper left", fontsize=8.5)
    ax = axes[2]
    types = _types(TT)
    y = np.arange(len(types))
    for i, gen in enumerate(GENS):
        s = TT[TT.generator == gen].pivot(index="type_id", columns="k", values="pct").reindex(types)
        off = (i - (len(GENS) - 1) / 2) * 0.25
        ax.hlines(y + off, s[1], s[10], color=COL[gen], lw=1.6, alpha=0.7)
        ax.plot(s[1], y + off, "o", mfc="white", mec=COL[gen], ms=5)
        ax.plot(s[10], y + off, "o", color=COL[gen], ms=5, label=f"{GEN_LABEL[gen].split('-it')[0]}")
    ax.set_yticks(y, [short_type(t) for t in types], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("% violated: k = 1 (open) → k = 10 (filled)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_title("C. The same rule types alone vs among 10 rules", loc="left")
    path = _save(fig, "f0_failure_by_k")
    print(F.pivot_table(index="k", columns=["generator", "quantity"], values="pct").round(1).to_string())
    return path


if __name__ == "__main__":
    run()
