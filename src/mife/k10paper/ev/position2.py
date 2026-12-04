"""Position, reworked (owner request 2026-11-28): ends vs middle contrasts, slot-shape curves and a permutation test of
the per-type position RMS. TEST observed outcomes only. Writes tables/pos2_*.csv and figures/pos2_*.png.

Slot risk s_j of a context (group, task, subset, target) = mean observed violation rate over the prompts that put the
target in slot j (balanced orders). For k >= 3:
  first - middle = s_1 - mean(s_2..s_{k-1});  last - middle = s_k - mean(...);  ends - middle = mean(s_1, s_k) - mean(...)
Aggregation: equal weight context -> task -> pool, per k; 22-pool paired bootstrap (10,000 draws, seed 20261203).
Permutation test (per rule type x model): statistic = mean over contexts of the variance of the k slot means; null =
slot labels shuffled among the prompts of each context (1,000 draws), which keeps each context's prompts and rates and
includes binomial noise automatically. p = (1 + #null >= observed) / 1001; Benjamini-Hochberg across all type x model."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import kdata  # noqa: E402
from .common import GEN_LABEL, GENS, short_type  # noqa: E402
from .figures import BASE, COL, GRID, INK2, MUTED, _save, _types, heat  # noqa: E402
from .matches import FIXED_TYPES, load  # noqa: E402
from .paths import EVAL_DIR, SPLIT  # noqa: E402
from .stats import Boot, estimate, group_table  # noqa: E402

T = EVAL_DIR / "tables"
KS = list(range(3, 11))


def cells(gen):
    c = load("position_cells")
    L = kdata.labels_prompt_rule(gen, SPLIT)
    L["p"] = L.v / L.n
    x = L.set_index(["prompt_id", "rule_id"]).p
    c["p"] = x.reindex(pd.MultiIndex.from_arrays([c.prompt_id, c.rule_id])).values
    assert c.p.notna().all()
    return c


def contrasts(c):
    s = c.groupby(["ctx", "slot"], sort=False).agg(p=("p", "mean"), group_id=("group_id", "first"),
                                                     task_key=("task_key", "first"), k=("k", "first"),
                                                     type_id=("type_id", "first")).reset_index()
    s["mean_k"] = s.groupby("ctx").p.transform("mean")
    s["dev"] = s.p - s.mean_k
    w = s[s.k >= 3]
    first = w[w.slot == 1].set_index("ctx").p
    last = w[w.slot == w.k].set_index("ctx").p
    mid = w[(w.slot > 1) & (w.slot < w.k)].groupby("ctx").p.mean()
    meta = w.drop_duplicates("ctx").set_index("ctx")[["group_id", "task_key", "k", "type_id"]]
    C = meta.assign(first_mid=first - mid, last_mid=last - mid, ends_mid=(first + last) / 2 - mid).reset_index()
    # k >= 2: last minus the mean of all other slots, and last minus the second-to-last slot
    v = s[s.k >= 2]
    lastv = v[v.slot == v.k].set_index("ctx").p
    others = v[v.slot < v.k].groupby("ctx").p.mean()
    prev = v[v.slot == v.k - 1].set_index("ctx").p
    meta2 = v.drop_duplicates("ctx").set_index("ctx")[["group_id", "task_key", "k", "type_id"]]
    C2 = meta2.assign(last_others=lastv - others, last_prev=lastv - prev).reset_index()
    return s, C, C2


def perm_test(c, n_perm=1000, seed=20261128):
    rng = np.random.default_rng(seed)
    out = []
    for t, d in c.groupby("type_id"):
        d = d.sort_values(["ctx", "slot"])
        ci = pd.factorize(d.ctx)[0]
        nctx = ci.max() + 1
        k = d.groupby("ctx", sort=False).k.first().values
        slot = d.slot.values - 1
        p = d.p.values
        # (context, slot) cell index; each context has k slots
        off = np.zeros(nctx + 1, dtype=np.int64)
        off[1:] = np.cumsum(k)
        cell_n = np.bincount(off[ci] + slot, minlength=off[-1])

        def stat(sl):
            cell = off[ci] + sl
            m = np.bincount(cell, weights=p, minlength=off[-1]) / cell_n
            ctx_of_cell = np.repeat(np.arange(nctx), k)
            mu = np.bincount(ctx_of_cell, weights=m, minlength=nctx) / k
            var = np.bincount(ctx_of_cell, weights=(m - mu[ctx_of_cell]) ** 2, minlength=nctx) / k
            return var.mean()
        obs = stat(slot)
        null = np.empty(n_perm)
        for b in range(n_perm):
            order = np.argsort(ci + rng.random(len(ci)), kind="stable")  # permutation within each context
            sl = np.empty_like(slot)
            sl[order] = slot[np.argsort(ci, kind="stable")]  # rows of a context receive that context's slot labels in random order
            null[b] = stat(sl)
        out.append({"type_id": t, "stat_obs": obs, "null_mean": null.mean(), "null_q95": np.quantile(null, 0.95),
                    "p_perm": (1 + (null >= obs).sum()) / (n_perm + 1), "n_contexts": int(nctx)})
    return pd.DataFrame(out)


def bh(p):
    p = np.asarray(p)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def run_extra():
    """Only the k-level contrasts (incl. last - others, last - second-to-last); no permutation test."""
    rows = []
    for gen in GENS:
        c = cells(gen)
        boot = Boot(sorted(c.group_id.unique()))
        s, C, C2 = contrasts(c)
        for name, D in (("ends_mid", C), ("first_mid", C), ("last_mid", C), ("last_others", C2), ("last_prev", C2)):
            tabs = group_table(D, [name], ["k"], ["task_key", "ctx"])
            for kk, r in zip(tabs[name].index, estimate(tabs, boot, lambda m: 100 * m[name], strata_mean=False, with_loo=False)):
                rows.append({"generator": gen, "contrast": name, "k": int(kk), "pp": r["est"], "lo": r["lo"], "hi": r["hi"]})
        print(gen, flush=True)
    pd.DataFrame(rows).to_csv(T / "pos2_ends_by_k.csv", index=False)
    rms_figure()


def rms_figure():
    """Panel A only: per-type noise-adjusted position RMS, filled = permutation BH q < 0.05."""
    PT = pd.read_csv(T / "pos2_perm_test.csv")
    rms = pd.read_csv(T / "eval2_position_rms_by_type.csv")
    types = _types(rms)
    NG = len(GENS)
    fig, ax = plt.subplots(figsize=(8, 6.4), constrained_layout=True)
    y = np.arange(len(types))
    for i, g in enumerate(GENS):
        s = rms[rms.generator == g].set_index("type_id").reindex(types)
        q = PT[PT.generator == g].set_index("type_id").reindex(types).q_bh
        off = (i - (NG - 1) / 2) * 0.25
        ax.errorbar(s.rms_pp, y + off, xerr=[s.rms_pp - s.rms_lo, s.rms_hi - s.rms_pp], fmt="none", ecolor=COL[g], elinewidth=1.3)
        sig = (q < 0.05).values
        ax.scatter(s.rms_pp[sig], (y + off)[sig], s=32, color=COL[g], zorder=3, label=GEN_LABEL[g])
        ax.scatter(s.rms_pp[~sig], (y + off)[~sig], s=32, facecolor="white", edgecolor=COL[g], zorder=3)
    ax.set_yticks(y, [short_type(t) for t in types])
    ax.invert_yaxis()
    ax.axhline(sum(t in FIXED_TYPES for t in types) - 0.5, color="#0b0b0b", lw=1.2)
    ax.set_xlim(left=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("noise-adjusted RMS change over all slot pairs (pts)")
    ax.set_title("Position sensitivity by rule type (filled: significant, BH q < 0.05; open: not)", loc="left", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, "pos2_rms_sig")


def run():
    rows_k, rows_tk, rows_dev, perm = [], [], [], []
    for gen in GENS:
        c = cells(gen)
        boot = Boot(sorted(c.group_id.unique()))
        s, C, _ = contrasts(c)
        for name in ("ends_mid", "first_mid", "last_mid"):
            tabs = group_table(C, [name], ["k"], ["task_key", "ctx"])
            for kk, r in zip(tabs[name].index, estimate(tabs, boot, lambda m: 100 * m[name], strata_mean=False, with_loo=False)):
                rows_k.append({"generator": gen, "contrast": name, "k": int(kk), "pp": r["est"], "lo": r["lo"], "hi": r["hi"]})
            tabs = group_table(C, [name], ["type_id", "k"], ["task_key", "ctx"])
            for (t, kk), r in zip(tabs[name].index, estimate(tabs, boot, lambda m: 100 * m[name], strata_mean=False, with_loo=False)):
                rows_tk.append({"generator": gen, "contrast": name, "type_id": t, "k": int(kk), "pp": r["est"], "lo": r["lo"],
                                "hi": r["hi"], "n_pools": r["n_groups"]})
        tabs = group_table(s, ["dev"], ["k", "slot"], ["task_key", "ctx"])
        for (kk, j), r in zip(tabs["dev"].index, estimate(tabs, boot, lambda m: 100 * m["dev"], strata_mean=False, with_loo=False)):
            rows_dev.append({"generator": gen, "k": int(kk), "slot": int(j), "dev_pp": r["est"], "lo": r["lo"], "hi": r["hi"]})
        pt = perm_test(c)
        pt["generator"] = gen
        perm.append(pt)
        print(gen, "done", flush=True)
    K, TK, DV, PT = map(pd.DataFrame, (rows_k, rows_tk, rows_dev, [None]))
    PT = pd.concat(perm, ignore_index=True)
    PT["q_bh"] = bh(PT.p_perm.values)
    K.to_csv(T / "pos2_ends_by_k.csv", index=False)
    TK.to_csv(T / "pos2_ends_type_k.csv", index=False)
    DV.to_csv(T / "pos2_slot_deviation.csv", index=False)
    PT.to_csv(T / "pos2_perm_test.csv", index=False)
    figures()


def figures():
    K, TK, DV, PT = (pd.read_csv(T / f"pos2_{n}.csv") for n in ("ends_by_k", "ends_type_k", "slot_deviation", "perm_test"))
    rms = pd.read_csv(T / "eval2_position_rms_by_type.csv")
    NG = len(GENS)
    # Figure 1: ends - middle by k (all models), then first/last - middle per model
    fig, axes = plt.subplots(1, 1 + NG, figsize=(5 + 4.3 * NG, 4.2), constrained_layout=True, sharey=True)
    ax = axes[0]
    for i, g in enumerate(GENS):
        s = K[(K.generator == g) & (K.contrast == "ends_mid")].sort_values("k")
        x = s.k + (i - (NG - 1) / 2) * 0.12
        ax.errorbar(x, s.pp, yerr=[s.pp - s.lo, s.hi - s.pp], fmt="-o", ms=4, lw=1.8, color=COL[g], label=GEN_LABEL[g])
    ax.axhline(0, color=BASE, lw=1)
    ax.set_title("A. Ends − middle, all models", loc="left")
    ax.set_ylabel("risk difference (pts)")
    ax.legend(fontsize=8, loc="upper left")
    for ax, g in zip(axes[1:], GENS):
        for name, ls, lab in (("first_mid", "--", "first − middle"), ("last_mid", "-", "last − middle")):
            s = K[(K.generator == g) & (K.contrast == name)].sort_values("k")
            x = s.k + (-0.08 if name == "first_mid" else 0.08)
            ax.errorbar(x, s.pp, yerr=[s.pp - s.lo, s.hi - s.pp], fmt="o", ls=ls, ms=4, lw=1.6, color=COL[g],
                        mfc="white" if name == "first_mid" else COL[g], label=lab)
        ax.axhline(0, color=BASE, lw=1)
        ax.set_title(f"{'BCD'[GENS.index(g)]}. Which end, {GEN_LABEL[g]}", loc="left")
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_xticks(KS)
        ax.set_xlabel("rules in the prompt (k)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    _save(fig, "pos2_ends")
    # Figure 2: panel A RMS with permutation significance + ends - middle heatmaps by type x k
    types = _types(rms)
    fig = plt.figure(figsize=(5 + 5 * NG, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(1, 1 + NG, width_ratios=[1.15] + [1] * NG)
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(types))
    for i, g in enumerate(GENS):
        s = rms[rms.generator == g].set_index("type_id").reindex(types)
        q = PT[PT.generator == g].set_index("type_id").reindex(types).q_bh
        off = (i - (NG - 1) / 2) * 0.25
        ax.errorbar(s.rms_pp, y + off, xerr=[s.rms_pp - s.rms_lo, s.rms_hi - s.rms_pp], fmt="none", ecolor=COL[g], elinewidth=1.3)
        sig = (q < 0.05).values
        ax.scatter(s.rms_pp[sig], (y + off)[sig], s=30, color=COL[g], zorder=3, label=GEN_LABEL[g])
        ax.scatter(s.rms_pp[~sig], (y + off)[~sig], s=30, facecolor="white", edgecolor=COL[g], zorder=3)
    ax.set_yticks(y, [short_type(t) for t in types])
    ax.invert_yaxis()
    ax.axhline(sum(t in FIXED_TYPES for t in types) - 0.5, color="#0b0b0b", lw=1.2)
    ax.set_xlim(left=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("noise-adjusted RMS change over all slot pairs (pts)")
    ax.set_title("A. Position sensitivity (filled: permutation q < 0.05)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=NG, fontsize=8)
    vmax = np.nanquantile(np.abs(TK[TK.contrast == "ends_mid"].pp), 0.98)
    for i, g in enumerate(GENS):
        axh = fig.add_subplot(gs[i + 1])
        M = TK[(TK.generator == g) & (TK.contrast == "ends_mid")].pivot(index="type_id", columns="k", values="pp").reindex(types).reindex(columns=KS)
        heat(axh, M.values, types, [f"k={k}" for k in KS], f"{'BCD'[i]}. ends − middle, {GEN_LABEL[g]}", vmax,
             "pts (positive = ends riskier than middle)", fig, rowlab=[short_type(t) for t in types] if i == 0 else [""] * len(types),
             n_fixed_rows=sum(t in FIXED_TYPES for t in types))
    _save(fig, "pos2_type_figure")
    # Figure 3: slot shape (deviation from each k's mean)
    ks = list(range(2, 11))
    fig, axes = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 3.6), constrained_layout=True, sharey=True)
    for ax, kk in zip(axes, ks):
        for i, g in enumerate(GENS):
            s = DV[(DV.generator == g) & (DV.k == kk)].sort_values("slot")
            x = s.slot + (i - (NG - 1) / 2) * 0.1
            ax.errorbar(x, s.dev_pp, yerr=[s.dev_pp - s.lo, s.hi - s.dev_pp], fmt="-o", ms=3, lw=1.5, color=COL[g],
                        label=GEN_LABEL[g] if kk == 2 else None)
        ax.axhline(0, color=BASE, lw=1)
        ax.set_xticks(range(1, kk + 1))
        ax.set_title(f"k={kk}", loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlabel("slot")
    axes[0].set_ylabel("slot risk − mean of that k (pts)")
    fig.legend(loc="lower center", ncol=NG, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.08))
    _save(fig, "pos2_slot_shape")


if __name__ == "__main__":
    import sys
    run_extra() if "extra" in sys.argv else run()
