"""Designed-difficulty analyses (new for the difficulty build; replaces K10's factor E terciles, whose 'difficulty'
was inferred from k = 1 rates). Every number is a pool-level statistic: equal weight per pool (seed group), paired
pool bootstrap (B = 10,000, seed 20261203, percentile 95% intervals) and, for contrasts, a pool-level sign-flip
permutation test (100,000 flips; ev.sigtests.signflip). TRAIN by default; TEST only after its prespec.

Tables (results/difficulty/probe/tables/):
  levels_grid.csv           violation rate by rule level x task step level (pool -> rule -> rows), plus margins
  levels_by_k.csv           violation rate by rule level x k
  levels_type.csv           violation rate by rule type x rule level x step level (descriptive, no intervals)
  levels_rule_contrast.csv  rule-level effect (hard - easy, medium - easy; between rules, same pools), overall and
                            within each step level
  levels_step_matched.csv   step effect matched on the exact ordered rule configuration (same pool, same rules, only
                            the task's step level differs): s12 - s02, s20 - s02, s20 - s12, for all targets and by
                            target rule level; and the interaction (hard - easy) x (s20 - s02) and (medium - easy)
  levels_step_skill.csv     Evaluation 2 Delta-MSE of predicted vs observed matched step shifts, by target rule level
                            (skipped when only observed outcomes are available)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import matches
from .common import COMPS, GENS, OBSERVED_ONLY, PREDS, data
from .sigtests import signflip
from .stats import Boot, group_table

LEVELS = ["easy", "medium", "hard"]
STEPS = ["s02", "s12", "s20"]
PP = 100.0


def _pool_means(tab: pd.DataFrame, boot: Boot):
    """tab: rows = strata, columns = pools (NaN = absent). Returns point (S,), boot (B, S), pool matrix X (S, G)."""
    X = tab.reindex(columns=boot.groups).to_numpy(float)
    S = ~np.isnan(X)
    res = []
    for W in (boot.one, boot.M):
        with np.errstate(invalid="ignore", divide="ignore"):
            res.append((W @ np.nan_to_num(X).T) / (W @ S.T.astype(float)))
    return res[0][0], res[1], X


def _ci(b):
    b = b[np.isfinite(b)]
    return (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))) if len(b) else (np.nan, np.nan)


def _contrast(gen, name, tab, a, b, boot, extra=None):
    """Pool-level contrast row a - b of a strata x pools table (pp), with bootstrap CI and sign-flip p."""
    pt, bt, X = _pool_means(tab, boot)
    idx = list(tab.index)
    ia, ib = idx.index(a), idx.index(b)
    est, bd = pt[ia] - pt[ib], bt[:, ia] - bt[:, ib]
    both = ~np.isnan(X[ia]) & ~np.isnan(X[ib])
    lo, hi = _ci(bd)
    return {"generator": gen, "contrast": name, "est_pp": PP * est, "lo": PP * lo, "hi": PP * hi,
            "p_signflip": signflip(X[ia, both] - X[ib, both]), "n_pools": int(both.sum()),
            "pools_positive": int(((X[ia] - X[ib])[both] > 0).sum()), **(extra or {})}


def _rate_table(d, strata):
    """Pool x strata violation rate: rows -> rule (mean of its rows) -> pool, equal weight at each level."""
    r = d.groupby(strata + ["group_id", "rule_id"], observed=True).p_obs.mean()
    r = r.groupby(level=list(range(len(strata) + 1)), observed=True).mean()
    return r.unstack("group_id")


def _grid(d, gen, boot):
    rows = []
    for strata in (["level", "task_level"], ["level"], ["task_level"], []):
        if strata:
            tab = _rate_table(d, strata)
        else:
            tab = _rate_table(d.assign(_all="all"), ["_all"])
        pt, bt, X = _pool_means(tab, boot)
        for s, key in enumerate(tab.index):
            key = key if isinstance(key, tuple) else (key,)
            rec = dict(zip(strata, key)) if strata else {}
            lo, hi = _ci(bt[:, s])
            rows.append({"generator": gen, "level": rec.get("level", "all"), "task_level": rec.get("task_level", "all"),
                         "rate_pct": PP * pt[s], "lo": PP * lo, "hi": PP * hi, "n_pools": int((~np.isnan(X[s])).sum())})
    return pd.DataFrame(rows)


def _by_k(d, gen, boot):
    rows = []
    for lv in LEVELS + ["all"]:
        x = d if lv == "all" else d[d.level == lv]
        tab = _rate_table(x, ["k"])
        pt, bt, X = _pool_means(tab, boot)
        for s, k in enumerate(tab.index):
            lo, hi = _ci(bt[:, s])
            rows.append({"generator": gen, "level": lv, "k": int(k), "rate_pct": PP * pt[s], "lo": PP * lo, "hi": PP * hi,
                         "n_pools": int((~np.isnan(X[s])).sum())})
    return pd.DataFrame(rows)


def _rule_contrasts(d, gen, boot):
    rows = []
    for tl in ["all"] + STEPS:
        x = d if tl == "all" else d[d.task_level == tl]
        tab = _rate_table(x, ["level"])
        for a in ("hard", "medium"):
            rows.append(_contrast(gen, f"{a} - easy", tab, a, "easy", boot, {"task_level": tl}))
        rows.append(_contrast(gen, "hard - medium", tab, "hard", "medium", boot, {"task_level": tl}))
    return pd.DataFrame(rows)


def _step_pairs(d):
    """Matched task pairs (ev.matches task_pairs: same pool, configuration and target; tasks differ in step level)."""
    x = d.set_index(["prompt_id", "rule_id"])
    t = matches.load("task_pairs")
    ka = pd.MultiIndex.from_arrays([t.prompt_a, t.rule_id])
    kb = pd.MultiIndex.from_arrays([t.prompt_b, t.rule_id])
    t["pa"], t["pb"] = x.p_obs.reindex(ka).values, x.p_obs.reindex(kb).values
    t["level"] = x.level.reindex(ka).values
    assert t[["pa", "pb", "level"]].notna().all().all()
    assert (t.family_a < t.family_b).all(), "task pairs must be oriented low step -> high step (sorted task ids)"
    t["step_pair"] = t.family_b + "-" + t.family_a
    t["dobs"] = t.pb - t.pa
    for p in ([] if OBSERVED_ONLY else PREDS):
        t[f"d_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
    t["cfg_target"] = t.config_id + "|" + t.rule_id
    return t


def _step_matched(t, gen, boot):
    rows = []
    lv_ = ["k", "cfg_target"]
    for sp in ("s12-s02", "s20-s02", "s20-s12"):
        s = t[t.step_pair == sp]
        tab = group_table(s.assign(_all="all"), ["dobs"], ["_all"], lv_)["dobs"]
        pt, bt, X = _pool_means(tab, boot)
        lo, hi = _ci(bt[:, 0])
        rows.append({"generator": gen, "contrast": sp, "target_level": "all", "est_pp": PP * pt[0], "lo": PP * lo,
                     "hi": PP * hi, "p_signflip": signflip(X[0][~np.isnan(X[0])]), "n_pools": int((~np.isnan(X[0])).sum())})
        tab = group_table(s, ["dobs"], ["level"], lv_)["dobs"]
        pt, bt, X = _pool_means(tab, boot)
        idx = list(tab.index)
        for i, lv in enumerate(idx):
            lo, hi = _ci(bt[:, i])
            rows.append({"generator": gen, "contrast": sp, "target_level": lv, "est_pp": PP * pt[i], "lo": PP * lo,
                         "hi": PP * hi, "p_signflip": signflip(X[i][~np.isnan(X[i])]), "n_pools": int((~np.isnan(X[i])).sum())})
        for a in ("hard", "medium"):  # interaction: does the step effect grow with rule difficulty?
            if a in idx and "easy" in idx:
                r = _contrast(gen, f"({a} - easy) x ({sp})", tab, a, "easy", boot)
                rows.append({**r, "target_level": f"{a} - easy"})
    return pd.DataFrame(rows)


def _step_skill(t, gen, boot):
    """Delta-MSE (comparator - candidate) of predicted vs observed matched step shifts, x1e-3, by target level."""
    rows = []
    for p in PREDS:
        t[f"se_{p}"] = (t[f"d_{p}"] - t.dobs) ** 2
    for cid, c, k, lab, prim in COMPS:
        t[f"dmse_{cid}"] = t[f"se_{c}"] - t[f"se_{k}"]
    for lv in ["all"] + LEVELS:
        s = t if lv == "all" else t[t.level == lv]
        for cid, c, k, lab, prim in COMPS:
            tab = group_table(s.assign(_all="all"), [f"dmse_{cid}"], ["_all"], ["step_pair", "k", "cfg_target"])[f"dmse_{cid}"]
            pt, bt, X = _pool_means(tab, boot)
            lo, hi = _ci(bt[:, 0])
            rows.append({"generator": gen, "target_level": lv, "comparison": cid, "label": lab, "primary": prim,
                         "dmse_x1e3": 1e3 * pt[0], "lo": 1e3 * lo, "hi": 1e3 * hi,
                         "n_pools": int((~np.isnan(X[0])).sum())})
    return pd.DataFrame(rows)


def _types(d, gen):
    r = d.groupby(["type_id", "level", "task_level"]).agg(v=("v", "sum"), n=("n", "sum"), pools=("group_id", "nunique"),
                                                          rules=("rule_id", "nunique")).reset_index()
    r["rate_pct"] = PP * r.v / r.n
    return r.assign(generator=gen)


def figure(T) -> str:
    """Lead difficulty figure: (A) violation rate by step level, one line per rule level, per model; (B) matched
    s20 - s02 step effect by rule level, per model. 95% pool-bootstrap intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .common import GEN_LABEL
    from .figures import COL, GRID, _save
    g = pd.read_csv(T / "levels_grid.csv")
    s = pd.read_csv(T / "levels_step_matched.csv")
    gens = [x for x in GENS if x in set(g.generator)]
    fig, axes = plt.subplots(1, len(gens) + 1, figsize=(4.4 * (len(gens) + 1), 4.0), constrained_layout=True, squeeze=False)
    axes = axes[0]
    lc = {"easy": "#2E7D57", "medium": "#B7791F", "hard": "#C2410C"}
    for ax, gen in zip(axes, gens):
        for lv in LEVELS:
            x = g[(g.generator == gen) & (g.level == lv) & (g.task_level.isin(STEPS))].set_index("task_level").reindex(STEPS)
            ax.errorbar(range(3), x.rate_pct, yerr=[x.rate_pct - x.lo, x.hi - x.rate_pct], fmt="-o", color=lc[lv],
                        capsize=0, lw=2, ms=4, label=f"{lv} rules")
        ax.set_xticks(range(3), ["2 steps", "12 steps", "20 steps"])
        ax.set_title(f"{GEN_LABEL[gen]}", loc="left", fontsize=10)
        ax.set_ylabel("rule checks violated (%)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].legend(fontsize=8, frameon=False)
    ax = axes[-1]
    for i, gen in enumerate(gens):
        x = s[(s.generator == gen) & (s.contrast == "s20-s02") & s.target_level.isin(LEVELS)].set_index("target_level").reindex(LEVELS)
        off = (i - (len(gens) - 1) / 2) * 0.18
        ax.errorbar(np.arange(3) + off, x.est_pp, yerr=[x.est_pp - x.lo, x.hi - x.est_pp], fmt="o", color=COL[gen],
                    capsize=0, ms=5, label=GEN_LABEL[gen])
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.set_xticks(range(3), LEVELS)
    ax.set_title("Step effect (20 − 2 steps), same rules", loc="left", fontsize=10)
    ax.set_ylabel("change in violation (pts)")
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, "levels_rule_x_step")


def run(T) -> None:
    acc = {k: [] for k in ("grid", "by_k", "type", "rule_contrast", "step_matched", "step_skill")}
    for gen in GENS:
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        acc["grid"].append(_grid(d, gen, boot))
        acc["by_k"].append(_by_k(d, gen, boot))
        acc["type"].append(_types(d, gen))
        acc["rule_contrast"].append(_rule_contrasts(d, gen, boot))
        t = _step_pairs(d)
        acc["step_matched"].append(_step_matched(t, gen, boot))
        if not OBSERVED_ONLY:
            acc["step_skill"].append(_step_skill(t, gen, boot))
        print(gen, "levels done", flush=True)
    for k, v in acc.items():
        if v:
            pd.concat(v, ignore_index=True).to_csv(T / f"levels_{k}.csv", index=False)
    print(figure(T))


if __name__ == "__main__":
    from .paths import EVAL_DIR
    (EVAL_DIR / "tables").mkdir(parents=True, exist_ok=True)
    run(EVAL_DIR / "tables")
