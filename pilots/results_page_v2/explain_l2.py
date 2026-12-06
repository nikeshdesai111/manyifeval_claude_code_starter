"""L2 of PLAN_position_companions_2026-12-05 (TRAIN out of fold, exploratory; existing predictions, no fitting).
Target: the TASK-AVERAGED companion advantage of the probe (H2+T) over text (B2+T). Where does it sit?

Each companion swap (target A, companion B replaced by C, same list otherwise) is oriented by instruction type (the
companion with the smaller type id is "from"), and its triplet mean (average over the pool's three tasks) is split:
  level 1  TYPE COMBINATION   mean over pools of the cell (target type, the two companion types, k, companion
                              before/after the target): what a type-level table could know
  level 2  EXACT SWAP         the exact swap's mean (pool, exact target, exact companions, before/after) minus level 1.
                              Exact instructions and parameters, tied to their pool and to the rest of their list
                              (each exact swap exists at one k inside one fixed remainder of the list)
  level 3  ORDERING           the triplet mean minus its exact swap's mean (orderings / slots of the same lists)
Sums of squares: task-averaged = E_T; level 3 = E_T - E_C2; level 1 + level 2 = E_C2.
Level 1 is estimated from products across DIFFERENT pools only (explain_nested.Multi, 'cross'): unbiased for the
type-combination mean and free of sampling noise; type combinations seen in one pool cannot be told apart from an
exact-swap effect and count as level 2 (weight reported). The in-sample ('naive') level 1, which absorbs a 1/n_pools
share of level 2, is reported beside it. Level 2 = E_C2 - noise - level 1.
THREE-TASK CORRECTION (explain_nested): the three-task mean still contains a third of the task-specific variance.
With P = (exact swap, task): 'specific_stable' = 1.5 x (E_P - E_C2) is the task-specific part that is the same in
every ordering, 'specific_ordering' = 1.5 x the rest of the task-dependent part; 'exact_general' and
'ordering_general' are levels 2 and 3 with their share of that leak removed; level 1 needs no correction (products
across pools). type + exact_general + ordering_general + specific_stable + specific_ordering = total, exactly.
Per level: noise-free size, share captured by each predictor, advantage (x1e3), share of the task-averaged advantage,
and advantage per unit of noise-free variation (= difference in captured share).
Subsets: all; core types only (every type in all 50 pools); by number of pools of the type combination; by parameter
status; by target type.  Pool bootstrap 10,000 draws (subsets 2,000), seed 20261203; p_le0 = one-sided
bootstrap p; jk_se = delete-one-pool jackknife standard error (the bootstrap leaves fewer distinct pools per type
combination than the data have, which shifts its replicates from level 1 towards level 2).
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_l2.py
  --selftest  synthetic check of the cross-pool estimator
Writes tables/explain_l2_train.csv, tables/explain_l2_reconciliation_train.csv
"""
import gc, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_nested as NS
TXT, PRB = "B2+T", "H2+T"
PREDS = ["B2", "H2", TXT, PRB]
LEVELS = ("total", "dep", "avg", "type", "type_naive", "exact", "ordering",
          "general", "specific", "exact_general", "ordering_general", "specific_stable", "specific_ordering")


def quantities(ql, qm):
    W = ql["W"]
    def comp(z):
        et = ql[("T", z)] - ql[("T", "N")]
        e2 = ql[("C2", z)] - ql[("C2", "N")]
        raw = ql[("raw", z)] - ql[("raw", "N")]
        l1 = qm[("C1", "cross", z)]
        dep = raw - et
        pers = (ql[("P", z)] - ql[("P", "N")]) - e2          # task-dependent part that is the same in every ordering of an exact swap
        return {"total": raw / W, "dep": dep / W, "avg": et / W, "type": l1 / W,
                "type_naive": (qm[("C1", "naive", z)] - qm[("C1", "N")]) / W, "exact": (e2 - l1) / W, "ordering": (et - e2) / W,
                # three-task correction: a third of the task-specific variance sits in every three-task mean
                "general": (et - dep / 2) / W, "specific": 1.5 * dep / W,
                "exact_general": (e2 - l1 - pers / 2) / W, "ordering_general": ((et - e2) - (dep - pers) / 2) / W,
                "specific_stable": 1.5 * pers / W, "specific_ordering": 1.5 * (dep - pers) / W}
    sig = comp("y")
    err = {p: comp(p) for p in PREDS}
    out = {"weight_share_single_pool_type_combinations": qm[("C1", "w_single")] / W}
    adv_avg = err[TXT]["avg"] - err[PRB]["avg"]
    for c in LEVELS:
        out[f"signal_{c}_x1e3"] = 1e3 * sig[c]
        for p in PREDS:
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"captured_{c}|{p}"] = 1 - err[p][c] / sig[c]
        for nm, (a, b) in {"tbl": (TXT, PRB), "reg": ("B2", "H2")}.items():
            adv = err[a][c] - err[b][c]
            out[f"advantage_{c}_x1e3|{nm}"] = 1e3 * adv
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"advantage_per_unit_{c}|{nm}"] = adv / sig[c]
        if c in ("type", "exact", "ordering"):
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"advantage_share_of_avg_{c}|tbl"] = (err[TXT][c] - err[PRB][c]) / adv_avg
                out[f"signal_share_of_avg_{c}"] = sig[c] / sig["avg"]
        if c in ("type", "exact_general", "ordering_general"):
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"advantage_share_of_general_{c}|tbl"] = (err[TXT][c] - err[PRB][c]) / (err[TXT]["general"] - err[PRB]["general"])
                out[f"signal_share_of_general_{c}"] = sig[c] / sig["general"]
    return out


def direct(D):
    """Row-level check of the nested identity with the in-sample level 1 (noise not removed; advantage only)."""
    w = D.w.values
    def mean(v, key):
        k = pd.factorize(key)[0]
        return (np.bincount(k, w * v) / np.bincount(k, w))[k]
    res = {}
    for p in (TXT, PRB):
        r = D.y.values - D[f"x_{p}"].values
        mt, m2, m1 = mean(r, D.triplet), mean(r, D.c2), mean(r, D.c1)
        res[p] = [(w * v * v).sum() / w.sum() for v in (mt, m1, m2 - m1, mt - m2)]
    return [res[TXT][i] - res[PRB][i] for i in range(4)]


def selftest():
    rng = np.random.default_rng(0)
    G, C, n = 40, 300, 6
    mu = rng.normal(0, 0.1, C)
    rows = []
    for c in range(C):
        for g in rng.choice(G, size=rng.integers(1, 12), replace=False):
            pe = rng.normal(0, 0.15)                       # pool-specific (level 2) effect
            for _ in range(n):
                rows.append((f"g{g:02d}", c, mu[c] + pe + rng.normal(0, 0.2)))
    D = pd.DataFrame(rows, columns=["group_id", "c1", "y"])
    D["w"], D["V"] = rng.uniform(0.5, 1.5, len(D)), 0.04
    groups = sorted(D.group_id.unique())
    M = NS.Multi(D, [], D.c1.values, groups)
    q = M.get(np.ones((1, len(groups))))
    Wc = D.groupby("c1").w.sum()
    multi = D.groupby("c1").group_id.nunique() > 1
    truth = float((Wc[multi] * mu[multi.values] ** 2).sum() / D.w.sum())
    print("cross %.5f  truth (multi-pool cells) %.5f  naive %.5f" % (q[("C1", "cross", "y")][0] / D.w.sum(), truth, q[("C1", "naive", "y")][0] / D.w.sum()))
    assert abs(q[("C1", "cross", "y")][0] / D.w.sum() - truth) < 0.15 * truth
    print("selftest ok")


def main():
    import encompassing as ENC
    from explain_b1 import strip
    from mife.k10paper import kdata
    from mife.k10paper.ev import common
    from mife.k10paper.ev.paths import SPLIT
    assert SPLIT == "train", "TRAIN only"
    R = kdata.prompt_rules("train").drop_duplicates(["group_id", "rule_id"])
    npools = R.groupby("type_id").group_id.nunique()
    CORE = set(npools[npools == R.group_id.nunique()].index)
    PARAM = set(R[R.kwargs_json != "{}"].type_id)
    orig = common.data
    rows, rec = [], []
    for gen in common.GENS:
        d = NS.load_preds(gen, [TXT, PRB])
        ENC.PREDS, ENC.COMPS = PREDS, []
        common.data = lambda g, _d=d: _d
        D = ENC.build(gen)["companion"][0].copy()
        common.data = orig
        del d; gc.collect()
        D["triplet"] = strip(D.cmp_id) + "|" + D.rule_id
        n = D.groupby("triplet").task_key.nunique()
        D = D[D.triplet.map(n) == 3].copy()
        flip = (D.comp_a_type > D.comp_b_type).values
        s = np.where(flip, -1.0, 1.0)
        D["y"] = D.y.values * s
        for p in PREDS:
            D[f"x_{p}"] = D[f"x_{p}"].values * s
        lo, hi = np.where(flip, D.comp_b, D.comp_a), np.where(flip, D.comp_a, D.comp_b)
        D["combo"] = D.type_id + "|" + D.ct_lo + "~" + D.ct_hi
        D["c1"] = D.combo + "|" + D.k.astype(str) + "|" + D.relative_order
        D["c2"] = D.group_id + "|" + D.rule_id + "|" + lo + "~" + hi + "|" + D.relative_order
        assert (D.groupby("triplet").c2.nunique() == 1).all() and (D.groupby("c2").c1.nunique() == 1).all()
        np_c = D.groupby("combo").group_id.nunique()
        D["pools"] = D.combo.map(np_c).values
        pt = D.type_id.isin(PARAM).values
        ncp = D.comp_a_type.isin(PARAM).values.astype(int) + D.comp_b_type.isin(PARAM).values.astype(int)
        core = (D.type_id.isin(CORE) & D.comp_a_type.isin(CORE) & D.comp_b_type.isin(CORE)).values
        groups = sorted(D.group_id.unique())
        subsets = {"all": np.ones(len(D), bool), "core types only": core,
                   "pools: 1-4": (D.pools < 5).values, "pools: 5-9": ((D.pools >= 5) & (D.pools < 10)).values,
                   "pools: 10-19": ((D.pools >= 10) & (D.pools < 20)).values, "pools: 20+": (D.pools >= 20).values}
        for a, an in ((True, "target has a parameter"), (False, "target has no parameter")):
            for b in (0, 1, 2):
                subsets[f"params: {an}, {b} of 2 companions have one"] = (pt == a) & (ncp == b)
        for t in sorted(D.type_id.unique()):
            subsets["target type: " + t] = (D.type_id == t).values
        Wall = D.w.sum()
        for sn, mask in subsets.items():
            Ds = D[mask]
            if not len(Ds):
                continue
            m = NS.boot_m(len(groups), b=NS.B if sn in ("all", "core types only") else 2000)
            L = NS.Lin(Ds, PREDS, {"T": Ds.triplet.values, "C2": Ds.c2.values, "P": (Ds.c2 + "|" + Ds.task_key.astype(str)).values}, groups)
            Mu = NS.Multi(Ds, PREDS, Ds.c1.values, groups)
            mj = NS.jack_m(len(groups))
            r = NS.summarise(quantities(L.get(m), Mu.get(m)), jk=quantities(L.get(mj), Mu.get(mj)))
            for k_, v_ in (("weight_share", float(Ds.w.sum() / Wall)), ("n_type_combination_cells", Ds.c1.nunique()), ("n_exact_swaps", Ds.c2.nunique()),
                           ("n_triplets", Ds.triplet.nunique()), ("subset", sn), ("generator", gen), ("split", "train")):
                r.insert(0, k_, v_)
            rows.append(r)
            if sn in ("all", "core types only"):
                q = r.set_index("quantity").est
                dd = direct(Ds)
                e2 = (q["advantage_type_x1e3|tbl"] + q["advantage_exact_x1e3|tbl"] + q["advantage_ordering_x1e3|tbl"] - q["advantage_avg_x1e3|tbl"]) / 1e3
                e5 = (q["advantage_type_x1e3|tbl"] + q["advantage_exact_general_x1e3|tbl"] + q["advantage_ordering_general_x1e3|tbl"]
                      + q["advantage_specific_stable_x1e3|tbl"] + q["advantage_specific_ordering_x1e3|tbl"] - q["advantage_total_x1e3|tbl"]) / 1e3
                rec.append(dict(split="train", generator=gen, subset=sn, task_averaged=dd[0], type_naive=dd[1], exact_naive=dd[2], ordering=dd[3],
                                direct_sum_minus_avg=dd[1] + dd[2] + dd[3] - dd[0], engine_levels_sum_minus_avg=e2, engine_five_parts_sum_minus_total=e5,
                                engine_minus_direct_avg=q["advantage_avg_x1e3|tbl"] / 1e3 - dd[0], engine_minus_direct_ordering=q["advantage_ordering_x1e3|tbl"] / 1e3 - dd[3],
                                engine_minus_direct_type_naive=q["advantage_type_naive_x1e3|tbl"] / 1e3 - dd[1]))
                print(gen, sn, "adv avg %.3f = type %.3f + exact %.3f + ordering %.3f (naive type %.3f); signal shares %s" % (
                    q["advantage_avg_x1e3|tbl"], q["advantage_type_x1e3|tbl"], q["advantage_exact_x1e3|tbl"], q["advantage_ordering_x1e3|tbl"], q["advantage_type_naive_x1e3|tbl"],
                    [round(q[f"signal_share_of_avg_{c}"], 3) for c in ("type", "exact", "ordering")]), flush=True)
            del L, Mu; gc.collect()
            pd.concat(rows, ignore_index=True).to_csv(HERE / "tables" / "explain_l2_train.csv", index=False)
            pd.DataFrame(rec).to_csv(HERE / "tables" / "explain_l2_reconciliation_train.csv", index=False)
        del D; gc.collect()


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
