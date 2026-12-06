"""L1 of PLAN_position_companions_2026-12-05 (TRAIN out of fold, exploratory; existing predictions, no fitting).
Target: the TASK-DEPENDENT positional advantage of the probe (H2+T) over text (B2+T).

L1a  LEVEL versus SENSITIVITY. On the log-odds scale each prediction = level + profile:
       list level      mean log-odds over all orderings of the same list, for that task and instruction
       ti level        the (task, instruction) mean log-odds over every list (mean over k of the per-k means)
     Hybrids (per prompt, then through the registered contrasts unchanged):
       HYA  = probe's level + text's profile     HYB  = text's level + probe's profile      (list level)
       HYA2 / HYB2 the same with the ti level only (the level the four task properties are about)
     For each error component c:  level_first = err(text) - err(HYA);  sens_after_level = err(HYA) - err(probe);
       sens_first = err(text) - err(HYB);  level_after_sens = err(HYB) - err(probe);  the two orders are averaged
       (level_avgpath + sens_avgpath = advantage exactly).
L1b  PERSISTENT versus LIST-SPECIFIC (position only). A (task, instruction, k, slot pair) contrast exists in several
     lists. The task-dependent deviation (centred over the triplet's three tasks) = its mean over those lists
     (persistent) + the remainder (list-specific). In sums of squares: persistent = E_P - E_Q, with P = (pool, task,
     instruction, k, slots) and Q = (pool, instruction, k, slots); task-dependent = raw - E_triplet. Checked against a
     direct row-level computation (tables/explain_l1_reconciliation_train.csv).
THREE-TASK CORRECTION (explain_nested): 'general' = avg - dep / 2 and 'specific' = 1.5 x dep are the unbiased
     task-general and task-specific components; 'avg' and 'dep' are the split for the three tasks at hand.
Appending and companions: total / task-averaged / task-dependent with the ti-level hybrids only (secondary).
Noise-free errors x1e3; pool bootstrap 10,000 draws, seed 20261203.
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_l1.py
Writes tables/explain_l1_train.csv, tables/explain_l1_reconciliation_train.csv
"""
import gc, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_guard
explain_guard.require_named(os.environ.get("MIFE_K10_SPLIT", "train"), "PRESPEC_position_explanations")   # before any data import
import numpy as np, pandas as pd
import encompassing as ENC
import explain_nested as NS
import explain_convfilter as CF
from explain_b1 import strip
from mife.k10paper import kdata
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
# Held-out pools: allowed only under the hashed PRESPEC_position_explanations (guard above). MIFE_EXPLAIN_LISTS:
# 'original' (default) = the original chain lists only, the construction every TRAIN pool has; 'all' = every list.
LISTS = os.environ.get("MIFE_EXPLAIN_LISTS", "original")
assert LISTS in ("original", "all")
OSFX = ("" if LISTS == "original" else "_alllists") + CF.SFX
TXT, PRB = "B2+T", "H2+T"
HY = ["HYA", "HYB", "HYA2", "HYB2"]
PREDS = ["B2", "H2", TXT, PRB] + HY
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sg = lambda l: 1 / (1 + np.exp(-l))


def add_hybrids(d):
    P = kdata.prompts(SPLIT)[["prompt_id", "subset_id", "task_key", "is_original"]]
    d = d.merge(P, on="prompt_id", how="left", validate="many_to_one")
    lb, lh = lg(d[TXT].values), lg(d[PRB].values)
    diff = pd.Series(lh - lb)
    lst = [d.task_key, d.subset_id, d.rule_id]
    d_list = diff.groupby([c.values for c in lst]).transform("mean").values
    use = d.is_original.values if LISTS == "original" else np.ones(len(d), bool)   # TRAIN: every list is original
    du = d[use]
    per_k = diff[use].groupby([du.task_key.values, du.rule_id.values, du.k.values]).mean()
    ti = per_k.groupby(level=[0, 1]).mean()
    d_ti = ti.reindex(pd.MultiIndex.from_arrays([d.task_key, d.rule_id])).values
    d["HYA"], d["HYB"] = sg(lb + d_list), sg(lh - d_list)
    d["HYA2"], d["HYB2"] = sg(lb + d_ti), sg(lh - d_ti)
    return d


def comps(q, z, pos):
    """Noise-free components of sum w z^2 / W for z (a column name of zcols). Returns dict c -> (R,)."""
    W = q["W"]
    tot, avg = q[("raw", z)] - q[("raw", "N")], q[("T", z)] - q[("T", "N")]
    out = {"total": tot / W, "avg": avg / W, "dep": (tot - avg) / W}
    out["general"], out["specific"] = out["avg"] - out["dep"] / 2, 1.5 * out["dep"]      # three-task correction
    if pos:
        pers = (q[("P", z)] - q[("P", "N")]) - (q[("Q", z)] - q[("Q", "N")])
        out["dep_persistent"] = pers / W
        out["dep_list"] = out["dep"] - out["dep_persistent"]
        out["specific_persistent"], out["specific_list"] = 1.5 * out["dep_persistent"], 1.5 * out["dep_list"]
    return out


def quantities(q, pos):
    sig = comps(q, "y", pos)
    err = {p: comps(q, p, pos) for p in PREDS}
    out = {}
    for c, s in sig.items():
        out[f"signal_{c}_x1e3"] = 1e3 * s
        for p in (TXT, PRB) + (("B2", "H2") if c in ("total", "avg", "dep", "general", "specific") else ()):
            out[f"captured_{c}|{p}"] = 1 - err[p][c] / s
        adv = err[TXT][c] - err[PRB][c]
        out[f"advantage_{c}_x1e3|tbl"] = 1e3 * adv
        out[f"advantage_{c}_x1e3|reg"] = 1e3 * (err["B2"][c] - err["H2"][c])
        for v, (a, b) in {"list": ("HYA", "HYB"), "ti": ("HYA2", "HYB2")}.items():
            if v == "list" and not pos:
                continue
            lf, sa = err[TXT][c] - err[a][c], err[a][c] - err[PRB][c]
            sf, la = err[TXT][c] - err[b][c], err[b][c] - err[PRB][c]
            lev, sen = (lf + la) / 2, (sa + sf) / 2
            for n, x in (("level_first", lf), ("sens_after_level", sa), ("sens_first", sf), ("level_after_sens", la),
                         ("level_avgpath", lev), ("sens_avgpath", sen)):
                out[f"{n}_{c}_x1e3|{v}"] = 1e3 * x
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"level_share_{c}|{v}"] = lev / adv
    if pos:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["advantage_share_persistent_of_dep|tbl"] = (err[TXT]["dep_persistent"] - err[PRB]["dep_persistent"]) / (err[TXT]["dep"] - err[PRB]["dep"])
            out["signal_share_persistent_of_dep"] = sig["dep_persistent"] / sig["dep"]
    return out


def direct(D):
    """Row-level check of the persistent / list-specific split of the task-dependent advantage (no engine)."""
    w = D.w.values
    def dev(v, key):
        k = pd.factorize(key)[0]
        return v - (np.bincount(k, w * v) / np.bincount(k, w))[k]
    def mean(v, key):
        k = pd.factorize(key)[0]
        return (np.bincount(k, w * v) / np.bincount(k, w))[k]
    res = {}
    for p in (TXT, PRB):
        r = D.y.values - D[f"x_{p}"].values
        e = dev(r, D.triplet)
        pe = mean(e, D.cellP)
        res[p] = ((w * e * e).sum() / w.sum(), (w * pe * pe).sum() / w.sum(), (w * (e - pe) ** 2).sum() / w.sum())
    return tuple(res[TXT][i] - res[PRB][i] for i in range(3))


def main():
    orig = common.data
    rows, rec = [], []
    for gen in common.GENS:
        d = add_hybrids(NS.load_preds(gen, [TXT, PRB]))
        orig_prompts = set(d.prompt_id[d.is_original]) if LISTS == "original" else None
        orig_lists = set(d.subset_id[d.is_original]) if LISTS == "original" else None
        ENC.PREDS, ENC.COMPS = PREDS, []
        common.data = lambda g, _d=d: _d
        F = ENC.build(gen)
        common.data = orig
        del d; gc.collect()
        for factor in ("position", "append", "companion"):
            D = F[factor][0].copy()
            pos = factor == "position"
            if orig_lists is not None:        # no-op on TRAIN
                if pos:
                    D = D[D.pair_id.str.split("|", expand=True)[2].isin(orig_lists)]
                else:
                    a_, b_ = ("prompt_before", "prompt_after") if factor == "append" else ("prompt_a", "prompt_b")
                    D = D[D[a_].isin(orig_prompts) & D[b_].isin(orig_prompts)]
            D = CF.drop(D, gen)               # no-op unless MIFE_EXCL_NONCONV=1
            if pos:
                p = D.pair_id.str.split("|", expand=True)
                D["triplet"] = p[0] + "|" + p[2] + "|" + p[3] + "|" + p[4]
                D["cellQ"] = p[0] + "|" + p[3] + "|" + D.k.astype(str) + "|" + p[4]
                D["cellP"] = D.cellQ + "|" + p[1]
            elif factor == "append":
                D["triplet"] = strip(D.pair_id) + "|" + D.rule_id
            else:
                D["triplet"] = strip(D.cmp_id) + "|" + D.rule_id
            n = D.groupby("triplet").task_key.nunique()
            D = D[D.triplet.map(n) == 3]
            groups = sorted(D.group_id.unique())
            m = NS.boot_m(len(groups))
            subsets = {"all": D}
            if pos:
                subsets.update({"k 2-9": D[D.k <= 9], "k 2-4": D[D.k <= 4], "k 5-7": D[(D.k >= 5) & (D.k <= 7)], "k 8-9": D[(D.k >= 8) & (D.k <= 9)]})
            for sn, Ds in subsets.items():
                st = {"T": Ds.triplet.values}
                if pos:
                    st.update({"P": Ds.cellP.values, "Q": Ds.cellQ.values})
                L = NS.Lin(Ds, PREDS, st, groups)
                r = NS.summarise(quantities(L.get(m), pos))
                r.insert(0, "n_triplets", Ds.triplet.nunique()); r.insert(0, "subset", sn); r.insert(0, "factor", factor); r.insert(0, "generator", gen); r.insert(0, "split", SPLIT)
                rows.append(r)
                if pos:
                    q = r.set_index("quantity").est
                    dd = direct(Ds)
                    eng = [q[f"advantage_{c}_x1e3|tbl"] / 1e3 for c in ("dep", "dep_persistent", "dep_list")]
                    rec.append(dict(split=SPLIT, generator=gen, subset=sn, task_dependent=dd[0], persistent=dd[1], list_specific=dd[2],
                                    sum_minus_dep=dd[1] + dd[2] - dd[0], engine_minus_direct_max=max(abs(eng[i] - dd[i]) for i in range(3)),
                                    lists_per_cell_min=int(Ds.groupby("cellP").size().min()), lists_per_cell_max=int(Ds.groupby("cellP").size().max())))
                del L
            q = rows[-len(subsets)].set_index("quantity").est
            print(gen, factor, "adv total/avg/dep", [round(q[f"advantage_{c}_x1e3|tbl"], 3) for c in ("total", "avg", "dep")],
                  "level share of dep (ti)", round(q["level_share_dep|ti"], 3),
                  ("list " + str(round(q["level_share_dep|list"], 3)) + " persistent share " + str(round(q["advantage_share_persistent_of_dep|tbl"], 3))) if pos else "", flush=True)
            pd.concat(rows, ignore_index=True).to_csv(HERE / "tables" / f"explain_l1_{SPLIT}{OSFX}.csv", index=False)
            pd.DataFrame(rec).to_csv(HERE / "tables" / f"explain_l1_reconciliation_{SPLIT}{OSFX}.csv", index=False)
            del D; gc.collect()
        del F; gc.collect()


if __name__ == "__main__":
    main()
