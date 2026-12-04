"""B2 of the two-component plan (exploratory; TRAIN out-of-fold only until the spec is frozen): one joint decomposition
of the task x instruction effect, and of the probe's edge, over what changes between lists.

Design facts used (k = 2..9: 10 instruction sets per count, k(k-1) orderings each; k = 10: one set, 90 orderings): for a
(task, exact instruction) cell, a list is described by its count k, the instruction set, the target's slot and the order
of the companions. Within a (set, slot) there are k - 1 orderings from k = 3, so arrangement is estimable.
Endpoint r_obs (double-centred within pool and configuration), k >= 2. Group means at nested / crossed levels:
  L0 cell (mean of its nine per-count means)   L1 cell x k   L2a cell x k x slot   L2b cell x set   L3 cell x set x slot   L4 row
Noise-free quantities from responses {0,1} vs {2,3,4}: signal_L = mean ybar_a ybar_b; error_L(p) = mean (ybar_a - pbar)(ybar_b - pbar),
p = B2 / H2 residual prediction with one slope per type fitted out of fold (the same prediction at every level).
Components (they sum exactly to the row-level total):
  persistent = L0;  count = L1 - L0;  slot = 1/2 [(L2a - L1) + (L3 - L2b)];  companions = 1/2 [(L2b - L1) + (L3 - L2a)];
  arrangement = L4 - L3.   slot_first / slot_last and set_first / set_last give the two orders.
Per k then averaged over k; pool bootstrap 2,000 draws, seed 20261203.
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_b2.py
Writes tables/explain_b2_train.csv and explain_b2_by_type_train.csv.
"""
from __future__ import annotations
import gc, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_t0b as T0  # noqa: E402
AN = T0.AN
OUT = T0.OUT
B, SEED = 2000, 20261203
LEVELS = ["L0", "L1", "L2a", "L2b", "L3", "L4"]

# ---- held-out application (PRESPEC_task_explanation): coefficients fitted on all TRAIN pools are saved by the TRAIN run
# and applied unchanged when MIFE_K10_SPLIT=test, or on TRAIN itself when MIFE_EXPLAIN_APPLY=1 (the "TRAIN-as-TEST" check).
import json, os
COEF = Path(__file__).resolve().parents[2] / "results" / "k10_paper" / "explain" / "coefs"
def apply_mode(split):
    return split == "test" or os.environ.get("MIFE_EXPLAIN_APPLY") == "1"
def tag(split):
    return "trainastest" if (split == "train" and os.environ.get("MIFE_EXPLAIN_APPLY") == "1") else split


def gmean(g, v, n=None):
    s = np.bincount(g, v)
    return s / np.bincount(g) if n is None else s / n


def main():
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    import explain_guard; explain_guard.require_freeze(SPLIT)
    import explain_base as XB; XB.install()
    APPLY = apply_mode(SPLIT)
    COEF.mkdir(parents=True, exist_ok=True)
    cells_tp = AN.cells_from_pairs(matches.load("task_pairs"))
    cells = AN.load_cells(GENS)
    fog = kdata.fold_of_group()
    rows, trows = [], []
    for gen in GENS:
        A = AN.awk_table(cells, gen)
        R = AN.cell_rates(gen, cells_tp)
        R["slot"] = cells_tp.set_index(["prompt_id", "rule_id"]).slot.reindex(pd.MultiIndex.from_arrays([R.prompt_id, R.rule_id])).values
        sr = T0.split_rates(gen, SPLIT)
        key = pd.MultiIndex.from_arrays([R.prompt_id, R.rule_id])
        R["po_a"], R["po_b"] = sr.po_a.reindex(key).values, sr.po_b.reindex(key).values
        del sr
        D = AN.residual_table(R, A, "primary").reset_index(drop=True)
        del R; gc.collect()
        D["r_a"], D["r_b"] = AN.double_center(D, "po_a").values, AN.double_center(D, "po_b").values
        D = D[D.k >= 2].reset_index(drop=True)
        D["set"] = D.config_id.str.replace(r"-o\d+$", "", regex=True)
        pools, types = sorted(D.group_id.unique()), sorted(D.type_id.unique())
        P, Tn = len(pools), len(types)
        pi = D.group_id.map({g: i for i, g in enumerate(pools)}).values
        ti = D.type_id.map({t: i for i, t in enumerate(types)}).values
        ki = D.k.values - 2
        fold = np.array([fog.get(g, 0) for g in pools])
        slopes = json.loads((COEF / f"b2_slopes_{gen}{XB.SUF}.json").read_text()) if APPLY else {}
        save = {}
        pred = {}
        for p in ("B2", "H2"):
            x, y = D[f"r_{p}"].values, D.r_obs.values
            sxy = np.bincount(pi * Tn + ti, x * y, minlength=P * Tn).reshape(P, Tn)
            sxx = np.bincount(pi * Tn + ti, x * x, minlength=P * Tn).reshape(P, Tn)
            beta = np.zeros((P, Tn))
            if APPLY:
                beta[:] = np.array([slopes[p][t] for t in types])[None, :]
            else:
                for f in np.unique(fold):
                    beta[fold == f] = sxy[fold != f].sum(0) / sxx[fold != f].sum(0)
                save[p] = dict(zip(types, (sxy.sum(0) / sxx.sum(0)).tolist()))
            pred[p] = beta[pi, ti] * x
        if not APPLY:
            (COEF / f"b2_slopes_{gen}{XB.SUF}.json").write_text(json.dumps(save))
        V = {"a": D.r_a.values, "b": D.r_b.values, **pred}
        gid = lambda cols: D.groupby(cols, sort=False).ngroup().values
        G = {"L1": gid(["task_key", "rule_id", "k"]), "L2a": gid(["task_key", "rule_id", "k", "slot"]),
             "L2b": gid(["task_key", "rule_id", "set"]), "L3": gid(["task_key", "rule_id", "set", "slot"])}
        cell = gid(["task_key", "rule_id"])
        cov = {"rows_in_set_slot_groups_ge2": float((np.bincount(G["L3"])[G["L3"]] >= 2).mean())}
        Mn = {}
        for L, g in G.items():
            Mn[L] = {n: gmean(g, v)[g] for n, v in V.items()}
        # L0: mean over k of the cell x k means
        first = pd.Series(np.arange(len(D))).groupby(G["L1"]).first().values
        c1 = cell[first]
        assert (np.bincount(c1) == 9).all()
        Mn["L0"] = {n: (np.bincount(c1, gmean(G["L1"], v)) / 9)[cell] for n, v in V.items()}
        Mn["L4"] = V
        flat = (pi * 9 + ki) * Tn + ti
        shape = (P, 9, Tn)
        CNT = np.bincount(flat, minlength=np.prod(shape)).reshape(shape).astype(float)
        SUM = {}
        for L in LEVELS:
            m = Mn[L]
            SUM[(L, "sig")] = np.bincount(flat, m["a"] * m["b"], minlength=np.prod(shape)).reshape(shape)
            for p in ("B2", "H2"):
                SUM[(L, p)] = np.bincount(flat, (m["a"] - m[p]) * (m["b"] - m[p]), minlength=np.prod(shape)).reshape(shape)
        del Mn, V, D; gc.collect()
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, P, size=(B, P))
        M = np.zeros((B, P))
        np.add.at(M, (np.repeat(np.arange(B), P), idx.ravel()), 1.0)
        M = np.vstack([np.ones((1, P)), M])

        def emit(tmask, label, sink, extra):
            n = np.einsum("bp,pk->bk", M, CNT[:, :, tmask].sum(-1))
            with np.errstate(invalid="ignore", divide="ignore"):
                m = {k_: np.nanmean(np.einsum("bp,pk->bk", M, v[:, :, tmask].sum(-1)) / n, 1) for k_, v in SUM.items()}
            lev = lambda q: {L: m[(L, q)] for L in LEVELS}
            def comp(x):
                return {"persistent": x["L0"], "count": x["L1"] - x["L0"],
                        "slot": 0.5 * ((x["L2a"] - x["L1"]) + (x["L3"] - x["L2b"])),
                        "companions": 0.5 * ((x["L2b"] - x["L1"]) + (x["L3"] - x["L2a"])),
                        "arrangement": x["L4"] - x["L3"], "total": x["L4"],
                        "slot_first": x["L2a"] - x["L1"], "slot_last": x["L3"] - x["L2b"],
                        "set_first": x["L2b"] - x["L1"], "set_last": x["L3"] - x["L2a"]}
            S, EB, EH = comp(lev("sig")), comp(lev("B2")), comp(lev("H2"))
            def put(c, q, a):
                bt = a[1:][np.isfinite(a[1:])]
                sink.append({"split": SPLIT, "generator": gen, **extra, "support": label, "component": c, "quantity": q,
                             "est": float(a[0]), "lo": float(np.quantile(bt, 0.025)), "hi": float(np.quantile(bt, 0.975)),
                             "p_le0": float(np.mean(bt <= 0)) if len(bt) else np.nan, "n_rows": int(CNT[:, :, tmask].sum()), "n_pools": P, **cov})
            with np.errstate(invalid="ignore", divide="ignore"):
                for c in S:
                    e = EB[c] - EH[c]
                    put(c, "signal_x1e3", 1e3 * S[c]); put(c, "share_of_signal", S[c] / S["total"])
                    put(c, "edge_x1e3", 1e3 * e); put(c, "share_of_edge", e / (EB["total"] - EH["total"]))
                    put(c, "captured_B2", 1 - EB[c] / S[c]); put(c, "captured_H2", 1 - EH[c] / S[c])
                    # the same captured amounts with ONE denominator, the total real effect, so the bars of a figure add up
                    put(c, "captured_B2_of_total", (S[c] - EB[c]) / S["total"]); put(c, "captured_H2_of_total", (S[c] - EH[c]) / S["total"])
                ls = lambda x: x["total"] - x["persistent"] - x["count"]
                e_ls = ls(EB) - ls(EH)
                for c in ("slot", "companions", "arrangement"):
                    put(c, "share_of_list_specific_signal", S[c] / ls(S))
                    put(c, "share_of_list_specific_edge", (EB[c] - EH[c]) / e_ls)

        emit(np.ones(Tn, bool), "all_types", rows, {})
        for i, t in enumerate(types):
            emit(np.arange(Tn) == i, "one_type", trows, {"type_id": t})
        pd.DataFrame(rows).to_csv(OUT / f"explain_b2_{tag(SPLIT)}{XB.SUF}.csv", index=False)
        pd.DataFrame(trows).to_csv(OUT / f"explain_b2_by_type_{tag(SPLIT)}{XB.SUF}.csv", index=False)
        print(gen, "done", cov, flush=True)
    R_ = pd.DataFrame(rows)
    R_["s"] = R_.est.round(3).astype(str) + " [" + R_.lo.round(3).astype(str) + "," + R_.hi.round(3).astype(str) + "]"
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(R_.pivot_table(index=["component", "quantity"], columns="generator", values="s", aggfunc="first", sort=False)[list(GENS)].to_string())


if __name__ == "__main__":
    main()
