"""POST-HOC CORRECTED version of explain_g.py (PRESPEC_task_explanation_ADDENDUM_scaling.md). explain_g.py is unchanged
and its frozen results stand; this file differs from it ONLY in how explanatory features are standardised:
  1. reliability gate for the single-instruction features: a (model, type, feature) whose TRAIN split-half reliability
     (Spearman-Brown 2r/(1+r) of the 2-vs-3 response split, tables/g2_feature_reliability.csv) is below 0.70 or
     undefined is set to zero, exactly as natural propensity already is;
  2. every standardised feature value (length, organisation, propensity, single-instruction, awkwardness) is clipped
     to the range that feature takes on TRAIN for that instruction type (task-level features: over TRAIN tasks).
B2 and H2 predictions are read as saved; nothing about the probes is refitted. Outputs carry the suffix _corrected.

G1 / G2 / G6 of the extension (exploratory; TRAIN out-of-fold only until the spec is frozen).

Support: lists of two or more instructions (k = 2..10); k = 1 outcomes are used only as features (block S).
Endpoint: r_obs, the task x instruction residual double-centred within (pool, configuration) (as T0 / T3).
Ledger of the effect and of the probe's edge (MSE of B2 minus MSE of H2), per k then averaged over k:
  total            row level (every list)
  given_count      the cell's mean over the design's lists at one count: y(cell, k)          [list-independent given k]
    persistent     the cell's mean of y(cell, k) over k = 2..10
    load           y(cell, k) minus that mean                                                [G6: changes with count only]
  list_specific    total - given_count
given_count = persistent + load exactly (every cell has all nine counts). Scores on the cell-level components are
noise-free: with y_a, y_b from responses {0,1} and {2,3,4}, mean (y_a - p)(y_b - p) estimates the squared error against
the true cell effect (sampling noise is independent between the two response sets).
Predictors at cell level: cell-by-count mean of the B2 / H2 residual prediction with one slope per type (unpenalised);
feature blocks as in explain_t3.py (one column per type, centred like the target, ridge 0.1 * sum x^2), fitted on the
full y(cell, k) of the other four folds' pools.
  L  natural response length   F  natural response organisation   N  natural propensity for the target instruction
  (each alone, all four jointly with S, and each left out in turn)      W  awkwardness (earlier formulation, archive)
  S  single-instruction block: shrunken k = 1 violation rate and mean k = 1 distance to compliance (explain_g2_features.py)
  K  (N and S columns) x standardised count
Pool bootstrap 2,000 draws, seed 20261203.
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_g.py
Writes tables/explain_g_train.csv and explain_g_by_type_train.csv.
"""
from __future__ import annotations
import gc, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_t3 as T3  # noqa: E402
import explain_t0b as T0  # noqa: E402
AN = T3.AN
OUT, FEAT = T3.OUT, T3.FEAT
B, SEED, SHRINK = 2000, 20261203, 0.1
# Four properties, each alone; all four jointly; each left out in turn (for "beyond the other three"); supporting sets.
BLOCKS = {"L": ["L"], "F": ["F"], "N": ["N"], "S": ["S"], "L+F+N+S": ["L", "F", "N", "S"],
          "F+N+S": ["F", "N", "S"], "L+N+S": ["L", "N", "S"], "L+F+S": ["L", "F", "S"], "L+F+N": ["L", "F", "N"],
          "N+S": ["N", "S"], "N+S+K": ["N", "S", "K"], "W": ["W"]}
INCR = {"L_beyond_other_three": ("L+F+N+S", "F+N+S"), "F_beyond_other_three": ("L+F+N+S", "L+N+S"),
        "N_beyond_other_three": ("L+F+N+S", "L+F+S"), "S_beyond_other_three": ("L+F+N+S", "L+F+N"),
        "S_beyond_N": ("N+S", "N"), "N_beyond_S": ("N+S", "S"), "K_beyond_N+S": ("N+S+K", "N+S")}
COMPS = ("given_count", "persistent", "load")

# ---- held-out application (PRESPEC_task_explanation): coefficients fitted on all TRAIN pools are saved by the TRAIN run
# and applied unchanged when MIFE_K10_SPLIT=test, or on TRAIN itself when MIFE_EXPLAIN_APPLY=1 (the "TRAIN-as-TEST" check).
import json, os
COEF = Path(__file__).resolve().parents[2] / "results" / "k10_paper" / "explain" / "coefs"
def apply_mode(split):
    return split == "test" or os.environ.get("MIFE_EXPLAIN_APPLY") == "1"
# Adaptation-required subset (see main): MIFE_ADAPT_THR=<max natural compliance, e.g. 0.05>, MIFE_ADAPT_SIDE=req|rest
ADAPT = os.environ.get("MIFE_ADAPT_THR") is not None
ADAPT_THR = float(os.environ.get("MIFE_ADAPT_THR", "nan"))
ADAPT_SIDE = os.environ.get("MIFE_ADAPT_SIDE", "req")
assert ADAPT_SIDE in ("req", "rest")
ADAPT_TAG = f"adapt{'' if ADAPT_SIDE == 'req' else 'rest'}{int(round(100 * ADAPT_THR)):02d}" if ADAPT else ""
ADAPT_SFX = "_" + ADAPT_TAG if ADAPT else ""

def tag(split):
    return "trainastest" if (split == "train" and os.environ.get("MIFE_EXPLAIN_APPLY") == "1") else split


def clip_to(x, ref):
    """Clip x to the range of the TRAIN reference values (no extrapolation beyond what the fit has seen)."""
    ref = ref.dropna()
    return x.clip(ref.min(), ref.max()) if len(ref) else x


def design_safe(D, gen, failed):
    """explain_t3.design with rule 2 applied to every standardised natural-response feature."""
    z, Centre, NO_N = T3.z, T3.Centre, T3.NO_N
    TK = pd.read_parquet(FEAT / f"t1_task_{gen}.parquet")
    CK = pd.read_parquet(FEAT / f"t1_cell_{gen}.parquet")
    trm = (TK.split == "train").values
    for f in ("L", "F1", "F2", "F3"):
        zz = z(TK[f], TK[f][trm])
        TK[f"z{f}"] = clip_to(zz, zz[trm])
    CK["zN"] = 0.0
    for ty, idx in CK.groupby("type_id").indices.items():
        d = CK.iloc[idx]
        if ty in NO_N or ty in failed or d.N.isna().all():
            continue
        zz = z(d.N, d.N[d.split == "train"]).fillna(0.0)
        CK.iloc[idx, CK.columns.get_loc("zN")] = clip_to(zz, zz[d.split == "train"]).values
    D = D.merge(TK[["task_key", "zL", "zF1", "zF2", "zF3"]], on="task_key", how="left", validate="many_to_one")
    D = D.merge(CK[["task_key", "rule_id", "dir", "zN"]], on=["task_key", "rule_id"], how="left", validate="many_to_one")
    assert D.zL.notna().all() and D.zN.notna().all()
    ce = Centre(D)
    types = sorted(D.type_id.unique())
    cols, names, blocks = [], [], []
    for ty in types:
        m = (D.type_id == ty).values.astype(float)
        for b, v in (("B2", D.r_B2.values * m), ("H2", D.r_H2.values * m)):
            cols.append(v); names.append(f"{b}|{ty}"); blocks.append(b)
        cand = [("L", D.dir.values * D.zL.values), ("W", D.A.values), ("F", D.zF1.values), ("F", D.zF2.values)]
        if ty != "length_constraints:number_sentences":
            cand.append(("F", D.zF3.values))
        if ty not in NO_N and ty not in failed:
            cand.append(("N", D.dir.values * D.zN.values))
        for i, (b, v) in enumerate(cand):
            cols.append(ce(v * m)); names.append(f"{b}{i}|{ty}"); blocks.append(b)
    return D, np.stack(cols, axis=1).astype(np.float32), names, np.array(blocks)


def addendum_guard(split):
    import hashlib
    if split != "test":
        return
    spec, sha = HERE / "PRESPEC_task_explanation_ADDENDUM_scaling.md", HERE / "PRESPEC_task_explanation_ADDENDUM_scaling.sha256"
    if not (spec.exists() and sha.exists()) or hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit("TEST refused: the scaling addendum is not frozen or has changed.")


def main():
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    import explain_guard; explain_guard.require_freeze(SPLIT); addendum_guard(SPLIT)
    import explain_base as XB; XB.install()
    if (ADAPT or os.environ.get("MIFE_EXPLAIN_DUMP_CELLS") == "1") and SPLIT == "test":
        raise SystemExit("TEST refused: the adaptation-required subset analysis has no hashed specification yet.")
    RELS = pd.read_csv(OUT / "g2_feature_reliability.csv")  # TRAIN reliabilities of the single-instruction features
    APPLY = apply_mode(SPLIT)
    COEF.mkdir(parents=True, exist_ok=True)
    REL = pd.read_csv(OUT / "task_feature_reliability.csv")
    cells_tp = AN.cells_from_pairs(matches.load("task_pairs"))
    cells = AN.load_cells(GENS)
    fog = kdata.fold_of_group()
    rows, trows, gated, support = [], [], [], []
    for gen in GENS:
        failed = set(REL[(REL.model == gen) & (REL.block == "N") & (REL.verdict == "fail")].type_id)
        A = AN.awk_table(cells, gen)
        for c_ in [c for c in A.columns if c.startswith("A_")]:  # rule 2 for the archived awkwardness block
            for ty, idx in A.groupby("type_id").indices.items():
                a_ = A.iloc[idx]
                A.iloc[idx, A.columns.get_loc(c_)] = clip_to(a_[c_], a_[c_][a_.split == "train"]).values
        R = AN.cell_rates(gen, cells_tp)
        sr = T0.split_rates(gen, SPLIT)
        key = pd.MultiIndex.from_arrays([R.prompt_id, R.rule_id])
        R["po_a"], R["po_b"] = sr.po_a.reindex(key).values, sr.po_b.reindex(key).values
        del sr
        D = AN.residual_table(R, A, "primary").reset_index(drop=True)
        del R; gc.collect()
        D["r_a"], D["r_b"] = AN.double_center(D, "po_a").values, AN.double_center(D, "po_b").values
        D, X, names, blk = design_safe(D, gen, failed)
        G2tr = pd.read_parquet(FEAT / f"g2_cell_{gen}.parquet")  # TRAIN cells: z-score constants always come from here
        G2 = G2tr if SPLIT == "train" else pd.read_parquet(FEAT / f"g2_cell_{gen}_test.parquet")
        for f in ("s_shr", "s_dist"):
            G2["z" + f] = 0.0
            for ty, idx in G2.groupby("type_id").indices.items():
                ref = G2tr[G2tr.type_id == ty][f]
                d = G2.iloc[idx][f]
                rr = RELS[(RELS.model == gen) & (RELS.type_id == ty) & (RELS.feature == ("s_rate" if f == "s_shr" else f))].split_r_2v3
                r_ = float(rr.iloc[0]) if len(rr) else float("nan")
                sbr = 2 * r_ / (1 + r_) if np.isfinite(r_) else float("nan")
                gated.append({"generator": gen, "type_id": ty, "feature": f, "split_r_2v3": r_, "spearman_brown": sbr, "kept": bool(np.isfinite(sbr) and sbr >= 0.70)})
                if not (np.isfinite(sbr) and sbr >= 0.70):
                    continue  # rule 1: unreliable or undefined on TRAIN -> zero
                if ref.notna().all() and ref.std() > 0 and d.notna().all():
                    zr = (ref - ref.mean()) / ref.std()
                    G2.iloc[idx, G2.columns.get_loc("z" + f)] = ((d - ref.mean()) / ref.std()).clip(zr.min(), zr.max()).values  # rule 2
        D = D.merge(G2[["task_key", "rule_id", "zs_shr", "zs_dist"]], on=["task_key", "rule_id"], how="left", validate="many_to_one")
        assert D.zs_shr.notna().all()
        ce = T3.Centre(D)
        types = sorted(D.type_id.unique())
        pools = sorted(D.group_id.unique())
        keep = (D.k >= 2).values
        Dk = D[keep]
        ck = Dk.groupby(["group_id", "task_key", "rule_id", "k"], sort=False).ngroup().values
        nck = ck.max() + 1
        cnt = np.bincount(ck, minlength=nck).astype(float)
        agg = lambda v: np.bincount(ck, np.asarray(v, dtype=np.float64)[keep], minlength=nck) / cnt
        first = pd.Series(np.arange(len(Dk))).groupby(ck).first().values
        Mt = Dk.iloc[first][["group_id", "task_key", "rule_id", "type_id", "k"]].reset_index(drop=True)
        cols, cblk, cnames = [agg(X[:, j]) for j in range(X.shape[1])], list(blk), list(names)
        for ty in types:
            m = (D.type_id == ty).values.astype(float)
            for f in ("zs_shr", "zs_dist"):
                v = D[f].values * m
                if np.abs(v).max() > 0:
                    cols.append(agg(ce(v))); cblk.append("S"); cnames.append(f"S_{f}|{ty}")
        kz = (Mt.k.values - 6.0) / 2.582
        for j in [j for j, b in enumerate(cblk) if b in ("N", "S")]:
            cols.append(cols[j] * kz); cblk.append("K"); cnames.append("K:" + cnames[j])
        Xc, cblk = np.stack(cols, 1), np.array(cblk)
        ya, yb, yf = agg(D.r_a.values), agg(D.r_b.values), agg(D.r_obs.values)
        po_ck = agg(D.po.values)  # observed violation rate per cell x count (for the cell export only)
        # ---- row-level total (k >= 2): raw MSE with per-type slopes fitted out of fold; signal = mean r_a r_b
        pi_r = D.group_id.map({g: i for i, g in enumerate(pools)}).values
        ti_r = D.type_id.map({t: i for i, t in enumerate(types)}).values
        fold = np.array([fog.get(g, 0) for g in pools])
        P, Tn = len(pools), len(types)
        saved = json.loads((COEF / f"g_coefs_{gen}_corrected{XB.SUF}.json").read_text()) if APPLY else {"slopes": {}, "stacks": {}}
        tot_rows = {}
        for p in ("B2", "H2"):
            x, y = D[f"r_{p}"].values, D.r_obs.values
            sxy = np.bincount((pi_r * Tn + ti_r)[keep], (x * y)[keep], minlength=P * Tn).reshape(P, Tn)
            sxx = np.bincount((pi_r * Tn + ti_r)[keep], (x * x)[keep], minlength=P * Tn).reshape(P, Tn)
            beta = np.zeros((P, Tn))
            if APPLY:
                beta[:] = np.array([saved["slopes"][p][t] for t in types])[None, :]
            else:
                for f in np.unique(fold):
                    beta[fold == f] = sxy[fold != f].sum(0) / sxx[fold != f].sum(0)
                saved["slopes"][p] = dict(zip(types, (sxy.sum(0) / sxx.sum(0)).tolist()))
            tot_rows[p] = (y - beta[pi_r, ti_r] * x) ** 2
        tot_rows["0"] = D.r_obs.values ** 2
        tot_rows["sig"] = D.r_a.values * D.r_b.values
        ks = np.arange(2, 11)
        flat = ((pi_r * 9 + (D.k.values - 2)) * Tn + ti_r)[keep]
        RC = np.bincount(flat, minlength=P * 9 * Tn).reshape(P, 9, Tn).astype(float)
        RS = {n: np.bincount(flat, v[keep], minlength=P * 9 * Tn).reshape(P, 9, Tn) for n, v in tot_rows.items()}
        del X, D, Dk; gc.collect()
        # ---- cell-level ridge stacks
        pi = Mt.group_id.map({g: i for i, g in enumerate(pools)}).values
        ti = Mt.type_id.map({t: i for i, t in enumerate(types)}).values
        cell = Mt.groupby(["task_key", "rule_id"], sort=False).ngroup().values
        ncell = cell.max() + 1
        assert (np.bincount(cell) == 9).all()
        cpi = np.zeros(ncell, int); cpi[cell] = pi
        cti = np.zeros(ncell, int); cti[cell] = ti
        # ---- optional evaluation subset (adaptation-required analysis, 2026-12-04): pool x exact-instruction groups in which
        # all three tasks naturally satisfy the instruction in at most ADAPT_THR of the instruction-free responses (or the
        # complement). Fits are unchanged (all cells, out of fold); only the cells that are SCORED change.
        cmask = np.ones(ncell)
        if ADAPT:
            NC = pd.read_parquet(HERE.parents[1] / f"pilots/awkwardness/data/scores/{gen}_cells.parquet")[["group_id", "task_key", "rule_id", "n", "passes"]]
            NC["task_key"] = NC.task_key.astype(int)
            NC["nc"] = NC.passes / NC.n
            gmax = NC.groupby(["group_id", "rule_id"]).nc.max()
            cg = Mt.iloc[np.unique(cell, return_index=True)[1]][["group_id", "rule_id", "type_id"]].reset_index(drop=True)
            mx = gmax.reindex(pd.MultiIndex.from_frame(cg[["group_id", "rule_id"]])).values
            assert np.isfinite(mx).all()
            req = mx <= ADAPT_THR + 1e-12
            cmask = (req if ADAPT_SIDE == "req" else ~req).astype(float)
            cg["selected"] = cmask.astype(bool)
            for ty, d_ in cg.groupby("type_id"):
                support.append({"split": SPLIT, "generator": gen, "subset": ADAPT_TAG, "type_id": ty, "cells_all": len(d_), "cells_selected": int(d_.selected.sum()),
                                "groups_selected": int(d_[d_.selected].groupby(["group_id", "rule_id"]).ngroups), "pools_selected": int(d_[d_.selected].group_id.nunique())})
            support.append({"split": SPLIT, "generator": gen, "subset": ADAPT_TAG, "type_id": "ALL", "cells_all": len(cg), "cells_selected": int(cg.selected.sum()),
                            "groups_selected": int(cg[cg.selected].groupby(["group_id", "rule_id"]).ngroups), "pools_selected": int(cg[cg.selected].group_id.nunique())})
            rmask = cmask[cell][ck]  # row-level (k >= 2 rows) selection
            RC = np.bincount(flat, rmask, minlength=P * 9 * Tn).reshape(P, 9, Tn).astype(float)
            RS = {n: np.bincount(flat, v[keep] * rmask, minlength=P * 9 * Tn).reshape(P, 9, Tn) for n, v in tot_rows.items()}
        Gm = np.einsum("ni,nj,np->pij", Xc, Xc, np.eye(P)[pi]) if False else np.stack([Xc[pi == p].T @ Xc[pi == p] for p in range(P)])
        cv = np.stack([Xc[pi == p].T @ yf[pi == p] for p in range(P)])
        stacks = {"0": []}
        for base in ("", "B2", "H2"):
            if base:
                stacks[f"{base}c"] = [base]
            for bn, bl in BLOCKS.items():
                stacks[f"{base}+{bn}" if base else bn] = ([base] if base else []) + bl
        SUM, PERCELL = {}, {}
        for sn, bl in stacks.items():
            p_ = np.zeros(len(Mt))
            sel = np.isin(cblk, bl)
            if sel.any():
                pen = ~np.isin(cblk[sel], ["B2", "H2"])
                seln = [n for n, s_ in zip(cnames, sel) if s_]
                def solve(mask):
                    Gs, cs = Gm[mask].sum(0)[np.ix_(sel, sel)], cv[mask].sum(0)[sel]
                    dg = np.diag(Gs).copy()
                    live = dg > 1e-12
                    beta = np.zeros(sel.sum())
                    beta[live] = np.linalg.solve(Gs[np.ix_(live, live)] + np.diag(np.where(pen, SHRINK * dg, 0.0)[live]), cs[live])
                    return beta
                if APPLY:
                    co = saved["stacks"][sn]
                    p_ = Xc[:, sel] @ np.array([co.get(n, 0.0) for n in seln])
                else:
                    for f in np.unique(fold):
                        r = np.isin(pi, np.where(fold == f)[0])
                        p_[r] = Xc[r][:, sel] @ solve(fold != f)
                    saved["stacks"][sn] = dict(zip(seln, solve(np.ones(P, bool)).tolist()))
            ea, eb = ya - p_, yb - p_
            gcv = np.bincount(cell, ea * eb, minlength=ncell) / 9
            per = (np.bincount(cell, ea, minlength=ncell) / 9) * (np.bincount(cell, eb, minlength=ncell) / 9)
            if sn in ("0", "B2c", "H2c"):
                PERCELL[sn] = per
            for comp, v in (("given_count", gcv), ("persistent", per), ("load", gcv - per)):
                SUM[(sn, comp)] = np.bincount(cpi * Tn + cti, v * cmask, minlength=P * Tn).reshape(P, Tn)
        if not APPLY and not ADAPT:
            (COEF / f"g_coefs_{gen}_corrected{XB.SUF}.json").write_text(json.dumps(saved))
        if os.environ.get("MIFE_EXPLAIN_DUMP_CELLS") == "1" and not ADAPT:
            # cell-level context-averaged quantities (noise-free products of the two response halves; unbiased per cell, noisy):
            # signal, and each predictor's error with its out-of-fold per-type slope. For where-is-the-advantage analyses.
            cx = Mt.iloc[np.unique(cell, return_index=True)[1]][["group_id", "task_key", "rule_id", "type_id"]].reset_index(drop=True)
            cx["sig"], cx["err_B2"], cx["err_H2"] = PERCELL["0"], PERCELL["B2c"], PERCELL["H2c"]
            cx["viol_k2plus"] = np.bincount(cell, po_ck, minlength=ncell) / 9
            (COEF.parent / "cells").mkdir(exist_ok=True)
            cx.to_parquet(COEF.parent / "cells" / f"g_cells_{gen}_{tag(SPLIT)}{XB.SUF}.parquet", index=False)
        CNT = np.bincount(cpi * Tn + cti, cmask, minlength=P * Tn).reshape(P, Tn).astype(float)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, P, size=(B, P))
        M = np.zeros((B, P))
        np.add.at(M, (np.repeat(np.arange(B), P), idx.ravel()), 1.0)
        M = np.vstack([np.ones((1, P)), M])

        def emit(tmask, label, sink, extra):
            n = M @ CNT[:, tmask].sum(-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                m = {k_: (M @ v[:, tmask].sum(-1)) / n for k_, v in SUM.items()}
                rt = {k_: np.nanmean(np.einsum("bp,pk->bk", M, v[:, :, tmask].sum(-1)) / np.einsum("bp,pk->bk", M, RC[:, :, tmask].sum(-1)), 1)
                      for k_, v in RS.items()}
            def put(comp, block, q, a):
                bt = a[1:][np.isfinite(a[1:])]
                sink.append({"split": SPLIT, "generator": gen, **extra, "support": label, "component": comp, "block": block,
                             "quantity": q, "est": float(a[0]), "lo": float(np.quantile(bt, 0.025)) if len(bt) else np.nan,
                             "hi": float(np.quantile(bt, 0.975)) if len(bt) else np.nan, "p_le0": float(np.mean(bt <= 0)) if len(bt) else np.nan, "n_cells": int(CNT[:, tmask].sum()), "n_pools": P})
            e_tot = rt["B2"] - rt["H2"]
            put("total", "none", "signal_x1e3", 1e3 * rt["sig"]); put("total", "none", "edge_x1e3", 1e3 * e_tot)
            e_gc = m[("B2c", "given_count")] - m[("H2c", "given_count")]
            put("list_specific", "none", "signal_x1e3", 1e3 * (rt["sig"] - m[("0", "given_count")]))
            put("list_specific", "none", "edge_x1e3", 1e3 * (e_tot - e_gc))
            with np.errstate(invalid="ignore", divide="ignore"):
                for comp in COMPS:
                    s0 = m[("0", comp)]
                    g0 = m[("B2c", comp)] - m[("H2c", comp)]
                    put(comp, "none", "signal_x1e3", 1e3 * s0)
                    put(comp, "none", "share_of_signal_given_count", s0 / m[("0", "given_count")])
                    put(comp, "none", "edge_x1e3", 1e3 * g0)
                    put(comp, "none", "share_of_total_edge", g0 / e_tot)
                    for b_ in ("B2c", "H2c"):
                        put(comp, "none", f"captured_{b_}", 1 - m[(b_, comp)] / s0)
                    sh, rem = {}, {}
                    for bn in BLOCKS:
                        gz = m[(f"B2+{bn}", comp)] - m[(f"H2+{bn}", comp)]
                        sh[bn] = (g0 - gz) / g0
                        rem[bn] = g0 - gz
                        if ADAPT:  # absolute amount of the edge removed (paired bootstrap), for types whose edge is small or uncertain
                            put(comp, bn, "edge_removed_x1e3", 1e3 * rem[bn])
                        put(comp, bn, "captured_alone", 1 - m[(bn, comp)] / s0)
                        put(comp, bn, "gain_B2_x1e3", 1e3 * (m[("B2c", comp)] - m[(f"B2+{bn}", comp)]))
                        put(comp, bn, "gain_H2_x1e3", 1e3 * (m[("H2c", comp)] - m[(f"H2+{bn}", comp)]))
                        put(comp, bn, "edge_left_x1e3", 1e3 * gz)
                        put(comp, bn, "share_of_edge", sh[bn])
                    for nm, (a_, b_) in INCR.items():
                        put(comp, nm, "share_of_edge_increment", sh[a_] - sh[b_])
                        if ADAPT:
                            put(comp, nm, "edge_removed_increment_x1e3", 1e3 * (rem[a_] - rem[b_]))

        emit(np.ones(Tn, bool), "all_types", rows, {})
        for i, t in enumerate(types):
            emit(np.arange(Tn) == i, "one_type", trows, {"type_id": t, "N_defined": t not in T3.NO_N and t not in failed})
        pd.DataFrame(rows).to_csv(OUT / f"explain_g_{tag(SPLIT)}_corrected{XB.SUF}{ADAPT_SFX}.csv", index=False)
        pd.DataFrame(trows).to_csv(OUT / f"explain_g_by_type_{tag(SPLIT)}_corrected{XB.SUF}{ADAPT_SFX}.csv", index=False)
        if ADAPT:
            pd.DataFrame(support).to_csv(OUT / f"explain_g_adapt_support_{tag(SPLIT)}{XB.SUF}{ADAPT_SFX}.csv", index=False)
        print(gen, "done", flush=True)
        if SPLIT == "train" and not APPLY and not ADAPT:
            pd.DataFrame(gated).to_csv(OUT / f"explain_g_corrected_gate{XB.SUF}.csv", index=False)
    R_ = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(R_.pivot_table(index=["component", "block", "quantity"], columns="generator", values="est", sort=False)[list(GENS)].round(3).to_string())


if __name__ == "__main__":
    main()
