"""P2 and P1 of PLAN_position_companions_2026-12-05 (TRAIN out of fold, exploratory).
Target: the TASK-SPECIFIC positional advantage of the probe (H2+T) over text (B2+T) (explain_l1.py, claim C2.14).

Every explanatory feature is a property of the (task, instruction) pair multiplied by a description of the move, is
centred over the three tasks of its triplet, and is added to BOTH predictors on the shift:
    x_aug = x_base + per-type linear combination of the features,
fitted by weighted least squares within triplets to (observed shift - base's shift), out of fold by pool (ridge 1e-4).
Because the features are centred within the triplet, only the task-dependent part of a prediction changes.

V   LEVEL CONTROL (starting risk / bounded scale; generation-assisted). The base's own log-odds profile moved to the
    OBSERVED risk level of the (task, instruction) pair, level = mean over k = 2..9 of logit(violation rate at k), the
    observed rate taken from the other chains of lists only (never the scored prompt's chain). Feature: that hybrid's
    shift minus the base's shift (for base 0: the text version).
R   P2, TRANSFER ACROSS COUNTS. Task-specific placement references from lists of 2 to 4 instructions: slope of the
    violation rate on the relative slot, last-slot excess, first-slot excess (per list, mean per k, mean over k).
    Features: slope x change in relative slot, last excess x (enters / leaves last slot), first excess x (first slot).
    0.70 split-half gate per (model, type, reference) on the task-centred reference (Ru: no gate). Scored on k >= 5.
Rall  the same references from every other chain of lists at any count (leave-one-chain-out): an upper bound on
    what a task-specific placement reference can reach; not a transfer test.
L F N S   P1, the four task-instruction properties exactly as standardised, gated and clipped in
    explain_g_corrected.py (length, organisation, natural propensity, single-instruction compliance), each multiplied by
    (a) the instruction type's average shift for that (k, slot pair), cross-fitted by pool, and (b) the change in
    relative slot. LFN = natural jointly, LFNS = all four. With "V+" the level control enters with them.
Scoring (explain_nested / explain_l1 machinery, noise-free, x1e3): the task-specific component (1.5 x task-dependent;
also its part recurring across lists) for text, probe, each augmented pair and the features alone (base 0):
  adv_before, adv_after, closed (= before - after), closed_share, closed_share_of_total (of the factor's total
  advantage), text_gain, probe_gain (each predictor's own error reduction), alone_captured (Level 1).
Supports: 'k>=5' (all blocks) and 'all k' (blocks that do not use the low-count reference). Pool bootstrap 2,000
draws, seed 20261203, conditional on the fitted coefficients; p_le0 one-sided.
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_p12.py
Writes tables/explain_p12_train.csv, explain_p12_by_type_train.csv, explain_p12_reliability_train.csv
"""
import gc, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_guard
explain_guard.require_named(os.environ.get("MIFE_K10_SPLIT", "train"), "PRESPEC_position_explanations")   # before any data import
import numpy as np, pandas as pd
import encompassing as ENC
import explain_nested as NS
import explain_convfilter as CF
import explain_l1 as L1
import explain_t0b as T0
import explain_t3 as T3
from mife.k10paper import kdata
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
# APPLY MODE (MIFE_EXPLAIN_APPLY=1; PRESPEC_position_explanations). TRAIN: every coefficient is fitted on all 50 TRAIN
# pools and saved with the TRAIN constants (type mean shifts), then applied back to TRAIN as a pipeline check (tables
# *_train_apply.csv; the out-of-fold tables are not touched). Held-out pools (only with the hashed specification): the
# saved coefficients and constants are applied unchanged. Without the flag the script is the TRAIN out-of-fold analysis.
APPLY = os.environ.get("MIFE_EXPLAIN_APPLY") == "1"
LISTS = os.environ.get("MIFE_EXPLAIN_LISTS", "original")      # 'original' chain lists only (default) or 'all'
assert LISTS in ("original", "all")
assert SPLIT == "train" or APPLY, "held-out pools are scored in apply mode only"
assert APPLY or LISTS == "original"
TXT, PRB = "B2+T", "H2+T"
FEAT, TB = T3.FEAT, HERE / "tables"
COEF = HERE.parents[1] / "results" / "k10_paper" / "explain" / "coefs"
BOOT = 2000
lg, sg = L1.lg, L1.sg
sb = lambda r: 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan
PROP = {"L": ["pL"], "F": ["pF1", "pF2", "pF3"], "N": ["pN"], "S": ["pS1", "pS2"]}
PROP["LFN"] = PROP["L"] + PROP["F"] + PROP["N"]
PROP["LFNS"] = PROP["LFN"] + PROP["S"]
REFQ = ("s", "l", "f")


def properties_split(gen, split):
    """As properties(), for any split: z-score constants, exclusions and gates from TRAIN; values clipped to the TRAIN
    range (PRESPEC_task_explanation_ADDENDUM_scaling, rule 2). For split = 'train' it returns exactly properties(gen)."""
    REL = pd.read_csv(TB / "task_feature_reliability.csv")
    RELS = pd.read_csv(TB / "g2_feature_reliability.csv")
    failed = set(REL[(REL.model == gen) & (REL.block == "N") & (REL.verdict == "fail")].type_id)
    TKa = pd.read_parquet(FEAT / f"t1_task_{gen}.parquet")
    CKa = pd.read_parquet(FEAT / f"t1_cell_{gen}.parquet")
    G2tr = pd.read_parquet(FEAT / f"g2_cell_{gen}.parquet")
    G2 = G2tr.copy() if split == "train" else pd.read_parquet(FEAT / f"g2_cell_{gen}_test.parquet")
    zc = lambda x, ref: ((x - ref.mean()) / ref.std()).clip(((ref - ref.mean()) / ref.std()).min(), ((ref - ref.mean()) / ref.std()).max()) if ref.std() > 0 else x * 0.0
    TKr, TK = TKa[TKa.split == "train"], TKa[TKa.split == split].copy()
    for f in ("L", "F1", "F2", "F3"):
        TK["z" + f] = zc(TK[f], TKr[f])
    CK = CKa[CKa.split == split].copy()
    CK["zN"] = 0.0
    for ty, idx in CK.groupby("type_id").indices.items():
        ref = CKa[(CKa.split == "train") & (CKa.type_id == ty)].N
        if ty in T3.NO_N or ty in failed or ref.isna().all():
            continue
        CK.iloc[idx, CK.columns.get_loc("zN")] = zc(CK.iloc[idx].N, ref).fillna(0.0).values
    for f in ("s_shr", "s_dist"):
        G2["z" + f] = 0.0
        for ty, idx in G2.groupby("type_id").indices.items():
            ref = G2tr[G2tr.type_id == ty][f]
            d = G2.iloc[idx][f]
            rr = RELS[(RELS.model == gen) & (RELS.type_id == ty) & (RELS.feature == ("s_rate" if f == "s_shr" else f))].split_r_2v3
            r_ = float(rr.iloc[0]) if len(rr) else float("nan")
            if not (np.isfinite(sb(r_)) and sb(r_) >= 0.70) or not ref.notna().all() or ref.std() == 0 or not d.notna().all():
                continue
            G2.iloc[idx, G2.columns.get_loc("z" + f)] = zc(d, ref).values
    P = CK[["task_key", "rule_id", "type_id", "dir", "zN"]].merge(TK[["task_key", "zL", "zF1", "zF2", "zF3"]], on="task_key", validate="many_to_one")
    P = P.merge(G2[["task_key", "rule_id", "zs_shr", "zs_dist"]], on=["task_key", "rule_id"], how="left", validate="one_to_one")
    assert P.zs_shr.notna().all()
    return pd.DataFrame({"task_key": P.task_key, "rule_id": P.rule_id, "pL": P.dir * P.zL, "pF1": P.zF1, "pF2": P.zF2,
                         "pF3": np.where(P.type_id == "length_constraints:number_sentences", 0.0, P.zF3), "pN": P.dir * P.zN,
                         "pS1": P.zs_shr, "pS2": P.zs_dist})


def properties(gen):
    """Per (task, instruction): the four properties as in explain_g_corrected.design_safe / main (TRAIN: clipping is a no-op)."""
    REL = pd.read_csv(TB / "task_feature_reliability.csv")
    RELS = pd.read_csv(TB / "g2_feature_reliability.csv")
    failed = set(REL[(REL.model == gen) & (REL.block == "N") & (REL.verdict == "fail")].type_id)
    TK = pd.read_parquet(FEAT / f"t1_task_{gen}.parquet"); TK = TK[TK.split == "train"]
    CK = pd.read_parquet(FEAT / f"t1_cell_{gen}.parquet"); CK = CK[CK.split == "train"].copy()
    G2 = pd.read_parquet(FEAT / f"g2_cell_{gen}.parquet")
    for f in ("L", "F1", "F2", "F3"):
        TK["z" + f] = T3.z(TK[f], TK[f])
    CK["zN"] = 0.0
    for ty, idx in CK.groupby("type_id").indices.items():
        d = CK.iloc[idx]
        if ty in T3.NO_N or ty in failed or d.N.isna().all():
            continue
        CK.iloc[idx, CK.columns.get_loc("zN")] = T3.z(d.N, d.N).fillna(0.0).values
    for f in ("s_shr", "s_dist"):
        G2["z" + f] = 0.0
        for ty, idx in G2.groupby("type_id").indices.items():
            d = G2.iloc[idx][f]
            rr = RELS[(RELS.model == gen) & (RELS.type_id == ty) & (RELS.feature == ("s_rate" if f == "s_shr" else f))].split_r_2v3
            r_ = float(rr.iloc[0]) if len(rr) else float("nan")
            if not (np.isfinite(sb(r_)) and sb(r_) >= 0.70) or not d.notna().all() or d.std() == 0:
                continue
            G2.iloc[idx, G2.columns.get_loc("z" + f)] = ((d - d.mean()) / d.std()).values
    P = CK[["task_key", "rule_id", "type_id", "dir", "zN"]].merge(TK[["task_key", "zL", "zF1", "zF2", "zF3"]], on="task_key", validate="many_to_one")
    P = P.merge(G2[["task_key", "rule_id", "zs_shr", "zs_dist"]], on=["task_key", "rule_id"], how="left", validate="one_to_one")
    assert P.zs_shr.notna().all()
    out = pd.DataFrame({"task_key": P.task_key, "rule_id": P.rule_id, "pL": P.dir * P.zL, "pF1": P.zF1, "pF2": P.zF2,
                        "pF3": np.where(P.type_id == "length_constraints:number_sentences", 0.0, P.zF3), "pN": P.dir * P.zN,
                        "pS1": P.zs_shr, "pS2": P.zs_dist})
    return out


def list_stats(d, y):
    """Per (task, instruction, list): placement slope, last-slot excess, first-slot excess of the rate y."""
    g = [d.task_key.values, d.rule_id.values, d.subset_id.values]
    u = (d.position.values - 1) / (d.k.values - 1) - 0.5
    last, first = (d.position.values == d.k.values), (d.position.values == 1)
    S = pd.DataFrame({"n": 1.0, "y": y, "uy": u * y, "uu": u * u, "u": u, "yl": y * last, "nl": last * 1.0, "yf": y * first, "nf": first * 1.0}).groupby(g).sum()
    out = pd.DataFrame({"s": (S.uy - S.u * S.y / S.n) / (S.uu - S.u ** 2 / S.n),
                        "l": S.yl / S.nl - (S.y - S.yl) / (S.n - S.nl), "f": S.yf / S.nf - (S.y - S.yf) / (S.n - S.nf)})
    out.index.names = ["task_key", "rule_id", "subset_id"]
    return out.reset_index()


def references(d, sr, gate=None, with_loo=True):
    """lo: from k = 2..4, per (task, instruction). loo: from every chain but one, per (task, instruction, chain).
    Apply mode: sr is None and `gate` (decided on TRAIN) is given; no reliability is computed."""
    d2 = d[d.k >= 2]
    key = pd.MultiIndex.from_arrays([d2.prompt_id, d2.rule_id])
    meta = d2.drop_duplicates(["task_key", "rule_id", "subset_id"])[["task_key", "rule_id", "subset_id", "k", "chain_index", "group_id", "type_id"]]
    halves = (("full", d2.p_obs.values),) + ((("a", sr.po_a.reindex(key).values), ("b", sr.po_b.reindex(key).values)) if sr is not None else ())
    st = {h: list_stats(d2, v).merge(meta, on=["task_key", "rule_id", "subset_id"]) for h, v in halves}
    def lo(S):
        x = S[S.k <= 4].groupby(["task_key", "rule_id", "k"])[list(REFQ)].mean().groupby(level=[0, 1]).mean()
        return x
    def loo(S):
        a = S.groupby(["task_key", "rule_id", "k"])[list(REFQ)].agg(["sum", "count"])
        rows = []
        for c, Sc in S.groupby("chain_index"):
            own = Sc.groupby(["task_key", "rule_id", "k"])[list(REFQ)].agg(["sum", "count"]).reindex(a.index).fillna(0.0)
            r = pd.DataFrame({q: (a[(q, "sum")] - own[(q, "sum")]) / (a[(q, "count")] - own[(q, "count")]).where(lambda v: v > 0) for q in REFQ})
            r = r.groupby(level=[0, 1]).mean()            # mean over the counts that have another chain
            r["chain_index"] = c
            rows.append(r.reset_index())
        return pd.concat(rows, ignore_index=True)
    ty = meta.drop_duplicates(["task_key", "rule_id"]).set_index(["task_key", "rule_id"])[["group_id", "type_id"]]
    LO = {h: lo(S) for h, S in st.items()}
    rel = []
    centre = lambda x: x - x.groupby([ty.group_id.reindex(x.index).values, x.index.get_level_values(1)]).transform("mean")
    fixed_gate = gate is not None
    gate = dict(gate) if fixed_gate else {}
    for q in (() if fixed_gate else REFQ):
        a, b = centre(LO["a"][q]), centre(LO["b"][q])
        t = ty.type_id.reindex(a.index).values
        for tt in np.unique(t):
            m = t == tt
            r = np.corrcoef(a[m], b[m])[0, 1] if a[m].std() > 0 and b[m].std() > 0 else np.nan
            rel.append(dict(reference=q, type_id=tt, n=int(m.sum()), reliability=sb(r), noise_free_sd=float(np.sqrt(max(np.mean(a[m] * b[m]), 0)))))
            gate[(q, tt)] = bool(np.isfinite(sb(r)) and sb(r) >= 0.70)
        r = np.corrcoef(a, b)[0, 1]
        rel.append(dict(reference=q, type_id="ALL", n=len(a), reliability=sb(r), noise_free_sd=float(np.sqrt(max(np.mean(a * b), 0)))))
    lo_f = LO["full"].reset_index()
    lo_f["type_id"] = ty.type_id.reindex(pd.MultiIndex.from_frame(lo_f[["task_key", "rule_id"]])).values
    for q in REFQ:
        lo_f[q + "_g"] = np.where([gate[(q, t)] for t in lo_f.type_id], lo_f[q], 0.0)
    return lo_f.drop(columns="type_id"), (loo(st["full"]) if with_loo else None), pd.DataFrame(rel)


def level_hybrids(d):
    """Each base's log-odds profile moved to the observed (leave-one-chain-out) risk level of the (task, instruction)."""
    use = d.use.values if "use" in d.columns else np.ones(len(d), bool)       # TRAIN: every list
    m = d[(d.k >= 2) & (d.k <= 9) & use]
    tot = m.groupby(["task_key", "rule_id", "k"]).agg(v=("v", "sum"), n=("n", "sum"))
    own = m.groupby(["task_key", "rule_id", "k", "chain_index"]).agg(v=("v", "sum"), n=("n", "sum")).reset_index()
    chains = sorted(d.chain_index[use].unique())
    idx = pd.MultiIndex.from_product([tot.index.droplevel(2).unique().get_level_values(0).unique(), [0]])  # placeholder (unused)
    rows = []
    for c in chains:
        o = own[own.chain_index == c].set_index(["task_key", "rule_id", "k"])[["v", "n"]].reindex(tot.index).fillna(0.0)
        n = tot.n - o.n
        rate = (tot.v - o.v + 0.5) / (n + 1.0)
        l = lg(rate.where(n > 0)).groupby(level=[0, 1]).mean().rename("l_obs").reset_index()
        l["chain_index"] = c
        rows.append(l)
    LOBS = pd.concat(rows, ignore_index=True)
    d = d.merge(LOBS, on=["task_key", "rule_id", "chain_index"], how="left", validate="many_to_one")
    assert d.l_obs[d.use.values if "use" in d.columns else slice(None)].notna().all()
    for base, nm in ((TXT, "LVB"), (PRB, "LVH")):
        lev = lg(m.groupby(["task_key", "rule_id", "k"])[base].mean()).groupby(level=[0, 1]).mean()
        lb = lev.reindex(pd.MultiIndex.from_arrays([d.task_key, d.rule_id])).values
        d[nm] = sg(lg(d[base].values) + d.l_obs.values - lb)
    return d


def fit_add(r, X, w, ty, fold, trip):
    """Out-of-fold per-type WLS of r on X (both centred within triplet). Returns the fitted addition (zero mean per triplet)."""
    t = pd.factorize(trip)[0]
    sw = np.bincount(t, w)
    cen = lambda v: v - (np.bincount(t, w * v) / sw)[t]
    Xc = np.column_stack([cen(X[:, j]) for j in range(X.shape[1])])
    rc = cen(r)
    add = np.zeros(len(r))
    for tt in np.unique(ty):
        m = np.where(ty == tt)[0]
        Xt = Xc[m]
        sc = np.sqrt((Xt ** 2 * w[m, None]).sum(0) / w[m].sum())
        live = sc > 1e-9
        if not live.any():
            continue
        Xt = Xt[:, live] / sc[live]
        for ff in np.unique(fold[m]):
            tr = fold[m] != ff
            A = (Xt[tr] * w[m][tr, None]).T @ Xt[tr]
            beta = np.linalg.solve(A + 1e-4 * np.trace(A) / len(A) * np.eye(len(A)), (Xt[tr] * w[m][tr, None]).T @ rc[m][tr])
            add[m[~tr]] = Xt[~tr] @ beta
    return add


def _centre(X, r, w, trip):
    t = pd.factorize(trip)[0]
    sw = np.bincount(t, w)
    cen = lambda v: v - (np.bincount(t, w * v) / sw)[t]
    return np.column_stack([cen(X[:, j]) for j in range(X.shape[1])]), (cen(r) if r is not None else None)


def fit_all(r, X, w, ty, trip):
    """Per-type WLS of r on X (both centred within triplet) on ALL rows given. -> {type: {live, sc, beta}}."""
    Xc, rc = _centre(X, r, w, trip)
    out = {}
    for tt in np.unique(ty):
        m = np.where(ty == tt)[0]
        Xt = Xc[m]
        sc = np.sqrt((Xt ** 2 * w[m, None]).sum(0) / w[m].sum())
        live = sc > 1e-9
        if not live.any():
            continue
        Xt = Xt[:, live] / sc[live]
        A = (Xt * w[m][:, None]).T @ Xt
        beta = np.linalg.solve(A + 1e-4 * np.trace(A) / len(A) * np.eye(len(A)), (Xt * w[m][:, None]).T @ rc[m])
        out[tt] = dict(live=[bool(x) for x in live], sc=[float(x) for x in sc[live]], beta=[float(x) for x in beta])
    return out


def apply_coefs(X, w, ty, trip, co):
    """The fitted addition for new rows: features centred within their own triplets, saved scales and coefficients."""
    Xc, _ = _centre(X, None, w, trip)
    add = np.zeros(len(w))
    for tt, c in co.items():
        m = np.where(ty == tt)[0]
        if len(m):
            add[m] = (Xc[m][:, np.array(c["live"])] / np.array(c["sc"])) @ np.array(c["beta"])
    return add


def blocks(lowref):
    B = {"V": ["V"]}
    for n, cols in PROP.items():
        f = [c + s for c in cols for s in ("_mu", "_du")]
        B[n], B["V+" + n] = f, ["V"] + f
    if LISTS == "original":
        B["Rall"], B["V+Rall"] = ["Rall_s", "Rall_l", "Rall_f"], ["V", "Rall_s", "Rall_l", "Rall_f"]
    if lowref:
        R = ["R_s", "R_l", "R_f"]
        B.update({"R": R, "Ru": ["Ru_s", "Ru_l", "Ru_f"], "V+R": ["V"] + R, "V+R+LFNS": ["V"] + R + B["LFNS"]})
    return B


def score(D, BL, groups, boot):
    preds = [TXT, PRB] + [f"{b}|{x}" for x in BL for b in ("0", TXT, PRB)]
    Lin = NS.Lin(D, preds, {"T": D.triplet.values, "P": D.cellP.values, "Q": D.cellQ.values}, groups)
    q = Lin.get(NS.boot_m(len(groups), b=boot))
    sig = L1.comps(q, "y", True)
    err = {p: L1.comps(q, p, True) for p in preds}
    out = {}
    tot_adv = err[TXT]["total"] - err[PRB]["total"]
    for c in ("specific", "specific_persistent"):
        before = err[TXT][c] - err[PRB][c]
        out[f"signal_{c}_x1e3"] = 1e3 * sig[c]
        out[f"adv_before_{c}_x1e3"] = 1e3 * before
        for p in (TXT, PRB):
            out[f"captured_{c}|{p}"] = 1 - err[p][c] / sig[c]
        for x in BL:
            after = err[f"{TXT}|{x}"][c] - err[f"{PRB}|{x}"][c]
            out[f"adv_after_{c}_x1e3|{x}"] = 1e3 * after
            out[f"closed_{c}_x1e3|{x}"] = 1e3 * (before - after)
            out[f"text_gain_{c}_x1e3|{x}"] = 1e3 * (err[TXT][c] - err[f"{TXT}|{x}"][c])
            out[f"probe_gain_{c}_x1e3|{x}"] = 1e3 * (err[PRB][c] - err[f"{PRB}|{x}"][c])
            out[f"alone_captured_{c}|{x}"] = 1 - err[f"0|{x}"][c] / sig[c]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"closed_share_{c}|{x}"] = (before - after) / before
                if c == "specific":
                    out[f"closed_share_of_total|{x}"] = (before - after) / tot_adv
        for x in BL:
            if x.startswith("V+"):
                out[f"closed_beyond_level_{c}_x1e3|{x}"] = out[f"closed_{c}_x1e3|{x}"] - out[f"closed_{c}_x1e3|V"]
                out[f"text_gain_beyond_level_{c}_x1e3|{x}"] = out[f"text_gain_{c}_x1e3|{x}"] - out[f"text_gain_{c}_x1e3|V"]
                out[f"probe_gain_beyond_level_{c}_x1e3|{x}"] = out[f"probe_gain_{c}_x1e3|{x}"] - out[f"probe_gain_{c}_x1e3|V"]
    out["adv_total_x1e3"] = 1e3 * tot_adv
    return NS.summarise(out)


def main():
    fog = kdata.fold_of_group()
    PM = kdata.prompts("train")[["prompt_id", "subset_id", "task_key", "chain_index"]]
    orig = common.data
    rows, trows, rel = [], [], []
    for gen in common.GENS:
        d = NS.load_preds(gen, [TXT, PRB]).merge(PM, on="prompt_id", how="left", validate="many_to_one")
        sr = T0.split_rates(gen, "train")
        LO, LOO, R = references(d, sr)
        del sr
        R.insert(0, "generator", gen); R.insert(0, "split", "train"); rel.append(R)
        pd.concat(rel, ignore_index=True).to_csv(TB / "explain_p12_reliability_train.csv", index=False)
        d = level_hybrids(d)
        ENC.PREDS, ENC.COMPS = ["B2", TXT, PRB, "LVB", "LVH"], []
        common.data = lambda g, _d=d: _d
        D = ENC.build(gen)["position"][0].copy()
        common.data = orig
        chain_of = d.drop_duplicates("subset_id").set_index("subset_id").chain_index
        del d; gc.collect()
        p = D.pair_id.str.split("|", expand=True)
        D["triplet"] = p[0] + "|" + p[2] + "|" + p[3] + "|" + p[4]
        D["cellQ"] = p[0] + "|" + p[3] + "|" + D.k.astype(str) + "|" + p[4]
        D["cellP"] = D.cellQ + "|" + p[1]
        D["chain_index"] = p[2].map(chain_of).values
        n = D.groupby("triplet").task_key.nunique()
        D = D[D.triplet.map(n) == 3].reset_index(drop=True)
        D["fold"] = D.group_id.map(fog).values
        # moves
        du = (D.j - D.i) / (D.k - 1)
        dl = (D.j == D.k).astype(float) - (D.i == D.k).astype(float)
        df = (D.j == 1).astype(float) - (D.i == 1).astype(float)
        cell = D.type_id + "|" + D.k.astype(str) + "|" + D.i.astype(str) + "|" + D.j.astype(str)
        tot = pd.DataFrame({"wy": D.w * D.y, "w": D.w}).groupby([cell, D.fold]).sum()
        allf = tot.groupby(level=0).sum()
        mu = ((allf.wy.reindex(cell).values - tot.wy.reindex(pd.MultiIndex.from_arrays([cell, D.fold])).values) /
              (allf.w.reindex(cell).values - tot.w.reindex(pd.MultiIndex.from_arrays([cell, D.fold])).values))
        # features
        PR = properties(gen)
        D = D.merge(PR, on=["task_key", "rule_id"], how="left", validate="many_to_one")
        D = D.merge(LO, on=["task_key", "rule_id"], how="left", validate="many_to_one")
        D = D.merge(LOO.rename(columns={q: "loo_" + q for q in REFQ}), on=["task_key", "rule_id", "chain_index"], how="left", validate="many_to_one")
        assert D[["pL", "s", "loo_s"]].notna().all().all()
        Fe = {}
        for c in PROP["LFNS"]:
            Fe[c + "_mu"], Fe[c + "_du"] = D[c].values * mu, D[c].values * du.values
        for pre, cols in (("R", ("s_g", "l_g", "f_g")), ("Ru", REFQ), ("Rall", ("loo_s", "loo_l", "loo_f"))):
            Fe[pre + "_s"], Fe[pre + "_l"], Fe[pre + "_f"] = D[cols[0]].values * du.values, D[cols[1]].values * dl.values, D[cols[2]].values * df.values
        Vf = {"0": D.x_LVB.values - D[f"x_{TXT}"].values, TXT: D.x_LVB.values - D[f"x_{TXT}"].values, PRB: D.x_LVH.values - D[f"x_{PRB}"].values}
        groups = sorted(D.group_id.unique())
        for support, mask, lowref in (("k>=5", (D.k >= 5).values, True), ("all k", np.ones(len(D), bool), False)):
            Ds = D[mask].copy()
            ix = np.where(mask)[0]
            BL = blocks(lowref)
            w, ty, fold, trip, y = Ds.w.values, Ds.type_id.values, Ds.fold.values, Ds.triplet.values, Ds.y.values
            for x, feats in BL.items():
                for b in ("0", TXT, PRB):
                    xb = np.zeros(len(Ds)) if b == "0" else Ds[f"x_{b}"].values
                    X = np.column_stack([Vf[b][ix] if f == "V" else Fe[f][ix] for f in feats])
                    Ds[f"x_{b}|{x}"] = xb + fit_add(y - xb, X, w, ty, fold, trip)
            r = score(Ds, BL, groups, BOOT)
            for k_, v_ in (("n_triplets", Ds.triplet.nunique()), ("support", support), ("generator", gen), ("split", "train")):
                r.insert(0, k_, v_)
            rows.append(r)
            pd.concat(rows, ignore_index=True).to_csv(TB / "explain_p12_train.csv", index=False)
            q = r.set_index("quantity").est
            print(gen, support, "adv specific %.3f" % q["adv_before_specific_x1e3"], {x: (round(q[f"closed_specific_x1e3|{x}"], 3), round(q[f"text_gain_specific_x1e3|{x}"], 3), round(q[f"probe_gain_specific_x1e3|{x}"], 3)) for x in BL}, flush=True)
            keep = [x for x in ("V", "R", "V+R", "Rall", "LFNS", "V+LFNS", "V+LFN", "V+S") if x in BL]
            BLt = {x: BL[x] for x in keep}
            for t in sorted(Ds.type_id.unique()):
                rt = score(Ds[Ds.type_id == t], BLt, groups, 500)
                rt = rt[rt.quantity.str.contains("specific_x1e3|adv_total|captured_specific")]
                for k_, v_ in (("type_id", t), ("support", support), ("generator", gen), ("split", "train")):
                    rt.insert(0, k_, v_)
                trows.append(rt)
            pd.concat(trows, ignore_index=True).to_csv(TB / "explain_p12_by_type_train.csv", index=False)
            del Ds; gc.collect()
        del D; gc.collect()


def main_apply():
    """Apply mode (see the note at the top). TRAIN: fit on all pools, save, apply back. Held-out: load and apply."""
    COEF.mkdir(parents=True, exist_ok=True)
    PM = kdata.prompts(SPLIT)[["prompt_id", "subset_id", "task_key", "chain_index", "is_original"]]
    RELT = pd.read_csv(TB / "explain_p12_reliability_train.csv")           # gate decided on TRAIN (out-of-fold run)
    orig = common.data
    tag = ("_apply" if SPLIT == "train" else "") + ("" if LISTS == "original" else "_alllists") + CF.SFX
    FIT = SPLIT == "train" and LISTS == "original" and not CF.ON      # the one run that fits and saves; every other run loads
    boot = BOOT if SPLIT == "train" else NS.B
    rows, trows = [], []
    for gen in common.GENS:
        g_ = RELT[(RELT.generator == gen) & (RELT.type_id != "ALL")]
        gate = {(q, t): bool(np.isfinite(r) and r >= 0.70) for q, t, r in zip(g_.reference, g_.type_id, g_.reliability)}
        d = NS.load_preds(gen, [TXT, PRB]).merge(PM, on="prompt_id", how="left", validate="many_to_one")
        d["use"] = d.is_original.values if LISTS == "original" else True
        if LISTS == "all":            # leave-one-LIST-out level: a list is its own unit
            d["chain_index"] = pd.factorize(d.subset_id)[0]
        du = d[d.use]
        for q in REFQ:                # every type present must have a TRAIN gate decision
            assert all((q, t) in gate for t in du.type_id.unique()), "a reference has no TRAIN reliability decision"
        LO, LOO, _ = references(du, None, gate=gate, with_loo=LISTS == "original")
        d = level_hybrids(d) if LISTS == "original" else level_hybrids_lists(d)
        ENC.PREDS, ENC.COMPS = ["B2", TXT, PRB, "LVB", "LVH"], []
        common.data = lambda g, _d=d: _d
        D = ENC.build(gen)["position"][0].copy()
        common.data = orig
        chain_of = d.drop_duplicates("subset_id").set_index("subset_id").chain_index
        lists_ok = set(du.subset_id)
        del d, du; gc.collect()
        p = D.pair_id.str.split("|", expand=True)
        D = D[p[2].isin(lists_ok).values].copy()
        p = D.pair_id.str.split("|", expand=True)
        D["triplet"] = p[0] + "|" + p[2] + "|" + p[3] + "|" + p[4]
        D["cellQ"] = p[0] + "|" + p[3] + "|" + D.k.astype(str) + "|" + p[4]
        D["cellP"] = D.cellQ + "|" + p[1]
        D["chain_index"] = p[2].map(chain_of).values
        n = D.groupby("triplet").task_key.nunique()
        D = D[D.triplet.map(n) == 3]
        D = CF.drop(D, gen).reset_index(drop=True)          # no-op unless MIFE_EXCL_NONCONV=1
        assert D[["x_LVB", "x_LVH"]].notna().all().all()
        du_ = (D.j - D.i) / (D.k - 1)
        dl = (D.j == D.k).astype(float) - (D.i == D.k).astype(float)
        df = (D.j == 1).astype(float) - (D.i == 1).astype(float)
        cell = D.type_id + "|" + D.k.astype(str) + "|" + D.i.astype(str) + "|" + D.j.astype(str)
        mu_path = COEF / f"p12_mu_{gen}.parquet"
        if FIT:                       # the type's mean shift per (type, k, slot pair) over ALL TRAIN pools
            t_ = pd.DataFrame({"wy": D.w * D.y, "w": D.w}).groupby(cell.values).sum()
            (t_.wy / t_.w).rename("mu").rename_axis("cell").reset_index().to_parquet(mu_path, index=False)
        MU = pd.read_parquet(mu_path).set_index("cell").mu
        mu = MU.reindex(cell.values).values
        assert np.isfinite(mu).all(), "a held-out (type, k, slot pair) cell has no TRAIN mean shift"
        PR = properties_split(gen, SPLIT)
        D = D.merge(PR, on=["task_key", "rule_id"], how="left", validate="many_to_one")
        D = D.merge(LO, on=["task_key", "rule_id"], how="left", validate="many_to_one")
        if LOO is not None:
            D = D.merge(LOO.rename(columns={q: "loo_" + q for q in REFQ}), on=["task_key", "rule_id", "chain_index"], how="left", validate="many_to_one")
        assert D[["pL", "s"]].notna().all().all()
        Fe = {}
        for c in PROP["LFNS"]:
            Fe[c + "_mu"], Fe[c + "_du"] = D[c].values * mu, D[c].values * du_.values
        refs = [("R", ("s_g", "l_g", "f_g")), ("Ru", REFQ)] + ([("Rall", ("loo_s", "loo_l", "loo_f"))] if LOO is not None else [])
        for pre, cols in refs:
            Fe[pre + "_s"], Fe[pre + "_l"], Fe[pre + "_f"] = D[cols[0]].values * du_.values, D[cols[1]].values * dl.values, D[cols[2]].values * df.values
        Vf = {"0": D.x_LVB.values - D[f"x_{TXT}"].values, TXT: D.x_LVB.values - D[f"x_{TXT}"].values, PRB: D.x_LVH.values - D[f"x_{PRB}"].values}
        groups = sorted(D.group_id.unique())
        cpath = COEF / f"p12_coefs_{gen}.json"
        CO = {} if FIT else json.loads(cpath.read_text())
        for support, mask, lowref in (("k>=5", (D.k >= 5).values, True), ("all k", np.ones(len(D), bool), False)):
            Ds = D[mask].copy()
            ix = np.where(mask)[0]
            BL = blocks(lowref)
            w, ty, trip, y = Ds.w.values, Ds.type_id.values, Ds.triplet.values, Ds.y.values
            if FIT:
                CO[support] = {}
            for x, feats in BL.items():
                for b in ("0", TXT, PRB):
                    xb = np.zeros(len(Ds)) if b == "0" else Ds[f"x_{b}"].values
                    X = np.column_stack([Vf[b][ix] if f == "V" else Fe[f][ix] for f in feats])
                    if FIT:
                        CO[support].setdefault(x, {})[b] = fit_all(y - xb, X, w, ty, trip)
                    Ds[f"x_{b}|{x}"] = xb + apply_coefs(X, w, ty, trip, CO[support][x][b])
            if FIT:
                cpath.write_text(json.dumps(CO))
            r = score(Ds, BL, groups, boot)
            for k_, v_ in (("n_triplets", Ds.triplet.nunique()), ("support", support), ("generator", gen), ("split", SPLIT)):
                r.insert(0, k_, v_)
            rows.append(r)
            pd.concat(rows, ignore_index=True).to_csv(TB / f"explain_p12_{SPLIT}{tag}.csv", index=False)
            q = r.set_index("quantity").est
            print(gen, SPLIT, "APPLY", support, "adv specific %.3f" % q["adv_before_specific_x1e3"],
                  {x: (round(q[f"closed_specific_x1e3|{x}"], 3), round(q[f"text_gain_specific_x1e3|{x}"], 3), round(q[f"probe_gain_specific_x1e3|{x}"], 3)) for x in ("V", "R", "V+F", "V+LFNS") if x in BL}, flush=True)
            keep = [x for x in ("V", "R", "V+R", "LFNS", "V+LFNS", "V+LFN", "V+F", "V+S") if x in BL]
            BLt = {x: BL[x] for x in keep}
            for t in sorted(Ds.type_id.unique()):
                rt = score(Ds[Ds.type_id == t], BLt, groups, 500 if SPLIT == "train" else 2000)
                rt = rt[rt.quantity.str.contains("specific_x1e3|adv_total|captured_specific")]
                for k_, v_ in (("type_id", t), ("support", support), ("generator", gen), ("split", SPLIT)):
                    rt.insert(0, k_, v_)
                trows.append(rt)
            pd.concat(trows, ignore_index=True).to_csv(TB / f"explain_p12_by_type_{SPLIT}{tag}.csv", index=False)
            del Ds; gc.collect()
        del D; gc.collect()


def level_hybrids_lists(d):
    """level_hybrids for the full design: the observed level leaves out the scored prompt's own LIST (not its chain)."""
    m = d[(d.k >= 2) & (d.k <= 9) & d.use.values]
    tot = m.groupby(["task_key", "rule_id", "k"]).agg(v=("v", "sum"), n=("n", "sum"))
    base = lg((tot.v + 0.5) / (tot.n + 1.0))
    S, N = base.groupby(level=[0, 1]).sum(), base.groupby(level=[0, 1]).size()
    own = m.groupby(["task_key", "rule_id", "k", "subset_id"]).agg(v=("v", "sum"), n=("n", "sum")).reset_index()
    kk = pd.MultiIndex.from_frame(own[["task_key", "rule_id", "k"]]); tr = pd.MultiIndex.from_frame(own[["task_key", "rule_id"]])
    n_ex = tot.n.reindex(kk).values - own.n.values
    ex = lg((tot.v.reindex(kk).values - own.v.values + 0.5) / (n_ex + 1.0))
    has = n_ex > 0                                # a count with one list drops out of that list's level
    own["l_obs"] = (S.reindex(tr).values - base.reindex(kk).values + np.where(has, ex, 0.0)) / (N.reindex(tr).values - (~has))
    d = d.merge(own[["task_key", "rule_id", "subset_id", "l_obs"]], on=["task_key", "rule_id", "subset_id"], how="left", validate="many_to_one")
    allk = (S / N).rename("l_all").reset_index()     # prompts at k = 1 or 10: no list of theirs is in the level
    d = d.merge(allk, on=["task_key", "rule_id"], how="left", validate="many_to_one")
    d["l_obs"] = d.l_obs.fillna(d.l_all)
    for base_, nm in ((TXT, "LVB"), (PRB, "LVH")):
        lev = lg(m.groupby(["task_key", "rule_id", "k"])[base_].mean()).groupby(level=[0, 1]).mean()
        d[nm] = sg(lg(d[base_].values) + d.l_obs.values - lev.reindex(pd.MultiIndex.from_arrays([d.task_key, d.rule_id])).values)
    return d.drop(columns="l_all")


if __name__ == "__main__":
    main_apply() if APPLY else main()
