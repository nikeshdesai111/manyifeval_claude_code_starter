"""Encompassing regression + noise-free metrics for the four "why" boxes.
Spec: PRESPEC_encompassing.md (sha256 dead1914…, frozen 2026-12-02T05:09:30Z). Exploratory, after TEST was opened.

Run (TRAIN first, then TEST):
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/encompassing.py
  MIFE_K10_SPLIT=test  ...
  `--selftest` runs a synthetic check of the solver first and stops.
Writes tables/encompassing_{split}.csv (long format).

Computation. Every quantity is a function of weighted sums inside fixed-effect cells. For pool g and cell c the code
stores S[g, c, stat] (stat = w, wy, wyy, wV, w²V, w·x_P, w·x_P², w·x_P·y, w·x_P·x_Q). In a bootstrap replicate with pool
counts m_g, a cell's totals are T = Σ_g m_g S[g, c] (and Σ m_g² S for the w²V term). Within-cell demeaned cross
products are Σ_c (T_ab − T_a T_b / T_w). For a cell that only one pool supports, this term is linear in m_g and is
precomputed; only cells shared by several pools are handled per replicate. The fixed effects are therefore re-solved
in every replicate, exactly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "tables"
PREDS = ["B1", "B2", "H1", "H2", "RCAP"]
COMPS = [("#1", "B1", "H1"), ("#2", "B2", "H2"), ("#3", "B2", "RCAP"), ("#4", "H2", "RCAP")]
B, SEED = 10_000, 20261203


# ----------------------------------------------------------------------------------------------- weights
def hier_weights(df, stratum, levels):
    """Equal weight per stratum, then pool, then each level, then row (frozen Evaluation 2 hierarchy)."""
    w = 1.0 / df[stratum].nunique()
    w = w / df.groupby(stratum).group_id.transform("nunique")
    keys = [stratum, "group_id"]
    for lv in levels:
        w = w / df.groupby(keys)[lv].transform("nunique")
        keys = keys + [lv]
    w = w / df.groupby(keys)[keys[-1]].transform("size")
    return w.values


# ----------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, D: pd.DataFrame, cell_cols, groups):
        self.groups = groups
        G = len(groups)
        gi = D.group_id.map({g: i for i, g in enumerate(groups)}).values
        ci = pd.factorize(pd.MultiIndex.from_frame(D[cell_cols].astype(str)) if len(cell_cols) > 1 else D[cell_cols[0]].astype(str))[0]
        w = D.w.values
        y = D.y.values
        X = {p: D[f"x_{p}"].values for p in PREDS}
        cols = {"w": w, "wy": w * y, "wyy": w * y * y, "wV": w * D.V.values, "w2V": w * w * D.V.values}
        for p in PREDS:
            cols[f"wx_{p}"] = w * X[p]
            cols[f"wxx_{p}"] = w * X[p] * X[p]
            cols[f"wxy_{p}"] = w * X[p] * y
        for _, a, b in COMPS:
            cols[f"wxx_{a}_{b}"] = w * X[a] * X[b]
        self.names = list(cols)
        self.k = {n: i for i, n in enumerate(self.names)}
        key = pd.DataFrame({"g": gi, "c": ci})
        agg = pd.DataFrame(cols).groupby([key.g, key.c]).sum()
        gidx = agg.index.get_level_values(0).values
        cidx = agg.index.get_level_values(1).values
        vals = agg.to_numpy()
        npools = pd.Series(gidx).groupby(cidx).nunique()
        multi = set(npools[npools > 1].index)
        is_multi = np.array([c in multi for c in cidx])
        # single-pool cells: linear in m_g -> per-pool contributions of every demeaned product we need
        sv = vals[~is_multi]
        sg = gidx[~is_multi]
        self.lin = np.zeros((G, len(self.names)))
        np.add.at(self.lin, sg, sv)
        self.lin_dm = {}
        wcol = sv[:, self.k["w"]]
        for a, b in self.pairs():
            t = sv[:, self.k[a]] * sv[:, self.k[b]] / wcol
            acc = np.zeros(G)
            np.add.at(acc, sg, t)
            self.lin_dm[(a, b)] = acc
        acc = np.zeros(G)
        np.add.at(acc, sg, sv[:, self.k["w2V"]] / wcol)
        self.lin_w2V_over_w = acc
        # multi-pool cells: dense (G, C_multi, stats)
        mc = np.array(sorted(multi))
        cpos = {c: i for i, c in enumerate(mc)}
        self.M = np.zeros((G, len(mc), len(self.names)))
        mv = vals[is_multi]
        self.M[gidx[is_multi], [cpos[c] for c in cidx[is_multi]], :] = mv
        self.n_cells, self.n_multi = len(np.unique(cidx)), len(mc)

    @staticmethod
    def pairs():
        """(sum_a, sum_b) whose product over w is subtracted when demeaning."""
        out = [("wy", "wy")]
        for p in PREDS:
            out += [(f"wx_{p}", f"wx_{p}"), (f"wx_{p}", "wy")]
        for _, a, b in COMPS:
            out.append((f"wx_{a}", f"wx_{b}"))
        return out

    def solve(self, m):
        """m: (R, G) pool multiplicities -> dict of (R,) arrays of every reported quantity."""
        R = m.shape[0]
        tot = m @ self.lin  # linear sums over all single-pool cells
        T = np.einsum("rg,gcs->rcs", m, self.M) if self.n_multi else None
        T2 = np.einsum("rg,gc->rc", m ** 2, self.M[:, :, self.k["w2V"]]) if self.n_multi else None
        if self.n_multi:
            tot = tot + T.sum(1)
        S = {n: tot[:, i] for n, i in self.k.items()}
        W = S["w"]
        dm = {}
        for a, b in self.pairs():
            sub = m @ self.lin_dm[(a, b)]
            if self.n_multi:
                Tw = T[:, :, self.k["w"]]
                with np.errstate(invalid="ignore", divide="ignore"):
                    sub = sub + np.nansum(np.where(Tw > 0, T[:, :, self.k[a]] * T[:, :, self.k[b]] / Tw, 0), 1)
            dm[(a, b)] = sub
        sq = {"yy": S["wyy"] - dm[("wy", "wy")]}
        for p in PREDS:
            sq[f"xx_{p}"] = S[f"wxx_{p}"] - dm[(f"wx_{p}", f"wx_{p}")]
            sq[f"xy_{p}"] = S[f"wxy_{p}"] - dm[(f"wx_{p}", "wy")]
        for _, a, b in COMPS:
            sq[f"x{a}x{b}"] = S[f"wxx_{a}_{b}"] - dm[(f"wx_{a}", f"wx_{b}")]
        # noise inside cells: sum_c (sum wV - sum w^2 V / W_c)
        nin = m @ self.lin_w2V_over_w
        if self.n_multi:
            Tw = T[:, :, self.k["w"]]
            with np.errstate(invalid="ignore", divide="ignore"):
                nin = nin + np.nansum(np.where(Tw > 0, T2 / Tw, 0), 1)
        Vin = (S["wV"] - nin) / W
        Vraw = S["wV"] / W
        vy_raw = S["wyy"] / W - (S["wy"] / W) ** 2
        vy_in = sq["yy"] / W
        out = {"Vbar_raw": Vraw, "var_y_raw": vy_raw, "reliability_within": 1 - Vin / vy_in}
        for p in PREDS:
            mse_raw = (S["wyy"] - 2 * S[f"wxy_{p}"] + S[f"wxx_{p}"]) / W
            mse_in = (sq["yy"] - 2 * sq[f"xy_{p}"] + sq[f"xx_{p}"]) / W
            out[f"r2true_raw_{p}"] = 1 - (mse_raw - Vraw) / (vy_raw - Vraw)
            out[f"r2true_within_{p}"] = 1 - (mse_in - Vin) / (vy_in - Vin)
            out[f"calib_slope_{p}"] = sq[f"xy_{p}"] / sq[f"xx_{p}"]
            out[f"rtrue_within_{p}"] = sq[f"xy_{p}"] / np.sqrt(sq[f"xx_{p}"] * (sq["yy"] - Vin * W))
        for cid, a, b in COMPS:
            caa, cbb, cab = sq[f"xx_{a}"], sq[f"xx_{b}"], sq[f"x{a}x{b}"]
            ya, yb = sq[f"xy_{a}"], sq[f"xy_{b}"]
            det = caa * cbb - cab ** 2
            out[f"beta_cand_{cid}"] = (caa * yb - cab * ya) / det
            out[f"beta_comp_{cid}"] = (cbb * ya - cab * yb) / det
            out[f"r2true_within_gain_{cid}"] = out[f"r2true_within_{b}"] - out[f"r2true_within_{a}"]
            out[f"r2true_raw_gain_{cid}"] = out[f"r2true_raw_{b}"] - out[f"r2true_raw_{a}"]
            out[f"rtrue_gain_{cid}"] = out[f"rtrue_within_{b}"] - out[f"rtrue_within_{a}"]
        return out

    def run(self, b=B, seed=SEED, batch=None):
        G = len(self.groups)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, G, size=(b, G))
        Mfull = np.zeros((b, G))
        np.add.at(Mfull, (np.repeat(np.arange(b), G), idx.ravel()), 1.0)
        pt = self.solve(np.ones((1, G)))
        if batch is None:
            batch = max(1, int(2e8 / max(1, self.n_multi * len(self.names) * 8)))
        res = {k: [] for k in pt}
        for s in range(0, b, batch):
            r = self.solve(Mfull[s:s + batch])
            for k_, v in r.items():
                res[k_].append(v)
        rows = []
        for k_, v in pt.items():
            bt = np.concatenate(res[k_])
            bt = bt[np.isfinite(bt)]
            rows.append({"quantity": k_, "est": float(v[0]), "lo": float(np.quantile(bt, 0.025)),
                         "hi": float(np.quantile(bt, 0.975))})
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- synthetic check
def selftest():
    """Synthetic data with a known answer: y = 0.6*xH + cell effect + noise; xB carries only the cell effect.
    Expect beta_cand(#2) ~ 0.6, beta_comp(#2) ~ 1 (it carries the cell part? no: cells absorb it, so ~0), calib slope H2 ~ 0.6,
    and r2true_within_H2 ~ the known share; compares the bootstrap engine with a direct statsmodels-free WLS."""
    rng = np.random.default_rng(0)
    n, G = 60000, 22
    df = pd.DataFrame({"group_id": rng.integers(0, G, n).astype(str), "cell": rng.integers(0, 300, n)})
    cell_eff = rng.normal(0, 0.1, 300)[df.cell]
    sig = rng.normal(0, 0.1, n)
    noise_v = np.full(n, 0.01)
    df["y"] = cell_eff + 0.6 * sig + rng.normal(0, 0.1, n)
    df["V"] = noise_v
    df["w"] = rng.uniform(0.5, 1.5, n)
    for p in PREDS:
        df[f"x_{p}"] = cell_eff + rng.normal(0, 0.05, n)
    df["x_H2"] = cell_eff + sig
    df["x_RCAP"] = cell_eff + 0.5 * sig + rng.normal(0, 0.05, n)
    eng = Engine(df, ["cell"], sorted(df.group_id.unique()))
    r = eng.run(b=200)
    # direct WLS within cells
    d = df.copy()
    for c in ["y", "x_B2", "x_H2"]:
        d[c + "_d"] = d[c] - d.groupby("cell").apply(lambda g: np.average(g[c], weights=g.w)).reindex(d.cell).values
    Xd = d[["x_B2_d", "x_H2_d"]].to_numpy()
    Wm = d.w.values
    beta = np.linalg.solve(Xd.T @ (Xd * Wm[:, None]), Xd.T @ (d.y_d.values * Wm))
    q = r.set_index("quantity")
    print("engine beta_comp, beta_cand (#2):", q.loc["beta_comp_#2", "est"].round(4), q.loc["beta_cand_#2", "est"].round(4))
    print("direct  beta (B2, H2):           ", beta.round(4))
    print("calib slope H2 (expect 0.6):", q.loc["calib_slope_H2", "est"].round(3))
    print("r2true_within_H2:", q.loc["r2true_within_H2", "est"].round(3), " expected about", round(1 - (0.4 ** 2 * 0.01) / (0.6 ** 2 * 0.01), 3))
    assert abs(q.loc["beta_cand_#2", "est"] - beta[1]) < 1e-6 and abs(q.loc["beta_comp_#2", "est"] - beta[0]) < 1e-6
    print("selftest ok")


# ----------------------------------------------------------------------------------------------- factor data
def build(gen):
    from mife.k10paper.ev.common import data
    from mife.k10paper.ev.matches import load
    d = data(gen)
    x = d.set_index(["prompt_id", "rule_id"])
    var = x.p_obs * (1 - x.p_obs) / (x.n - 1)

    def two(df, pa, pb, extra_v=None):
        ka = pd.MultiIndex.from_arrays([df[pa], df.rule_id])
        kb = pd.MultiIndex.from_arrays([df[pb], df.rule_id])
        df = df.copy()
        df["y"] = x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values
        df["V"] = var.reindex(ka).values + var.reindex(kb).values
        for p in PREDS:
            df[f"x_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
        df["risk"] = (x["B2"].reindex(kb).values + x["B2"].reindex(ka).values) / 2
        assert df.y.notna().all()
        return df

    F = {}
    # position, ordering-averaged slots
    cc = load("position_cells")
    key = pd.MultiIndex.from_arrays([cc.prompt_id, cc.rule_id])
    cc = cc.assign(p=cc.a * x.p_obs.reindex(key).values, a2v=cc.a ** 2 * var.reindex(key).values,
                   **{f"q_{p}": cc.a * x[p].reindex(key).values for p in PREDS})
    C = cc.groupby(["ctx", "slot"])[["p", "a2v"] + [f"q_{p}" for p in PREDS]].sum()
    P = load("position_pairs")
    ci = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.i]))
    cj = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.j]))
    P["y"] = cj.p.values - ci.p.values
    P["V"] = cj.a2v.values + ci.a2v.values
    for p in PREDS:
        P[f"x_{p}"] = cj[f"q_{p}"].values - ci[f"q_{p}"].values
    P["risk"] = (cj.q_B2.values + ci.q_B2.values) / 2
    P["w"] = hier_weights(P, "k", ["task_key", "ctx", "pair_id"])
    F["position"] = (P, {"type": ["type_id", "k", "i", "j"]})
    # position, matched pairs (only the target moves)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import matched_position as MP
    MPP, _ = MP.build_pairs()
    MPP = two(MPP[MPP.k >= 3], "prompt_a", "prompt_b")
    MPP["w"] = hier_weights(MPP, "k", ["task_key", "ctx", "pair_id"])
    F["position_matched"] = (MPP, {"type": ["type_id", "k", "i", "j"]})
    # append, retained rules except the former-last one
    A = load("append")
    A = A[A.slot < A.k_before]
    A = two(A, "prompt_before", "prompt_after")
    A["w"] = hier_weights(A, "transition", ["task_key", "pair_id"])
    F["append"] = (A, {"type": ["type_id", "transition", "slot"], "strict": ["added_type_id"]})
    # companion swaps
    Cp = load("companion_pairs")
    flip = Cp.comp_a_type > Cp.comp_b_type
    Cp["ct_lo"] = np.where(flip, Cp.comp_b_type, Cp.comp_a_type)
    Cp["ct_hi"] = np.where(flip, Cp.comp_a_type, Cp.comp_b_type)
    Cp = two(Cp, "prompt_a", "prompt_b")
    Cp["w"] = hier_weights(Cp, "k", ["task_key", "ctx", "cmp_id"])
    F["companion"] = (Cp, {"type": ["type_id", "k", "target_slot", "replacement_slot"], "strict": ["ct_lo", "ct_hi"]})
    # task swaps
    Tk = load("task_pairs")
    flip = Tk.family_a > Tk.family_b
    Tk["fam_lo"] = np.where(flip, Tk.family_b, Tk.family_a)
    Tk["fam_hi"] = np.where(flip, Tk.family_a, Tk.family_b)
    Tk = two(Tk, "prompt_a", "prompt_b")
    Tk["cfg_target"] = Tk.config_id + "|" + Tk.rule_id
    Tk["w"] = hier_weights(Tk, "k", ["cfg_target", "cmp_id"])
    F["task"] = (Tk, {"type": ["type_id", "k", "slot"], "strict": ["fam_lo", "fam_hi"]})
    return F


def main():
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    rows = []
    for gen in GENS:
        F = build(gen)
        for factor, (D, ctl) in F.items():
            D = D.copy()
            D["risk_decile"] = pd.qcut(D.risk, 10, labels=False, duplicates="drop")
            groups = sorted(D.group_id.unique())
            versions = [("type", ctl["type"]), ("type_risk", ctl["type"] + ["risk_decile"])]
            if "strict" in ctl:
                versions.append(("strict", ctl["type"] + ["risk_decile"] + ctl["strict"]))
            for name, cells in versions:
                eng = Engine(D, cells, groups)
                r = eng.run()
                r.insert(0, "control", name)
                r.insert(0, "factor", factor)
                r.insert(0, "generator", gen)
                r["n_rows"], r["n_cells"], r["n_multi_pool_cells"] = len(D), eng.n_cells, eng.n_multi
                rows.append(r)
                q = r.set_index("quantity")
                print(gen, factor, name, f"cells={eng.n_cells} multi={eng.n_multi}",
                      "beta_H2(#2)=%.3f [%.3f, %.3f]" % tuple(q.loc["beta_cand_#2", ["est", "lo", "hi"]]),
                      "R2true H2 %.3f vs B2 %.3f" % (q.loc["r2true_within_H2", "est"], q.loc["r2true_within_B2", "est"]), flush=True)
    OUT.mkdir(exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(OUT / f"encompassing_{SPLIT}.csv", index=False)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
