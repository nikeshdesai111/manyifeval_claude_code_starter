"""Robustness for D1-D7 (draft difficulty TEST prespec, section 11), TRAIN only.

  R2 leave one rule type out    D1, D3, D7 (and D6, secondary): every estimate refitted without one type; the largest
                                change and whether any pass decision flips
  R3 truncation                 responses that hit 2,048 new tokens removed (K10 F7 method), all of D1-D7
  R4 length control             D1 and D3 with output length as a covariate (descriptive): D1 adds the (pool, rule)
                                mean log output tokens; D3 adds the matched shift in mean log output tokens
  R5 Gemma <end_of_turn> cut    responses flagged eot_cut removed (Gemma models), all of D1-D7
  R7 solver cap                 share of ridge fits that did not converge, from the CV logs
  R9 D5 with k = 2..10          (D1 and D7 on k = 1 only are already in dtest_detail)

Filtered variants (R3, R5) recount v and n per (prompt, rule) from the per-response verification rows. A rule list is
dropped (at all three step levels) if any of its cells keeps fewer than 2 responses, so every step pair stays matched
and every noise estimate is defined; the number dropped is reported.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from . import difficulty_tests as DT

TESTS_LOTO = ("D1", "D3", "D7", "D6")


# ============================================================================================ filtered data
def responses(gen: str) -> pd.DataFrame:
    from .. import kdata
    from ..paths import VERIF
    V = pd.read_parquet(VERIF / f"{gen}_train.parquet", columns=["prompt_id", "sample_index", "position", "rule_id", "seed_id", "split", "passed",
                                                                 "hit_max_tokens", "eot_cut", "n_output_tokens"])
    assert V.split.eq("train").all() and not (set(V.seed_id) & kdata.test_groups())
    return V


def filtered(d: pd.DataFrame, V: pd.DataFrame, drop_col: str) -> tuple[pd.DataFrame, dict]:
    keep = V[~V[drop_col].astype(bool)]
    L = keep.assign(viol=(~keep.passed.astype(bool)).astype(int)).groupby(["prompt_id", "position", "rule_id"]).viol.agg(v="sum", n="size").reset_index()
    x = d.drop(columns=["v", "n", "p_obs"]).merge(L, on=["prompt_id", "position", "rule_id"], how="left")
    x[["v", "n"]] = x[["v", "n"]].fillna(0)
    bad = x[x.n < 2].groupby(["group_id", "config_id"]).size()
    badset = set(bad.index)
    m = pd.MultiIndex.from_frame(x[["group_id", "config_id"]]).isin(badset)
    x = x[~m].copy()
    x["p_obs"] = x.v / x.n
    info = {"flag": drop_col, "rule_checks_removed": int(V[drop_col].astype(bool).sum()), "rule_checks": int(len(V)),
            "responses_removed": int(V[V[drop_col].astype(bool)].drop_duplicates(["prompt_id", "sample_index"]).shape[0]) if "sample_index" in V else None,
            "rule_lists_dropped": len(badset), "rule_lists": int(d.groupby(["group_id", "config_id"]).ngroups)}
    return x.reset_index(drop=True), info


def run_core(d: pd.DataFrame, R: DT.Resampler, kmin: int = 3) -> dict:
    """D1-D7 main estimates on a (possibly filtered) data frame."""
    res = DT.d1_d7(d, R)
    t = DT.step_pairs(d)
    out = {"D1": res["D1"]["beta_hard"], "D7": res["D7"]["beta_hard"], "D2": DT.d2(t, R)["s20_minus_s02"],
           "D3": DT.d3(t, R)["beta_hard"]}
    d5 = d5_kmin(t, R, kmin)
    out["D5a"], out["D5b"] = d5["shared"], d5["rule_specific"]
    d4, d6 = DT.d4_d6(d, R)
    out["D4"], out["D6"] = d4["B2+D_minus_H2c"], d6["overlap_share"]
    return out


def d5_kmin(t, R, kmin):
    res = {}
    for name, D in orig_k(t, kmin).items():
        S = DT.errcut_sums(D, R)
        res[name] = DT.run_stat(lambda W, S=S: 100 * (W @ S)[:, 0] / ((W @ S)[:, 1] - (W @ S)[:, 2]), R, True)
    return res


def orig_k(t, kmin):
    """DT.d5_parts with the k floor as a parameter (identical construction otherwise)."""
    t = t[t.k >= kmin].copy()
    gk = ["group_id", "config_id"]
    J = t.groupby(gk).rule_id.transform("size").to_numpy(float)
    out = {}
    S = t.groupby(gk).V.transform("sum").to_numpy()
    rs = t[["group_id", "config_id", "rule_id", "k"]].copy()
    for c, s in (("y", "dobs"), ("x_B2", "d_B2"), ("x_H2", "d_H2")):
        rs[c] = t[s] - t.groupby(gk)[s].transform("mean")
    rs["V"] = (1 - 2 / J) * t.V.to_numpy() + S / J ** 2
    rs["w"] = DT.hier_weights(rs, ["config_id", "rule_id"])
    out["rule_specific"] = rs
    sh = t.groupby(gk).agg(k=("k", "first"), y=("dobs", "mean"), x_B2=("d_B2", "mean"), x_H2=("d_H2", "mean"),
                           S=("V", "sum"), J=("rule_id", "size")).reset_index()
    sh["V"] = sh.S / sh.J ** 2
    sh["w"] = DT.hier_weights(sh, ["config_id"])
    out["shared"] = sh
    return out


# ============================================================================================ R2 leave one type out
def loto(d: pd.DataFrame, R: DT.Resampler) -> pd.DataFrame:
    rows = []
    for ty in sorted(d.type_id.unique()):
        x = d[d.type_id != ty]
        res = _d1_d7_free(x, R)
        t = DT.step_pairs(x)
        res["D3"] = DT.d3(t, R)["beta_hard"]
        _, d6 = DT.d4_d6(x, R)
        res["D6"] = d6["overlap_share"]
        for test in TESTS_LOTO:
            rows.append({"left_out": ty, "test": test, **res[test]})
    return pd.DataFrame(rows)


def _d1_d7_free(d, R):
    """D1 and D7 without the '10 rules per pool' assertion (a type is left out)."""
    p = np.clip(d.B2.to_numpy(), DT.EPS, 1 - DT.EPS), np.clip(d.H2.to_numpy(), DT.EPS, 1 - DT.EPS)
    v, n = d.v.to_numpy(float), d.n.to_numpy(float)
    nll = [-(v * np.log(q) + (n - v) * np.log1p(-q)) / n for q in p]
    d = d.assign(viol_pp=DT.PP * d.p_obs, nllred=nll[0] - nll[1])
    out = {}
    for test, value, directional in (("D1", "viol_pp", True), ("D7", "nllred", False)):
        rt = DT.rule_table(d, value)
        out[test] = DT.fe_test(rt, value, ["group_id"], R, directional)["beta_hard"]
    return out


# ============================================================================================ R4 length control
def fe_cov(df, y, absorb, covs, R, w=None, directional=True):
    """DT.fe_suffstats with extra covariate columns; returns beta_hard (column 1)."""
    types = sorted(df.type_id.unique())
    X = np.c_[DT._design(df.level, df.type_id, types, "dummies"), df[covs].to_numpy(float)]
    yy = df[y].to_numpy(float)
    ww = np.ones(len(df)) if w is None else df[w].to_numpy(float)
    key = pd.factorize(pd.MultiIndex.from_frame(df[absorb]) if len(absorb) > 1 else df[absorb[0]])[0]
    sw = np.bincount(key, weights=ww)
    Xd = X - (np.stack([np.bincount(key, weights=ww * X[:, j]) for j in range(X.shape[1])], 1) / sw[:, None])[key]
    yd = yy - (np.bincount(key, weights=ww * yy) / sw)[key]
    gi = R.gi(df.group_id)
    p = X.shape[1]
    A, b = np.zeros((R.G, p, p)), np.zeros((R.G, p))
    for g in range(R.G):
        m = gi == g
        Xw = Xd[m] * ww[m, None]
        A[g], b[g] = Xw.T @ Xd[m], Xw.T @ yd[m]
    res = {"beta_hard": DT.run_stat(lambda W: DT.fe_beta(A, b, W, 1), R, directional)}
    for j, c in enumerate(covs):
        res[f"coef_{c}"] = DT.run_stat(lambda W, j=j: DT.fe_beta(A, b, W, X.shape[1] - len(covs) + j), R, False)
    return res


def length_control(d: pd.DataFrame, V: pd.DataFrame, R: DT.Resampler) -> dict:
    ln = V.assign(loglen=np.log1p(V.n_output_tokens)).groupby("prompt_id").loglen.mean()   # one value per prompt
    d = d.assign(loglen=d.prompt_id.map(ln), viol_pp=DT.PP * d.p_obs)
    assert d.loglen.notna().all()
    out = {}
    rt = DT.rule_table(d, "viol_pp").merge(DT.rule_table(d, "loglen")[["group_id", "rule_id", "loglen"]], on=["group_id", "rule_id"])
    out["D1"] = fe_cov(rt, "viol_pp", ["group_id"], ["loglen"], R)
    t = DT.step_pairs(d)
    a = d[d.task_level == DT.STEP_LO].set_index(["group_id", "config_id", "rule_id"]).loglen
    bb = d[d.task_level == DT.STEP_HI].set_index(["group_id", "config_id", "rule_id"]).loglen
    key = pd.MultiIndex.from_frame(t[["group_id", "config_id", "rule_id"]])
    dlen = bb.reindex(key).values - a.reindex(key).values
    # Output length belongs to the response, so its step shift is the same for every rule of a rule list: the D3
    # (pool, rule list) fixed effects absorb it exactly. D3 is therefore already length-controlled; no refit is made.
    spread = pd.Series(dlen).groupby([t.group_id.values, t.config_id.values]).agg(lambda x: x.max() - x.min()).max()
    out["D3_note"] = ("absorbed by the (pool, rule list) fixed effects: the length shift is constant within each rule list "
                      f"(max within-list spread {spread:.2e}); D3 is length-controlled as estimated")
    out["_mean_dlen_s20_minus_s02"] = float(np.mean(dlen))
    return out


# ============================================================================================ R7 solver cap
def solver_cap(gen: str) -> dict:
    """Share of individual ridge fits (fold x rule type x setting, every CV specification) that hit MAX_NEWTON
    without converging, from each specification's fits.jsonl."""
    from ..paths import OUT
    rows = []
    for fj in sorted((OUT / "v2" / "cv" / gen / "obj1" / "points").glob("*/fits.jsonl")):
        for line in fj.read_text().splitlines():
            r = json.loads(line)
            rows.append((fj.parent.name.split("__")[0], bool(r["converged"]), r.get("n_iter")))
    t = pd.DataFrame(rows, columns=["spec", "converged", "n_iter"])
    by = t.groupby("spec").converged.agg(fits="size", not_converged=lambda x: int((~x).sum())).reset_index()
    return {"fits": int(len(t)), "not_converged": int((~t.converged).sum()), "share": float((~t.converged).mean()),
            "by_spec": by.to_dict("records")}


# ============================================================================================ run
def run(gens=None, T=None):
    from .common import GENS
    from .paths import EVAL_DIR, SPLIT
    assert SPLIT == "train"
    gens = gens or GENS
    T = T or (EVAL_DIR / "tables")
    rows, lrows, meta = [], [], {}
    for gen in gens:
        d = DT.load(gen)
        R = DT.Resampler(d.group_id.unique())
        V = responses(gen)
        m = {}
        base = run_core(d, R)
        for k, v in base.items():
            rows.append({"generator": gen, "variant": "baseline", "test": k, **v})
        variants = [("no_truncated", "hit_max_tokens")] + ([("no_eot_cut", "eot_cut")] if gen != "llama" else [])
        for name, col in variants:
            x, info = filtered(d, V, col)
            m[name] = info
            if info["rule_checks_removed"] == 0:
                m[name]["note"] = "no flagged responses: identical to the baseline"
                continue
            for k, v in run_core(x, DT.Resampler(x.group_id.unique())).items():
                rows.append({"generator": gen, "variant": name, "test": k, **v})
        k2 = d5_kmin(DT.step_pairs(d), R, 2)
        rows.append({"generator": gen, "variant": "k2to10", "test": "D5a", **k2["shared"]})
        rows.append({"generator": gen, "variant": "k2to10", "test": "D5b", **k2["rule_specific"]})
        lc = length_control(d, V, R)
        for k, v in lc["D1"].items():
            rows.append({"generator": gen, "variant": "length_control", "test": "D1" if k == "beta_hard" else f"D1:{k}", **v})
        m["length_control"] = {"D3": lc["D3_note"], "mean_log_length_shift_s20_minus_s02": lc["_mean_dlen_s20_minus_s02"]}
        L = loto(d, R)
        lrows.append(L.assign(generator=gen))
        m["solver_cap"] = solver_cap(gen)
        meta[gen] = m
        print(gen, "robustness done", flush=True)
    pd.DataFrame(rows).to_csv(T / f"dtest_robust_{SPLIT}.csv", index=False)
    pd.concat(lrows).to_csv(T / f"dtest_leave_type_out_{SPLIT}.csv", index=False)
    (T / f"dtest_robust_meta_{SPLIT}.json").write_text(json.dumps(meta, indent=1, default=float))


if __name__ == "__main__":
    import os
    g = os.environ.get("MIFE_DPROBE_GENS")
    run(g.split(",") if g else None)
