"""P1-P12 of CONFIRMATION_difficulty_2026-12-02.md (+ amendment) on difficulty TRAIN, from the unchanged K10 code's
tables (tables/full: 20 pools; tables/loo/<pool>: 19 pools each, for the delete-one-pool jackknife-t).

Primary interval: jackknife-t on 19 df (TRAIN; 11 df on TEST), SE = sqrt((G-1)/G * sum (L_i - L_mean)^2) over the 20
leave-one-pool-out estimates L_i, centred on the full-sample estimate. The K10 code's bootstrap percentile interval is
kept beside it. P12 (Evaluation 1 NLL reduction, #2) is computed here directly with the Evaluation 1 convention
(response-pooled NLL, eval1.py), with the same jackknife.

Turning the spec's pass rules into one p-value per claim (for Holm across the whole primary family, as the spec asks):
  "interval above 0"              two-sided jackknife-t p, passes if p < 0.05 and the estimate > 0
  "both intervals above 0" (P8, P10) and "all 7 above 0" (P4)    intersection-union: p = max of the component p's
  P5 per model                    Llama b > 0, Gemma-2B b < 0 (two-sided p, direction); Gemma-9B: no prediction, reported
  P6 share additive >= 0.70       a point-estimate rule: reported with its interval, not in the Holm family
  P9 90% interval in [0.90, 1.10] equivalence (TOST): p = max of the two one-sided p's
Family: every claim with a p-value x 3 models (P3 and P11 count one claim per factor).
Run (difficulty worktree root): PYTHONPATH=src python pilots/difficulty_confirm/collect.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
FULL, LOO = HERE / "tables" / "full", HERE / "tables" / "loo"
GENS = ["llama", "gemma2b", "gemma9b"]


def pools():
    return sorted(p.name for p in LOO.iterdir() if p.is_dir())


def get(fname, sel, col, folder):
    x = pd.read_csv(folder / fname)
    for k, v in sel.items():
        x = x[x[k].astype(str) == str(v)]
    assert len(x) == 1, (fname, sel, len(x))
    return float(x.iloc[0][col])


def jk(fname, sel, col="est", lo="lo", hi="hi"):
    est = get(fname, sel, col, FULL)
    L = np.array([get(fname, sel, col, LOO / p) for p in pools()])
    G = len(L)
    se = float(np.sqrt((G - 1) / G * ((L - L.mean()) ** 2).sum()))
    blo, bhi = get(fname, sel, lo, FULL), get(fname, sel, hi, FULL)
    return {"est": est, "se": se, "G": G, "boot_lo": blo, "boot_hi": bhi}


def tstats(r, level=0.95):
    df = r["G"] - 1
    tq = sps.t.ppf(1 - (1 - level) / 2, df)
    t = r["est"] / r["se"] if r["se"] > 0 else np.inf
    return {**r, "df": df, "lo": r["est"] - tq * r["se"], "hi": r["est"] + tq * r["se"], "t": t, "p": float(2 * sps.t.sf(abs(t), df))}


def p12(gen):
    """Evaluation 1, #2: response-pooled NLL(B2) - NLL(H2), jackknife over pools."""
    import sys
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from mife.difficulty.probe.ev import difficulty_tests as DT
    d = DT.load(gen)
    R = DT.Resampler(d.group_id.unique())
    S = {p: DT.nll_pooled(d, d[p].to_numpy(), R) for p in ("B2", "H2")}
    f = lambda W: (W @ S["B2"][:, 0]) / (W @ S["B2"][:, 1]) - (W @ S["H2"][:, 0]) / (W @ S["H2"][:, 1])
    r = DT.run_stat(f, R, True)
    return {"est": r["est"], "se": r["se"], "G": R.G, "boot_lo": r["boot_lo"], "boot_hi": r["boot_hi"]}


def claims(gen):
    E = "encompassing_train.csv"
    out = []

    def add(cid, label, comp, direction=">0", in_family=True):
        out.append({"generator": gen, "claim": cid, "label": label, "direction": direction, "in_family": in_family,
                    "components": comp})
    add("P1", "last rule riskier than middle rules", [("last − middle (pts)", tstats(jk("sig_position_last_mid_train.csv", {"generator": gen, "contrast": "last_mid"}, "pp")))])
    add("P2", "probe beyond baseline on matched position pairs", [("β H2 over B2, matched pairs", tstats(jk(E, {"generator": gen, "factor": "position_matched", "control": "type_risk", "quantity": "beta_cand_#2"})))])
    for f, lab in (("position", "ordering-averaged position"), ("append", "append"), ("companion", "companion"), ("task", "step (task swaps)")):
        add(f"P3-{f}", f"probe beyond baseline: {lab}", [(f"β H2 over B2, {lab}", tstats(jk(E, {"generator": gen, "factor": f, "control": "type_risk", "quantity": "beta_cand_#2"})))])
    st = pd.read_csv(FULL / "append_trend_steps_train.csv")
    comps = [(f"cost {t} (pts)", tstats(jk("append_trend_steps_train.csv", {"generator": gen, "transition": t}, "effect_pp")))
             for t in st[st.generator == gen].transition.astype(str)]
    add("P4", "every added rule raises the others' risk (all 7 steps)", comps)
    if gen in ("llama", "gemma2b"):
        add("P5", "append trend direction", [("linear trend b", tstats(jk("append_trend_shape_train.csv", {"generator": gen, "quantity": "linear_b"})))],
            ">0" if gen == "llama" else "<0")
    else:
        add("P5", "append trend direction (no prediction)", [("linear trend b", tstats(jk("append_trend_shape_train.csv", {"generator": gen, "quantity": "linear_b"})))], "none", False)
    add("P6", "companion effects mostly additive (share ≥ 0.70, point)", [("share additive", tstats(jk("companion_additive_additivity_train.csv", {"generator": gen, "quantity": "share_additive"})))], ">=0.70", False)
    ti = pd.read_csv(FULL / "task_interaction_train.csv")
    add("P7", "step effect is rule-specific (interaction variance)", [("noise-corrected interaction variance", tstats(jk("task_interaction_train.csv", {"generator": gen, "scale": "probability"}, "interaction_var", "interaction_var_lo", "interaction_var_hi")))]
        if "interaction_var" in ti.columns else
        [("interaction RMS (pts)", tstats(jk("task_interaction_train.csv", {"generator": gen, "scale": "probability"}, "interaction_rms", "interaction_lo", "interaction_hi")))])
    add("P8", "ordering by the probe lowers violations and beats the baseline's ordering", [
        ("gain H2 (pts)", tstats(jk("n1_order_choice_train.csv", {"generator": gen, "quantity": "gain_H2_pp", "k": "all"}))),
        ("gain H2 − gain B2 (pts)", tstats(jk("n1_order_choice_train.csv", {"generator": gen, "quantity": "gain_H2_minus_B2_pp", "k": "all"})))])
    add("P9", "failures close to independent (90% interval inside [0.90, 1.10])",
        [("variance ratio", tstats(jk("n2_clustering_train.csv", {"generator": gen, "quantity": "variance_ratio", "k": "all"}), 0.90))], "equiv")
    add("P10", "the other rules' order is a factor the probe predicts", [
        ("arrangement RMS (pts)", tstats(jk("n3_arrangement_train.csv", {"generator": gen, "part": "size", "quantity": "arrangement_rms_pp", "k": "all"}))),
        ("β H2 over B2", tstats(jk("n3_arrangement_train.csv", {"generator": gen, "part": "encompassing_type_risk", "quantity": "beta_cand_#2"})))])
    for f, lab in (("position", "ordering-averaged position"), ("position_matched", "matched position"), ("append", "append"),
                   ("companion", "companion"), ("task", "step")):
        add(f"P11-{f}", f"R²true H2 − B2: {lab}", [(f"R²true gain, {lab}", tstats(jk(E, {"generator": gen, "factor": f, "control": "type", "quantity": "r2true_raw_gain_#2"})))])
    add("P12", "probe beats baseline on who breaks which rule (Evaluation 1)", [("NLL(B2) − NLL(H2), nats", tstats(p12(gen)))])
    return out


def claim_p(c):
    comps = [x for _, x in c["components"]]
    if c["direction"] == "equiv":
        x = comps[0]
        tl = (x["est"] - 0.90) / x["se"]
        tu = (1.10 - x["est"]) / x["se"]
        return float(max(sps.t.sf(tl, x["df"]), sps.t.sf(tu, x["df"]))), bool(x["lo"] > 0.90 and x["hi"] < 1.10)
    if c["direction"] == ">=0.70":
        return np.nan, bool(comps[0]["est"] >= 0.70)
    if c["direction"] == "none":
        return comps[0]["p"], None
    sign = 1 if c["direction"] == ">0" else -1
    ok = all(sign * x["est"] > 0 for x in comps)
    return float(max(x["p"] for x in comps)), ok


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty(len(p))
    out[o] = adj
    return out


def main():
    assert len(pools()) == 20, f"expected 20 leave-one-pool-out runs, found {len(pools())}"
    rows, comp = [], []
    for gen in GENS:
        for c in claims(gen):
            p, dir_ok = claim_p(c)
            rows.append({"generator": gen, "claim": c["claim"], "label": c["label"], "rule": c["direction"], "in_family": c["in_family"],
                         "p_claim": p, "direction_ok": dir_ok})
            for name, x in c["components"]:
                comp.append({"generator": gen, "claim": c["claim"], "component": name, **x})
    V = pd.DataFrame(rows)
    fam = V.in_family & V.p_claim.notna()
    V["p_holm"] = np.nan
    V.loc[fam, "p_holm"] = holm(V.loc[fam, "p_claim"].to_numpy())
    def passes(r, adj):
        if r.rule == ">=0.70":
            return bool(r.direction_ok)                      # point rule: same with or without Holm
        if r.rule == "none":
            return None                                      # no prediction (P5, Gemma-9B)
        p = r.p_holm if adj else r.p_claim
        if r.rule == "equiv":
            return bool(p < 0.05)
        return bool(p < 0.05 and r.direction_ok)
    V["passes_unadjusted"] = [passes(r, False) for r in V.itertuples()]
    V["passes_holm"] = [passes(r, True) for r in V.itertuples()]
    V.to_csv(HERE / "tables" / "confirmation_P_train.csv", index=False)
    pd.DataFrame(comp).to_csv(HERE / "tables" / "confirmation_P_components_train.csv", index=False)
    (HERE / "tables" / "confirmation_meta_train.json").write_text(json.dumps(
        {"family_size": int(fam.sum()), "pools": pools(), "interval": "delete-one-pool jackknife-t, 19 df (TRAIN)",
         "note": "A2 / #3 / #4 rows of the K10 tables are placeholders (attention removed) and are not read here"}, indent=1))
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(V.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
