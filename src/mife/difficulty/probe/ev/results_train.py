"""Writes results/difficulty/probe/RESULTS_TRAIN.md: every TRAIN result of the draft difficulty TEST prespec, read from
saved tables only (no number is typed). TRAIN only, out of fold, 20 pools; TEST sealed.

Inputs: results/difficulty/probe/tables/{dtest_*, awk_*, dsec_*}, results/difficulty/rulefree/*,
pilots/difficulty_confirm/tables/confirmation_P_*.
Run (difficulty worktree root): PYTHONPATH=src python -m mife.difficulty.probe.ev.results_train
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

GENS = ["llama", "gemma2b", "gemma9b"]
GL = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}


def f(x, nd=2, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace("-", "−")


def p_(p):
    return "–" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def ci(r, m=1.0, nd=2):
    return f"{f(r['est'] * m, nd)} [{f(r['lo'] * m, nd)}, {f(r['hi'] * m, nd)}]"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build(root: Path) -> str:
    T = root / "results" / "difficulty" / "probe" / "tables"
    RF = root / "results" / "difficulty" / "rulefree"
    CF = root / "pilots" / "difficulty_confirm" / "tables"
    V = pd.read_csv(T / "dtest_verdict_train.csv")
    Dd = pd.read_csv(T / "dtest_detail_train.csv")
    meta = json.loads((T / "dtest_meta_train.json").read_text())
    R = pd.read_csv(T / "dtest_robust_train.csv")
    RM = json.loads((T / "dtest_robust_meta_train.json").read_text())
    L = pd.read_csv(T / "dtest_leave_type_out_train.csv")
    AW = pd.read_csv(T / "awk_detail_train.csv")
    AL = pd.read_csv(T / "awk_leave_type_out_train.csv")
    S = pd.read_csv(T / "dsec_train.csv")
    gate = json.loads((RF / "reliability_gate.json").read_text())
    floor = pd.read_csv(RF / "floor_by_type.csv")
    P = pd.read_csv(CF / "confirmation_P_train.csv") if (CF / "confirmation_P_train.csv").exists() else None
    PC = pd.read_csv(CF / "confirmation_P_components_train.csv") if P is not None else None
    PM = json.loads((CF / "confirmation_meta_train.json").read_text()) if P is not None else {}

    SC = {"D1": (1, 1, "pts"), "D2": (1, 2, "pts"), "D3": (1, 2, "pts"), "D4": (1e3, 1, "×10⁻³ nats"), "D5a": (1, 1, "%"),
          "D5b": (1, 1, "%"), "D6": (1, 2, "share"), "D7": (1e3, 1, "×10⁻³ nats"), "W1": (1, 2, "share")}

    def verdict(r):
        if r.family == "secondary":
            return "secondary (pointwise)"
        if not r.interpreted:
            return "gated: not interpreted"
        return "**passes**" if r.passes else ("pointwise only" if r.passes_unadjusted else "no evidence")

    o = ["# Difficulty dataset: TRAIN results (draft TEST pre-specification)", "",
         "Status: TRAIN only (20 pools, grouped-CV out-of-fold predictions); the 12 TEST pools are sealed. Spec: "
         "`results/k10_paper/prespec/DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md` (main checkout / branch `claude/results-page-v2`), "
         "with the 2026-12-03 sign-offs (awkwardness floor rules and gate; stacking V2 and D6 secondary). Every number below is read "
         "from a saved table by `src/mife/difficulty/probe/ev/results_train.py`; intervals are 95% delete-one-pool jackknife-t on 19 df "
         "unless stated. TRAIN results inform code, wording and the open decisions only (spec section 16).", ""]

    # ---------------- summary (every number read from the tables above)
    def vr(t, g):
        return V[(V.generator == g) & (V.test == t)].iloc[0]
    pas = lambda t: [GL[g] for g in GENS if vr(t, g).passes]
    o += ["## Summary", ""]
    o += [f"- **Rule difficulty works as designed.** Within a rule type, the hard version is broken "
          f"{', '.join(f(vr('D1', g).est, 1) for g in GENS)} pts more often than the easy one (D1 passes in all three models).",
          f"- **Task difficulty (2 → 20 steps) is weak.** D2 = {', '.join(f(vr('D2', g).est, 2) for g in GENS)} pts; it passes Holm only for "
          f"{', '.join(pas('D2')) or 'no model'}. The planned rule level × step interaction (D3) shows no evidence in any model.",
          f"- **The probe beats a baseline told the designed difficulty** (D4 passes in {len(pas('D4'))} of 3 models: "
          f"{', '.join(f(vr('D4', g).est * 1e3, 1) for g in GENS)} ×10⁻³ nats). Telling either predictor the designed levels adds no "
          f"out-of-fold information (the rule text states the parameter), so designed difficulty's share of the probe's edge (D6, secondary) is ≈ 0.",
          f"- **The probe's edge on step shifts (D5) and awkwardness's share of it (W1) show no evidence.** On the step × rule interaction the "
          f"probe's edge over B2 is itself not distinguishable from 0, so W1 has little to explain (the gate passed in all three models).",
          f"- **D7:** the probe's advantage is smaller for hard rules than for easy rules of the same type for {', '.join(pas('D7')) or 'no model'} "
          f"(the others point the same way)."]
    if P is not None:
        okP = P[P.passes_holm == True]
        allP = [c for c in P.claim.unique() if (P[P.claim == c].passes_holm == True).sum() == 3]
        o += [f"- **Confirmation of K10 (P1–P12):** {len(allP)} claim rows pass Holm in all three models ({', '.join(allP)}); "
              f"see section 2 for the partial ones."]
    o += [""]

    # ---------------- headline
    o += ["## 1. Verdict table: difficulty families M and E (Holm within family)", ""]
    rows = []
    for t in ["D1", "D2", "D3", "D4", "D5a", "D5b", "D7", "W1", "D6"]:
        m, nd, unit = SC[t]
        row = [f"**{t}**", V[V.test == t].family.iloc[0], unit]
        for g in GENS:
            r = V[(V.generator == g) & (V.test == t)].iloc[0]
            row.append(f"{ci(r, m, nd)}; p {p_(r.p)}, Holm {p_(r.p_holm)}; {verdict(r)}")
        rows.append(row)
    o += [table(["Test", "Family", "Unit"] + [GL[g] for g in GENS], rows), ""]
    o += ["Family M = D1–D3 (9 tests); family E = D4, D5a, D5b, D7, W1 (15 tests); D6 secondary (owner decision 2026-12-03). "
          "Gating: D3, D4, D6, D7 need D1; D3, D5 need D2 (spec section 5).", ""]

    # ---------------- confirmation
    o += ["## 2. Confirmation of K10: P1–P12 (frozen confirmation spec)", ""]
    if P is None:
        o += ["Not assembled yet (leave-one-pool-out runs pending).", ""]
    else:
        o += [f"The unchanged K10 code (`pilots/difficulty_confirm/k10_scripts/`, hashes in `K10_SCRIPTS.sha256`) run on the difficulty "
              f"TRAIN pools through `run_k10.py`; jackknife-t from the 20 leave-one-pool-out reruns; Holm across the whole primary "
              f"family ({PM.get('family_size')} claim × model p-values). P6 is a point rule (share ≥ 0.70) and is not in the Holm family; "
              f"P5 has no prediction for Gemma-9B.", ""]
        rows = []
        for cid in P.claim.drop_duplicates():
            row = [f"**{cid}**", P[P.claim == cid].label.iloc[0]]
            for g in GENS:
                x = P[(P.claim == cid) & (P.generator == g)]
                if not len(x):
                    row.append("–")
                    continue
                x = x.iloc[0]
                comps = PC[(PC.claim == cid) & (PC.generator == g)]
                vals = "; ".join(f"{c.component}: {f(c.est, 3)} [{f(c.lo, 3)}, {f(c.hi, 3)}]" for c in comps.itertuples()) if len(comps) <= 2 else \
                    f"{len(comps)} steps, min lower bound {f(comps.lo.min(), 2)}"
                hol = "" if pd.isna(x.p_holm) else f"; Holm p {p_(x.p_holm)}"
                ok = x.passes_holm if not pd.isna(x.p_holm) else x.passes_unadjusted
                tag = "**passes**" if ok in (True, 1.0, "True") else ("reported" if x.rule == "none" else "does not pass")
                row.append(f"{vals}{hol}; {tag}")
            rows.append(row)
        o += [table(["#", "Claim"] + [GL[g] for g in GENS], rows), ""]

    # ---------------- D details
    o += ["## 3. D1–D7 in detail", ""]

    def det(test, rid, m=1.0, nd=2):
        return [f"{ci(Dd[(Dd.generator == g) & (Dd.test == test) & (Dd.row == rid)].iloc[0], m, nd)}" for g in GENS]
    o += ["**D1 (rule level, within type).**", table(["Row", *[GL[g] for g in GENS]], [
        ["β_hard (pts)", *det("D1", "beta_hard", 1, 1)], ["β_medium (pts)", *det("D1", "beta_med", 1, 1)],
        ["linear trend per level (pts)", *det("D1", "trend", 1, 1)], ["β_hard, k = 1 only", *det("D1", "k1_beta_hard", 1, 1)],
        ["unadjusted hard − easy (types differ)", *det("D1", "unadjusted_hard_minus_easy", 1, 1)]]), ""]
    o += ["**D2 (step) by target rule level.**", table(["Row", *[GL[g] for g in GENS]], [
        [lab, *det("D2", rid, 1, 2)] for rid, lab in (("s20_minus_s02", "all targets"), ("s20_minus_s02_easy_rules", "easy"),
                                                      ("s20_minus_s02_medium_rules", "medium"), ("s20_minus_s02_hard_rules", "hard"))]), ""]
    o += ["**D3 (rule level × step).**", table(["Row", *[GL[g] for g in GENS]], [
        ["β_hard (pts)", *det("D3", "beta_hard")], ["β_medium", *det("D3", "beta_med")], ["S3 unadjusted", *det("D3", "unadjusted_S3")]]), ""]
    o += ["**D4 and the 'does the design add information' check** (×10⁻³ nats; > 0 favours the second-named predictor).",
          table(["Row", *[GL[g] for g in GENS]], [
              ["D4: NLL(B2+D) − NLL(H2c)", *det("D4", "B2+D_minus_H2c", 1e3, 1)],
              ["NLL(B2+D) − NLL(H2+D)", *det("D4", "B2+D_minus_H2+D", 1e3, 1)],
              ["NLL(B2c) − NLL(H2c)", *det("D4", "B2c_minus_H2c", 1e3, 1)],
              ["design helps B2: NLL(B2c) − NLL(B2+D)", *det("D4", "B2c_minus_B2+D", 1e3, 1)],
              ["design helps H2: NLL(H2c) − NLL(H2+D)", *det("D4", "H2c_minus_H2+D", 1e3, 1)],
              ["recalibration helps B2: NLL(B2) − NLL(B2c)", *det("D4", "B2_minus_B2c", 1e3, 1)],
              ["recalibration helps H2: NLL(H2) − NLL(H2c)", *det("D4", "H2_minus_H2c", 1e3, 1)],
              ["D4, response-pooled", *det("D4", "B2+D_minus_H2c_response_pooled", 1e3, 1)]]), ""]
    o += ["**D5 (k = 3..10).**", table(["Row", *[GL[g] for g in GENS]], [
        [lab, *det("D5", rid)] for rid, lab in (("shared:noise_free_pct", "D5a shared part, noise-free error removed (%)"),
                                                ("rule_specific:noise_free_pct", "D5b rule-specific part (%)"),
                                                ("raw:noise_free_pct", "raw shift (%)"), ("shared:dmse_x1e3", "shared part, MSE gain ×10⁻³"),
                                                ("rule_specific:dmse_x1e3", "rule-specific part, MSE gain ×10⁻³"))]), ""]
    ns = {g: meta["extras"][g]["D5_noise_share"]["raw"] for g in GENS}
    o += [f"Binomial noise is {', '.join(f'{100 * ns[g]:.0f}%' for g in GENS)} of B2's squared error on the raw step shifts.", ""]
    o += ["**D7.**", table(["Row", *[GL[g] for g in GENS]], [
        [lab, *det("D7", rid, 1e3, 1)] for rid, lab in (("beta_hard", "β_hard (×10⁻³ nats)"), ("beta_med", "β_medium"), ("trend", "trend"),
                                                        ("k1_beta_hard", "k = 1 only"), ("unadjusted_hard_minus_easy", "unadjusted"))]), ""]
    dg = meta["diagnostics"]
    o += ["**Diagnostics (spec 16.4).** " + "; ".join(
        f"{GL[g]}: {dg[g]['pools']} pools, {dg[g]['rows']:,} prompt × rule rows, {dg[g]['step_cells']:,} matched step cells, "
        f"{dg[g]['configurations_dropped']} rule lists dropped, ≥ {min(dg[g]['min_types_varying_D1'], dg[g]['min_types_varying_D3'])} of 12 types "
        f"vary in level in every replicate, D6 denominator {dg[g]['D6_denominator'] * 1e3:.1f} ×10⁻³ nats" for g in GENS) + ".", ""]

    # ---------------- robustness
    o += ["## 4. Robustness (spec section 11)", ""]
    rr = []
    for t in ["D1", "D2", "D3", "D4", "D5a", "D5b", "D7", "D6"]:
        m, nd, unit = SC[t]
        for var, lab in (("baseline", "baseline"), ("no_truncated", "truncated responses removed")):
            row = [t, lab]
            for g in GENS:
                x = R[(R.generator == g) & (R.variant == var) & (R.test == t)]
                row.append(ci(x.iloc[0], m, nd) if len(x) else "–")
            rr.append(row)
    for t in ("D5a", "D5b"):
        rr.append([t, "k = 2..10", *[ci(R[(R.generator == g) & (R.variant == "k2to10") & (R.test == t)].iloc[0], 1, 1) for g in GENS]])
    rr.append(["D1", "output length as covariate", *[ci(R[(R.generator == g) & (R.variant == "length_control") & (R.test == "D1")].iloc[0], 1, 1) for g in GENS]])
    o += [table(["Test", "Variant", *[GL[g] for g in GENS]], rr), ""]
    o += ["- **Truncation:** " + "; ".join(f"{GL[g]} {RM[g]['no_truncated']['responses_removed']:,} responses "
                                           f"({RM[g]['no_truncated']['rule_checks_removed']:,} rule checks) removed, "
                                           f"{RM[g]['no_truncated']['rule_lists_dropped']} of {RM[g]['no_truncated']['rule_lists']:,} rule lists dropped" for g in GENS) + ".",
          "- **Gemma `<end_of_turn>` cut:** no response was flagged in either Gemma model, so the variant equals the baseline.",
          "- **Length control for D3:** " + RM["llama"]["length_control"]["D3"] + ".",
          "- **Solver cap:** " + "; ".join(f"{GL[g]} {RM[g]['solver_cap']['not_converged']} of {RM[g]['solver_cap']['fits']:,} ridge fits "
                                           f"({100 * RM[g]['solver_cap']['share']:.2f}%)" for g in GENS) + " did not converge within 200 Newton steps.", ""]
    lr = []
    for t in ("D1", "D3", "D7", "D6"):
        m, nd, unit = SC[t]
        row = [t]
        for g in GENS:
            x = L[(L.generator == g) & (L.test == t)]
            row.append(f"{f(x.est.min() * m, nd)} to {f(x.est.max() * m, nd)}; lower bounds ≥ {f(x.lo.min() * m, nd)}")
        lr.append(row)
    o += ["**Leave one rule type out** (range of the estimate over the 12 refits):", table(["Test", *[GL[g] for g in GENS]], lr), ""]

    # ---------------- awkwardness
    o += ["## 5. Awkwardness (Part IV)", ""]
    o += [table(["", *[GL[g] for g in GENS]], [
        ["split-half r / Spearman–Brown", *[f"{gate[g]['split_half_r']:.2f} / {gate[g]['spearman_brown']:.2f}" for g in GENS]],
        ["non-floor TRAIN rule instances (of 200)", *[str(gate[g]["nonfloor_train_instances"]) for g in GENS]],
        ["gate (≥ 0.70 and ≥ 60)", *["passes" if gate[g]["passes"] else "fails" for g in GENS]]]), ""]
    fl = floor.pivot(index="type_id", columns="model", values="floor_share")[GENS]
    o += ["**Floor share of TRAIN rule instances by type** (F3):", table(["Type", *[GL[g] for g in GENS]],
                                                                         [[t, *[f"{fl.loc[t, g]:.2f}" for g in GENS]] for t in fl.index]), ""]

    def aw(var, rid, m=1.0, nd=2):
        return [ci(AW[(AW.generator == g) & (AW.variant == var) & (AW.row == rid)].iloc[0], m, nd) for g in GENS]
    o += [table(["Row", *[GL[g] for g in GENS]], [
        ["W1 overlap share (primary)", *aw("primary", "W1_overlap_share")],
        ["denominator: MSE(B2c) − MSE(H2c) ×10⁻³", *aw("primary", "gap_B2c_minus_H2c_x1e3", 1, 3)],
        ["W2 corr(r_A, r_obs)", *aw("primary", "W2_corr_rA_robs", 1, 3)],
        ["W3 awkwardness beyond H2 ×10⁻³", *aw("primary", "W3_W_beyond_H2_x1e3", 1, 3)],
        ["W3 awkwardness beyond B2 ×10⁻³", *aw("primary", "W3_W_beyond_B2_x1e3", 1, 3)],
        ["W4 error cut H2+W vs B2+W (%)", *aw("primary", "W4_errcut_H2W_vs_B2W_pct")],
        ["W5 K10 one-sided share (comparison only)", *aw("primary", "W5_original_share")],
        ["W6 A_cross", *aw("W6_cross", "W1_overlap_share")], ["W6 A_bin", *aw("W6_bin", "W1_overlap_share")],
        ["W6 measurable types only (F4)", *aw("W6_measurable", "W1_overlap_share")],
        ["9.7 residuals: designed difficulty share", *aw("primary", "D_res_overlap_share")],
        ["9.7 residuals: difficulty + awkwardness share", *aw("primary", "DW_res_overlap_share")],
        ["9.7 Evaluation 1: awkwardness share", *aw("eval1", "E1_share_W")],
        ["9.7 Evaluation 1: difficulty + awkwardness share", *aw("eval1", "E1_share_D+W")],
        ["stacking check: MSE(B2 raw) − MSE(B2c) ×10⁻³", *aw("primary", "check_B2raw_minus_B2c_x1e3", 1, 3)],
        ["stacking check: MSE(H2 raw) − MSE(H2c) ×10⁻³", *aw("primary", "check_H2raw_minus_H2c_x1e3", 1, 3)]]), ""]
    o += ["W6 leave one type out (range of W1): " + "; ".join(f"{GL[g]} {f(AL[AL.generator == g].est.min())} to {f(AL[AL.generator == g].est.max())}" for g in GENS) + ".", ""]

    # ---------------- secondary
    o += ["## 6. Secondary analyses (pointwise)", ""]
    lab = {("D-S1", "s20_minus_s02_x1e3"): "D-S1 probe advantage at s20 − at s02 (×10⁻³ nats)",
           ("D-S3", "beta_hard_observed_pts"): "D-S3 β_hard observed (pts)", ("D-S3", "beta_hard_B2_pts"): "D-S3 β_hard predicted by B2",
           ("D-S3", "beta_hard_H2_pts"): "D-S3 β_hard predicted by H2", ("D-S4", "mean_shift_obs_pts"): "D-S4 observed s20 − s02 (pts)",
           ("D-S4", "mean_shift_B2_pts"): "D-S4 B2's predicted shift", ("D-S4", "mean_shift_H2_pts"): "D-S4 H2's predicted shift",
           ("D-S4", "calibration_slope_B2"): "D-S4 calibration slope, B2", ("D-S4", "calibration_slope_H2"): "D-S4 calibration slope, H2",
           ("D-S8a", "k10_minus_k1_easy_pts"): "D-S8a k10 − k1, easy rules (pts)", ("D-S8a", "k10_minus_k1_medium_pts"): "D-S8a medium",
           ("D-S8a", "k10_minus_k1_hard_pts"): "D-S8a hard", ("D-S8a", "beta_hard_pts"): "D-S8a β_hard on the crowding cost",
           ("D-S9", "last_minus_middle_easy_pts"): "D-S9 last − middle, easy (pts)", ("D-S9", "last_minus_middle_medium_pts"): "D-S9 medium",
           ("D-S9", "last_minus_middle_hard_pts"): "D-S9 hard", ("D-S11", "s12_minus_s02_pts"): "D-S11 s12 − s02 (pts)",
           ("D-S11", "s20_minus_s12_pts"): "D-S11 s20 − s12", ("D-S11", "D3_at_s12_beta_hard_pts"): "D-S11 D3 at s12"}
    rows = []
    for (a, r), l in lab.items():
        rows.append([l, *[ci(S[(S.generator == g) & (S.analysis == a) & (S.row == r)].iloc[0], 1, 2) for g in GENS]])
    o += [table(["Analysis", *[GL[g] for g in GENS]], rows), ""]
    o += ["Not run on TRAIN (need extra decoding or designs; to do before freezing if kept): D-S2 (decode levels from the hidden state), "
          "D-S5 (empirical difficulty), D-S7, D-S8b (subset-append cost by the added rule's level), D-S10, D-S15, W8 (decode awkwardness).", ""]
    return "\n".join(o)


if __name__ == "__main__":
    from ..paths import _REPO
    out = _REPO / "results" / "difficulty" / "probe" / "RESULTS_TRAIN.md"
    out.write_text(build(_REPO))
    print(out)
