#!/usr/bin/env python3
"""Build paper_acl/CLAIM_LEDGER.csv from the research master's claims registry.

Every number in the manuscript is a pointer to a row of a saved table. The pointers are taken from
research_master/claims.yaml (read only) so that the paper and the master cannot drift apart; a few values
that the registry does not carry are given as direct pointers (DIRECT below). The ledger is then verified
against the tables and turned into LaTeX macros by the authoring skill's make_numbers.py.

Run from the repository root:  .venv/bin/python paper_acl/tools/build_ledger.py

Macro naming: \\<stem><M>[Lo|Hi], M = L (Llama-3.1-8B), S (Gemma-2-2B), N (Gemma-2-9B).
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_master"))
import build_lib as B  # noqa: E402

GEN = {"llama": "L", "gemma2b": "S", "gemma9b": "N"}
HO = "prespecified_heldout"      # registered before the held-out pools were opened
FR = "exploratory_replicated"    # specification frozen before its own run on already-opened held-out pools
PH = "post_hoc"                  # chosen or corrected after held-out results had been seen
EX = "exploratory"               # training pools, out of fold
DE = "descriptive"

# (stem, claim id, value index, scale, decimals, CI?, evidence type, status, where used, short description)
SPEC = [
    # --- motivation
    ("allKone", "C0.1", 0, 1, 0, False, "descriptive", DE, "abstract;intro;data", "responses following every instruction, k=1 (%)"),
    ("allKten", "C0.1", 1, 1, 1, False, "descriptive", DE, "abstract;intro;data", "responses following every instruction, k=10 (%)"),
    ("violKone", "C0.1", 2, 1, 0, False, "descriptive", DE, "data", "per-instruction violation rate, k=1 (%)"),
    ("violKten", "C0.1", 3, 1, 0, False, "descriptive", DE, "data", "per-instruction violation rate, k=10 (%)"),
    # --- evaluation 1
    ("nllReg", "C1.1", 2, 1, 3, True, "predictive", HO, "eval1", "NLL reduction B2 to H2"),
    ("aurocReg", "C1.1", 3, 1, 3, True, "predictive", HO, "eval1", "AUROC gain B2 to H2"),
    ("nllTbl", "C1.1", 0, 1, 3, True, "predictive", PH, "eval1", "NLL reduction B2+T to H2+T"),
    ("aurocTbl", "C1.1", 1, 1, 3, True, "predictive", PH, "eval1", "AUROC gain B2+T to H2+T"),
    ("wtTextTbl", "C1.2", 0, 1, 3, False, "predictive", PH, "eval1", "within-type AUROC, B2+T"),
    ("wtProbeTbl", "C1.2", 1, 1, 3, False, "predictive", PH, "eval1", "within-type AUROC, H2+T"),
    # --- evaluation 2: four factors (x1e-3)
    ("posReg", "C2.1", 4, 1, 2, True, "predictive", HO, "eval2", "position: squared-error reduction x1e3, B2 to H2"),
    ("appReg", "C2.1", 5, 1, 2, True, "predictive", HO, "eval2", "appending: same"),
    ("compReg", "C2.1", 6, 1, 2, True, "predictive", HO, "eval2", "companions: same"),
    ("taskReg", "C2.1", 7, 1, 1, True, "predictive", HO, "eval2", "task: same"),
    ("posTbl", "C2.1", 0, 1, 2, True, "predictive", PH, "eval2", "position: squared-error reduction x1e3, B2+T to H2+T"),
    ("appTbl", "C2.1", 1, 1, 2, True, "predictive", PH, "eval2", "appending: same"),
    ("compTbl", "C2.1", 2, 1, 2, True, "predictive", PH, "eval2", "companions: same"),
    ("taskTbl", "C2.1", 3, 1, 1, True, "predictive", PH, "eval2", "task: same"),
    ("lastMid", "C2.2", 0, 1, 1, True, "descriptive", FR, "eval2", "last minus middle slot, violation (points)"),
    ("appendCost", "C2.3", 0, 1, 1, True, "descriptive", FR, "eval2", "mean cost per added instruction (points)"),
    ("taskSdSpecific", "C2.4", 0, 1, 0, False, "descriptive", FR, "eval2", "instruction-specific SD of the task effect (points)"),
    ("taskSdShared", "C2.4", 1, 1, 0, False, "descriptive", FR, "eval2", "shared SD of the task effect (points)"),
    ("taskCapText", "C1.0", 13, 100, 0, False, "predictive", PH, "eval2;task", "share of real task effect captured by B2+T (%)"),
    ("taskCapProbe", "C1.0", 15, 100, 0, False, "predictive", PH, "eval2;task", "share of real task effect captured by H2+T (%)"),
    # --- corrected task-general / task-specific split, held-out (x1e-3)
    ("posGenFull", "C2.33", 4, 1, 2, True, "predictive", FR, "ordered", "position: task-general advantage, B2 vs H2, full held-out design"),
    ("clPosFull", "C2.29", 11, 1, 2, True, "explanatory", FR, "ordered", "position: closure by ordered companions, full held-out design (secondary)"),
    # --- behaviour on the registered contrasts, training pools (shares, %)
    ("slotBeh", "C2.32", 2, 100, 0, False, "descriptive", EX, "ordered", "position: share of task-general shift on a linear slot term (%)"),
    ("orderBeh", "C2.32", 8, 100, 0, False, "descriptive", EX, "ordered", "position: share of task-general shift on ordered companion types (%)"),
    ("orderAdv", "C2.32", 9, 100, 0, False, "explanatory", EX, "ordered", "position: share of the probe's task-general advantage on ordered companion types (%)"),
    ("pairBehComp", "C2.32", 24, 100, 0, False, "descriptive", EX, "ordered", "companions: share of shift on unordered type pair, cumulative (%)"),
    ("pairAdvComp", "C2.32", 25, 100, 0, False, "explanatory", EX, "ordered", "companions: share of advantage on unordered type pair, cumulative (%)"),
    ("sideAdvComp", "C2.32", 29, 100, 0, False, "explanatory", EX, "ordered", "companions: share of advantage on side dependence alone (%)"),
    # --- held-out transfer (S3, S4), x1e-3
    ("trAfter", "C2.29", 41, 1, 1, True, "descriptive", FR, "ordered", "appended-after table: gain on after-side swaps"),
    ("trBefore", "C2.29", 42, 1, 1, True, "descriptive", FR, "ordered", "appended-after table: gain on before-side swaps"),
    ("trDiff", "C2.29", 39, 1, 1, True, "descriptive", FR, "ordered", "S3: after minus before"),
    ("trOrder", "C2.29", 43, 1, 2, True, "descriptive", FR, "ordered", "S4: order table from position moves, gain on swaps beyond presence"),
    # --- held-out closure by ordered companions (S1, S2), x1e-3 and shares
    ("clAdvPos", "C2.29", 0, 1, 2, True, "predictive", FR, "ordered", "position: task-general advantage on the closure contrasts"),
    ("clPos", "C2.29", 1, 1, 2, True, "explanatory", FR, "ordered", "position: closure by ordered companions"),
    ("clSharePos", "C2.29", 3, 100, 0, True, "explanatory", FR, "ordered", "position: share closed (%)"),
    ("clTextPos", "C2.29", 4, 1, 2, False, "explanatory", FR, "ordered", "position: text baseline's own gain"),
    ("clProbePos", "C2.29", 5, 1, 2, False, "explanatory", FR, "ordered", "position: probe's own gain"),
    ("clAdvApp", "C2.29", 13, 1, 2, True, "predictive", FR, "ordered", "appending: task-general advantage"),
    ("clApp", "C2.29", 14, 1, 2, True, "explanatory", FR, "ordered", "appending: closure by ordered companions"),
    ("clShareApp", "C2.29", 16, 100, 0, True, "explanatory", FR, "ordered", "appending: share closed (%)"),
    ("clTextApp", "C2.29", 17, 1, 2, False, "explanatory", FR, "ordered", "appending: text baseline's own gain"),
    ("clProbeApp", "C2.29", 18, 1, 2, False, "explanatory", FR, "ordered", "appending: probe's own gain"),
    ("clAdvComp", "C2.29", 26, 1, 2, True, "predictive", FR, "ordered", "companions: task-general advantage"),
    ("clComp", "C2.29", 27, 1, 2, True, "explanatory", FR, "ordered", "companions: closure by ordered companions"),
    ("clShareComp", "C2.29", 29, 100, 0, True, "explanatory", FR, "ordered", "companions: share closed (%)"),
    ("clTextComp", "C2.29", 30, 1, 2, False, "explanatory", FR, "ordered", "companions: text baseline's own gain"),
    ("clProbeComp", "C2.29", 31, 1, 2, False, "explanatory", FR, "ordered", "companions: probe's own gain"),
    ("leftPos", "C2.29", 10, 1, 2, True, "explanatory", FR, "ordered", "position: task-general advantage left with the whole table, full refits (secondary)"),
    ("leftApp", "C2.29", 23, 1, 2, True, "explanatory", FR, "ordered", "appending: same (secondary)"),
    ("leftComp", "C2.29", 36, 1, 2, True, "explanatory", FR, "ordered", "companions: same (secondary)"),
    # --- quotation concentration (post hoc diagnostic)
    ("quotSharePos", "C2.30", 0, 100, 0, False, "descriptive", PH, "ordered", "position: share of closure on quotation targets (%)"),
    ("quotShareApp", "C2.30", 6, 100, 0, False, "descriptive", PH, "ordered", "appending: share of closure on quotation targets (%)"),
    ("quotShareComp", "C2.30", 12, 100, 0, False, "descriptive", PH, "ordered", "companions: share of closure on quotation targets (%)"),
    ("noQuotPos", "C2.30", 3, 1, 2, True, "explanatory", PH, "ordered", "position: closure without quotation targets"),
    ("noQuotApp", "C2.30", 9, 1, 2, True, "explanatory", PH, "ordered", "appending: closure without quotation targets"),
    ("noQuotComp", "C2.30", 15, 1, 2, True, "explanatory", PH, "ordered", "companions: closure without quotation targets"),
    ("noQuotAdvPos", "C2.30", 2, 1, 2, True, "predictive", PH, "ordered", "position: task-general advantage without quotation targets"),
    ("noQuotAdvApp", "C2.30", 8, 1, 2, True, "predictive", PH, "ordered", "appending: same"),
    ("noQuotAdvComp", "C2.30", 14, 1, 2, True, "predictive", PH, "ordered", "companions: same"),
    # --- strength vs ordering, held-out, frozen (rank correlations)
    ("rOne", "C2.34", 0, 1, 2, True, "descriptive", FR, "ordered", "R1 strength vs ordering, all pairs"),
    ("rTwo", "C2.34", 2, 1, 2, True, "descriptive", FR, "ordered", "R2 same without quotation targets"),
    ("rThree", "C2.34", 4, 1, 2, True, "predictive", FR, "ordered", "R3 ordering sensitivity vs absolute probe advantage"),
    ("rFour", "C2.34", 6, 1, 2, True, "predictive", FR, "ordered", "R4 same without quotation targets"),
    ("rFive", "C2.34", 8, 1, 2, True, "descriptive", FR, "appendix", "R5 strength vs ordering within target"),
    ("rSix", "C2.34", 10, 1, 2, True, "predictive", FR, "appendix", "R6 ordering vs advantage within target, no quotation"),
    # --- illustrative ordering example (training pools, points)
    ("exObs", "C2.28", 0, 1, 0, False, "descriptive", EX, "ordered", "quotation target, title before minus after: observed (points)"),
    ("exText", "C2.28", 1, 1, 0, False, "descriptive", EX, "ordered", "same: text baseline"),
    ("exProbe", "C2.28", 2, 1, 0, False, "descriptive", EX, "ordered", "same: probe"),
    ("exTextTbl", "C2.28", 3, 1, 0, False, "descriptive", EX, "ordered", "same: text + table"),
    # --- task-instruction effect: context-averaged vs context-dependent (held-out)
    ("ctxBeh", "C3.1", 3, 100, 0, False, "descriptive", FR, "task", "context-averaged share of the real task-instruction effect (%)"),
    ("ctxAdv", "C3.2", 1, 100, 0, True, "predictive", FR, "abstract;task", "context-averaged share of the probe's advantage, +T (%)"),
    ("ctxAdvReg", "C3.2", 19, 100, 0, True, "predictive", FR, "task", "same, B2 vs H2 (%)"),
    ("ctxEdge", "C3.0", 0, 1, 2, True, "predictive", FR, "task", "context-averaged advantage x1e3, +T"),
    ("listEdge", "C3.0", 3, 1, 2, True, "predictive", FR, "task", "list-specific advantage x1e3, +T"),
    # --- behavioural references (held-out; corrected scaling is post hoc), shares of the context-averaged advantage (%)
    ("prLen", "C3.4", 2, 100, 0, True, "explanatory", PH, "task", "natural length alone"),
    ("prOrg", "C3.4", 5, 100, 0, True, "explanatory", PH, "task", "natural organisation alone"),
    ("prProp", "C3.4", 8, 100, 0, True, "explanatory", PH, "task", "natural propensity alone"),
    ("prSingle", "C3.4", 11, 100, 0, True, "explanatory", PH, "task", "single-instruction compliance alone"),
    ("prNat", "C3.5", 14, 100, 0, True, "explanatory", PH, "task", "three natural properties jointly"),
    ("prSingleBeyond", "C3.5", 11, 100, 0, True, "explanatory", PH, "task", "single-instruction compliance beyond the natural properties"),
    ("prAll", "C3.4", 14, 100, 0, True, "explanatory", PH, "task", "all four jointly, corrected scaling"),
    ("prAllFrozen", "C3.4", 13, 100, 0, True, "explanatory", FR, "task", "all four jointly, as frozen (B2 vs H2)"),
    ("natPredictsSingle", "C3.16", 0, 100, 0, False, "descriptive", EX, "task", "share of single-instruction compliance predicted by natural features (%)"),
    ("singleReliab", "C3.16", 1, 1, 2, False, "descriptive", EX, "appendix", "reliability of the single-instruction rate"),
    # --- task-specific positional sensitivity (held-out, frozen S1-S5)
    ("slopePos", "C2.19", 12, 1, 2, True, "descriptive", FR, "position", "S5 bullet-list placement slope per unit list-likeness, risk-adjusted"),
    # --- bullet-list illustration (training pools, %)
    ("bulProseFirst", "C2.18", 0, 1, 0, False, "descriptive", EX, "position", "least list-like task, first slot"),
    ("bulProseLast", "C2.18", 2, 1, 0, False, "descriptive", EX, "position", "least list-like task, last slot"),
    ("bulListFirst", "C2.18", 3, 1, 0, False, "descriptive", EX, "position", "most list-like task, first slot"),
    ("bulListLast", "C2.18", 5, 1, 0, False, "descriptive", EX, "position", "most list-like task, last slot"),
    ("bulNoneFirst", "C2.18", 18, 1, 0, False, "descriptive", EX, "appendix", "least list-like task, instruction first: no bullets (%)"),
    ("bulNoneLast", "C2.18", 19, 1, 0, False, "descriptive", EX, "appendix", "least list-like task, instruction last: no bullets (%)"),
    ("bulManyFirst", "C2.18", 20, 1, 0, False, "descriptive", EX, "appendix", "most list-like task, instruction first: too many bullets (%)"),
    ("bulManyLast", "C2.18", 21, 1, 0, False, "descriptive", EX, "appendix", "most list-like task, instruction last: too many bullets (%)"),
]

# Values the registry does not carry: (stem, file, where, cols, scale, dp, CI?, evidence type, status, where used, description)
DIRECT = [
    ("orgPos", "pilots/results_page_v2/tables/explain_pos_spec_summary_test_reweighted_v2.csv", {"statement": "S3"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "position", "S3 organisation closure beyond risk level x1e3, corrected weighting"),
    ("shortPos", "pilots/results_page_v2/tables/explain_pos_spec_summary_test_reweighted_v2.csv", {"statement": "S4"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "appendix", "S4 short-list reference closure x1e3, corrected weighting"),
    ("posGenReg", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "position: task-general advantage, reg, corrected weighting (post hoc correction of the frozen run)"),
    ("posGenRegAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "position", "subset": "all", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "position: task-general advantage, reg, as run (full-design weights)"),
    ("posGenTbl", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "position: task-general advantage, tbl, corrected weighting (post hoc correction of the frozen run)"),
    ("posGenTblAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "position", "subset": "all", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "position: task-general advantage, tbl, as run (full-design weights)"),
    ("posSpecReg", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "position: task-specific advantage, reg, corrected weighting (post hoc correction of the frozen run)"),
    ("posSpecRegAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "position", "subset": "all", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "position: task-specific advantage, reg, as run (full-design weights)"),
    ("posSpecTbl", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "advantage_specific_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "position: task-specific advantage, tbl, corrected weighting (post hoc correction of the frozen run)"),
    ("posSpecTblAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "position", "subset": "all", "quantity": "advantage_specific_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "position: task-specific advantage, tbl, as run (full-design weights)"),
    ("appGenReg", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "append: task-general advantage, reg, corrected weighting (post hoc correction of the frozen run)"),
    ("appGenRegAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "append", "subset": "all", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "append: task-general advantage, reg, as run (full-design weights)"),
    ("appGenTbl", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "append: task-general advantage, tbl, corrected weighting (post hoc correction of the frozen run)"),
    ("appGenTblAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "append", "subset": "all", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "append: task-general advantage, tbl, as run (full-design weights)"),
    ("appSpecReg", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "append: task-specific advantage, reg, corrected weighting (post hoc correction of the frozen run)"),
    ("appSpecRegAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "append", "subset": "all", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "append: task-specific advantage, reg, as run (full-design weights)"),
    ("appSpecTbl", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "advantage_specific_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "append: task-specific advantage, tbl, corrected weighting (post hoc correction of the frozen run)"),
    ("appSpecTblAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "append", "subset": "all", "quantity": "advantage_specific_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "append: task-specific advantage, tbl, as run (full-design weights)"),
    ("compGenReg", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "companion: task-general advantage, reg, corrected weighting (post hoc correction of the frozen run)"),
    ("compGenRegAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "companion: task-general advantage, reg, as run (full-design weights)"),
    ("compGenTbl", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "companion: task-general advantage, tbl, corrected weighting (post hoc correction of the frozen run)"),
    ("compGenTblAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "companion: task-general advantage, tbl, as run (full-design weights)"),
    ("compSpecReg", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "companion: task-specific advantage, reg, corrected weighting (post hoc correction of the frozen run)"),
    ("compSpecRegAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "companion: task-specific advantage, reg, as run (full-design weights)"),
    ("compSpecTbl", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_specific_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "split", "companion: task-specific advantage, tbl, corrected weighting (post hoc correction of the frozen run)"),
    ("compSpecTblAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_specific_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "appendix", "companion: task-specific advantage, tbl, as run (full-design weights)"),
    ("sensPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted_v2.csv", {"factor": "position", "subset": "all", "quantity": "sens_avgpath_specific_x1e3|ti"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "position", "S2 sensitivity-to-placement component x1e3, corrected weighting; versioned rerun v2 of the task split (2026-12-06)"),
    ("shareSpecPos", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "share_of_signal_specific"}, ["est", "lo", "hi"], 100, 0, True, "descriptive", PH, "list", "position: task-specific share of the real effect (%), original chains, corrected weights; derived scoring-only rerun"),
    ("capGenTextRegPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_general|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-general real effect captured by B2 (%), corrected weights"),
    ("capGenProbeRegPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_general|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-general real effect captured by H2 (%), corrected weights"),
    ("capGenTextTblPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_general|B2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-general real effect captured by B2+T (%), corrected weights"),
    ("capGenProbeTblPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_general|H2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-general real effect captured by H2+T (%), corrected weights"),
    ("capSpecTextRegPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_specific|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-specific real effect captured by B2 (%), corrected weights"),
    ("capSpecProbeRegPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_specific|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-specific real effect captured by H2 (%), corrected weights"),
    ("capSpecTextTblPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_specific|B2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-specific real effect captured by B2+T (%), corrected weights"),
    ("capSpecProbeTblPos", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "position", "subset": "all", "quantity": "captured_specific|H2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: share of the task-specific real effect captured by H2+T (%), corrected weights"),
    ("shareSpecApp", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "append", "subset": "all", "quantity": "share_of_signal_specific"}, ["est", "lo", "hi"], 100, 0, True, "descriptive", PH, "list", "append: task-specific share of the real effect (%), original chains, corrected weights; derived scoring-only rerun"),
    ("capGenTextRegApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_general|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-general real effect captured by B2 (%), corrected weights"),
    ("capGenProbeRegApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_general|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-general real effect captured by H2 (%), corrected weights"),
    ("capGenTextTblApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_general|B2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-general real effect captured by B2+T (%), corrected weights"),
    ("capGenProbeTblApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_general|H2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-general real effect captured by H2+T (%), corrected weights"),
    ("capSpecTextRegApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_specific|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-specific real effect captured by B2 (%), corrected weights"),
    ("capSpecProbeRegApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_specific|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-specific real effect captured by H2 (%), corrected weights"),
    ("capSpecTextTblApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_specific|B2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-specific real effect captured by B2+T (%), corrected weights"),
    ("capSpecProbeTblApp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "append", "subset": "all", "quantity": "captured_specific|H2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "append: share of the task-specific real effect captured by H2+T (%), corrected weights"),
    ("shareSpecComp", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "companion", "subset": "all", "quantity": "share_of_signal_specific"}, ["est", "lo", "hi"], 100, 0, True, "descriptive", PH, "list", "companion: task-specific share of the real effect (%), original chains, corrected weights; derived scoring-only rerun"),
    ("capGenTextRegComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_general|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-general real effect captured by B2 (%), corrected weights"),
    ("capGenProbeRegComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_general|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-general real effect captured by H2 (%), corrected weights"),
    ("capGenTextTblComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_general|B2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-general real effect captured by B2+T (%), corrected weights"),
    ("capGenProbeTblComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_general|H2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-general real effect captured by H2+T (%), corrected weights"),
    ("capSpecTextRegComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_specific|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-specific real effect captured by B2 (%), corrected weights"),
    ("capSpecProbeRegComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_specific|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-specific real effect captured by H2 (%), corrected weights"),
    ("capSpecTextTblComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_specific|B2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-specific real effect captured by B2+T (%), corrected weights"),
    ("capSpecProbeTblComp", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv", {"factor": "companion", "subset": "all", "quantity": "captured_specific|H2+T"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "companion: share of the task-specific real effect captured by H2+T (%), corrected weights"),
    ("sensPosAsRun", "pilots/results_page_v2/tables/explain_l1_test.csv", {"factor": "position", "subset": "all", "quantity": "sens_avgpath_specific_x1e3|ti"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "position", "S2 sensitivity-to-placement component x1e3, as run (full-design weights)"),
    ("tiEdge", "pilots/results_page_v2/tables/explain_b2_test_tbl.csv", {"component": "total", "quantity": "edge_x1e3"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "eval2;task", "task-instruction effect: probe advantage x1e3, +T"),
    ("tiEdgeReg", "pilots/results_page_v2/tables/explain_b2_test.csv", {"component": "total", "quantity": "edge_x1e3"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "eval2;task", "task-instruction effect: probe advantage x1e3, B2 vs H2"),
    ("ctxCapText", "pilots/results_page_v2/tables/explain_b2_test_tbl.csv", {"component": "persistent", "quantity": "captured_B2_of_total"}, ["est", "lo", "hi"], 100, 0, True, "predictive", FR, "task", "context-averaged part captured by B2+T, % of the real effect"),
    ("ctxCapProbe", "pilots/results_page_v2/tables/explain_b2_test_tbl.csv", {"component": "persistent", "quantity": "captured_H2_of_total"}, ["est", "lo", "hi"], 100, 0, True, "predictive", FR, "task", "context-averaged part captured by H2+T, % of the real effect"),
    ("depCapText", "paper_acl/derived/tables/explain_b2_test_tbl.csv", {"component": "context_dependent", "quantity": "captured_B2_of_total"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "task", "context-dependent part captured by B2+T, % of the real effect; derived scoring-only rerun"),
    ("depCapProbe", "paper_acl/derived/tables/explain_b2_test_tbl.csv", {"component": "context_dependent", "quantity": "captured_H2_of_total"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "task", "context-dependent part captured by H2+T, % of the real effect; derived scoring-only rerun"),
    ("depOwnProbe", "paper_acl/derived/tables/explain_b2_test_tbl.csv", {"component": "context_dependent", "quantity": "captured_H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "task", "share of the context-dependent effect itself captured by H2+T (%); derived"),
    ("depEdge", "paper_acl/derived/tables/explain_b2_test_tbl.csv", {"component": "context_dependent", "quantity": "edge_x1e3"}, ["est", "lo", "hi"], 1, 2, True, "predictive", PH, "task", "context-dependent advantage x1e3, +T; derived scoring-only rerun"),
    ("compShareSig", "pilots/results_page_v2/tables/explain_b2_test_tbl.csv", {"component": "companions", "quantity": "share_of_signal"}, ["est", "lo", "hi"], 100, 0, True, "descriptive", FR, "task", "companion-identity modulation, share of the real task-instruction effect (%)"),
    ("prAllCorrReg", "pilots/results_page_v2/tables/explain_g_test_corrected.csv", {"component": "persistent", "block": "L+F+N+S", "quantity": "share_of_edge"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "task", "all four references jointly, corrected scaling, B2 vs H2 (%)"),
    ("xmNllOther", "pilots/behaviour_factors/tables/other_model_summary_test.csv", {"pair": "registered", "family": "A other beats text", "cell": "Evaluation 1: pooled NLL per response"}, ["est", "lo", "hi"], 1, 3, True, "predictive", FR, "cross", "other-model state vs text: NLL reduction per response, held-out"),
    ("xmNllOwn", "pilots/behaviour_factors/tables/other_model_summary_test.csv", {"pair": "registered", "family": "B own beats other", "cell": "Evaluation 1: pooled NLL per response"}, ["est", "lo", "hi"], 1, 3, True, "predictive", FR, "cross", "own state vs other-model state: NLL reduction per response"),
    ("xmNllShare", "pilots/behaviour_factors/tables/other_model_summary_test.csv", {"pair": "registered", "family": "A other beats text", "cell": "Evaluation 1: pooled NLL per response"}, ["share"], 1, 2, False, "predictive", FR, "cross", "share of the own-state NLL gain recovered by the other state (not tested)"),
    ("xmCtxOther", "pilots/behaviour_factors/tables/other_model_summary_test.csv", {"pair": "registered", "family": "A other beats text", "cell": "task-instruction effect: context-averaged"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "cross", "context-averaged task-instruction effect: other state vs text, x1e3"),
    ("xmCtxOwn", "pilots/behaviour_factors/tables/other_model_summary_test.csv", {"pair": "registered", "family": "B own beats other", "cell": "task-instruction effect: context-averaged"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "cross", "context-averaged task-instruction effect: own vs other state, x1e3"),
    ("xmPosOther", "pilots/behaviour_factors/tables/other_model_summary_test.csv", {"pair": "registered", "family": "A other beats text", "cell": "position: overall shift"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "cross", "position shift: other state vs text, x1e3"),
    ("xmPosOwn", "pilots/behaviour_factors/tables/other_model_summary_test.csv", {"pair": "registered", "family": "B own beats other", "cell": "position: overall shift"}, ["est", "lo", "hi"], 1, 2, True, "predictive", FR, "cross", "position shift: own vs other state, x1e3"),
    ("exNcObs", "pilots/behaviour_factors/tables/examples_slot_fixed_train.csv", {"target": "no comma", "companion": "all lowercase", "quantity": "observed"}, ["est"], 1, 0, False, "descriptive", EX, "ordered", "no-comma target, all-lowercase companion before minus after: observed (points; training pools)"),
    ("exNcText", "pilots/behaviour_factors/tables/examples_slot_fixed_train.csv", {"target": "no comma", "companion": "all lowercase", "quantity": "B2"}, ["est"], 1, 0, False, "descriptive", EX, "ordered", "no-comma target, all-lowercase companion before minus after: B2 (points; training pools)"),
    ("exNcProbe", "pilots/behaviour_factors/tables/examples_slot_fixed_train.csv", {"target": "no comma", "companion": "all lowercase", "quantity": "H2"}, ["est"], 1, 0, False, "descriptive", EX, "ordered", "no-comma target, all-lowercase companion before minus after: H2 (points; training pools)"),
    ("ordCapTextNq", "pilots/behaviour_factors/tables/strength_order_foldsafe_train.csv", {"scope": "without quotation targets", "quantity": "all pairs: share of the ordering effect captured by text"}, ["est", "lo_recentred", "hi_recentred"], 100, 0, True, "predictive", EX, "ordered", "share of slot-fixed ordering effects captured by text, without quotation targets (training pools, fold-respecting; recentred interval)"),
    ("ordCapProbeNq", "pilots/behaviour_factors/tables/strength_order_foldsafe_train.csv", {"scope": "without quotation targets", "quantity": "all pairs: share of the ordering effect captured by probe"}, ["est", "lo_recentred", "hi_recentred"], 100, 0, True, "predictive", EX, "ordered", "share of slot-fixed ordering effects captured by probe, without quotation targets (training pools, fold-respecting; recentred interval)"),
    ("shareGenPos", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "share_of_signal_general"}, ["est", "lo", "hi"], 100, 0, True, "descriptive", PH, "list", "position: task-general share of the real effect (%)"),
    ("genTotTextPos", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "captured_general_of_total|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: task-general amount captured by B2, % of the total real effect (as drawn in Figure 2B)"),
    ("genTotProbePos", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "captured_general_of_total|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: task-general amount captured by H2, % of the total real effect (as drawn in Figure 2B)"),
    ("specTotTextPos", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "captured_specific_of_total|B2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: task-specific amount captured by B2, % of the total real effect (as drawn in Figure 2B)"),
    ("specTotProbePos", "paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "captured_specific_of_total|H2"}, ["est", "lo", "hi"], 100, 0, True, "predictive", PH, "list", "position: task-specific amount captured by H2, % of the total real effect (as drawn in Figure 2B)"),
    ("chgGenPos", "paper_acl/derived/sens/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "advantage_change_general_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "position: paired change of the task-general advantage with the structure table (x1e3)"),
    ("chgGenApp", "paper_acl/derived/sens/tables/explain_l1_test_reweighted_derived.csv", {"factor": "append", "subset": "all", "quantity": "advantage_change_general_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "append: paired change of the task-general advantage with the structure table (x1e3)"),
    ("chgGenComp", "paper_acl/derived/sens/tables/explain_l1_test_reweighted_derived.csv", {"factor": "companion", "subset": "all", "quantity": "advantage_change_general_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "companion: paired change of the task-general advantage with the structure table (x1e3)"),
    ("shareSpecExactPos", "paper_acl/derived/sens/tables/explain_l1_test_reweighted_derived.csv", {"factor": "position", "subset": "all", "quantity": "share_of_signal_dep"}, ["est", "lo", "hi"], 100, 0, True, "descriptive", PH, "list", "position: task-dependent share of behaviour, exact sample split (%)"),
    ("nullCaBeh", "paper_acl/derived/sim_task/real_ca/explain_b2_test_tbl.csv", {"component": "persistent", "quantity": "share_of_signal"}, ["est"], 100, 0, False, "descriptive", PH, "task", "null simulation: list-invariant effect booked as context-averaged (%)"),
    ("nullCaAdv", "paper_acl/derived/sim_task/real_ca/explain_b2_test_tbl.csv", {"component": "persistent", "quantity": "share_of_edge"}, ["est"], 100, 0, False, "descriptive", PH, "task", "null simulation: list-invariant effect booked as context-averaged (%)"),
    ("nullCompBeh", "paper_acl/derived/sim_task/real_ca/explain_b2_test_tbl.csv", {"component": "companions", "quantity": "share_of_signal"}, ["est"], 100, 0, False, "descriptive", PH, "task", "null simulation: list-invariant effect booked as companion-dependent (%)"),
    ("avgAdvGenRegPos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: task-general advantage, B2 vs H2 (x1e3)"),
    ("avgAdvGenTblPos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: task-general advantage, B2+T vs H2+T (x1e3)"),
    ("avgAdvSpecRegPos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: task-specific advantage, B2 vs H2 (x1e3)"),
    ("avgChgGenPos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "advantage_change_general_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: paired change of the task-general advantage with T (x1e3)"),
    ("avgChgSpecPos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "advantage_change_specific_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: paired change of the task-specific advantage with T (x1e3)"),
    ("avgCapTextPos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "captured_total_of_total|B2"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: total share captured by B2 (%)"),
    ("avgCapProbePos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "captured_total_of_total|H2"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: total share captured by H2 (%)"),
    ("avgSpecSharePos", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "position", "quantity": "share_of_signal_specific"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): position: task-specific share of the real effect, corrected split (%)"),
    ("avgAdvGenRegApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: task-general advantage, B2 vs H2 (x1e3)"),
    ("avgAdvGenTblApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: task-general advantage, B2+T vs H2+T (x1e3)"),
    ("avgAdvSpecRegApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: task-specific advantage, B2 vs H2 (x1e3)"),
    ("avgChgGenApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "advantage_change_general_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: paired change of the task-general advantage with T (x1e3)"),
    ("avgChgSpecApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "advantage_change_specific_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: paired change of the task-specific advantage with T (x1e3)"),
    ("avgCapTextApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "captured_total_of_total|B2"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: total share captured by B2 (%)"),
    ("avgCapProbeApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "captured_total_of_total|H2"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: total share captured by H2 (%)"),
    ("avgSpecShareApp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "append", "quantity": "share_of_signal_specific"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): append: task-specific share of the real effect, corrected split (%)"),
    ("avgAdvGenRegComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "advantage_general_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: task-general advantage, B2 vs H2 (x1e3)"),
    ("avgAdvGenTblComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "advantage_general_x1e3|tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: task-general advantage, B2+T vs H2+T (x1e3)"),
    ("avgAdvSpecRegComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "advantage_specific_x1e3|reg"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: task-specific advantage, B2 vs H2 (x1e3)"),
    ("avgChgGenComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "advantage_change_general_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: paired change of the task-general advantage with T (x1e3)"),
    ("avgChgSpecComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "advantage_change_specific_x1e3|reg_minus_tbl"}, ["est", "lo", "hi"], 1, 2, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: paired change of the task-specific advantage with T (x1e3)"),
    ("avgCapTextComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "captured_total_of_total|B2"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: total share captured by B2 (%)"),
    ("avgCapProbeComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "captured_total_of_total|H2"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: total share captured by H2 (%)"),
    ("avgSpecShareComp", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "l1", "scope": "companion", "quantity": "share_of_signal_specific"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "list", "EQUAL-MODEL MEAN (same value under each model key): companion: task-specific share of the real effect, corrected split (%)"),
    ("avgCtxBeh", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "b2", "scope": "persistent", "quantity": "share_of_signal"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "task", "EQUAL-MODEL MEAN (same value under each model key): context-averaged share of the real task-instruction effect (%)"),
    ("avgCapTextTask", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "b2", "scope": "total", "quantity": "captured_B2_of_total"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "task", "EQUAL-MODEL MEAN (same value under each model key): task-instruction effect captured by B2+T (%)"),
    ("avgCapProbeTask", "paper_acl/derived/avg/tables/model_average_ledger.csv", {"source": "b2", "scope": "total", "quantity": "captured_H2_of_total"}, ["est", "lo", "hi"], 100, 0, True, "explanatory", PH, "task", "EQUAL-MODEL MEAN (same value under each model key): task-instruction effect captured by H2+T (%)"),
    ("aurocText", "results/k10_paper/test/tables/eval1_a1_metrics.csv", {"predictor": "B2"}, ["auroc"], 1, 3, False, "predictive", HO, "eval1", "AUROC of B2"),
    ("nllText", "results/k10_paper/test/tables/eval1_a1_metrics.csv", {"predictor": "B2"}, ["nll"], 1, 3, False, "predictive", HO, "eval1", "NLL of B2"),
    ("aurocProbe", "results/k10_paper/test/tables/eval1_a1_metrics.csv", {"predictor": "H2"}, ["auroc"], 1, 3, False, "predictive", HO, "eval1", "AUROC of H2"),
    ("nllProbe", "results/k10_paper/test/tables/eval1_a1_metrics.csv", {"predictor": "H2"}, ["nll"], 1, 3, False, "predictive", HO, "eval1", "NLL of H2"),
    ("ordCapText", "pilots/behaviour_factors/tables/strength_order_foldsafe_train.csv", {"scope": "all pairs", "quantity": "all pairs: share of the ordering effect captured by text"}, ["est"], 100, 0, False, "predictive", EX, "ordered", "share of slot-fixed ordering effects captured by text (training pools, fold-respecting estimator)"),
    ("ordCapProbe", "pilots/behaviour_factors/tables/strength_order_foldsafe_train.csv", {"scope": "all pairs", "quantity": "all pairs: share of the ordering effect captured by probe"}, ["est"], 100, 0, False, "predictive", EX, "ordered", "share of slot-fixed ordering effects captured by probe (training pools, fold-respecting estimator)"),
    ("wtGainReg", "pilots/results_page_v2/tables/auroc_within_type_gain.csv", {"row": "#2"}, ["macro_auroc", "lo", "hi"],
     1, 3, True, "predictive", FR, "eval1", "paired within-type AUROC gain, B2 to H2"),
    ("wtGainTbl", "pilots/results_page_v2/tables/auroc_within_type_gain_tbl.csv", {"row": "#2"}, ["macro_auroc", "lo", "hi"],
     1, 3, True, "predictive", PH, "abstract;eval1", "paired within-type AUROC gain, B2+T to H2+T"),
    ("wtGainTblPct", "pilots/results_page_v2/tables/auroc_within_type_gain_tbl.csv", {"row": "#2"}, ["macro_auroc"],
     100, 1, False, "predictive", PH, "abstract;intro", "same, in percentage points"),
]

COLS = "id,macro,claim,value,unit,source_file,row_filter,column,scale,evidence_type,status,scope,verified,where_used,note".split(",")
SCOPE = {HO: "22 held-out pools; registered before unblinding", FR: "22 held-out pools; specification frozen before this run, pools previously opened",
         PH: "22 held-out pools; post hoc", EX: "50 training pools, out of fold", DE: "22 held-out pools; descriptive"}


def emit(rows, stem, cid, desc, file, where, cols, scale, dp, ci, etype, status, used, by="generator"):
    rel = str(B.path(file).relative_to(B.ROOT)) if "/" in file and file.split("/")[0] in B.ALIAS else file
    v = {"file": file if rel == file and not (B.ROOT / file).exists() else file, "where": where, "cols": cols, "scale": scale, "by": by}
    d = B.table(file) if file.split("/")[0] in B.ALIAS else None
    import pandas as pd
    if d is None:
        d = pd.read_csv(B.ROOT / file)
    for c, val in where.items():
        d = d[d[c].astype(str) == str(val)]
    for g, m in GEN.items():
        r = d[d[by] == g]
        if len(r) != 1:
            raise LookupError(f"{stem} {file} {where} {g}: {len(r)} rows")
        r = r.iloc[0]
        filt = ";".join([f"{by}={g}"] + [f"{c}={val}" for c, val in where.items()])
        parts = [("", cols[0])] + ([("Lo", cols[1]), ("Hi", cols[2])] if ci and len(cols) == 3 else [])
        for suf, col in parts:
            x = float(r[col]) * scale
            if x != x:
                continue
            val = f"{x:.{dp}f}"
            if float(val) == 0:
                val = val.replace("-", "")
            rows.append(dict(id=cid, macro=stem + m + suf, claim=f"{desc} [{B.NAMES[g]}{' ' + suf.lower() if suf else ''}]",
                             value=val, unit="", source_file=rel, row_filter=filt, column=col, scale=scale,
                             evidence_type=etype, status=status, scope=SCOPE[status], verified="", where_used=used, note=""))


def main():
    _, C = B.load()
    by_id = {c["id"]: c for c in C}
    rows = []
    for stem, cid, i, mult, dp, ci, etype, status, used, desc in SPEC:
        v = by_id[cid]["values"][i]
        if v.get("one_minus"):
            raise SystemExit(f"{stem}: complement pointers are not supported; add a direct pointer")
        cols = v.get("cols", ["est", "lo", "hi"])
        emit(rows, stem, cid, desc, v["file"], v.get("where", {}), cols, v.get("scale", 1) * mult, dp, ci, etype, status, used, v.get("by", "generator"))
    for stem, file, where, cols, scale, dp, ci, etype, status, used, desc in DIRECT:
        emit(rows, stem, "direct", desc, file, where, cols, scale, dp, ci, etype, status, used)
    out = ROOT / "paper_acl" / "CLAIM_LEDGER.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} ledger rows to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
