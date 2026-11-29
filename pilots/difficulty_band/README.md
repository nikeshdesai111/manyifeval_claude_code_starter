# Is the probe's lead over B2 biggest at medium rule x task difficulty? (exploratory, 2026-11-26)

**Short answer: no, not as pre-specified, in either model.** Pre-spec: `PRESPEC.md` (sha256 in
`prespec_sha256.txt`, written 03:16 UTC before any gap was computed). S3 TRAIN grouped-CV OOF predictions only;
TEST untouched. Within-model only.

## Primary result (D1 = same rule on same task, other configurations; H2 - B2 within-type AUROC)

| model | easy (<10%) | medium (10-90%) | hard (>=90%) | medium - outside [95% CI] | verdict |
|---|---:|---:|---:|---|---|
| Llama | +0.018 | +0.050 | +0.065 (14 groups) | +0.039 [-0.002, +0.073] | no detectable difference |
| Qwen | +0.031 | +0.024 | +0.030 (9 groups) | -0.061 [-0.141, +0.019] | no detectable difference |

Relative NLL gain, medium - outside: Llama +0.008 [-0.052, +0.074]; Qwen **-0.108 [-0.167, -0.024]** (the probe's
calibration gain is *larger* outside the medium band for Qwen). A2/RCAP: no medium advantage in either model
(Qwen medium - outside AUROC -0.116 [-0.232, -0.015]).

Six-band curve (H2 - B2 within-type AUROC, `tables/train_bands.csv`):
- Llama: <2% +0.003, 2-10% +0.022, 10-30% +0.015, 30-70% +0.051, 70-90% +0.040, >=90% +0.065. The lead
  grows with difficulty rather than peaking in the middle (medium - easy +0.033 [-0.001, +0.065], p = 0.06).
- Qwen: +0.038, +0.015, +0.021, +0.026, +0.016, +0.030. Flat.

So the consistent-across-models reading is: the probe's lead does not depend much on rule x task difficulty.
Llama hints at "harder = bigger lead" (monotone, not inverted-U), Qwen does not.

## Warning: predictor-defined difficulty manufactures the hypothesis
Banding on B2's own prediction (D3) or on (B2 + H2)/2 (D4) gives a clear inverted U in Llama (medium gap +0.08,
hard band negative) because banding on a predictor removes that predictor's own spread. D1 and D2 (neutral) do
not show it. Any "medium difficulty" claim should use a neutral difficulty measure.

D2 (type x task family rate from other folds) gives the same picture: Llama +0.023 [-0.013, +0.062], Qwen
-0.013 [-0.066, +0.057]. Per-type (`tables/train_pertype_D1.csv`): medium > easy in 7 of 13 Llama types and
5 of 8 Qwen types; Llama bullets (+0.068 -> +0.125) is the clearest.

## Caveats
- The pre-specified "outside" slice pools easy and hard pairs, so its within-type AUROC includes easy-vs-hard
  separation; the medium-easy and medium-hard contrasts are cleaner and agree.
- Hard bands are small (Llama 14 groups, Qwen 9); some bootstrap draws had no hard rows (>= 969 of 1,000 kept).
- Medium spans 10-90%, so the medium band is itself a mix of difficulties.

## TEST
Not run: TRAIN is not "supported" in either model, which the pre-spec requires before a TEST check.

## Files
`code/common.py` (loaders, difficulty scores D1-D4, metrics), `code/run.py` (`python3 run.py train 1000`),
`code/pertype.py`; tables `train_bands.csv`, `train_contrasts.csv`, `train_pertype_D1.csv`.

---

# Follow-up A (post hoc, 2026-11-26): the rule x task interaction edge, by difficulty band

Asked by Nicky after seeing the results above, so post hoc. TRAIN grouped CV only. Method from
`pilots/rule_task_interaction/` (stratum = same rule + same configuration, the group's 3 tasks; conditional
likelihood; beta cross-fitted over the 5 folds inside each band; all 15 rule types). Stratum difficulty = the
same rule's violation rate over the group's other configurations (never the stratum's own labels).
Code `code/rti_bands.py`, table `tables/train_rti_by_band.csv`, 2,000 group-bootstrap draws.

B2 -> H2 (positive = probe better; NLL per informative stratum):

| model | band | informative strata (groups) | ΔNLL | cross-task AUROC B2 -> H2 | ΔBrier | ΔECE |
|---|---|---|---|---|---|---|
| Llama | easy <10% | 11,381 (50) | **+0.16 [+0.01, +0.31]** | 0.602 -> 0.633, +0.031 [-0.017, +0.078] | **+0.0007 [+0.0000, +0.0014]** | +0.0004 [-0.0023, +0.0014] |
| Llama | medium | 20,755 (44) | **+0.89 [+0.17, +1.55]** | 0.512 -> 0.621, **+0.109 [+0.065, +0.153]** | **+0.0063 [+0.0012, +0.0112]** | **-0.0031 [-0.0135, -0.0001]** |
| Llama | hard >=90% | 115 (9) | +1.31 [-0.80, +1.87] | 0.425 -> 0.485, +0.059 [-0.217, +0.359] | +0.0045 [-0.0010, +0.0060] | +0.0187 [-0.0146, +0.0270] |
| Qwen | easy | 9,313 (49) | +0.01 [-0.06, +0.10] | 0.481 -> 0.526, +0.044 [-0.024, +0.112] | +0.0000 [-0.0003, +0.0004] | +0.0012 [-0.0009, +0.0024] |
| Qwen | medium | 10,056 (38) | +0.38 [-0.10, +0.82] | 0.515 -> 0.580, **+0.065 [+0.009, +0.125]** | +0.0027 [-0.0003, +0.0055] | +0.0012 [-0.0080, +0.0024] |
| Qwen | hard | 233 (8) | +0.75 [-4.02, +3.74] | 0.450 -> 0.844, +0.394 [-0.295, +0.789] | +0.0118 [-0.0030, +0.0245] | +0.0052 [-0.0264, +0.0319] |

A2/RCAP: Llama medium ΔNLL +0.55 [+0.10, +1.00], AUROC +0.088 [+0.049, +0.127]; easy ~0. Qwen: easy AUROC
+0.078 [+0.018, +0.144], medium +0.047 [-0.007, +0.105].

Reading: for **Llama the rule x task edge sits in the medium band** (AUROC +0.11 vs +0.03 on easy strata; the two
intervals overlap slightly and no formal contrast was run). For **Qwen it does not concentrate** (H2 medium +0.065,
easy +0.044; A2 is larger on easy). Hard strata are almost all "every response fails", so there is nearly nothing to
score. Caveat: strata whose rule rarely fails have little task contrast to learn, so some concentration in the
medium band is expected for any predictor that carries task information.

# Follow-up B (post hoc): inside the medium band, does the gain vary with k, position or companion rules?

Medium = D1 10-90% (same rule on same task, other configurations). H2/RCAP - B2, TRAIN, 300 group-bootstrap draws.
k slope = OLS over k = 1..5; position slope uses k >= 2 with a separate intercept per k; companion contrasts =
gap when a rule type is among the *other* rules minus gap when it is not, averaged over k = 2..5 (so k is held
fixed). Code `code/medium_factors.py`, tables `tables/train_medium_factors.csv`, `tables/train_medium_cells.csv`.

| model | probe | k slope (within-type AUROC, per extra rule) | position slope | any format companion present - absent |
|---|---|---|---|---|
| Llama | H2 | **-0.026 [-0.043, -0.008]** | -0.006 [-0.014, +0.001] | +0.016 [-0.022, +0.053] |
| Llama | A2 | **-0.026 [-0.041, -0.008]** | **-0.009 [-0.017, -0.000]** | +0.005 [-0.027, +0.040] |
| Qwen | H2 | -0.015 [-0.041, +0.009] | +0.001 [-0.007, +0.008] | -0.019 [-0.104, +0.061] |
| Qwen | A2 | **-0.032 [-0.058, -0.006]** | -0.001 [-0.014, +0.009] | +0.010 [-0.054, +0.081] |

- **k**: inside the medium band the probe's lead *shrinks* as rules are added (Llama H2 within-type AUROC gap
  +0.15 at k = 1 down to +0.04 at k = 5; relative NLL and Brier agree). Same direction as `pilots/load_position/`.
  k = 1 has few medium rows (Llama 310, Qwen 177).
- **Position**: no trend in either model (one marginal A2 slope for Llama).
- **Companions**: no format-companion effect. Of 216 per-companion-type tests, 14 have an interval excluding 0,
  about what chance gives (~11), with no pattern shared by both models. Nothing to report.

---

# TEST check of Follow-up A (pre-specified, 2026-11-26)

Pre-spec `prespec_test_rti_bands.md` (sha256 in `prespec_test_rti_bands_sha256.txt`, written 05:27 UTC before any
TEST file for this pilot was staged). Authorised by Nicky. Code `code/rti_bands_test.py`; tables
`tables/test_rti_by_band.csv`, `tables/test_rti_contrast.csv`. 22 TEST groups, 10,000 paired group-bootstrap draws,
beta frozen from TRAIN per band.

**Primary (Llama, H2 - B2 cross-task AUROC, medium minus easy): REVERSED, -0.113 [-0.205, -0.016].** On TEST the
probe's task-level edge is larger on *easy* strata (+0.138 [+0.059, +0.212]; B2 0.503 -> H2 0.640) than on medium
strata (+0.025 [-0.031, +0.074]; B2 0.637 -> H2 0.661). The TRAIN pattern does not replicate.

| model | band | informative strata | ΔNLL | AUROC B2 -> H2 | ΔBrier | ΔECE |
|---|---|---|---|---|---|---|
| Llama | easy | 9,893 | +0.28 [-0.09, +0.59] | 0.503 -> 0.640, **+0.138 [+0.059, +0.212]** | +0.0008 [-0.0009, +0.0020] | +0.0020 [-0.0040, +0.0065] |
| Llama | medium | 15,174 | **+1.38 [+0.44, +2.33]** | 0.637 -> 0.661, +0.025 [-0.031, +0.074] | **+0.0100 [+0.0036, +0.0169]** | **-0.0169 [-0.0295, -0.0089]** |
| Qwen | easy | 8,055 | +0.11 [-0.05, +0.29] | 0.557 -> 0.523, -0.034 [-0.113, +0.037] | +0.0003 [-0.0003, +0.0012] | +0.0016 [-0.0006, +0.0026] |
| Qwen | medium | 7,942 (17 groups) | -0.42 [-1.39, +0.36] | 0.423 -> 0.527, **+0.104 [+0.003, +0.187]** | -0.0025 [-0.0086, +0.0024] | **-0.0091 [-0.0226, -0.0026]** |

Hard band: 0 informative strata for Llama, 47 (one group) for Qwen; not interpretable.

Secondary, read with care:
- Llama's medium-band ΔNLL is large (+1.38) while its AUROC gain is not. That NLL gain mostly reflects B2's
  TRAIN-fitted slope being ~0 in the medium band (beta 0.04), so B2 scores like "no information" there even though
  its raw ranking on TEST is above chance (0.637). This is the same frozen-slope effect noted in
  `pilots/rule_task_interaction/`. Calibration (ECE) of the task component is significantly *worse* for the probes in
  the medium band.
- A2 (RCAP), Llama: medium - easy AUROC -0.050 [-0.140, +0.038], not confirmed.
- Qwen (secondary): medium - easy AUROC +0.138 [+0.017, +0.243] for H2 and +0.129 [+0.032, +0.216] for A2, but in the
  medium band B2 ranks tasks *below* chance (0.423), so part of the "gain" is B2 being anti-informative, as in
  Round 4 of `pilots/rule_task_interaction/`.

**Bottom line:** whether the rule x task edge sits in the medium band does not hold up. It flips between TRAIN and
TEST for Llama, and the Qwen TEST pattern is driven by B2 falling below chance.
