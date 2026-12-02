# Additive companion model (exploratory, written 2026-12-02 before it is run)

Fixes review issues C1 and C2 (`results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`). Replaces, as the primary
analysis for "which companion pairs matter", the relative pair effect (named companion vs the mean of the other
eligible companions in that slot), whose reference set changes by context and which is sum-to-zero, so one very
harmful companion makes the others look protective. The per-type permutation test, the noise-adjusted sizes and the
strong-pair list used by the probe "where" rows are unchanged.

## Data
Strict one-companion swaps (`matches.load("companion_pairs")`): the same task, k, target rule, target slot and other
rules, with the companion at one slot changed from rule a (type X) to rule b (type Y). Observed shift
y = rate(b) − rate(a) for the target, from the verifier labels (v / n). Noise V = Σ p̂(1 − p̂)/(n − 1) over the two
prompts. Swaps where X = Y are dropped. Weights: the frozen Evaluation 2 hierarchy (equal per k, then pool, task,
context, swap), computed once on the full split.

## Model (per generator and target type)
y = θ_Y − θ_X + e, weighted least squares over all swaps for that target type. θ is identified only up to a constant
(a fixed-k design has no "no companion" prompt), so it is reported relative to the **median companion type** for that
target: θ_c − median(θ). A positive value means the target is more likely to break with c than with a typical
companion. Companion types are only kept if they are connected to the rest through swaps.

## Inference
Paired pool bootstrap, 10,000 draws, seed 20261203: each replicate reweights the swaps by the pool's draw count,
re-solves θ and recomputes the median. Percentile 95% intervals. Two-sided bootstrap p = 2 · min(P(θ* ≤ 0), P(θ* ≥ 0)),
floored at 2/10,001. BH within each model across (target, companion) cells with at least 6 pools (C2).

## Additivity check (per generator, pooled over target types)
Pair means ȳ_XY (oriented X < Y) with weight W_XY = Σw; the additive fit θ_Y − θ_X is the same weighted fit on these
means. Noise-corrected non-additivity: Σ ω(ȳ − f)² minus its expected noise tr(Ω(I − H)Σ(I − H)ᵀ), where H is the
weighted hat matrix and Σ the pair-mean noise; total signal Σ ω ȳ² − Σ ω var. Equal weight per target type.
Reported: RMS of the non-additive part, RMS of the pair means, and share additive = 1 − non-additive / total, with
bootstrap intervals.

## Comparison with the earlier pair list
For each model, the correlation between θ (vs median) and the earlier relative effect, and the pairs whose sign or
significance changes.

## Reading rule (fixed now)
A (target, companion) cell is reported as "riskier (or safer) than a typical companion in every model" if TEST
q < 0.05 with the same sign in all three models, and as train-confirmed if TRAIN meets the same condition. Earlier
claims that a companion "lowers" a target's risk are kept only if they meet this rule. TRAIN runs first, then TEST.
