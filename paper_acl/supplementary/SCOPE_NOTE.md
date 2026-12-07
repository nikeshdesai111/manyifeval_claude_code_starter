# Scope note: predictors studied in the paper

- The registration of 2026-11-27 named eight comparisons, including two with attention-based predictors (A2: attention from the
  final prompt token to each instruction's tokens).
- On 2026-12-02, after the registered held-out results had been seen, the investigation was narrowed to one question: what a
  hidden-state probe predicts that the tested text representation does not. Attention-based predictors were set aside; no
  further analysis of them was run, and none of the explanatory analyses involves them.
- The registered results are preserved unchanged: on negative log-likelihood the attention predictor A2 improves on the text
  baseline B2 in all three models and on the probe H2 on Llama and Gemma-9B (NLL reduction H2 -> A2: 0.008 [0.001, 0.014],
  0.001 [-0.008, 0.011], 0.015 [0.006, 0.026]; `results/k10_paper/test/tables/eval1_contrasts.csv`, comparison #4).
- In the manuscript: the full registered family is one appendix table with a short statement of scope; the main text does not
  discuss attention predictors; B1 against H1 stays in the appendix. The paper claims nothing about the best predictor
  obtainable from a model's internals, or about text representations other than the one tested.
- The comparison B2+T against H2+T was adopted post hoc on 2026-12-04 and is labelled as such wherever it appears.
