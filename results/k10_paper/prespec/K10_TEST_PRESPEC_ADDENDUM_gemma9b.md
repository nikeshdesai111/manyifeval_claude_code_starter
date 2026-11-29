# Addendum to the K10 held-out TEST pre-specification: Gemma-2-9B-it

Extends `K10_TEST_PRESPEC.md` (sha256 a42cbbd99205eb2e74324b4821befc67f4d911aff7b6de50f026b793f54eeb74, unchanged) to
Gemma-2-9B-it. Authorisation: Nicky in the project thread, 2026-11-29 16:19 UTC ("I just want you to do the train for
everything and then the test for everything as soon as possible").

Written 2026-11-29, after Gemma-2-9B TEST responses were verified and its observed-only TEST effects were reported
(CHANGES.md, 2026-11-27 22:55 UTC), but before any Gemma-2-9B TEST feature or TEST prediction was computed. Its
predictors were selected and frozen on the 50 TRAIN groups only (HASHES.json, 2026-11-29 03:38) and are not changed.
Same metrics, tables, B = 10,000 and seed 20261203 as the frozen prespec; TEST responses use the verify-time
`<end_of_turn>` cut.

Details, all as in the frozen prespec unless stated:

- Predictors: the K10 V2 recipe (`src/mife/k10paper/recipe_k10.yaml`, recorded hash unchanged), with Gemma-2-9B's
  candidate hidden rows 11/16/21/32/43 (the PRESPEC depths .25/.375/.5/.75 of 42 layers plus the pre-final-norm
  output). Selected by grouped 5-fold CV on the 50 S3 TRAIN groups and refitted once on all 50; frozen models in
  `results/k10_paper/v2/models/gemma9b/obj1/` with `HASHES.json`.
- Solver note: the exact float64 Hessian fallback in `ridge.fit` (commit ea8a26f) was used during TRAIN fitting
  where the float32-assembled Hessian could not be factorised; it is part of the frozen models.
- TEST set, comparisons, Evaluation 1 and 2, Factor E: identical to the frozen prespec.
- TEST labels: `pilots/high_k/data/verification/gemma9b_test.parquet` (official verifiers, `<end_of_turn>` cut as in
  `pilots/high_k/PRESPEC.md`, "Generation issues").
- TEST features: built from the same K10 Betty CUDA feature pass and frozen BGE-M3 encoder, with the same code as the
  other two generators; standardisation and rule-embedding bases from the TRAIN refit only.
