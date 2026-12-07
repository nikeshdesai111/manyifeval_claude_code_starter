# Research master: index and rules (K10)

Created 2026-12-03. This folder is the single source of truth for what the K10 investigation has found, how, and how
strongly. It supersedes nothing by deletion: the earlier results page, its build chain, the frozen specifications and
the paper planning files are unchanged and remain the historical record.

## Authoritative documents

| What you need | File | Edited by hand? |
|---|---|---|
| Which experiments exist, their status and evidence level | `experiments.yaml` | yes |
| Every claim, its wording, evidence and pointers to table rows | `claims.yaml` | yes |
| The claims ledger as a readable document | `CLAIMS.md` | no, generated |
| Definitions, weighting, noise correction, inference for every experiment | `METHODOLOGY.md` | yes |
| The master results page | `page/index.html` (source `page_src.html`) | source yes, page generated |
| Proposed paper narrative and outline | `NARRATIVE.md` | yes |
| Prioritised remaining work | `REMAINING.md` | yes |
| Builder, shared resolver, consistency check | `build_master.py`, `build_lib.py`, `check.py` | - |

Published master page: see the link recorded at the bottom of this file.

## Historical versions (do not edit, do not delete)

| Artifact | Where | Status |
|---|---|---|
| Results page v43 and its 14-step build chain | `pilots/results_page_v2/page/`, `BUILD.md` | Frozen record of the held-out analyses. Never re-run `build_v2.py` alone. |
| Every earlier page version | `pilots/results_page_v2/archive/page_versions/` | Archive |
| Methods walkthrough for the v43 page | `pilots/results_page_v2/METHODS_EXPLAINED.md` | Still the detailed reference for Parts 1-8; `METHODOLOGY.md` points into it |
| Paper-readiness ledger v43 | `results/k10_paper/PAPER_LEDGER.md` | Superseded by `CLAIMS.md` for claim status; kept for exhibit-level detail |
| Frozen specifications and hashes | `pilots/results_page_v2/PRESPEC_*.md`, `results/k10_paper/prespec/` | Binding for the analyses they cover |
| Paper strategy, outline, status, figure plan | `paper/PAPER_STRATEGY.md`, `PAPER_OUTLINE.md`, `PAPER_STATUS.md`, `FIGURE_PLAN.md` | Current paper decisions; `NARRATIVE.md` proposes changes and does not edit them |
| Plans from 3 December | `pilots/results_page_v2/RESEARCH_PLAN_two_component_K10_2026-12-03.md`, `task_explanation_audit_K10.md` | Planning history; superseded by this folder for status |

## Rules

1. **No number is typed into a document.** A result enters by adding a pointer in `claims.yaml` to a row of a saved
   table. `CLAIMS.md` and the page are rebuilt from it.
2. **Every number carries its evidence level** (A to E, defined in `experiments.yaml`). A sentence in the paper may
   not be stronger than the level of the claim it cites.
3. **Three kinds of share are never mixed:** share of the real effect, share of the probe's edge, share of the edge
   removed by a property (`METHODOLOGY.md`, section 0.6).
4. **Model order is always** Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B.
5. **Held-out data.** K10 held-out pools are used only under a frozen, hashed specification. The difficulty dataset's
   held-out groups are sealed; nothing in this folder reads them.

## When an experiment finishes

1. Save its table under `pilots/results_page_v2/tables/` (or `results/k10_paper/test/tables/`), with `est`, `lo`, `hi`
   and a `generator` column where possible.
2. Add or update its entry in `experiments.yaml` (status, evidence level, script, tables, spec).
3. Add its section to `METHODOLOGY.md` (use the template at the top of that file).
4. Add its claims to `claims.yaml`, each with the strongest defensible wording and its limits.
5. Add its block to `page_src.html` under the right question, using `{{t:ID}}` and `{{chart:...}}` placeholders.
6. Run `.venv/bin/python research_master/check.py` then `.venv/bin/python research_master/build_master.py`.
7. If the result changes a paper decision, add a line to `NARRATIVE.md` and move the item in `REMAINING.md`.

## Major organisational decisions (2026-12-03)

- The master page is a new, separate build. The old page's patch chain is not extended.
- Organised by question (prediction; four factors; why on task; representation; difficulty dataset), not by date.
- The "why the probe wins" analyses for position, appending and companions stay with their factor in Question 2.
- The five-part joint split is the primary decomposition of the task effect; the ceiling test is a stated alternative
  (reconciled in `METHODOLOGY.md` 3.4).
- Analyses using single-instruction outcomes are labelled as a generation-assisted behavioural reference everywhere.

## Published master page

https://claude.ai/artifact/6ri9N6k3HQCXvm1SFNnE9Z (version 1, 2026-12-03; private). Republish `research_master/page/index.html` to the same link after each rebuild. The earlier results page remains at https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH.

## Audit of 2026-12-06

- Tables may now also live under `pilots/behaviour_factors/tables/` (alias `BF/` in `build_lib.py`); the page embeds
  figures from `pilots/behaviour_factors/figures/` with `{{bfimg:file|caption}}`.
- `METHODOLOGY.md` 0.10 defines the two decompositions and the two estimators of the first; 2.19 is the audit of which
  component each explanatory analysis measures. Terms: "task-averaged / task-dependent" = exact sample split;
  "task-general / task-specific" = corrected split; "context-averaged / context-dependent" = the task-instruction split
  of Question 3.
- The state of every master file before this audit is in `archive/pre_audit_2026-12-06/`.
- Republished to the same link on 2026-12-06 (version 25) after this rebuild. The link is shared as "anyone with the link".
- Republished on 2026-12-06 (version 27) with the held-out strength-versus-ordering validation (C2.34, METHODOLOGY 2.18b) and the held-out other-model comparison (C4.9, METHODOLOGY 4.6); built on the other session's version 26 edits (C2.31 correction, C2.35).
