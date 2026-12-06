# Provenance of this installed skill

- Source: https://github.com/K-Dense-AI/scientific-agent-skills, directory `skills/peer-review`
- Commit: `4c84072e38c381581b8217a314211d24cc20a4d3` (2026-11-30), installed 2026-12-06
- Licence: MIT, Copyright (c) 2025 K-Dense Inc. (`LICENSE.md` in this directory)
- Role here: a supporting skill for `.claude/skills/acl-paper-authoring`. It is manual-only
  (`disable-model-invocation: true`) so that it never competes with the project's own `research-writing` and
  `scientific-figures` skills; the ACL skill reads its files and runs its scripts by path.
- Run its scripts with `.venv-paper/bin/python` (Python >= 3.11 is required; the default `python3` on this
  machine is 3.8).

## Local changes
- `SKILL.md` front matter: added `disable-model-invocation: true`. Nothing else changed.

## Security review (2026-12-06)
- 8 scripts, Python standard library only. No network, subprocess, `eval`/`exec`, pickle or environment-variable
  access (checked by reading the import lists and grepping the tree; upstream also ships AST tests for this).
- Inputs are local JSON/CSV/Markdown with size caps; outputs are reports of IDs and counts.
- Smoke-tested here: `validate_claim_evidence.py` and `audit_statistics_reproducibility.py` on the bundled templates.

## What to use, what to ignore
- Use: the claim-evidence matrix, the statistics and reproducibility audit, the review scaffold and `lint_review.py`.
- Ignore for this project: the biomedical reporting-guideline selector (CONSORT, PRISMA and similar) and the
  intake gate's journal-reviewer fields. For a review of our own manuscript the authorisation basis is "author".
