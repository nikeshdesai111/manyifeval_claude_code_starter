# Provenance of this installed skill

- Source: https://github.com/K-Dense-AI/scientific-agent-skills, directory `skills/citation-management`
- Commit: `4c84072e38c381581b8217a314211d24cc20a4d3` (2026-11-30), installed 2026-12-06
- Licence: MIT, Copyright (c) 2025 K-Dense Inc. (`LICENSE.md` in this directory)
- Role here: a supporting skill for `.claude/skills/acl-paper-authoring`. It is manual-only
  (`disable-model-invocation: true`) so that it never competes with the project's own `research-writing` and
  `scientific-figures` skills; the ACL skill reads its files and runs its scripts by path.
- Run its scripts with `.venv-paper/bin/python` (Python >= 3.11 is required; the default `python3` on this
  machine is 3.8).

## Local changes
- `SKILL.md` front matter: added `disable-model-invocation: true`; removed Google Scholar from the description.
- Removed `scripts/search_google_scholar.py` and `references/google_scholar_search.md`: they scrape Google Scholar
  through the `scholarly` package with optional proxies, which is fragile and against that site's terms. Remaining
  upstream text that mentions Google Scholar refers to files that are not installed.

## Security review (2026-12-06)
- Scripts use `requests` and contact only public bibliographic APIs: api.openalex.org, api.crossref.org, doi.org,
  export.arxiv.org, api.datacite.org, eutils.ncbi.nlm.nih.gov, pmc.ncbi.nlm.nih.gov. No subprocess, `eval` or pickle.
- Optional environment variables (`NCBI_EMAIL`, `NCBI_API_KEY`, `OPENALEX_EMAIL`, `OPENALEX_API_KEY`) are read only
  to identify the client to those APIs. Do not set them with personal details unless the author asks.
- Queries sent are titles, DOIs and arXiv IDs of published papers. Never send unpublished manuscript text.
- The upstream docs suggest `parallel-cli` web search for metadata enrichment; it is not installed and not needed.

## What to use, what to ignore
- Use: `doi_to_bibtex.py`, `extract_metadata.py` (DOI, arXiv), `validate_citations.py`, `format_bibtex.py`,
  `search_openalex.py`.
- Ignore: PubMed material (biomedical). For ACL Anthology entries use
  `.claude/skills/acl-paper-authoring/scripts/check_citations.py`, which this skill does not cover.
