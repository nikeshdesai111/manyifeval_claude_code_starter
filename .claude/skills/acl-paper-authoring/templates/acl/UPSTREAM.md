# Official ACL style files (verbatim copy)

- Source: https://github.com/acl-org/acl-style-files, branch `master`
- Commit: `d5adc823ff0f80f98c80405ca0ab66c68e684409` (2026-06-29), copied 2026-12-06
- Files: `acl.sty`, `acl_natbib.bst`, `acl_latex.tex`, `acl_lualatex.tex`, `formatting.md`, `custom.bib`, `README.md`
- The upstream repository carries no licence file; these are the files ACL instructs authors to use.

Rules:
- Never edit `acl.sty` or `acl_natbib.bst`. ARR: "Authors may not modify these style files or use templates
  designed for other conferences."
- `formatting.md` here is older than the live guidelines at https://acl-org.github.io/ACLPUB/formatting.html
  (which add figure/table font size, Limitations and Ethical Considerations placement, two-column appendices and
  metadata rules). The live page wins; `references/venue_requirements.md` records the differences.
- Re-verify before manuscript work starts: `python scripts/check_upstream.py` compares these files with upstream.
