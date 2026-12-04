"""Review step 14 (2026-12-02): bring the paper-readiness ledger up to date with steps 11-13.

The ledger (ledger.py, inserted by insert_completion_b.py in step 8, and results/k10_paper/PAPER_LEDGER.md) predates
the awkwardness box (step 11), the task-extras box (step 12) and the truncation table (step 13). This step:
  1. adds three task-card rows (awkwardness overlap, shared vs rule-specific part, decoding awkwardness);
  2. points the truncation row at tables/trunc_rates_*.csv as well;
  3. corrects the awkwardness footnote, which still said test c "was not run" (step 12 ran it);
  4. applies the same rows to results/k10_paper/PAPER_LEDGER.md and adds a known limit.
No number changes. Applies once after fix_truncation_text.py; refuses to run twice.
"""
import html
from pathlib import Path

from ledger import EX

HERE = Path(__file__).resolve().parent
PAGE = HERE / "page" / "index.html"
MD = HERE.parents[1] / "results" / "k10_paper" / "PAPER_LEDGER.md"
MARK = "<!-- ledger v43 -->"

s = PAGE.read_text()
m = MD.read_text()
assert "<!-- truncation v42 -->" in s, "apply fix_truncation_text.py first"
assert MARK not in s and "ledger v43" not in m, "update_ledger.py already applied"

AWK_SPEC = "Exploratory, spec written after the task results were seen, hashed before the run"
TRUNC_OLD = ("Failure", "Truncation sensitivity", "Results unchanged without truncated responses",
             "Rates with hit_max_tokens responses removed", "Pool bootstrap 95%", "None",
             EX + " (PRESPEC_completion F7)", "Test + train", "tables/comp_trunc_{test,train}.csv")
TRUNC_NEW = ("Failure", "Truncation: share and sensitivity",
             "0.45% / 0.34% / 0.01% of test responses hit the limit; results unchanged without them",
             "Share per response and per response × rule check, by k; rates with hit_max_tokens responses removed",
             "Pool bootstrap 95% (sensitivity); share descriptive", "None",
             EX + " (PRESPEC_completion F7); share descriptive", "Test + train",
             "tables/comp_trunc_{test,train}.csv, tables/trunc_rates_{test,train}.csv")
AFTER = ("D Task", "Why / where probes win on task")
NEW = [
    ("D Task", "Awkwardness and the probe's task edge (box)",
     "Awkwardness accounts for a modest part of the probe's task edge (16% / 25% / 16%); most of the edge is something else",
     "Overlap share on double-centred task × rule residuals, per-type stacking (awkwardness added to B2 and H2); "
     "13-type and other-models variants; awkwardness's own value beyond H2; correlation with the interaction",
     "Paired pool bootstrap 95%", "Pointwise",
     AWK_SPEC + " (pilots/awkwardness/PRESPEC_awkwardness.md, PRESPEC_awkwardness_overlap.md)", "Test + train",
     "tables/awk_overlap_{test,train}.csv, tables/awk_overlap_by_type_test.csv, tables/awk_scores_{test,train}.csv"),
    ("D Task", "Shared vs rule-specific part of the task effect (box)",
     "The probe's task edge is in both parts: shared by all rules (21% / 11% / 15%) and rule-specific (22% / 14% / 19%)",
     "Noise-free error removed, H2 vs B2, k ≥ 3, each part with exact binomial noise",
     "Paired pool bootstrap 95%", "Pointwise",
     AWK_SPEC + " (pilots/k10_task_extras/PRESPEC_task_extras.md, part B)", "Test + train",
     "tables/partB_task_edge_{test,train}.csv"),
    ("D Task", "Decoding awkwardness: hidden state vs text (box)",
     "The hidden state decodes more of the rule-specific awkwardness than the text (R² +0.08 / +0.04 / +0.06; above 0 for Llama and, just, Gemma-2B)",
     "Ridge per rule type, random projection to 1,024, penalty by pooled out-of-fold R² on train, train fit applied to test; paired R² difference",
     "Paired pool bootstrap 95%", "Pointwise",
     AWK_SPEC + " (PRESPEC_task_extras.md, part A; penalty grid widened to 10⁹ before the test run, DEVIATION_partA_grid_2026-12-02.md)",
     "Test + train", "tables/partA_decode_awk_{test,train}.csv"),
]


def html_row(r):
    return ("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r[:8]) + f"<td><code>{html.escape(r[8])}</code></td></tr>")


def md_row(r):
    return "| " + " | ".join(r[:8]) + f" | `{r[8]}` |"


# --- page ledger
assert s.count(html_row(TRUNC_OLD)) == 1, "truncation row not found on the page"
s = s.replace(html_row(TRUNC_OLD), html_row(TRUNC_NEW))
i = s.index("<td>" + html.escape(AFTER[1]) + "</td>")
j = s.index("</tr>", i) + len("</tr>")
s = s[:j] + "".join(html_row(r) for r in NEW) + s[j:]
old_fn = "Whether awkwardness can be read off the hidden state (test c) was not run."
assert s.count(old_fn) == 1, "awkwardness footnote sentence not found"
s = s.replace(old_fn, "Whether awkwardness can be read off the hidden state (test c) is in the next box.")
s = s.replace("<!-- truncation v42 -->", "<!-- truncation v42 -->" + MARK, 1)

# --- PAPER_LEDGER.md
assert m.count(md_row(TRUNC_OLD)) == 1, "truncation row not found in PAPER_LEDGER.md"
m = m.replace(md_row(TRUNC_OLD), md_row(TRUNC_NEW))
lines = m.split("\n")
k = next(n for n, ln in enumerate(lines) if ln.startswith(f"| {AFTER[0]} | {AFTER[1]} |"))
lines[k + 1:k + 1] = [md_row(r) for r in NEW]
m = "\n".join(lines)
m = m.replace("# Paper-readiness ledger (K10 results page, 2026-12-02)",
              "# Paper-readiness ledger (K10 results page, 2026-12-02; ledger v43 adds the task-card boxes of steps 11-12 and the truncation table of step 13)", 1)
lim = "## Known limits to state in the paper\n"
assert m.count(lim) == 1
m = m.replace(lim, lim + "\n- The awkwardness, shared-part and decoding analyses on the task card were specified after the K10 task results were "
              "seen (specs hashed before each run); they are exploratory, and the difficulty dataset re-tests the awkwardness overlap under a "
              "pre-specification (W1). The shared part there is measured from outcomes, not designed, so it is not a difficulty claim.", 1)

PAGE.write_text(s)
MD.write_text(m)
print("ledger v43: page and PAPER_LEDGER.md updated (3 rows added, truncation row updated, footnote corrected)")
