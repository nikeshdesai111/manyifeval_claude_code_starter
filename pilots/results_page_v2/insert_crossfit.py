"""Replace the circular TRAIN numbers in the companion strong/weak and task high/low rows with the cross-fitted ones
(PRESPEC_crossfit_splits.md), add the paired difference rows, and fix the 'Earlier version' labels. Idempotent check."""
import re, pandas as pd
from pathlib import Path
D = Path(__file__).parent
H = D / "page/index.html"
G = ["llama", "gemma2b", "gemma9b"]
h = H.read_text()
assert "train, cross-fitted" not in h, "already applied"

def span(r):
    c = "pos" if r.lo > 0 else ("neg" if r.hi < 0 else "")
    return f'<span class="{c}">{r.est:+.1f}</span> <span class="iv">[{r.lo:+.1f}, {r.hi:+.1f}]</span>%'

TR = '<span class="iv">train </span>'
NEW = '<span class="iv">train, cross-fitted </span>'
for w, subs in (("companion", {"strong": "strong", "weak": "weak"}), ("task", {"high": "high_task_sensitivity", "low": "low_task_sensitivity"})):
    P = pd.read_csv(D / f"tables/crossfit_{w}_probe_train.csv")
    P = P[(P.metric == "pct_error_reduction") & (P.comparison == "#2")].set_index(["generator", "subset"])
    for word, sub in subs.items():
        lab = {"strong": "(a) Error cut on swaps involving <b>strong</b> pairs", "weak": "(a) Error cut on swaps involving only <b>weak</b> pairs",
               "high": "(a) Error cut, <b>high</b> task-sensitivity rule types", "low": "(a) Error cut, <b>low</b> task-sensitivity rule types"}[word]
        i = h.find(f"<tr><td>{lab}</td>"); assert i > 0, lab
        e = h.find("</tr>", i)
        row = h[i:e]
        cells = row.split("<td class=n>")[1:]
        assert len(cells) == 3
        new = []
        for gen, cell in zip(G, cells):
            test_part = cell.split("<br>")[0]
            new.append(f"<td class=n>{test_part}<br>{NEW}{span(P.loc[(gen, sub)])}</td>")
        h = h[:i] + f"<tr><td>{lab}</td>" + "".join(new) + h[e:]
    # difference row after the second row
    Dd = pd.read_csv(D / f"tables/crossfit_{w}_diff_train.csv").set_index(["generator", "comparison"])
    last = {"companion": "(a) Error cut on swaps involving only <b>weak</b> pairs", "task": "(a) Error cut, <b>low</b> task-sensitivity rule types"}[w]
    name = {"companion": "(a) Difference, strong − weak", "task": "(a) Difference, high − low"}[w]
    i = h.find(f"<tr><td>{last}</td>"); e = h.find("</tr>", i) + 5
    cells = "".join(f'<td class=n><span class="iv">test not computed</span><br>{NEW}{span(Dd.loc[(g, "#2")])}</td>' for g in G)
    h = h[:e] + f"<tr><td>{name}</td>{cells}</tr>" + h[e:]

# accurate label for the older tables: the 'where' rows are current, only the 'beyond' rows are superseded
old = '<p class="note"><b>Earlier version</b> (demean-then-correlate, observed-risk bins; kept for reference, superseded by the table above):</p>'
assert h.count(old) == 4
h = h.replace(old, '<p class="note"><b>Earlier tables.</b> The &ldquo;where&rdquo; rows (error cuts by subset, marked (a)) are current. '
              'The &ldquo;beyond type / risk&rdquo; correlation rows (demean-then-correlate with observed-risk bins) are superseded by the '
              'table above and will be removed in the final cleanup. Companion and task TRAIN subset rows are cross-fitted: the strong pairs '
              'or high types were chosen on 4 TRAIN folds and scored on the 5th (<code>PRESPEC_crossfit_splits.md</code>).</p>')
H.write_text(h)
print("ok")
