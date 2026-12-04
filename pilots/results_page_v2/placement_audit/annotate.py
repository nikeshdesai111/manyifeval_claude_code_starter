"""Build the placement-audit copy of the results page (index.html) and its paper-writing brief (PLACEMENT_AUDIT.md).

Inputs: ../page/index.html, outline.json (outline.py), placement.py (decisions) and
../paper_figures_v2/figure_registry.py (labels). Fails if any content block lacks a decision, if a decision names an
unknown block, row or section, or if verify_numbers.py finds a number that is not on the page.
Run: python outline.py && python verify_numbers.py && python annotate.py
"""
import html
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper_figures_v2"))
from figure_registry import FIGURES, TABLES  # noqa: E402
from placement import B, R, SECTIONS, NIP  # noqa: E402

PAGE = HERE.parent / "page" / "index.html"
src = PAGE.read_text()
blocks = json.loads((HERE / "outline.json").read_text())
byid = {b["id"]: b for b in blocks}
rows = {r["id"]: (b, r) for b in blocks for r in b.get("rows", [])}

CONTENT = {"say", "fv", "note", "p", "table", "figure", "summary", "list"}
need = {b["id"] for b in blocks if b["kind"] in CONTENT}
assert not need - set(B), f"blocks without a decision: {sorted(need - set(B))}"
assert not set(B) - need - {"HERO"}, f"decisions for unknown blocks: {sorted(set(B) - need - {'HERO'})}"
assert set(R) <= set(rows), f"unknown rows: {sorted(set(R) - set(rows))}"
CATS = ["main-fig", "main-tab", "main-text", "app", "cut"]
for k, v in list(B.items()) + list(R.items()):
    assert len(v) == 3 and v[0] in CATS and v[1] in SECTIONS, (k, v[:2])
    assert (v[0] == "cut") == (v[1] == NIP), (k, "cut <-> 'Not in the paper' must match")
    assert (v[0].startswith("main")) == (not v[1].startswith(("Appendix", NIP))), (k, "main entries need a main section")
r = subprocess.run([sys.executable, str(HERE / "verify_numbers.py")], capture_output=True, text=True)
assert r.returncode == 0, "verify_numbers.py found numbers that are not on the page:\n" + r.stdout

LABEL = {"main-fig": "MAIN · figure", "main-tab": "MAIN · table", "main-text": "MAIN · say it in the text",
         "app": "APPENDIX", "cut": "NOT IN PAPER"}
SHORT = {"main-fig": "MAIN fig", "main-tab": "MAIN table", "main-text": "MAIN text", "app": "APPENDIX", "cut": "CUT"}

# figure blocks -> registry stems (the page's <figure id> is the stem)
fig_stem = {}
for b in blocks:
    if b["kind"] == "figure" and b.get("src"):
        stem = Path(b["src"]).stem
        assert stem in FIGURES, stem
        fig_stem[b["id"]] = stem
for bid, stem in fig_stem.items():
    want = "main-fig" if FIGURES[stem][1] == "main" else "app"
    assert B[bid][0] == want, f"{bid} ({stem}): audit says {B[bid][0]}, registry says {FIGURES[stem][1]}"

# ------------------------------------------------------------------ inject annotations (back to front)
ins = []
for b in blocks:
    if b["id"] not in B:
        continue
    cat, sec, note = B[b["id"]]
    lab = f" · {FIGURES[fig_stem[b['id']]][0]}" if b["id"] in fig_stem else ""
    rownotes = ""
    if b["kind"] == "table":
        items = []
        for rw in b["rows"]:
            if rw["id"] in R:
                rc, rs, rn = R[rw["id"]]
                items.append(f'<li><span class="audpill aud-{rc}">{SHORT[rc]}</span> <span class="audid">{rw["id"]}</span> '
                             f'<b>{html.escape(rw["cells"][0][:70])}</b> — {html.escape(rn)}</li>')
                ins.append((rw["first_open_end"], f'<span class="audrow aud-{rc}">{SHORT[rc]}</span>'))
        if items:
            rownotes = '<ul class="audrows">' + "".join(items) + "</ul>"
    box = (f'<div class="aud aud-{cat}" id="aud-{b["id"]}"><span class="audtag">{LABEL[cat]}{lab}</span>'
           f'<span class="audid">{b["id"]}</span><span class="audsecname">{html.escape(sec)}</span> {html.escape(note)}{rownotes}</div>')
    ins.append((b["start"], box))
hc, hs, hn = B["HERO"]
ins.append((src.index('<section id="verdict"'),
            f'<div class="wrap"><div class="aud aud-{hc}" id="aud-HERO"><span class="audtag">{LABEL[hc]}</span>'
            f'<span class="audid">HERO</span><span class="audsecname">{hs}</span> {html.escape(hn)}</div></div>'))
out = src
for off, text in sorted(ins, key=lambda x: -x[0]):
    out = out[:off] + text + out[off:]

# ------------------------------------------------------------------ summary
entries = [(k,) + v for k, v in list(B.items()) + list(R.items())]
cnt = Counter(v[0] for k, v in B.items() if k != "HERO")
rcnt = Counter(v[0] for v in R.values())
by_section = defaultdict(list)
for k, c, sec, n in entries:
    by_section[sec].append((k, c, n))


def sort_key(k):
    return (0, "") if k == "HERO" else (1, k)


FIX = [
    ("Fixed on the page", "The task card text still described two removed figures (the dot plot and the distribution plot); reworded."),
    ("Fixed on the page", "The N3 sentence comparing slot and arrangement read ungrammatically; rewritten."),
    ("Fixed everywhere", "Figures had three naming schemes (old Fig 1–10 / A1–A4, page tags 'Main 1–7', file names with old numbers). Files now have descriptive names with no numbers, and every label (Figure 1–7, A1–A9, Table 1–2) comes from one registry, figure_registry.py."),
    ("Fixed on the page", "Rounding: the position card said the probe removes '17% / 19% / 19%' of the baseline's error on pairs without the last slot; the table values are 17.5 / 19.5 / 18.9 (truncated, not rounded). The text now gives the exact values. A scan of every number triplet in the page text against its section's tables found no other rounding mismatch."),
    ("Fixed in the audit tooling", "The outline extractor listed a cell's plain text before its tagged text, so test and train values could appear swapped in outline.txt; it now keeps document order. The notes were written from the HTML order and were not affected."),
    ("Added after the audit", "The awkwardness result (task card): awkwardness accounts for a modest part of the probe's task edge (overlap share 16% / 25% / 16%; 17% / 25% / 31% cross-model). The originally pre-registered share (36–71%) overstated it because it also counted awkwardness's own predictive value; a dated addendum (PRESPEC_awkwardness_overlap.md) fixed the estimand before the run."),
    ("Added after the audit", "Two K10 task results (task card, exploratory): the probe's task edge is as large on the part of the task effect shared by all rules (21% / 11% / 15%) as on the rule-specific part (22% / 14% / 19%); and the hidden state decodes more awkwardness than the text (R² difference +0.08 / +0.04 / +0.06). Spec pilots/k10_task_extras/PRESPEC_task_extras.md, one logged deviation (penalty grid)."),
    ("Fixed on the page", "Truncation: the failure note called 0.54% / 0.37% / 0.01% the share of test responses hitting the token limit, but that is the share of response × rule checks (prompts with more rules count more and are truncated more often). The share of responses is 0.45% / 0.34% / 0.01%, which the robustness row already gave. Both sentences now come from a saved table (tables/trunc_rates_*.csv). An earlier version of this audit had flagged the robustness row instead; that was wrong."),
    ("Page cosmetics", "The three per-k position tables in card A ('By k, per model') have no model name in their headers; they are Llama, Gemma-2B, Gemma-9B in that order."),
]
exhibits = [(v[0], v[2], v[3], k) for k, v in FIGURES.items() if v[1] == "main"] + \
           [(v[0], v[2], v[3], "—") for v in TABLES.values()]
appfigs = [(v[0], v[2], v[3], k) for k, v in FIGURES.items() if v[1] == "app"]


def sec_html(sec):
    items = sorted(by_section.get(sec, []), key=lambda x: sort_key(x[0]))
    if not items:
        return ""
    li = "".join(f'<li><span class="audpill aud-{c}">{SHORT[c]}</span> {html.escape(n)} '
                 f'<a class="audsmall" href="#aud-{k if k in B else rows[k][0]["id"]}">[{k}]</a></li>' for k, c, n in items)
    return f'<details class="audsec-d" open><summary>{html.escape(sec)} <span class="audsmall">({len(items)})</span></summary><ul>{li}</ul></details>'


def exrow(t):
    return f"<tr><td><b>{t[0]}</b></td><td>{html.escape(t[1])}</td><td>{t[2]}</td><td><code>{t[3]}</code></td></tr>"


summary = f"""<section id="placement"><div class="wrap"><h2>Paper placement audit</h2>
<p class="lede2">Every content block on this page carries a box saying where it belongs in the paper, which section, and exactly what to show or say: <span class="audpill aud-main-fig">MAIN fig</span> <span class="audpill aud-main-tab">MAIN table</span> <span class="audpill aud-main-text">MAIN text</span> (state it in words, no exhibit) <span class="audpill aud-app">APPENDIX</span> <span class="audpill aud-cut">CUT</span> (not in the paper). Table rows whose placement differs from their table carry their own badge. Every number triplet is Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B, and every number in the notes was checked against the page. Labels (Figure 1–7, A1–A9, Table 1–2) are the same on the results page, here and in the figure files' registry.</p>
<div class="audfilter" role="group" aria-label="Show boxes"><button data-f="all" class="on">All boxes</button><button data-f="main">Main only</button><button data-f="app">Appendix only</button><button data-f="cut">Not in paper only</button></div>
<div class="audgrid">
<div><h3>Counts</h3><table class="audcount"><tr><th></th><th>Blocks</th><th>Rows</th></tr>
{''.join(f'<tr><td><span class="audpill aud-{c}">{SHORT[c]}</span></td><td>{cnt.get(c, 0)}</td><td>{rcnt.get(c, 0)}</td></tr>' for c in CATS)}</table></div>
<div><h3>Main-text exhibits, in paper order</h3><div class="scroll"><table class="audex"><tr><th>Label</th><th>Content</th><th>Card</th><th>File stem</th></tr>{''.join(exrow(t) for t in exhibits)}</table></div></div>
</div>
<h3>Appendix figures</h3><div class="scroll"><table class="audex"><tr><th>Label</th><th>Content</th><th>Card</th><th>File stem</th></tr>{''.join(exrow(t) for t in appfigs)}</table></div>
<h3>What to write, by paper section</h3>
{''.join(sec_html(s) for s in SECTIONS if not s.startswith(("Appendix", NIP)))}
<h3>Appendix, by section</h3>
{''.join(sec_html(s).replace(' open>', '>') for s in SECTIONS if s.startswith("Appendix"))}
<h3>Not in the paper</h3>
{sec_html(NIP).replace(' open>', '>')}
<h3>Found and fixed during the audit</h3><ul>{''.join(f'<li><b>{a}.</b> {html.escape(t)}</li>' for a, t in FIX)}</ul>
</div></section>"""

out = out.replace('<section id="verdict"', summary + '<section id="verdict"', 1)
out = re.sub(r"<title>[^<]*</title>", "<title>Paper Placement Audit</title>", out, count=1)
out = out.replace('<a href="#verdict">Verdict</a>', '<a href="#placement">Placement audit</a><a href="#verdict">Verdict</a>', 1)
css = """<style>
.aud{border:1.5px solid;border-radius:8px;padding:8px 12px;margin:14px 0 8px;font-size:13.5px;line-height:1.5}
.audtag{display:inline-block;font-weight:700;font-size:11.5px;letter-spacing:.05em;padding:2px 8px;border-radius:4px;margin-right:8px;color:#fff}
.audid{font:11px ui-monospace,Menlo,monospace;opacity:.6;margin-right:6px}
.audsecname{font-size:11.5px;font-weight:600;margin-right:6px;opacity:.75}.audsecname::after{content:" ·"}
.aud-main-fig{border-color:#1F4E8C;background:#EDF3FB;color:#13233A}.aud-main-fig .audtag,.audpill.aud-main-fig,.audrow.aud-main-fig{background:#1F4E8C;color:#fff}
.aud-main-tab{border-color:#2F6FA8;background:#EEF5FB;color:#13233A}.aud-main-tab .audtag,.audpill.aud-main-tab,.audrow.aud-main-tab{background:#2F6FA8;color:#fff}
.aud-main-text{border-color:#17803D;background:#EDF8F1;color:#123321}.aud-main-text .audtag,.audpill.aud-main-text,.audrow.aud-main-text{background:#17803D;color:#fff}
.aud-app{border-color:#A86A00;background:#FDF5E6;color:#3A2700}.aud-app .audtag,.audpill.aud-app,.audrow.aud-app{background:#A86A00;color:#fff}
.aud-cut{border-color:#8A919C;background:#F2F3F5;color:#30343A;border-style:dashed}.aud-cut .audtag,.audpill.aud-cut,.audrow.aud-cut{background:#6B7280;color:#fff}
.audpill,.audrow{display:inline-block;font-size:10.5px;font-weight:700;letter-spacing:.04em;padding:1px 6px;border-radius:3px;white-space:nowrap}
.audrow{margin-right:6px;vertical-align:1px}.audrows{margin:6px 0 0;padding-left:18px}.audrows li{margin:3px 0}
#placement .lede2{max-width:84ch}#placement h3{margin-top:22px}
.audgrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2.4fr);gap:24px}@media(max-width:760px){.audgrid{grid-template-columns:minmax(0,1fr)}}
.audcount td,.audcount th,.audex td,.audex th{padding:4px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.audsmall{font-size:12px;color:var(--muted)}
.audsec-d{margin:6px 0;border-left:3px solid var(--line);padding-left:10px}.audsec-d summary{cursor:pointer;font-weight:600}.audsec-d li{margin:5px 0;max-width:96ch}
.audfilter{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}.audfilter button{font:inherit;font-size:13px;padding:5px 10px;border-radius:6px;border:1px solid var(--line);background:transparent;color:inherit;cursor:pointer}
.audfilter button.on{background:#1F4E8C;color:#fff;border-color:#1F4E8C}.audfilter button:focus-visible{outline:2px solid #1F4E8C;outline-offset:2px}
body.f-main .aud:not(.aud-main-fig):not(.aud-main-tab):not(.aud-main-text){display:none}
body.f-app .aud:not(.aud-app){display:none}body.f-cut .aud:not(.aud-cut){display:none}
</style>"""
js = """<script>
document.querySelectorAll('.audfilter button').forEach(function(b){b.addEventListener('click',function(){
document.querySelectorAll('.audfilter button').forEach(function(x){x.classList.toggle('on',x===b)});
document.body.classList.remove('f-main','f-app','f-cut');if(b.dataset.f!=='all')document.body.classList.add('f-'+b.dataset.f);});});
</script>"""
i = out.index("</style>") + len("</style>")
out = out[:i] + css + out[i:] + js
(HERE / "index.html").write_text(out)

# ------------------------------------------------------------------ markdown brief
md = ["# Paper placement audit and writing brief (results page, 2026-12-02)", "",
      "Source: the 10-rule ManyIFEval results page (https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH). Every content "
      "block was read and assigned to the main paper (figure, table, or stated in the text), the appendix, or nothing. "
      "Block ids (B001 …, rows B004r02 …) match the annotated page (https://claude.ai/artifact/Mc9owuKyy5ACHRu2ZF4A4Q).", "",
      "Conventions:",
      "- Every number triplet is Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B.",
      "- Test results are on the 22 held-out test pools; 'train' means the 50 training pools (replication).",
      "- pts = percentage points of violation probability.",
      "- Predictors: B1 = S + P, B2 = S + P + R (text baselines); H1 = S + H, H2 = S + R + H (hidden-state probes); "
      "S = structure (k, slot, rule type), P = prompt embedding, R = rule embedding, H = final prompt-token hidden state. "
      "Comparisons #1 B1 → H1 and #2 B2 → H2 are primary, #5 B1 → B1+H and #6 B2 → B2+H secondary.",
      "- Status: pre-specified (fixed before any test outcome was read), exploratory (chosen after unblinding, spec "
      "hashed before the run, replicated on train), descriptive (no test).",
      "- Figure and table labels come from paper_figures_v2/figure_registry.py; files are "
      "paper_figures_v2/outputs/<stem>.pdf. Placement is a proposal; FIGURE_PLAN.md decides.",
      "- Every number in this brief was checked against the results page (verify_numbers.py).", "",
      "## Counts", "", "| | Blocks | Rows |", "|---|---|---|"]
md += [f"| {SHORT[c]} | {cnt.get(c, 0)} | {rcnt.get(c, 0)} |" for c in CATS]
md += ["", "## Main-text exhibits, in paper order", "", "| Label | Content | Card | File stem |", "|---|---|---|---|"]
md += [f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} |" for t in exhibits]
md += ["", "## Appendix figures", "", "| Label | Content | Card | File stem |", "|---|---|---|---|"]
md += [f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} |" for t in appfigs]
md += ["", "## What to write, by paper section", ""]
for s in SECTIONS:
    items = sorted(by_section.get(s, []), key=lambda x: sort_key(x[0]))
    if not items:
        continue
    if s.startswith("Appendix") and "## Appendix, by section" not in md:
        md += ["## Appendix, by section", ""]
    if s == NIP:
        md += ["## Not in the paper", ""]
    else:
        md += [f"### {s}", ""]
    md += [f"- [{SHORT[c]}] {n} ({k})" for k, c, n in items] + [""]
md += ["## Found and fixed during the audit", ""] + [f"- **{a}.** {t}" for a, t in FIX]
(HERE / "PLACEMENT_AUDIT.md").write_text("\n".join(md) + "\n")
print("annotated", len(B), "blocks +", len(R), "rows;", dict(cnt), dict(rcnt))
