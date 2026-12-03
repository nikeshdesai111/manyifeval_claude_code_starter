"""Builds page/index.html: a plain-language guide to the draft difficulty TEST pre-specification, in the K10 results
page's visual style. Spec: results/k10_paper/prespec/DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md (status 2026-12-03).
Every TRAIN number is read from tables/ (copies of the difficulty worktree's dtest tables; see tables/SOURCE.txt).
Run: python build.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
T = HERE / "tables"
V = pd.read_csv(T / "dtest_verdict_train.csv")
D = pd.read_csv(T / "dtest_detail_train.csv")
META = json.loads((T / "dtest_meta_train.json").read_text())
SEL = pd.read_csv(T / "dtest_stacking_selection_train.csv")
PCL = pd.read_csv(T / "confirmation_P_train.csv")
PCO = pd.read_csv(T / "confirmation_P_components_train.csv")
PMETA = json.loads((T / "confirmation_meta_train.json").read_text())
AWD = pd.read_csv(T / "awk_detail_train.csv")
AWL = pd.read_csv(T / "awk_leave_type_out_train.csv")
ROB = pd.read_csv(T / "dtest_robust_train.csv")
ROBM = json.loads((T / "dtest_robust_meta_train.json").read_text())
LOTO = pd.read_csv(T / "dtest_leave_type_out_train.csv")
SEC = pd.read_csv(T / "dsec_train.csv")
GATE = json.loads((T / "reliability_gate.json").read_text())
FLOOR = pd.read_csv(T / "floor_by_type.csv")
GENS = ["llama", "gemma2b", "gemma9b"]
GL = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
GC = {"llama": "L", "gemma2b": "G", "gemma9b": "N"}
e = html.escape

# ------------------------------------------------------------------------------------------- number formatting
SCALE = {"W1": (1, "", 2), "D1": (1, "pts", 1), "D2": (1, "pts", 2), "D3": (1, "pts", 2), "D4": (1e3, "×10⁻³ nats", 1),
         "D5a": (1, "%", 1), "D5b": (1, "%", 1), "D6": (1, "", 2), "D7": (1e3, "×10⁻³ nats", 1)}


def fmt(x, nd=1, sign=True):
    if pd.isna(x):
        return "–"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def pfmt(p):
    if pd.isna(p):
        return "–"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def cell(est, lo, hi, nd):
    cls = "pos" if lo > 0 else ("negv" if hi < 0 else "ns")
    return f'<span class="{cls}">{fmt(est, nd)}</span> <span class="iv">[{fmt(lo, nd)}, {fmt(hi, nd)}]</span>'


def chip(row):
    if row.family == "secondary":
        lab, c = ("interval above 0 (pointwise)", "c-mid") if row.passes_unadjusted else ("secondary · no claim", "c-off")
    elif not row.interpreted:
        lab, c = ("gated · not interpreted", "c-off")
    elif row.passes:
        lab, c = ("passes (Holm)", "c-yes")
    elif row.passes_unadjusted:
        lab, c = ("pointwise only", "c-mid")
    else:
        lab, c = ("no evidence", "c-no")
    return f'<span class="chip {c}">{lab}</span>'


def verdict_table(test):
    m, unit, nd = SCALE[test]
    rows = []
    for g in GENS:
        r = V[(V.generator == g) & (V.test == test)].iloc[0]
        holm = "not in a family" if pd.isna(r.p_holm) else f"Holm {pfmt(r.p_holm)}"
        rows.append(f'<td class=n>{cell(r.est * m, r.lo * m, r.hi * m, nd)}<br><span class="iv">{pfmt(r.p)}; {holm}</span><br>{chip(r)}</td>')
    u = f" ({unit})" if unit else ""
    return (f'<div class="scroll"><table><thead><tr><th>TRAIN, 20 pools, out of fold{u}</th>'
            + "".join(f'<th class=n><span class="{GC[g]}">{GL[g]}</span></th>' for g in GENS)
            + f'</tr></thead><tbody><tr><td><b>{test}</b> main estimate<br><span class="iv">95% jackknife-t interval</span></td>'
            + "".join(rows) + "</tr></tbody></table></div>")


def detail_table(test, rows, mult=1.0, nd=1, unit=""):
    """rows: list of (detail row id, label)."""
    out = []
    for rid, lab in rows:
        tds = []
        for g in GENS:
            x = D[(D.generator == g) & (D.test == test) & (D.row == rid)]
            if not len(x):
                tds.append("<td class=n>–</td>")
                continue
            x = x.iloc[0]
            tds.append(f"<td class=n>{cell(x.est * mult, x.lo * mult, x.hi * mult, nd)}</td>")
        out.append(f"<tr><td>{lab}</td>{''.join(tds)}</tr>")
    u = f" ({unit})" if unit else ""
    return (f'<div class="scroll"><table class="det"><thead><tr><th>Reported beside it{u}</th>'
            + "".join(f'<th class=n>{GL[g]}</th>' for g in GENS) + "</tr></thead><tbody>" + "".join(out) + "</tbody></table></div>")


def vrow(g, t):
    return V[(V.generator == g) & (V.test == t)].iloc[0]


def est(g, t, nd=None):
    m, unit, d = SCALE[t]
    return fmt(vrow(g, t).est * m, nd if nd is not None else d)


def three(t, nd=None):
    return " / ".join(est(g, t, nd) for g in GENS)


# ------------------------------------------------------------------------------------------- page pieces
def card(letter, title, fv, body, label="TRAIN result · out of fold · not the test"):
    f = "".join(f"<div><b>{e(k)}</b>{v}</div>" for k, v in fv)
    return (f'<div class="factor"><div class="fh"><span class="letter">{letter}</span><h3>{title}</h3></div>'
            f'<div class="fv">{f}</div>{body}</div>')


def keybox(label, inner, cls=""):
    return f'<div class="keybox {cls}"><div class="keylabel">{label}</div>{inner}</div>'


def section(sid, eyebrow, title, inner):
    return (f'<section id="{sid}"><div class="wrap"><div class="eyebrow">{eyebrow}</div><h2>{title}</h2>{inner}</div></section>')


CSS = r"""
/* Layout: the K10 results page's system (tokens, sticky section bar, factor cards, key boxes); one reading column. */
:root{--bg:#F4F6F9;--surface:#FFFFFF;--sunk:#EAEEF4;--ink:#172131;--muted:#576377;--line:#D7DDE7;--accent:#1F5FAD;--accent-soft:#E3ECF8;
--viol:#C2410C;--ok:#2E7D57;--gL:#2563EB;--gG:#0E9F8E;--g9:#7C3AED;--pend:#A16207;--pend-soft:#FBF1DC;--key:#dc2626;--key-soft:#fef2f2;
--easy:#2E7D57;--med:#B7791F;--hard:#C2410C;--neg:#B42318;
--display:"Space Grotesk","Segoe UI",system-ui,sans-serif;--body:"Inter",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"JetBrains Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#0E131A;--surface:#161D27;--sunk:#1C2531;--ink:#E3E8EF;--muted:#97A3B6;--line:#2A3544;--accent:#78AEF0;--accent-soft:#1B2B42;--viol:#F2925F;--ok:#6CCB98;--gL:#7DA7F7;--gG:#4FD1C0;--g9:#B79CF7;--pend:#E7B556;--pend-soft:#33291A;--key:#f87171;--key-soft:#3a1717;--easy:#6CCB98;--med:#E7B556;--hard:#F2925F;--neg:#F97066;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0E131A;--surface:#161D27;--sunk:#1C2531;--ink:#E3E8EF;--muted:#97A3B6;--line:#2A3544;--accent:#78AEF0;--accent-soft:#1B2B42;--viol:#F2925F;--ok:#6CCB98;--gL:#7DA7F7;--gG:#4FD1C0;--g9:#B79CF7;--pend:#E7B556;--pend-soft:#33291A;--key:#f87171;--key-soft:#3a1717;--easy:#6CCB98;--med:#E7B556;--hard:#F2925F;--neg:#F97066;color-scheme:dark}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:15px/1.6 var(--body);margin:0}
body::before{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--surface)}
.wrap{max-width:1040px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1,h2,h3{font-family:var(--display);line-height:1.2;text-wrap:balance;margin:0}
h1{font-size:clamp(28px,4.6vw,42px);font-weight:700} h2{font-size:clamp(22px,3vw,28px);font-weight:600} h3{font-size:17px;font-weight:600}
h4{font-family:var(--display);font-size:15px;font-weight:600;margin:6px 0 0}
p{margin:0;max-width:72ch} code{font-family:var(--mono);font-size:.86em}
ul,ol{margin:0;padding-left:20px;max-width:72ch} li+li{margin-top:4px}
.bar{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--surface);border-bottom:1px solid var(--line)}
.bar .wrap{display:flex;gap:6px;overflow-x:auto;padding-block:8px}
.bar a{flex:0 0 auto;text-decoration:none;color:var(--muted);font-size:12.5px;padding:4px 10px;border-radius:999px;border:1px solid var(--line);white-space:nowrap}
.bar a:hover,.bar a:focus-visible{border-color:var(--accent);color:var(--accent);outline:none}
header{padding-block:36px 24px} header .wrap{display:grid;gap:14px}
.eyebrow{font:600 12px/1 var(--body);letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}
.lede{font-size:17px;color:var(--muted)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 14px;min-width:0}
.tile .big{font:700 26px/1.1 var(--display);font-variant-numeric:tabular-nums} .tile .lab{font-size:12.5px;color:var(--muted)}
.L{color:var(--gL)} .G{color:var(--gG)} .N{color:var(--g9)}
section{padding-block:28px;border-top:1px solid var(--line)} section .wrap{display:grid;gap:16px}
.say{background:var(--sunk);border-radius:10px;padding:12px 16px;font-size:14.5px;max-width:none}
.say p+p{margin-top:8px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums;background:var(--surface);border-radius:10px}
th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.04em}
td.n,th.n{text-align:right} td.n{min-width:150px}
table.det td.n{white-space:nowrap}
.iv{color:var(--muted);font-size:.9em} .pos{color:var(--ok);font-weight:600} .negv{color:var(--neg);font-weight:600} .ns{color:var(--ink)}
.note{font-size:13px;color:var(--muted)}
.factor{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:18px;display:grid;gap:14px;min-width:0}
.fh{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}
.letter{font:700 20px/1 var(--display);color:var(--surface);background:var(--accent);border-radius:8px;padding:6px 10px;white-space:nowrap}
.letter.m{background:var(--ok)} .letter.s{background:var(--muted)}
.fv{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.fv>div{background:var(--sunk);border-radius:10px;padding:10px 12px;font-size:13.5px;min-width:0}
.fv b{display:block;font:600 11px/1.3 var(--body);text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:4px}
.keybox{border:2.5px solid var(--key);border-radius:14px;padding:16px;display:grid;gap:12px;position:relative;margin-top:8px;min-width:0}
.keylabel{max-width:calc(100% - 28px);position:absolute;top:-11px;left:14px;background:var(--key);color:var(--surface);font:600 11.5px/1 var(--body);letter-spacing:.05em;text-transform:uppercase;padding:5px 9px;border-radius:6px}
.keybox.blue{border-color:var(--accent)} .keybox.blue .keylabel{background:var(--accent)}
.keybox.pend{border-color:var(--pend);border-style:dashed} .keybox.pend .keylabel{background:var(--pend)}
.pendbox{border:1px dashed var(--pend);background:var(--pend-soft);border-radius:12px;padding:12px 16px;font-size:14px}
.chip{display:inline-block;font:600 11.5px/1 var(--body);padding:4px 8px;border-radius:6px;white-space:nowrap;margin-top:4px}
.c-yes{background:var(--ok);color:var(--surface)} .c-mid{background:var(--pend-soft);color:var(--pend);border:1px solid var(--pend)}
.c-no{border:1px solid var(--line);color:var(--muted)} .c-off{background:var(--sunk);color:var(--muted)}
.st{display:inline-block;font:600 11px/1 var(--body);padding:4px 7px;border-radius:5px;white-space:nowrap}
.st.done{background:var(--accent-soft);color:var(--accent)} .st.wait{background:var(--pend-soft);color:var(--pend)} .st.todo{background:var(--sunk);color:var(--muted)} .st.seal{background:var(--key-soft);color:var(--key)}
.diagram{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px;overflow-x:auto}
.diagram svg{display:block;margin:0 auto;max-width:100%;height:auto}
.diagram figcaption{font-size:12.5px;color:var(--muted);margin-top:8px}
figure{margin:0}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.two>*{min-width:0}
.q{display:grid;grid-template-columns:auto 1fr;gap:6px 12px;align-items:baseline}
.q b{font-family:var(--display);color:var(--accent)}
.steps{display:grid;gap:10px;counter-reset:s}
.stepc{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 14px;display:grid;grid-template-columns:auto 1fr auto;gap:12px;align-items:start}
.stepc .num{font:700 18px/1 var(--display);color:var(--accent);min-width:22px}
.stepc .txt{min-width:0}
@media (max-width:560px){.stepc{grid-template-columns:auto 1fr}.stepc .st{grid-column:2}}
dl.gl{display:grid;grid-template-columns:minmax(150px,220px) 1fr;gap:8px 16px;margin:0}
dl.gl dt{font-weight:600} dl.gl dd{margin:0;color:var(--ink);min-width:0}
@media (max-width:560px){dl.gl{grid-template-columns:1fr} dl.gl dd{margin-bottom:6px}}
details{background:var(--sunk);border-radius:10px;padding:10px 14px;display:grid;gap:10px}
summary{cursor:pointer;font-weight:600;font-size:14px}
summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
footer{padding-block:28px 48px;color:var(--muted);font-size:13px}
.sv-t{font:600 12px var(--body);fill:var(--ink)} .sv-s{font:400 11px var(--body);fill:var(--muted)} .sv-h{font:600 13px var(--display);fill:var(--ink)}
.sv-box{fill:var(--sunk);stroke:var(--line)} .sv-acc{fill:var(--accent-soft);stroke:var(--accent)} .sv-line{stroke:var(--muted);fill:none}
.sv-easy{fill:var(--easy)} .sv-med{fill:var(--med)} .sv-hard{fill:var(--hard)} .sv-w{font:600 10.5px var(--body);fill:var(--surface)}
.sv-zero{stroke:var(--line)} .sv-bar{fill:var(--accent)} .sv-mean{stroke:var(--viol);stroke-width:2;stroke-dasharray:5 3}
@media (prefers-reduced-motion: reduce){*{scroll-behavior:auto}}
html{scroll-behavior:smooth}
"""

# ------------------------------------------------------------------------------------------- diagrams (inline SVG)
SVG_POOL = """<svg viewBox="0 0 900 330" width="900" role="img" aria-label="Anatomy of one pool: one scenario written at 2, 12 and 20 steps; 10 rules at three levels; 2,500 rule lists each shown with all three tasks">
<rect x="10" y="20" width="250" height="290" rx="12" class="sv-acc"/>
<text x="26" y="46" class="sv-h">One pool = one seed scenario</text>
<text x="26" y="66" class="sv-s">e.g. a logistics question with one final answer</text>
<g transform="translate(26,84)">
<rect width="218" height="58" rx="8" class="sv-box"/><text x="12" y="24" class="sv-t">Task s02</text><text x="12" y="44" class="sv-s">the scenario in 2 dependent steps</text>
<rect y="70" width="218" height="58" rx="8" class="sv-box"/><text x="12" y="94" class="sv-t">Task s12</text><text x="12" y="114" class="sv-s">the same scenario in 12 steps</text>
<rect y="140" width="218" height="58" rx="8" class="sv-box"/><text x="12" y="164" class="sv-t">Task s20</text><text x="12" y="184" class="sv-s">the same scenario in 20 steps</text>
</g>
<text x="26" y="300" class="sv-s">same answer; lengths within 8.2%</text>
<text x="270" y="170" class="sv-h">×</text>
<rect x="290" y="20" width="270" height="290" rx="12" class="sv-acc"/>
<text x="306" y="46" class="sv-h">10 rules, one per type</text>
<text x="306" y="66" class="sv-s">types drawn from 12; at most 2 per category</text>
<g transform="translate(306,84)" font-family="Inter,system-ui,sans-serif">
<rect width="114" height="26" rx="6" class="sv-easy"/><text x="10" y="17" class="sv-w">questions · easy</text>
<rect x="124" width="114" height="26" rx="6" class="sv-easy"/><text x="134" y="17" class="sv-w">emoji · easy</text>
<rect y="34" width="114" height="26" rx="6" class="sv-easy"/><text x="10" y="51" class="sv-w">semicolons · easy</text>
<rect x="124" y="34" width="114" height="26" rx="6" class="sv-med"/><text x="134" y="51" class="sv-w">table · medium</text>
<rect y="68" width="114" height="26" rx="6" class="sv-med"/><text x="10" y="85" class="sv-w">P.S. · medium</text>
<rect x="124" y="68" width="114" height="26" rx="6" class="sv-med"/><text x="134" y="85" class="sv-w">unique words · med.</text>
<rect y="102" width="114" height="26" rx="6" class="sv-hard"/><text x="10" y="119" class="sv-w">dividers · hard</text>
<rect x="124" y="102" width="114" height="26" rx="6" class="sv-hard"/><text x="134" y="119" class="sv-w">longest word · hard</text>
<rect y="136" width="114" height="26" rx="6" class="sv-hard"/><text x="10" y="153" class="sv-w">conjunctions · hard</text>
<rect x="124" y="136" width="114" height="26" rx="6" class="sv-hard"/><text x="134" y="153" class="sv-w">parenth. · hard</text>
</g>
<text x="306" y="268" class="sv-s">every pool: 3 easy / 3 medium / 4 hard</text>
<text x="306" y="286" class="sv-s">a type's level changes from pool to pool</text>
<text x="570" y="170" class="sv-h">=</text>
<rect x="590" y="20" width="300" height="290" rx="12" class="sv-acc"/>
<text x="606" y="46" class="sv-h">2,500 ordered rule lists</text>
<text x="606" y="66" class="sv-s">k = 1 … 10 rules: chains, subsets, balanced orders</text>
<text x="606" y="98" class="sv-t">each list is shown with all 3 tasks</text>
<text x="606" y="118" class="sv-s">→ 7,500 prompts per pool</text>
<text x="606" y="150" class="sv-t">× 5 sampled responses × 3 models</text>
<text x="606" y="170" class="sv-s">every rule in every response checked</text>
<text x="606" y="170" class="sv-s"/>
<line x1="606" y1="196" x2="874" y2="196" class="sv-line"/>
<text x="606" y="222" class="sv-t">TRAIN: 20 pools · 150,000 prompts</text>
<text x="606" y="244" class="sv-t">TEST: 12 pools · 90,000 prompts (sealed)</text>
<text x="606" y="266" class="sv-s">+ a 333,000-prompt TEST expansion</text>
<text x="606" y="284" class="sv-s">(used only where the frozen K10 code reads it)</text>
</svg>"""

SVG_CONTRAST = """<svg viewBox="0 0 900 250" width="900" role="img" aria-label="Two kinds of comparison: step level is paired within a pool; rule level compares the same type across pools">
<rect x="10" y="10" width="430" height="230" rx="12" class="sv-box"/>
<text x="26" y="36" class="sv-h">Step level: a perfect pair</text>
<text x="26" y="56" class="sv-s">same pool, same rule list, same target rule; only the task changes</text>
<rect x="26" y="74" width="180" height="52" rx="8" class="sv-acc"/><text x="38" y="96" class="sv-t">s02 task + [A, B, C]</text><text x="38" y="114" class="sv-s">rule B broken 1 of 5</text>
<rect x="244" y="74" width="180" height="52" rx="8" class="sv-acc"/><text x="256" y="96" class="sv-t">s20 task + [A, B, C]</text><text x="256" y="114" class="sv-s">rule B broken 2 of 5</text>
<line x1="208" y1="100" x2="240" y2="100" class="sv-line" marker-end="url(#ar)"/>
<text x="26" y="156" class="sv-t">shift for B = 2/5 − 1/5 = +0.2</text>
<text x="26" y="178" class="sv-s">Every rule list appears with all three tasks, so every rule in every</text>
<text x="26" y="194" class="sv-s">list gives such a pair: 366,200 matched (list, rule) cells on TRAIN</text>
<text x="26" y="216" class="sv-s">per model (s02 vs s20). Used by D2, D3, D5.</text>
<rect x="460" y="10" width="430" height="230" rx="12" class="sv-box"/>
<text x="476" y="36" class="sv-h">Rule level: same type, different pools</text>
<text x="476" y="56" class="sv-s">inside a pool each type appears once, at one level</text>
<rect x="476" y="74" width="180" height="52" rx="8" class="sv-acc"/><text x="488" y="96" class="sv-t">pool 3: emoji · easy</text><text x="488" y="114" class="sv-s">"at least 2 different emoji"</text>
<rect x="694" y="74" width="180" height="52" rx="8" class="sv-acc"/><text x="706" y="96" class="sv-t">pool 9: emoji · hard</text><text x="706" y="114" class="sv-s">"at least 14 different emoji"</text>
<text x="476" y="156" class="sv-t">"hard − easy" inside one pool would compare</text>
<text x="476" y="174" class="sv-t">different types (emoji vs P.S.), so the tests</text>
<text x="476" y="192" class="sv-s">hold the type fixed (type fixed effects) and learn</text>
<text x="476" y="208" class="sv-s">the level effect from the same type in different</text>
<text x="476" y="224" class="sv-s">pools. Used by D1, D3, D7.</text>
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" style="fill:var(--muted)"/></marker></defs>
</svg>"""

# D5: one configuration, four rules; shifts; mean = shared part
_shifts = [0.20, 0.05, 0.10, -0.03]
_mean = sum(_shifts) / 4


def _svg_parts():
    W, x0, base, sc = 900, 70, 150, 400
    out = [f'<svg viewBox="0 0 {W} 260" width="{W}" role="img" aria-label="Splitting the step shifts of one rule list into a shared part and a rule-specific part">',
           f'<line x1="{x0 - 10}" y1="{base}" x2="440" y2="{base}" class="sv-zero"/>',
           f'<text x="{x0 - 50}" y="{base + 4}" class="sv-s">0</text>',
           '<text x="20" y="24" class="sv-h">One rule list, k = 4: the shift s02 → s20 of each rule</text>']
    for i, s in enumerate(_shifts):
        x = x0 + 20 + i * 88
        h = s * sc
        y = base - h if h > 0 else base
        out.append(f'<rect x="{x}" y="{y:.1f}" width="50" height="{abs(h):.1f}" rx="4" class="sv-bar"/>')
        out.append(f'<text x="{x + 8}" y="{base + 22 if h > 0 else base + abs(h) + 16:.0f}" class="sv-t">rule {"ABCD"[i]}</text>')
        out.append(f'<text x="{x + 4}" y="{(y - 6) if h > 0 else (base - 6):.0f}" class="sv-s">{s:+.2f}</text>')
    ym = base - _mean * sc
    out.append(f'<line x1="{x0 + 10}" y1="{ym:.1f}" x2="440" y2="{ym:.1f}" class="sv-mean"/>')
    out.append(f'<text x="{x0 + 10}" y="{ym - 8:.0f}" class="sv-t" style="fill:var(--viol)">mean = {_mean:+.3f}</text>')
    tx = 480
    out += [f'<text x="{tx}" y="60" class="sv-h">Shared part (D5a)</text>',
            f'<text x="{tx}" y="80" class="sv-s">the dashed mean: how much harder the long task is</text>',
            f'<text x="{tx}" y="96" class="sv-s">for every rule in this list ("task difficulty")</text>',
            f'<text x="{tx}" y="136" class="sv-h">Rule-specific part (D5b)</text>',
            f'<text x="{tx}" y="156" class="sv-s">each bar minus the mean: which rules the long task</text>',
            f'<text x="{tx}" y="172" class="sv-s">hurts more than the others ("rule–task fit")</text>',
            f'<text x="{tx}" y="212" class="sv-t">D5 asks, on each part separately: does H2 predict</text>',
            f'<text x="{tx}" y="230" class="sv-t">these numbers better than B2 does?</text>', "</svg>"]
    return "".join(out)


SVG_PARTS = _svg_parts()

SVG_OVERLAP = """<svg viewBox="0 0 900 230" width="900" role="img" aria-label="Overlap share: the probe's edge before and after both predictors are told a variable">
<text x="20" y="26" class="sv-h">Overlap share of a variable Z (designed difficulty for D6; awkwardness for W1)</text>
<text x="20" y="62" class="sv-t">Edge without Z</text><text x="20" y="78" class="sv-s">loss(B2c) − loss(H2c)</text>
<rect x="190" y="50" width="420" height="30" rx="5" class="sv-bar"/>
<text x="620" y="70" class="sv-t">the probe's edge, both recalibrated</text>
<text x="20" y="122" class="sv-t">Edge with Z</text><text x="20" y="138" class="sv-s">loss(B2+Z) − loss(H2+Z)</text>
<rect x="190" y="110" width="250" height="30" rx="5" class="sv-bar" style="opacity:.55"/>
<rect x="440" y="110" width="170" height="30" rx="5" fill="none" style="stroke:var(--viol);stroke-dasharray:5 3"/>
<text x="452" y="130" class="sv-t" style="fill:var(--viol)">shared with Z</text>
<text x="620" y="130" class="sv-t">what is left when both are told Z</text>
<text x="20" y="180" class="sv-t">share = 1 − (edge with Z) ÷ (edge without Z) = 170 ÷ 420 ≈ 0.40 in this drawing</text>
<text x="20" y="202" class="sv-s">Z is added to both predictors, so Z's own predictive value is not counted; only the part of the probe's edge that Z can stand in for.</text>
</svg>"""

SVG_DOUBLE = """<svg viewBox="0 0 900 200" width="900" role="img" aria-label="Double-centring a 3 by 3 table">
<text x="20" y="24" class="sv-h">Double-centring (sections 9.4–9.5): keep only the task × rule part</text>
<g font-family="Inter,system-ui,sans-serif">
<text x="20" y="56" class="sv-s">raw rates</text>
<text x="90" y="56" class="sv-t">rule A</text><text x="150" y="56" class="sv-t">rule B</text><text x="210" y="56" class="sv-t">rule C</text>
<text x="20" y="82" class="sv-t">s02</text><text x="96" y="82" class="sv-t">.20</text><text x="156" y="82" class="sv-t">.40</text><text x="216" y="82" class="sv-t">.30</text>
<text x="20" y="108" class="sv-t">s12</text><text x="96" y="108" class="sv-t">.24</text><text x="156" y="108" class="sv-t">.44</text><text x="216" y="108" class="sv-t">.38</text>
<text x="20" y="134" class="sv-t">s20</text><text x="96" y="134" class="sv-t">.28</text><text x="156" y="134" class="sv-t">.48</text><text x="216" y="134" class="sv-t">.46</text>
<text x="290" y="100" class="sv-h">→</text>
<text x="330" y="56" class="sv-s">minus row mean, minus column mean, plus grand mean</text>
<text x="400" y="82" class="sv-t">+.027</text><text x="460" y="82" class="sv-t">+.027</text><text x="520" y="82" class="sv-t">−.053</text>
<text x="400" y="108" class="sv-t">.000</text><text x="460" y="108" class="sv-t">.000</text><text x="520" y="108" class="sv-t">.000</text>
<text x="400" y="134" class="sv-t">−.027</text><text x="460" y="134" class="sv-t">−.027</text><text x="520" y="134" class="sv-t">+.053</text>
<text x="330" y="82" class="sv-s">s02</text><text x="330" y="108" class="sv-s">s12</text><text x="330" y="134" class="sv-s">s20</text>
</g>
<text x="620" y="70" class="sv-t">What survives: rule C reacts to the</text>
<text x="620" y="88" class="sv-t">long task more than A and B do.</text>
<text x="620" y="116" class="sv-s">Every task average (s20 harder for all)</text>
<text x="620" y="132" class="sv-s">and every rule average (B harder overall)</text>
<text x="620" y="148" class="sv-s">is removed. So difficulty as a main effect</text>
<text x="620" y="164" class="sv-s">cannot explain anything left in this table.</text>
</svg>"""



def ci_cell(est, lo, hi, nd=2, mult=1.0):
    return cell(est * mult, lo * mult, hi * mult, nd)


def confirmation_block():
    rows = []
    for cid in PCL.claim.drop_duplicates():
        tds = []
        for g in GENS:
            x = PCL[(PCL.claim == cid) & (PCL.generator == g)].iloc[0]
            comps = PCO[(PCO.claim == cid) & (PCO.generator == g)]
            if len(comps) > 2:
                body = f'{len(comps)} steps; lowest bound {fmt(comps.lo.min(), 2)}'
            else:
                body = "<br>".join(f'{ci_cell(c.est, c.lo, c.hi, 3)}' for c in comps.itertuples())
            if x.rule == "none":
                tag = '<span class="chip c-off">no prediction</span>'
            elif x.passes_holm in (True, "True"):
                tag = '<span class="chip c-yes">passes (Holm)</span>'
            elif x.passes_unadjusted in (True, "True"):
                tag = '<span class="chip c-mid">pointwise only</span>'
            else:
                tag = '<span class="chip c-no">does not pass</span>'
            tds.append(f'<td class=n>{body}<br>{tag}</td>')
        lab = PCL[PCL.claim == cid].label.iloc[0]
        rows.append(f'<tr><td><b>{e(cid)}</b><br><span class="iv">{e(lab)}</span></td>{"".join(tds)}</tr>')
    allp = [c for c in PCL.claim.unique() if (PCL[PCL.claim == c].passes_holm.astype(str) == "True").sum() == 3]
    return keybox("TRAIN result · out of fold · not the test", f"""<p>The K10 scripts were copied byte for byte and run on the difficulty data (<code>pilots/difficulty_confirm/</code>); the jackknife-t comes from 20 reruns, each leaving one pool out. Holm runs across the whole family of {PMETA['family_size']} claim × model p-values, as the frozen spec asks. "Both intervals above 0" and "all 7 steps above 0" use the largest component p; P9 is an equivalence test; P6 is a point rule outside Holm.</p>
<div class="scroll"><table><thead><tr><th>Claim</th>{''.join(f'<th class=n>{GL[g]}</th>' for g in GENS)}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<div class="say"><b>Reading:</b> {len(allp)} claim rows pass Holm in all three models ({', '.join(allp)}): the last-slot effect, the probe's edge beyond the baseline for position, append and companion contrasts, the rule-specific step effect, order choice, near-independence of failures, arrangement, and R²true for position. The probe's step-swap edge (P3-task, P11-task) is weak, as the step manipulation itself is. Llama's append curve is flat (P5), and Gemma-9B's companion additivity falls below 0.70 (P6).</div>""")


def awk_block():
    def r(var, rid, g):
        return AWD[(AWD.generator == g) & (AWD.variant == var) & (AWD.row == rid)].iloc[0]
    rows = [("W1 overlap share (primary)", "primary", "W1_overlap_share", 2, 1),
            ("Its denominator: probe edge MSE(B2c) − MSE(H2c), ×10⁻³", "primary", "gap_B2c_minus_H2c_x1e3", 3, 1),
            ("W2 correlation of awkwardness with the interaction", "primary", "W2_corr_rA_robs", 3, 1),
            ("W3 awkwardness beyond H2, ×10⁻³", "primary", "W3_W_beyond_H2_x1e3", 3, 1),
            ("W6 share with the other models' awkwardness", "W6_cross", "W1_overlap_share", 2, 1),
            ("W6 share on measurable types only", "W6_measurable", "W1_overlap_share", 2, 1),
            ("9.7 Evaluation 1: awkwardness share", "eval1", "E1_share_W", 2, 1),
            ("9.7 Evaluation 1: difficulty + awkwardness share", "eval1", "E1_share_D+W", 2, 1)]
    body = "".join(f'<tr><td>{lab}</td>{"".join(f"<td class=n>{ci_cell(r(v, rid, g).est, r(v, rid, g).lo, r(v, rid, g).hi, nd)}</td>" for g in GENS)}</tr>' for lab, v, rid, nd, _ in rows)
    gate = "".join(f'<td class=n>{GATE[g]["spearman_brown"]:.2f}; {GATE[g]["nonfloor_train_instances"]} of 200 not at floor</td>' for g in GENS)
    fl = FLOOR[FLOOR.floor_share >= 0.999].groupby("type_id").model.nunique()
    always = ", ".join(sorted(t.replace("_", " ") for t, n in fl.items() if n == 3))
    return keybox("TRAIN result · awkwardness", f"""<div class="scroll"><table><thead><tr><th></th>{''.join(f'<th class=n>{GL[g]}</th>' for g in GENS)}</tr></thead><tbody>
<tr><td>Reliability gate: Spearman–Brown; non-floor instances</td>{gate}</tr>{body}</tbody></table></div>
<p class="note">Types entirely at floor in all three models: {always}. The gate passed everywhere, so W1 is tested in all three models (family E).</p>
<div class="say"><b>Reading:</b> no evidence that awkwardness accounts for part of the probe's edge, in any model or variant. The reason is upstream: on the step × rule interaction, the probe's edge over the baseline (W1's denominator) is itself not distinguishable from 0 here, so there is little edge to explain. Awkwardness does track the interaction slightly (W2 above 0). On Evaluation 1, adding awkwardness to either predictor adds no out-of-fold information.</div>""")


def robust_block():
    def rv(g, var, t):
        x = ROB[(ROB.generator == g) & (ROB.variant == var) & (ROB.test == t)]
        return x.iloc[0] if len(x) else None
    rows = []
    for t in ("D1", "D2", "D3", "D4", "D5a", "D5b", "D7"):
        m, unit, nd = SCALE[t]
        for var, lab in (("baseline", "as estimated"), ("no_truncated", "2,048-token responses removed")):
            tds = []
            for g in GENS:
                x = rv(g, var, t)
                tds.append(f"<td class=n>{ci_cell(x.est, x.lo, x.hi, nd, m) if x is not None else '–'}</td>")
            rows.append(f"<tr><td><b>{t}</b> {lab}</td>{''.join(tds)}</tr>")
    for t in ("D5a", "D5b"):
        rows.append(f"<tr><td><b>{t}</b> k = 2..10</td>{''.join(f'<td class=n>{ci_cell(rv(g, 'k2to10', t).est, rv(g, 'k2to10', t).lo, rv(g, 'k2to10', t).hi, 1)}</td>' for g in GENS)}</tr>")
    rows.append(f"<tr><td><b>D1</b> output length as covariate</td>{''.join(f'<td class=n>{ci_cell(rv(g, 'length_control', 'D1').est, rv(g, 'length_control', 'D1').lo, rv(g, 'length_control', 'D1').hi, 1)}</td>' for g in GENS)}</tr>")
    loto = []
    for t in ("D1", "D3", "D7"):
        m, unit, nd = SCALE[t]
        loto.append(f"<tr><td><b>{t}</b> leave one type out: range</td>" + "".join(
            f"<td class=n>{fmt(LOTO[(LOTO.generator == g) & (LOTO.test == t)].est.min() * m, nd)} to {fmt(LOTO[(LOTO.generator == g) & (LOTO.test == t)].est.max() * m, nd)}</td>" for g in GENS) + "</tr>")
    tr = "; ".join(f"{GL[g]} {ROBM[g]['no_truncated']['responses_removed']:,} responses" for g in GENS)
    sc = "; ".join(f"{GL[g]} {100 * ROBM[g]['solver_cap']['share']:.2f}%" for g in GENS)
    return keybox("TRAIN result · robustness", f"""<div class="scroll"><table><thead><tr><th>Check</th>{''.join(f'<th class=n>{GL[g]}</th>' for g in GENS)}</tr></thead><tbody>{''.join(rows)}{''.join(loto)}</tbody></table></div>
<ul class="note"><li>Truncation removed {tr} (of 750,000 each).</li><li>Gemma's <code>&lt;end_of_turn&gt;</code> cut never fired, so that check equals the baseline.</li>
<li>D3 needs no separate length control: output length belongs to the response, so its step shift is the same for every rule of a rule list and the rule-list fixed effects already absorb it.</li>
<li>Ridge fits that hit the 200-step cap: {sc} (K10: about 0.3%).</li></ul>
<div class="say"><b>Reading:</b> no conclusion changes under any check. Leaving out any one of the 12 rule types never removes the D1 effect, and D3 stays near 0.</div>""")


def secondary_block():
    def r(a, rid, g):
        return SEC[(SEC.generator == g) & (SEC.analysis == a) & (SEC.row == rid)].iloc[0]
    rows = [("D-S1 probe advantage at 20 steps minus at 2 steps (×10⁻³ nats)", "D-S1", "s20_minus_s02_x1e3", 1),
            ("D-S3 hard − easy, observed (pts)", "D-S3", "beta_hard_observed_pts", 1),
            ("D-S3 hard − easy, predicted by B2", "D-S3", "beta_hard_B2_pts", 1),
            ("D-S3 hard − easy, predicted by H2", "D-S3", "beta_hard_H2_pts", 1),
            ("D-S4 step shift, observed (pts)", "D-S4", "mean_shift_obs_pts", 2),
            ("D-S4 step shift, predicted by H2", "D-S4", "mean_shift_H2_pts", 2),
            ("D-S8a crowding k = 10 − k = 1, easy rules (pts)", "D-S8a", "k10_minus_k1_easy_pts", 1),
            ("D-S8a crowding, hard rules (pts)", "D-S8a", "k10_minus_k1_hard_pts", 1),
            ("D-S9 last − middle, easy rules (pts)", "D-S9", "last_minus_middle_easy_pts", 1),
            ("D-S9 last − middle, hard rules (pts)", "D-S9", "last_minus_middle_hard_pts", 1),
            ("D-S11 s12 − s02 (pts)", "D-S11", "s12_minus_s02_pts", 2),
            ("D-S11 s20 − s12 (pts)", "D-S11", "s20_minus_s12_pts", 2)]
    body = "".join(f'<tr><td>{lab}</td>{"".join(f"<td class=n>{ci_cell(r(a, rid, g).est, r(a, rid, g).lo, r(a, rid, g).hi, nd)}</td>" for g in GENS)}</tr>' for lab, a, rid, nd in rows)
    return keybox("TRAIN result · secondary · pointwise", f"""<div class="scroll"><table><thead><tr><th>Analysis</th>{''.join(f'<th class=n>{GL[g]}</th>' for g in GENS)}</tr></thead><tbody>{body}</tbody></table></div>
<p class="note">Not run on TRAIN (each needs extra decoding or a new design): D-S2, D-S5, D-S7, D-S8b, D-S10, D-S15, W8.</p>
<div class="say"><b>Reading:</b> hard rules suffer much more from crowding than easy rules; the baseline predicts a slightly larger hard − easy gap than observed (significant for Llama), the probe less so; and the probe anticipates only part of the small step effect (about half of it for Llama, none for the Gemmas).</div>""", "plain")


# ------------------------------------------------------------------------------------------- content
def build() -> str:
    d6 = {g: vrow(g, "D6") for g in GENS}
    sel = SEL.groupby("variant").agg(recal=("recal_ok", "all"), design=("design_ok", "all"), mean=("mean_nll_stacked", "mean"))
    thr = META["holm_first_rejection_t_on_11df"]

    nav = [("big", "In one minute"), ("data", "The dataset"), ("proc", "Procedure"), ("pred", "Predictors"), ("judge", "How tests are judged"),
           ("p1", "Part I · P1–P12"), ("p2", "Part II · D1–D7"), ("power", "Power"), ("p3", "Part III"), ("p4", "Part IV · awkwardness"),
           ("p5", "Part V · from K10"), ("rob", "Robustness"), ("dec", "Decisions"), ("read", "Reading the results"), ("todo", "Before freezing"),
           ("gloss", "Glossary")]
    parts = []
    parts.append('<title>Difficulty Test Plan</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
                 '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap">\n'
                 f"<style>{CSS}</style>")
    parts.append('<nav class="bar" aria-label="Sections"><div class="wrap">' + "".join(f'<a href="#{i}">{t}</a>' for i, t in nav) + "</div></nav>")
    parts.append(f"""<header><div class="wrap">
<div class="eyebrow">Difficulty dataset · draft TEST pre-specification · explained · status 3 December 2026</div>
<h1>What the difficulty dataset will test, and how</h1>
<p class="lede">A guide to <code>DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md</code>. It explains each test in plain words: what is compared, why, how it is judged, what we will say for each outcome, and what the TRAIN data already show. The spec is a draft: nothing here is frozen, and the 12 TEST pools are sealed.</p>
<div class="tiles">
<div class="tile"><div class="big">32</div><div class="lab">seed scenarios (pools): 20 TRAIN, 12 TEST (sealed)</div></div>
<div class="tile"><div class="big">12 × 3</div><div class="lab">new rule types, each at easy / medium / hard</div></div>
<div class="tile"><div class="big">2 · 12 · 20</div><div class="lab">dependent reasoning steps: the same scenario at three task difficulties</div></div>
<div class="tile"><div class="big">3</div><div class="lab">models: Llama-3.1-8B, Gemma-2-2B, Gemma-2-9B (as K10)</div></div>
</div>
<div class="say"><b>Where things stand (3 Dec, evening).</b> The whole TRAIN run is done: the confirmation tests P1–P12, the difficulty tests D1–D7, awkwardness (W1–W7, with the rule-free responses and the reliability gate), the robustness checks and the secondary analyses. Every result below is TRAIN, out of fold, 20 pools. Four decisions are open (<a href="#dec">Decisions</a>). Then: owner review → freeze with a hash → "go" → TEST.</div>
</div></header>""")

    # ---------------- big picture
    parts.append(section("big", "In one minute", "Why this dataset exists", f"""
<p>K10 found that whether a model breaks a rule depends on where the rule sits, how many rules there are, which other rules are present, and the task. It also found that a probe reading the model's hidden state <b>before it writes anything</b> (H2) predicts which rules will break better than strong text baselines (B2). Most of those findings were exploratory: chosen after K10's test set had been opened.</p>
<div class="two">
<div class="factor"><div class="fh"><span class="letter m">Job 1</span><h3>Confirm K10</h3></div><p>Re-test K10's general claims on new rule types and new tasks, with every test, threshold and pass rule written down before any data are seen (Part I, P1–P12).</p></div>
<div class="factor"><div class="fh"><span class="letter">Job 2</span><h3>Explain with difficulty</h3></div><p>Here, unlike K10, difficulty is designed. Rules come at three levels (easy / medium / hard), and each task comes at three step counts (2 / 12 / 20). That lets us ask whether difficulty drives violations and whether difficulty is what the probe picks up (Part II, D1–D7, and Part IV).</p></div>
</div>
<h3>The six questions</h3>
<div class="q">
<b>Q-A</b><span>Does difficulty change violations? Rule level, step level, and their interaction. <span class="note">D1, D2, D3</span></span>
<b>Q-B</b><span>Is the probe's advantage over the baseline bigger or smaller for hard rules? <span class="note">D7</span></span>
<b>Q-C</b><span>Does the probe's advantage come from knowing the difficulty? If the baseline is told the designed levels, is the probe still better? <span class="note">D4, D6</span></span>
<b>Q-D</b><span>When only the step count changes, does the probe anticipate how each rule's risk moves? Is that in the part shared by all rules, or the rule-specific part? <span class="note">D5a, D5b</span></span>
<b>Q-E</b><span>Can the designed level be read from the hidden state better than from the text? <span class="note">D-S2, secondary</span></span>
<b>Q-F</b><span>Awkwardness: is part of the probe's edge shared with how far a rule is from what the model writes anyway? <span class="note">W1, Part IV</span></span>
</div>
<div class="say"><b>One lesson from K10 shapes the design.</b> K10's task analyses of the probe used the task × rule interaction, which removes every task's average and every rule's average first. Difficulty could not explain anything there by construction. So here every step-level analysis of the probe is run on the raw shift, and separately on its shared part and its rule-specific part (D5).</div>"""))

    # ---------------- dataset
    parts.append(section("data", "Section 2", "The dataset, and how it differs from K10", f"""
<figure class="diagram">{SVG_POOL}<figcaption>Anatomy of one pool. The rule chips are an illustration; real pools draw 10 of the 12 types. Counts are from the build summaries on the difficulty branch.</figcaption></figure>
<div class="scroll"><table><thead><tr><th></th><th>K10</th><th>Difficulty dataset</th></tr></thead><tbody>
<tr><td>Pools</td><td>72: 50 TRAIN / 22 TEST</td><td>32 seed scenarios (8 domains × 4 task types): <b>20 TRAIN / 12 TEST</b></td></tr>
<tr><td>Tasks per pool</td><td>3 different tasks from 3 families</td><td><b>3 versions of one scenario</b> at 2 / 12 / 20 dependent steps; same final answer; lengths within 8.2%</td></tr>
<tr><td>Rules</td><td>15 IFEval types; 10 exact rules per pool</td><td>12 new types, each at easy / medium / hard; 10 rules per pool, one per type; 3 / 3 / 4 rules per level in every pool</td></tr>
<tr><td>Prompt structure</td><td colspan=2>identical: 10 cyclic chains + the full pool, balanced orderings, 2,500 rule lists per task</td></tr>
<tr><td>Models and decoding</td><td colspan=2>identical: 3 models, 5 samples, temperature 0.6, top-p 0.9, 2,048 new tokens</td></tr>
<tr><td>Checking</td><td>official ManyIFEval verifiers</td><td>frozen checkers <code>difficulty-checkers-v1</code></td></tr>
<tr><td>Predictors</td><td colspan=2>identical recipe: B1, B2, H1, H2, B1+H, B2+H (attention removed 2 Dec); folds 5 × 4 pools</td></tr>
</tbody></table></div>
<figure class="diagram">{SVG_CONTRAST}<figcaption>The two manipulations are compared in different ways, and this decides how every test is built.</figcaption></figure>
<div class="say"><p><b>Step strength is weak.</b> In the pre-registered step pilot, 20 − 2 steps raised violations by +3.26 pts [90% CI 1.58, 4.67], below that pilot's own 5-point gate (Llama +6.7, Gemma-9B +3.8, Gemma-2B −1.3; Gemma-2B was at the accuracy floor). So step claims are reported per model and are not required in all three.</p>
<p><b>Few TEST pools.</b> With 12 TEST pools the percentile bootstrap undercovers, so the main interval is the delete-one-pool jackknife-t with 11 degrees of freedom.</p></div>"""))

    # ---------------- procedure
    steps = [("0", "Awkwardness inputs", "Generate 20 rule-free responses per task (no rules in the prompt) for all 96 tasks and score them; evaluate the reliability gate. Reads no outcome.", '<span class="st done">done; gate passed in all 3 models</span>'),
             ("1", "TRAIN first", "Run every analysis on the 20 TRAIN pools with out-of-fold predictions, to check the code and estimate effect sizes. TRAIN may change code, wording and the open decisions; never a test or threshold because of its size or sign without saying so.", '<span class="st done">done 3 Dec</span>'),
             ("2", "Freeze", "Owner approves the spec; it is copied to the difficulty worktree with its sha256; predictors are refitted on all 20 TRAIN pools and frozen.", '<span class="st todo">not yet</span>'),
             ("3", "\"Go\"", "Only then are TEST features decoded, TEST labels checked and TEST analyses run, with no code change between TRAIN and TEST. The code refuses to read TEST until the frozen file and its hash exist.", '<span class="st seal">sealed</span>'),
             ("4", "Report everything", "Every result, whatever its outcome, with TRAIN beside TEST. Any later change is a dated deviation.", '<span class="st todo">after TEST</span>')]
    parts.append(section("proc", "Section 3", "Procedure: TRAIN first, then freeze, then TEST", '<div class="steps">' + "".join(
        f'<div class="stepc"><div class="num">{n}</div><div class="txt"><h4>{t}</h4><p>{x}</p></div>{s}</div>' for n, t, x, s in steps) + "</div>"))

    # ---------------- predictors
    parts.append(section("pred", "Section 4", "The predictors", f"""
<p>Every predictor outputs, for each prompt and each rule in it, a probability that the rule will be broken. All are fitted out of fold on TRAIN: a pool's predictions always come from a model that never saw that pool.</p>
<div class="scroll"><table><thead><tr><th>Name</th><th>What it sees</th><th>Role</th></tr></thead><tbody>
<tr><td><b>S</b></td><td>structure only: k, position, companion counts per type, token counts</td><td>part of every predictor</td></tr>
<tr><td><b>B1</b> = S + P</td><td>+ a frozen text embedding of the whole prompt</td><td>baseline for H1</td></tr>
<tr><td><b>B2</b> = S + P + R</td><td>+ an embedding of the rule's own text</td><td>the main baseline</td></tr>
<tr><td><b>H1</b> = S + H</td><td>the model's hidden state at the last prompt token, instead of the prompt embedding</td><td>probe</td></tr>
<tr><td><b>H2</b> = S + R + H</td><td>hidden state + the rule embedding</td><td>the main probe</td></tr>
<tr><td>B1+H, B2+H</td><td>baseline kept, hidden state added</td><td>secondary comparisons #5, #6</td></tr>
<tr><td>REF_design</td><td>S + the designed step and rule levels</td><td>reference only</td></tr>
<tr><td><b>B2c, H2c</b></td><td>B2 or H2, recalibrated: one logistic regression per model on the predictor's logit</td><td>adds no information; used so that D4 and D6 compare like with like</td></tr>
<tr><td><b>B2+D, H2+D</b></td><td>the same recalibration plus the designed levels (step, rule, and their product: 8 terms)</td><td>"told the difficulty"; D4, D6</td></tr>
<tr><td>B2+W, H2+W</td><td>plus awkwardness</td><td>Part IV</td></tr>
</tbody></table></div>
<p>Primary comparisons: <b>#1 B1 → H1</b> and <b>#2 B2 → H2</b>. Secondary: #5 B1 → B1+H and #6 B2 → B2+H. New: <b>D4 = H2c against B2+D</b>.</p>
{keybox("Changed after TRAIN · owner decision 3 Dec", f'''<p><b>How B2c / H2c / B2+D / H2+D are fitted.</b> The spec first fitted them separately for each rule type. On TRAIN that made predictions <b>worse</b> out of fold than no recalibration at all, in every model: calibration differs from pool to pool, and 16 training pools do not pin down 2–10 coefficients per type. Five variants were compared under a rule fixed in advance (recalibration must not hurt; adding the design must not hurt). The adopted variant fits <b>one model over all rule types</b>, the only one whose recalibration helped in all three models.</p>
<div class="scroll"><table><thead><tr><th>Variant (TRAIN, out of fold)</th><th>Recalibration does not hurt, all 3 models</th><th>Adding the design does not hurt, all 3 models</th><th class=n>Mean NLL</th></tr></thead><tbody>
{"".join(f"<tr><td>{lab}</td><td>{'yes' if sel.loc[v,'recal'] else 'no'}</td><td>{'yes' if sel.loc[v,'design'] else 'no'}</td><td class=n>{sel.loc[v,'mean']:.3f}</td></tr>" for v, lab in [("V0","V0 per type (as first written)"),("V1","V1 per type, slope fixed at 1"),("V2","<b>V2 one model for all types (adopted)</b>"),("V3","V3 per type, shrunk toward no change"),("V4","V4 one model, slope fixed at 1")])}
</tbody></table></div>
<p><b>No variant passed the second condition.</b> Even 8 design terms shared over all types made predictions slightly worse. The rule texts state the level's number ("at least 14 emoji"), so B2 already reads the difficulty. That finding is why D6 became secondary.</p>''', "blue")}"""))

    # ---------------- judging
    parts.append(section("judge", "Section 5", "How a test is judged", f"""
<div class="two">
<div class="factor"><h3>The unit is the pool</h3><p>Outcomes inside a pool share a scenario and a set of rules, so they are not independent. Every interval resamples whole pools. <b>Jackknife-t:</b> recompute the estimate 12 times (TEST) or 20 times (TRAIN), each time leaving one pool out; the spread of those estimates gives a standard error; t = estimate ÷ SE, on 11 (TEST) or 19 (TRAIN) degrees of freedom. The paired pool bootstrap (10,000 draws) is shown beside it.</p></div>
<div class="factor"><h3>Two-sided p, plus a direction</h3><p>Every p-value is two-sided. A directional test passes only if its estimate is in the predicted direction <b>and</b> its Holm-adjusted p &lt; 0.05. Unadjusted, that is the same as "95% interval above 0". D7 has no predicted direction.</p></div>
</div>
<h3>Holm families: how many tests share the 5%</h3>
<div class="scroll"><table><thead><tr><th>Family</th><th>Tests</th><th>Count</th><th>Question</th></tr></thead><tbody>
<tr><td>Confirmation</td><td>P1–P12</td><td>as frozen</td><td>do K10's claims hold here?</td></tr>
<tr><td><b>M</b> manipulation checks</td><td>D1, D2, D3</td><td>3 × 3 models = 9</td><td>does difficulty change behaviour?</td></tr>
<tr><td><b>E</b> the probe and difficulty</td><td>D4, D5a, D5b, D7, W1</td><td>up to 5 × 3 = 15</td><td>does difficulty explain the probe?</td></tr>
<tr><td>Secondary</td><td>D6, D-S1…D-S15, W2–W9</td><td>no correction</td><td>reported, labelled pointwise</td></tr>
</tbody></table></div>
<p class="note">Holm: sort the family's p-values; the smallest must beat 0.05 ÷ (family size), the next 0.05 ÷ (size − 1), and so on, stopping at the first failure. One family of 24 would need t &gt; {thr['single family (24)']:.1f} on 11 df for the first rejection; family M needs {thr['M (9)']:.2f}, family E {thr['E (15, with W1)']:.2f}.</p>
<h3>Gating: some tests only make sense if a manipulation worked</h3>
<ul>
<li>D3, D4, D6 and D7 are <b>interpreted</b> in a model only if D1 passes there (rule difficulty must matter).</li>
<li>D3 and D5 are interpreted only if D2 passes there (step difficulty must matter).</li>
<li>A gated-out test is still computed, reported as "not interpreted", and <b>stays in its Holm family</b>, so the correction does not depend on outcomes.</li>
<li>W1 is <b>tested</b> only if awkwardness passes its reliability gate in that model. The gate uses rule-free responses only, so dropping W1 does not depend on outcomes.</li>
</ul>
<div class="say"><b>Wording.</b> "Confirmed" = passes in all three models; "partly confirmed" = one or two. A result that is not significant is "no evidence of", never "no effect". Statements about where the probe's advantage comes from are about what its predictions carry, not about mechanism.</div>"""))

    # ---------------- Part I
    P = [("P1", "Last rule riskier than the middle rules", "last − middle, k = 3..10", "interval above 0"),
         ("P2", "Probe predicts position shifts beyond baseline, type and risk", "encompassing β of H2 over B2, matched pairs k = 3..7", "interval above 0"),
         ("P3", "Same for averaged position, append, companion, step contrasts", "β of H2 over B2, per factor (4 tests)", "interval above 0"),
         ("P4", "Every added rule raises the others' risk", "middle-slot cost of adding a rule, 3 → 4 … 9 → 10", "all 7 intervals above 0"),
         ("P5", "Append trend direction per model", "linear trend b", "Llama b > 0; Gemma-2B b < 0; Gemma-9B reported"),
         ("P6", "Companion effects mostly additive", "share additive (point)", "≥ 0.70"),
         ("P7", "Step effect is rule-specific", "noise-corrected step × rule interaction RMS", "interval above 0"),
         ("P8", "Ordering by the probe lowers violations, beats the baseline's ordering", "Gain H2; Gain H2 − Gain B2", "both above 0"),
         ("P9", "Failures close to independent within a response", "variance ratio", "90% interval inside [0.90, 1.10]"),
         ("P10", "The other rules' order is a factor the probe predicts", "arrangement RMS; β H2 over B2", "both above 0"),
         ("P11", "Probe explains more noise-free variation than the baseline", "R²true(H2) − R²true(B2), per factor (5)", "above 0"),
         ("P12", "Probe beats the baseline on who breaks which rule", "Evaluation 1 NLL reduction, #2", "above 0")]
    parts.append(section("p1", "Part I · section 6", "Confirmation of K10: P1–P12 (frozen elsewhere, unchanged)", """
<p>These were frozen on 2 December in <code>CONFIRMATION_difficulty_2026-12-02.md</code> (and its amendment). They reuse the K10 code with only the dataset paths changed. "Step" replaces K10's "task family", because the three tasks of a pool are one scenario at three step counts.</p>
<div class="scroll"><table><thead><tr><th>#</th><th>K10 claim re-tested</th><th>Statistic</th><th>Passes if</th></tr></thead><tbody>""" + "".join(
        f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in P) + """</tbody></table></div>
""" + confirmation_block() + """
<p class="note">Secondary, as frozen: S1 (arrangement − slot), S2 (position β with type × level cells), S3 (the unadjusted (hard − easy) × (s20 − s02) interaction; D3 is its type-adjusted version and carries the claim if they disagree), S5 (share of the oracle gain).</p>"""))

    # ---------------- Part II cards
    cards = []
    cards.append(card("D1", "Rule difficulty: is the same rule type broken more often at a harder level?", [
        ("Compared", "Each rule's violation rate in its pool, averaged equally over k, then rule list, then step level: 200 values (20 pools × 10 rules)."),
        ("Held fixed", "Rule type (type fixed effects) and pool (pool fixed effects). So hard emoji is compared with easy emoji from other pools, never with a different type."),
        ("Estimand", "β_hard in a least-squares fit: rate = type effect + pool effect + β_med·[medium] + β_hard·[hard]. In points."),
        ("Passes if", "β_hard > 0 (family M).")],
        keybox("TRAIN result · out of fold · not the test", verdict_table("D1") + detail_table("D1", [("beta_med", "β_med (medium − easy)"), ("trend", "linear trend per level step"), ("k1_beta_hard", "β_hard on k = 1 prompts only (the rule alone)"), ("unadjusted_hard_minus_easy", "unadjusted: hard − easy within pool, different types")], 1, 1, "pts")
               + f'<div class="say"><b>Reading:</b> the rule levels work strongly as a manipulation in every model (+{est("llama","D1")[1:]} / +{est("gemma2b","D1")[1:]} / +{est("gemma9b","D1")[1:]} pts). With only one rule in the prompt the effect is smaller and, for Llama, not detectable: the level matters most when it competes with other rules.</div>')))
    cards.append(card("D2", "Task difficulty: is the same prompt violated more with the 20-step task than the 2-step task?", [
        ("Compared", "Matched pairs: same pool, same ordered rule list, same target rule; only the task's step level differs (s20 vs s02)."),
        ("Weights", "Equal per pool, then k, then (rule list, target) cell. Identical to the existing <code>levels_step_matched.csv</code> row."),
        ("Estimand", "Mean of p(s20) − p(s02), in points."),
        ("Passes if", "> 0 (family M). s12 contrasts are secondary: the pilot was not monotone.")],
        keybox("TRAIN result · out of fold · not the test", verdict_table("D2") + detail_table("D2", [("s20_minus_s02_easy_rules", "easy target rules"), ("s20_minus_s02_medium_rules", "medium target rules"), ("s20_minus_s02_hard_rules", "hard target rules")], 1, 2, "pts")
               + '<div class="say"><b>Reading:</b> the step manipulation works clearly for Llama only, as the pilot warned. Gemma-2B moves in the right direction but does not survive Holm; Gemma-9B shows no step effect. Where D2 fails, D3 and D5 are not interpreted.</div>')))
    cards.append(card("D3", "The planned interaction: does the long task hurt hard rules more than easy rules of the same type?", [
        ("Compared", "The matched step shifts of D2, one per (rule list, target rule)."),
        ("Held fixed", "Rule type, and each (pool, rule list), so only rules shown together in the same prompts are compared."),
        ("Estimand", "β_hard in: shift = type effect + list effect + β_med·[medium] + β_hard·[hard]."),
        ("Passes if", "β_hard > 0 (family M). The pilot pointed this way, unadjusted: easy +0.9, medium +3.7, hard +5.1 pts.")],
        keybox("TRAIN result · out of fold · not the test", verdict_table("D3") + detail_table("D3", [("beta_med", "β_med"), ("trend", "linear trend"), ("unadjusted_S3", "S3: unadjusted hard − easy shift (types differ)")], 1, 2, "pts")
               + '<div class="say"><b>Reading:</b> no evidence on TRAIN in any model, adjusted or not. The pilot\'s pattern came from different types at different levels, which the type-adjusted test removes.</div>')))
    cards.append(card("D4", "Does the probe beat a baseline that is told the difficulty?", [
        ("Compared", "Evaluation 1: for every response and rule, the probability of breaking it, scored by negative log-likelihood (NLL)."),
        ("The two sides", "<b>H2c</b> (probe, recalibrated) against <b>B2+D</b> (baseline, recalibrated, plus the designed step and rule levels). Both are recalibrated the same way, so the only difference is hidden state against designed difficulty."),
        ("Why", "Rule texts state the parameter (for example 100 vs 160 unique words). B2 may already read difficulty. This separates \"the probe knows something\" from \"the probe read the number\"."),
        ("Passes if", "NLL(B2+D) − NLL(H2c) > 0, equal weight per k then pool (family E).")],
        keybox("TRAIN result · out of fold · not the test", verdict_table("D4") + detail_table("D4", [("B2+D_minus_H2+D", "H2+D vs B2+D: the edge when both are told"), ("B2c_minus_H2c", "B2c vs H2c: the edge with recalibration only"), ("B2c_minus_B2+D", "does the design help B2? (> 0 = yes)"), ("H2c_minus_H2+D", "does the design help H2? (> 0 = yes)"), ("B2+D_minus_H2c_response_pooled", "D4 with every response weighted equally")], 1e3, 1, "×10⁻³ nats")
               + f'<div class="say"><b>Reading:</b> the probe beats a baseline told the designed difficulty in all three models. Telling the baseline the levels does not help it (the design rows are at or below 0), because the rule text already carries them. So on TRAIN, D4 is essentially the probe\'s recalibrated edge.</div>')))
    cards.append(card("D5", "Where is the probe's step-level edge: difficulty or fit?", [
        ("Compared", "Matched s20 − s02 shifts, k = 3..10, each split into a shared part (the list's mean shift) and a rule-specific part (each rule's deviation from it)."),
        ("Statistic", "Share of B2's noise-free error that H2 removes: (MSE_B2 − MSE_H2) ÷ (MSE_B2 − noise). The binomial noise of 5 samples is subtracted exactly."),
        ("Noise formulas", "shared part: S_c / J²; rule-specific part: (1 − 2/J)·V + S_c / J², with V each cell's noise and S_c its sum over the J rules of the list."),
        ("Passes if", "D5a (shared) > 0; D5b (rule-specific) > 0 (family E).")],
        f'<figure class="diagram">{SVG_PARTS}<figcaption>Illustration with made-up shifts.</figcaption></figure>'
        + keybox("TRAIN result · out of fold · not the test", verdict_table("D5a") + verdict_table("D5b") + detail_table("D5", [("raw:noise_free_pct", "raw shift, both parts together (%)"), ("shared:dmse_x1e3", "shared part: absolute MSE gain ×10⁻³"), ("rule_specific:dmse_x1e3", "rule-specific part: absolute MSE gain ×10⁻³")], 1, 2)
                 + f'<div class="say"><b>Reading:</b> no evidence in either part. Llama points the right way ({est("llama","D5a")}% and {est("llama","D5b")}%) but with wide intervals; Gemma-9B points the wrong way, and its D2 failed, so it is not interpreted. Noise is about {META["extras"]["llama"]["D5_noise_share"]["raw"]*100:.0f}% of B2\'s squared error on these shifts, so there is little signal left to predict.</div>')))
    d6say = ("<b>Reading:</b> about 0 for Llama and slightly below 0 for both Gemmas. Because the designed levels add no information to either predictor (D4's design rows), a share near or below 0 is estimation noise from the extra terms, not overlap. This is why D6 was moved to secondary on 3 December.")
    cards.append(card("D6", "How much of the probe's edge is designed difficulty? <span class=\"chip c-off\">secondary since 3 Dec</span>", [
        ("Estimand", "Overlap share = 1 − [NLL(B2+D) − NLL(H2+D)] ÷ [NLL(B2c) − NLL(H2c)]."),
        ("Why both sides", "Difficulty is added to both predictors, so only the part of the edge that difficulty shares with the probe is counted, not difficulty's own predictive value (K10 showed the one-sided version overstates)."),
        ("Undefined if", "the denominator is ≤ 0 (no probe edge)."),
        ("Reading rule", "\"most of the edge\" if the estimate ≥ 0.50 and the lower bound > 0; \"a minor part\" if the upper bound < 0.50. Read only if the design adds information to at least one predictor.")],
        f'<figure class="diagram">{SVG_OVERLAP}<figcaption>The overlap share, drawn with made-up bar lengths.</figcaption></figure>'
        + keybox("TRAIN result · secondary · pointwise", verdict_table("D6") + f'<div class="say">{d6say}</div>', "plain")))
    cards.append(card("D7", "Does the probe's advantage differ between hard and easy rules of the same type?", [
        ("Compared", "The per-response NLL reduction of #2, NLL(B2) − NLL(H2), averaged per (pool, rule) like D1."),
        ("Estimand", "β_hard in the D1 fit with this as the outcome: hard − easy difference in the probe's advantage, within type."),
        ("Direction", "None predicted: passes if the two-sided Holm p < 0.05; the direction is reported."),
        ("Passes if", "Holm p < 0.05 (family E).")],
        keybox("TRAIN result · out of fold · not the test", verdict_table("D7") + detail_table("D7", [("beta_med", "β_med"), ("trend", "linear trend"), ("k1_beta_hard", "k = 1 only"), ("unadjusted_hard_minus_easy", "unadjusted pool-level contrast")], 1e3, 1, "×10⁻³ nats")
               + '<div class="say"><b>Reading:</b> for Llama the probe\'s advantage is <b>smaller</b> for hard rules; the Gemmas point the same way without reaching significance. Hard rules are where the baseline\'s rule embedding already says most (the stated number), which would leave the hidden state less to add.</div>')))
    # fix the first card's letter (built generically)
    parts.append(section("p2", "Part II · section 7", "The difficulty tests D1–D7", """
<p>Common rules: main build only (the TEST expansion is not used, so TRAIN and TEST have the same kind of rule lists); the unit is each response × rule outcome; step contrasts use s02 and s20 only; every rule-level estimate holds the rule type fixed, and every jackknife replicate must keep at least 8 types with level variation (on TRAIN: all 12, in every replicate).</p>
<div class="note">Green numbers: interval above 0. Red: interval below 0. Chips give the verdict under the spec's rules, computed on TRAIN with 19 df; on TEST the same rules use 11 df.</div>""" + "".join(cards)))

    # ---------------- power
    rows = []
    for t in ("D4", "D5a", "D5b", "D7", "W1"):
        rows.append("<tr><td><b>" + t + "</b></td>" + "".join(f'<td class=n>{fmt(vrow(g, t).projected_test_t, 1)}</td>' for g in GENS) + "</tr>")
    parts.append(section("power", "Section 16, item 5", "Will family E have the power to pass on 12 TEST pools?", f"""
<p>A rough projection: if TEST shows the same effect as TRAIN, its t will be about TRAIN estimate ÷ (TRAIN SE × √(20/12)), because TEST has 12 pools instead of 20. This informs only how the tests are grouped (open decision 1), never a test's definition.</p>
<div class="scroll"><table><thead><tr><th>Projected TEST t</th>{''.join(f'<th class=n>{GL[g]}</th>' for g in GENS)}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<div class="scroll"><table><thead><tr><th>Option for decision 1</th><th class=n>first Holm cut, |t| on 11 df</th></tr></thead><tbody>
{''.join(f'<tr><td>{e(k)}</td><td class=n>{v:.2f}</td></tr>' for k, v in thr.items())}
</tbody></table></div>
<div class="say"><b>Reading:</b> D4 is near or above every cut. D5a, D5b and D7 are well below them, so in family E they will probably read "no evidence" on TEST, whichever grouping is chosen.</div>"""))

    # ---------------- Part III
    parts.append(section("p3", "Part III · section 8", "Secondary analyses (reported, no correction)", """
<div class="two">
<div class="factor"><h3>Difficulty and the probe</h3><ul>
<li><b>D-S1</b> probe advantage at 20 steps minus at 2 steps.</li>
<li><b>D-S2</b> can the designed level be decoded from the hidden state better than from the text? (Q-E)</li>
<li><b>D-S3</b> does each predictor's predicted risk rise across levels as much as the observed risk?</li>
<li><b>D-S4</b> calibration of predicted step shifts against observed ones.</li>
<li><b>D-S5</b> the D6 share with difficulty measured from outcomes (how hard the model actually found the task or rule) instead of design.</li>
<li><b>D-S6</b> designed difficulty and awkwardness together (9.7).</li>
<li><b>D-S7</b> the D6 share on step shifts and their two parts.</li></ul></div>
<div class="factor"><h3>Difficulty and the K10 factors</h3><ul>
<li><b>D-S8</b> crowding by level: k = 10 − k = 1 by rule level; does adding a hard rule cost the others more than adding an easy one?</li>
<li><b>D-S9</b> last − middle by rule level.</li>
<li><b>D-S10</b> swapping one companion: does a harder incoming companion raise the target's risk?</li>
<li><b>D-S11</b> s12 contrasts, and D3 at s12.</li>
<li><b>D-S12, S14</b> descriptive grids: violation by type × level × step; output length and truncation.</li>
<li><b>D-S13</b> task accuracy is <b>not</b> computed (owner decision): the outcome is rule compliance.</li>
<li><b>D-S15</b> step encompassing β with rule level in the cells.</li></ul></div>
</div>""" + secondary_block()))

    # ---------------- Part IV
    parts.append(section("p4", "Part IV · section 9", "Awkwardness: re-testing a K10 finding", f"""
<p><b>What it is.</b> Awkwardness is how far following a rule is from what the model would write for that task anyway. For example, a rule demanding a markdown table is awkward for a task the model answers in prose. In K10, added to both predictors, it accounted for 16% / 25% / 16% of the probe's edge on the task × rule interaction (exploratory). Here it is re-tested under rules fixed in advance.</p>
<div class="two">
<div class="factor"><h3>9.2 Rule-free responses</h3><p>For each of the 96 tasks and each model: 20 responses to the task text alone, with no rules, same decoding as the main build. 1,920 per model. Generated on Betty, scored on the Mac, before freezing. They read no rule-bearing outcome, so scoring TEST tasks is allowed.</p><p><span class="st done">generated and scored 3 Dec: 1,920 responses per model, none missing</span></p></div>
<div class="factor"><h3>9.3 The measure</h3><p>For each rule-free response and each of the pool's 10 rules, a <b>continuous distance to compliance</b> from the same quantity the checker uses: 0 or below = compliant. Count rules use a log distance, log(n + ½) − log(q + ½), so producing the feature at all matters most; scope rules (dividers, initial letters) use a share. Averaged over 20 responses, z-scored within type with TRAIN constants.</p></div>
</div>
{keybox("Signed off 3 Dec · floor rules", '''<p>For rare features (emoji, P.S., tables, dividers) all 60 rule-free responses of a scenario may show none. The measure is then identical across the scenario's three tasks: it carries no signal about this rule–task fit, and double-centring would copy the other rules' deviations into it.</p>
<ul><li><b>F1</b> A rule instance is <b>at floor</b> if its awkwardness is exactly equal across its pool's three tasks.</li>
<li><b>F2</b> Floor instances get awkwardness residual 0 in every analysis and are left out of the gate's correlation.</li>
<li><b>F3</b> Floor shares are reported per model and type when the responses are scored.</li>
<li><b>F4</b> A type is "measurable" if at most half its TRAIN instances are at floor; used only in a robustness variant.</li></ul>''', "blue")}
<figure class="diagram">{SVG_DOUBLE}<figcaption>Made-up rates. The awkwardness analyses work only on what is left after double-centring within each rule list.</figcaption></figure>
<div class="two">
<div class="factor"><h3>9.5 Reliability gate</h3><p>The three tasks differ only in step count, so their rule-free responses may barely differ. Split each task's 20 responses into even and odd halves, compute double-centred awkwardness on each, correlate (non-floor cells only), step up to 20 responses (Spearman–Brown). <b>Tested only if ≥ 0.70 and at least 60 of 200 TRAIN rule instances are not at floor.</b> Otherwise: "not measurable in this design". (K10, with three different tasks: 0.94–0.97.)</p></div>
<div class="factor"><h3>9.6 The test, W1 (family E)</h3><p>Overlap share on the double-centred residuals: 1 − [MSE(B2+W) − MSE(H2+W)] ÷ [MSE(B2c) − MSE(H2c)], the same form as D6. Passes if the interval is above 0. Secondary: W2 correlation with the interaction; W3 awkwardness's own value; W4 the probe beyond awkwardness; W5 K10's old one-sided form (comparison only); W6 robustness; W7 per type; W8 can the hidden state decode awkwardness?; W9 with difficulty.</p><p class="note">Added 3 Dec: W1's per-type stacking must pass the same check as D4 on TRAIN (stacked no worse than unstacked).</p></div>
</div>
""" + awk_block() + """<div class="say"><b>Reading, fixed now.</b> "Confirms the K10 finding" if W1 passes in at least one model; "confirmed" if in all three. "Most of the edge is not awkwardness" if W1's upper bound is below 0.50. Section 9.7 reports designed difficulty, awkwardness and both together side by side, with no order-dependent "unique" shares: "the named properties together account for X% of the probe's edge; the rest is information not yet named".</div>"""))

    # ---------------- Part V
    parts.append(section("p5", "Part V · section 10", "What carries over from K10", """
<div class="two">
<div class="factor"><h3>Re-run, same code, side by side</h3><ul><li>Violation and all-followed by k, with the independence prediction.</li><li>Factor sizes per type: position, companion, step.</li><li>Slot profile at k = 10 and last − middle by k.</li><li>Predictor NLL and AUROC (K10 Table 2).</li><li>Order choice: gains and share of the oracle.</li></ul></div>
<div class="factor"><h3>Adapted</h3><ul><li>Fixed vs parameterised types → designed rule level.</li><li>Task families → step level.</li><li>Task × rule interaction → the same, plus the shared vs rule-specific split (D5).</li><li>Task encompassing β → with rule level in the cells (D-S15).</li><li>High vs low task-sensitive types → by rule level (D7).</li><li>Companion pairs → additivity share only (P6) and companion level (D-S10).</li><li>Awkwardness → the corrected two-sided share from the start (W1).</li></ul></div>
</div>
<details><summary>Dropped, and why</summary><ul>
<li>Per-type tables for specific K10 types, companion heatmaps: the types are new; type × level cells are too thin.</li>
<li>Within-context permutation tests per type: in K10 every type sat at the minimum p, so they cannot rank types.</li>
<li>Strict-prefix append curve: confounded with position; the subset measure (P4, P5) is primary.</li>
<li>Task-family differences: no families.</li>
<li>"Where the probe wins" subset tables: only to explain a result that differs from K10.</li>
<li>Uncontrolled R²true per factor: P11 already tests it.</li>
<li>Attention predictors and comparisons #3, #4, #7, #8: removed by owner decision.</li></ul></details>"""))

    # ---------------- robustness
    parts.append(section("rob", "Section 11", "Robustness: reported for every primary test", robust_block()))

    # ---------------- decisions
    parts.append(section("dec", "Section 12", "Decisions: settled and open", """
<div class="two">
<div class="factor"><h3>Settled</h3><ul>
<li><b>2 Dec</b> "+D" predictors built by post hoc stacking, no recipe change.</li>
<li><b>2 Dec</b> rule-free generation goes ahead, so W1 stays primary.</li>
<li><b>2 Dec</b> task accuracy is not computed.</li>
<li><b>2 Dec</b> rule-level tests hold type fixed; D4 compares recalibrated predictors on both sides; D5 uses k = 3..10; two-sided p with direction checks; gated tests stay in their family.</li>
<li><b>3 Dec</b> awkwardness distances, floor rules F1–F4, gate ≥ 0.70 with ≥ 60 non-floor instances.</li>
<li><b>3 Dec</b> stacking = one model over all rule types; <b>D6 secondary</b>. Changed because of a TRAIN result, and recorded as such.</li></ul></div>
<div class="factor"><h3>Open, to settle before freezing</h3><ol>
<li><b>Families.</b> Proposed: M (9) and E (up to 15). Alternatives: one family of 24, or E reduced to D4, D5b, W1 with D5a and D7 secondary. Decide from TRAIN effect sizes and the power table, never from TEST.</li>
<li><b>Step level s12:</b> confirm it stays secondary.</li>
<li><b>Directions:</b> confirm D1–D5b and W1 directional, D7 not.</li>
<li><b>W1 stacking (found on TRAIN).</b> The per-type residual stacking is slightly worse than no stacking for Llama (not significant) and better for H2 in both Gemmas. Keep it (K10's construction), or use unstacked residuals for the recalibrated predictors.</li></ol></div>
</div>"""))

    # ---------------- reading results
    tmpl = [("D1", "Within each rule type, the hard version was broken X pts more often than the easy version.", "The designed rule levels did not raise violations within type in model M (X). Rule-difficulty claims in M are not interpreted."),
            ("D2", "The same prompts were violated X pts more often with the 20-step task than with the 2-step task.", "The step manipulation did not raise violations in model M (X). Step claims in M are not interpreted."),
            ("D3", "The longer task raised violations X pts more for hard rules than for easy rules of the same type.", "No evidence that task length hurts hard rules more than easy rules (X)."),
            ("D4", "The probe predicted violations better than a baseline told the designed rule and step levels (X).", "A baseline told the designed difficulty matched the probe (X): the probe's edge in M can be reproduced from the design."),
            ("D5a / D5b", "The probe removed X% of the baseline's noise-free error on the shared part / on which rules the long task hurt most.", "No evidence that the probe anticipates that part of the step effect better than the baseline (X)."),
            ("D6", "Designed difficulty accounts for X of the probe's edge (most / a minor part).", "No evidence that designed difficulty accounts for any of the edge (X); or, if the design adds no information: its share is not defined in a useful sense."),
            ("D7", "The probe's advantage was larger (smaller) for hard rules than for easy rules of the same type (X).", "The probe's advantage did not differ detectably between hard and easy rules (X).")]
    tree = [("A code or data error is found after \"go\"", "Fix it, rerun every affected analysis on TRAIN and TEST with the same code, report both versions, log a dated deviation."),
            ("The awkwardness gate fails in a model", "W1 is not tested there: \"not measurable in this design\". Known before freezing."),
            ("D1 fails in a model", "D3, D4, D6, D7 reported but not interpreted: the rule levels did not work as a manipulation there."),
            ("D2 fails in a model", "D3 and D5 not interpreted; D4 and D6 read as rule-level only. If D2 fails in all three, the step question is unanswered by this design."),
            ("D1 and D2 pass, D4 passes, D6 small", "The probe knows more than the designed difficulty, which is not most of its edge."),
            ("D4 fails", "The probe's edge over B2 can be reproduced from the design: a headline negative result, reported as such."),
            ("A confirmation claim fails", "\"Not confirmed\" with its interval. No replacement analysis."),
            ("TRAIN and TEST disagree in sign", "Both reported; TEST carries the claim."),
            ("Jackknife and bootstrap disagree", "The jackknife-t carries the claim; the disagreement is reported.")]
    parts.append(section("read", "Sections 14–15", "Reading the results: fixed before TEST", """
<p>The sentences are written now, so the results cannot shape the wording. X = estimate [interval], per model.</p>
<div class="scroll"><table><thead><tr><th>Test</th><th>If it passes</th><th>If it fails</th></tr></thead><tbody>""" + "".join(
        f"<tr><td><b>{a}</b></td><td>“{e(b)}”</td><td>“{e(c)}”</td></tr>" for a, b, c in tmpl) + """</tbody></table></div>
<h3>Decision tree after TEST</h3>
<div class="scroll"><table><thead><tr><th>If…</th><th>Then…</th></tr></thead><tbody>""" + "".join(
        f"<tr><td>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in tree) + """</tbody></table></div>
<p class="note">Outputs: <code>dtest_verdict.csv</code> (one row per test × model), one detail table per test, Figure D-A (violation by step level, one line per rule level), Figure D-B (forest of family E per model), Figure D-C (overlap shares of difficulty, awkwardness and both).</p>"""))

    # ---------------- todo
    todo = [("Every module written and tested on synthetic data", '<span class="st done">done: 150 tests pass</span>'),
            ("Full TRAIN run with the verdict table", '<span class="st done">P1–P12, D1–D7, W1–W7, 9.7, robustness</span> <span class="st todo">D-S2, D-S5, D-S7, D-S8b, D-S10, D-S15, W8 not run</span>'),
            ("Awkwardness reliability and the gate", '<span class="st done">passed in all 3 models</span>'),
            ("Diagnostics: types with level variation, dropped lists, solver cap, D6 denominators, stacking check", '<span class="st done">done for D1–D7 (12 types, 0 dropped, all fits converged)</span>'),
            ("Power estimate for family E", '<span class="st done">done</span>'),
            ("Dated change list", '<span class="st done">stacking + D6; D3 length control; W1 stacking flagged (3 Dec)</span>'),
            ("Owner review → freeze → refit on all TRAIN → \"go\"", '<span class="st todo">after the above</span>')]
    parts.append(section("todo", "Section 16", "Before freezing: the TRAIN-first checklist", '<div class="steps">' + "".join(
        f'<div class="stepc"><div class="num">{i}</div><div class="txt"><p>{e(a)}</p></div><div>{b}</div></div>' for i, (a, b) in enumerate(todo, 1)) + "</div>"))

    # ---------------- glossary
    gl = [("Pool", "One seed scenario with its 10 rules and its three step-level tasks. The resampling unit."),
          ("Rule list (configuration)", "An ordered list of k of the pool's rules. Each list appears with all three tasks."),
          ("k", "How many rules are in the prompt (1 to 10)."),
          ("Step level", "s02 / s12 / s20: how many dependent reasoning steps the task takes. The task-difficulty manipulation."),
          ("Rule level", "easy / medium / hard: the same rule type with a harder parameter. The rule-difficulty manipulation."),
          ("Out of fold", "TRAIN predictions for a pool come from a model fitted on the other 4 folds (16 pools), so no pool predicts itself."),
          ("Fixed effects", "A separate constant for each rule type (and pool, or rule list), so comparisons happen within type."),
          ("Jackknife-t", "Leave one pool out at a time; the spread of the estimates gives the standard error; t with (pools − 1) df."),
          ("Holm", "A step-down multiple-testing correction within a family of tests."),
          ("NLL", "Negative log-likelihood: how surprised a predictor is by what happened. Lower is better; differences are in nats."),
          ("Stacking / recalibration", "A small logistic regression fitted on top of a predictor's output, out of fold. Recalibration alone adds no information."),
          ("Noise-free error removed", "(MSE of baseline − MSE of probe) ÷ (MSE of baseline − binomial noise): the share of the explainable error the probe removes."),
          ("Overlap share", "1 − (edge after both predictors are told Z) ÷ (edge before): the part of the probe's edge that Z can stand in for."),
          ("Double-centring", "In a step × rule table, subtract row and column means and add back the grand mean, leaving only the interaction."),
          ("Awkwardness", "How far a rule is from what the model writes for that task without any rules, from rule-free responses."),
          ("Encompassing β", "The weight on H2's predicted shift when B2's is in the same regression: does H2 add anything beyond B2?")]
    parts.append(section("gloss", "Appendix A", "Glossary", '<dl class="gl">' + "".join(f"<dt>{e(a)}</dt><dd>{e(b)}</dd>" for a, b in gl) + "</dl>"))

    parts.append(f"""<footer><div class="wrap"><p>Source: <code>results/k10_paper/prespec/DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md</code> (draft, status 3 Dec 2026), with <code>DRAFT_AWKWARDNESS_DISTANCE_GATE_SIGNOFF_2026-12-03.md</code> and <code>DRAFT_STACKING_CHANGE_2026-12-03.md</code>. TRAIN numbers: <code>tables/dtest_*_train.*</code>, copied from the difficulty worktree (commit 5c0a518), written by <code>src/mife/difficulty/probe/ev/difficulty_tests.py</code>. Built by <code>pilots/difficulty_spec_page/build.py</code>. No TEST pool, label or feature was read.</p></div></footer>""")
    return "\n".join(parts)


if __name__ == "__main__":
    out = HERE / "page" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build())
    print(out, out.stat().st_size)
