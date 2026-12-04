"""Builds the master results page (page/index.html) and CLAIMS.md from experiments.yaml, claims.yaml and the saved tables.
No number is typed here: text placeholders are filled from claims.yaml pointers, charts are drawn from the tables.
  cd ~/Documents/manyifeval_claude_code_starter && .venv/bin/python research_master/build_master.py
Placeholders in page_src.html:  {{t:ID}} value table of a claim   {{v:ID:n}} n-th value, three models, no interval
  {{w:ID}} the claim's defensible wording   {{chart:name}}   {{fig:stem|caption}}   {{tier:X}}   {{inventory}}   {{open}}
"""
import base64, html, re, sys
from pathlib import Path
import pandas as pd
import build_lib as L

HERE = Path(__file__).resolve().parent
E, C = L.load()
CL = {c["id"]: c for c in C}
EX = {e["id"]: e for e in E["experiments"]}
G, NAMES = L.GENS, L.NAMES
SHORT = {"llama": "Llama", "gemma2b": "Gemma-2B", "gemma9b": "Gemma-9B"}
COL = {"text": "#7d8797", "probe": "#0b6e6e", "ref": "#a8551a", "ink": "#1b2430", "mute": "#5c6675", "grid": "#e3e6ea",
       "persistent": "#1f3a5f", "count": "#4f7cac", "slot": "#86bcc4", "companions": "#d9a441", "arrangement": "#c8553d"}
MCOL = {"llama": "#1f3a5f", "gemma2b": "#c8553d", "gemma9b": "#0b6e6e"}
esc = html.escape

def tier_badge(t):
    return f'<span class="tier tier{t}">{esc(E["tiers"][t])}</span>'

def claim_tier(c):
    return EX[c["experiment"]]["tier"]

# ---------------------------------------------------------------- tables
def value_table(cid):
    c = CL[cid]
    rows = []
    for v in c["values"]:
        r = L.resolve(v)
        dp = v.get("dp", 2)
        cells = ""
        for g in G:
            e, lo, hi = r[g]
            ci = f'<span class="ci">[{lo:.{dp}f}, {hi:.{dp}f}]</span>' if lo is not None else ""
            cells += f'<td class="num">{e:.{dp}f} {ci}</td>'
        co = "POST-HOC CORRECTED" in v["label"]
        ho = v["label"].startswith("HELD-OUT") or "(held-out" in v["label"]
        lab = v["label"].replace("HELD-OUT, POST-HOC CORRECTED scaling: ", "").replace("HELD-OUT: ", "")
        rows.append(f"<tr class='{'ho' if ho else ''}'><th scope='row'>{'<span class=hob>held-out</span> ' if v['label'].startswith('HELD-OUT') else ''}{'<span class="hob cob">post-hoc corrected</span> ' if co else ''}{esc(lab)}</th>{cells}</tr>")
    src = sorted({v["file"] for v in c["values"]})
    return (f'<div class="tw"><table class="vt"><thead><tr><th></th>' + "".join(f"<th>{SHORT[g]}</th>" for g in G) + "</tr></thead><tbody>"
            + "".join(rows) + f'</tbody></table></div><p class="src">{cid} · {tier_badge(claim_tier(c))} · source: '
            + ", ".join(f"<code>{esc(s)}</code>" for s in src) + " · brackets are 95% pool-bootstrap intervals</p>")

def inline(cid, n):
    v = CL[cid]["values"][int(n)]
    return L.fmt(v, L.resolve(v), ci=False)

# ---------------------------------------------------------------- charts (inline SVG, one scale per chart)
def svg(w, h, body, label):
    return f'<div class="chart"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg" font-family="Inter, system-ui, sans-serif">{body}</svg></div>'

def forest(rows, series, xlab, label, dp=2, pct=False):
    """rows: [(row label, {series: {gen: (est, lo, hi)}})]; one panel per model, shared x scale."""
    vals = [x for _, d in rows for s in d.values() for t in s.values() for x in t if x is not None] + [0.0]
    lo, hi = min(vals), max(vals)
    import math
    raw = (hi - lo) / 4 or 0.1
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    nt = int(round((hi - lo) / step))
    left, pw, gap, top, rh = 190, 180, 40, 70, 26 if len(series) > 1 else 22
    W = left + 3 * pw + 2 * gap + 24
    H = top + rh * len(rows) + 46
    X = lambda v, p: left + p * (pw + gap) + (v - lo) / (hi - lo) * pw
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"{v:.{dp}f}")
    b = ""
    for p, g in enumerate(G):
        x0 = left + p * (pw + gap)
        b += f'<text x="{x0 + pw / 2}" y="46" text-anchor="middle" font-size="12" font-weight="600" fill="{COL["ink"]}">{SHORT[g]}</text>'
        b += f'<rect x="{x0}" y="{top - 14}" width="{pw}" height="{rh * len(rows) + 8}" fill="#f7f8fa"/>'
        for i in range(nt + 1):
            tv = lo + i * step
            b += f'<line x1="{X(tv, p):.1f}" x2="{X(tv, p):.1f}" y1="{top - 14}" y2="{top + rh * len(rows) - 6}" stroke="{COL["grid"]}" stroke-width="1"/>'
            b += f'<text x="{X(tv, p):.1f}" y="{top + rh * len(rows) + 10}" text-anchor="middle" font-size="10" fill="{COL["mute"]}">{f(tv)}</text>'
        b += f'<line x1="{X(0, p):.1f}" x2="{X(0, p):.1f}" y1="{top - 14}" y2="{top + rh * len(rows) - 6}" stroke="{COL["mute"]}" stroke-width="1"/>'
    for i, (lab, d) in enumerate(rows):
        y = top + i * rh
        b += f'<text x="{left - 10}" y="{y + 4}" text-anchor="end" font-size="11.5" fill="{COL["ink"]}">{esc(lab)}</text>'
        present = [x for x in series if x[0] in d]
        for j, (sn, sc) in enumerate(present):
            yy = y + (j - (len(present) - 1) / 2) * 9
            for p, g in enumerate(G):
                e, l, h = d[sn][g]
                if l is not None:
                    b += f'<line x1="{X(l, p):.1f}" x2="{X(h, p):.1f}" y1="{yy}" y2="{yy}" stroke="{sc}" stroke-width="2" stroke-linecap="round"/>'
                b += f'<circle cx="{X(e, p):.1f}" cy="{yy}" r="4" fill="{sc}"><title>{esc(lab)} · {sn} · {SHORT[g]}: {f(e)}</title></circle>'
    b += f'<text x="{left + (3 * pw + 2 * gap) / 2}" y="{H - 6}" text-anchor="middle" font-size="11" fill="{COL["mute"]}">{esc(xlab)}</text>'
    x = left
    for sn, sc in series:
        b += f'<circle cx="{x + 5}" cy="14" r="4" fill="{sc}"/><text x="{x + 14}" y="18" font-size="11" fill="{COL["ink"]}">{esc(sn)}</text>'
        x += 30 + 7 * len(sn)
    return svg(W, H, b, label)

COMPS5 = [("persistent", "Context-averaged"), ("count", "Count"), ("slot", "Target slot"), ("companions", "Which companions"), ("arrangement", "Arrangement")]

SP = "train"
REG = False  # False: table-augmented pair (primary since 2026-12-04); True: registered pair (chart name suffix "_reg")
def PN(kind, short=False):
    if REG:
        return {"text": "Text (B2)", "probe": "Probe (H2)"}[kind] if short else {"text": "Text baseline (B2), registered", "probe": "Hidden-state probe (H2), registered"}[kind]
    return {"text": "Text + table", "probe": "Probe + table"}[kind] if short else {"text": "Text baseline + table (B2+T)", "probe": "Hidden-state probe + table (H2+T)"}[kind]
def b2file():
    sp = SP.replace("_corrected", "")
    return f"P/explain_b2_{sp}.csv" if REG else f"P/explain_b2_{sp}_tbl.csv"
def gfile():
    if REG:
        return f"P/explain_g_{SP}.csv"
    return f"P/explain_g_{SP.replace('_corrected', '')}_corrected_tbl.csv"

def _b2(g, comp, q):
    d = L.table(b2file())
    d = d[d.support == "all_types"] if "support" in d else d
    return float(d[(d.generator == g) & (d.component == comp) & (d.quantity == q)].est.iloc[0])

def _legend(x0, y, extra=()):
    b, x = "", x0
    for k, nm in COMPS5:
        b += f'<rect x="{x}" y="{y - 10}" width="11" height="11" fill="{COL[k]}"/><text x="{x + 15}" y="{y}" font-size="11" fill="{COL["ink"]}">{nm}</text>'
        x += 24 + 6.6 * len(nm)
    for c, nm in extra:
        b += f'<rect x="{x}" y="{y - 10}" width="11" height="11" fill="{c}" stroke="{COL["grid"]}"/><text x="{x + 15}" y="{y}" font-size="11" fill="{COL["ink"]}">{nm}</text>'
        x += 24 + 6.6 * len(nm)
    return b

def stacked(label):
    """Per model, three bars on ONE denominator (the total real task effect): what the effect consists of, how much of
    each part the probe captures, how much the text baseline captures; the rest of each predictor bar is 'not captured'."""
    left, pw, top, rh, blk = 178, 500, 44, 22, 92
    W, H = left + pw + 64, top + 3 * blk + 26
    b = _legend(left, 16, [("#e9ecef", "Not captured")])
    rows = (("share_of_signal", "Actual task effect"), ("captured_H2_of_total", PN("probe", 1) + " captures"), ("captured_B2_of_total", PN("text", 1) + " captures"))
    for i, g in enumerate(G):
        y0 = top + i * blk
        b += f'<text x="8" y="{y0 + 10}" font-size="12.5" font-weight="600" fill="{COL["ink"]}">{SHORT[g]}</text>'
        for j, (q, nm) in enumerate(rows):
            y = y0 + j * rh
            b += f'<text x="{left - 8}" y="{y + 13}" text-anchor="end" font-size="11" fill="{COL["mute"]}">{nm}</text>'
            b += f'<rect x="{left}" y="{y}" width="{pw}" height="{rh - 5}" fill="#e9ecef"/>'
            x, tot = left, _b2(g, "total", q) if j else 1.0
            for k, cn in COMPS5:
                v = _b2(g, k, q)
                w = max(v, 0) * pw
                b += f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{rh - 5}" fill="{COL[k]}"><title>{SHORT[g]} · {nm} · {cn}: {100 * v:.1f}% of the real task effect</title></rect>'
                if w > 28:
                    b += f'<text x="{x + w / 2:.1f}" y="{y + 12.5}" text-anchor="middle" font-size="10.5" fill="{"#fff" if k in ("persistent", "count", "arrangement") else COL["ink"]}">{100 * v:.0f}%</text>'
                x += w
            if j:
                b += f'<text x="{(x + left + pw) / 2:.1f}" y="{y + 12.5}" text-anchor="middle" font-size="10.5" fill="{COL["mute"]}">{100 * (1 - tot):.0f}% not captured</text>'
            b += f'<text x="{left + pw + 8}" y="{y + 13}" font-size="11.5" font-weight="600" fill="{COL["ink"]}">{100 * tot:.1f}%</text>'
    for t in (0, .25, .5, .75, 1):
        b += f'<text x="{left + t * pw}" y="{H - 8}" text-anchor="middle" font-size="10" fill="{COL["mute"]}">{int(100 * t)}%</text>'
    return svg(W, H, b, label)

def percomp(label):
    """Per part: actual size, amount the probe captures, amount the text captures; all in % of the total real task effect."""
    left, pw, gap, top, rh, grp = 118, 196, 44, 48, 11, 46
    W, H = left + 3 * (pw + gap), top + 5 * grp + 26
    ser = (("share_of_signal", "Actual", "#3b4656"), ("captured_H2_of_total", PN("probe", 1) + " captures", COL["probe"]), ("captured_B2_of_total", PN("text", 1) + " captures", COL["text"]))
    mx = 0.6
    b, x = "", left
    for _, nm, c in ser:
        b += f'<rect x="{x}" y="6" width="11" height="11" fill="{c}"/><text x="{x + 15}" y="16" font-size="11" fill="{COL["ink"]}">{nm}</text>'
        x += 28 + 6.6 * len(nm)
    for p, g in enumerate(G):
        x0 = left + p * (pw + gap)
        b += f'<text x="{x0}" y="38" font-size="12" font-weight="600" fill="{COL["ink"]}">{SHORT[g]}</text>'
        for t in (0, .2, .4, .6):
            xx = x0 + t / mx * pw
            b += f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{top}" y2="{top + 5 * grp - 8}" stroke="{COL["grid"]}"/><text x="{xx:.1f}" y="{H - 8}" text-anchor="middle" font-size="10" fill="{COL["mute"]}">{int(100 * t)}%</text>'
        for i, (k, cn) in enumerate(COMPS5):
            y0 = top + i * grp
            if p == 0:
                b += f'<text x="{left - 10}" y="{y0 + 20}" text-anchor="end" font-size="11.5" fill="{COL["ink"]}">{cn}</text>'
            for j, (q, nm, c) in enumerate(ser):
                v = _b2(g, k, q)
                w = max(v, 0) / mx * pw
                y = y0 + j * (rh + 1)
                b += f'<rect x="{x0}" y="{y}" width="{max(w, 0.8):.1f}" height="{rh}" fill="{c}"><title>{SHORT[g]} · {cn} · {nm}: {100 * v:.1f}%</title></rect>'
                b += f'<text x="{x0 + w + 4:.1f}" y="{y + 9}" font-size="9.5" fill="{COL["mute"]}">{abs(100 * v) if abs(100 * v) < 0.05 else 100 * v:.1f}%</text>'
    return svg(W, H, b, label)

def edgebars(label):
    """Where the probe's ADDITIONAL captured effect sits: shares of (probe captured - text captured)."""
    left, pw, top, rh = 110, 560, 34, 26
    W, H = left + pw + 20, top + 3 * rh + 26
    b = _legend(left, 16)
    for i, g in enumerate(G):
        y, x = top + i * rh, left
        b += f'<text x="{left - 8}" y="{y + 14}" text-anchor="end" font-size="12" font-weight="600" fill="{COL["ink"]}">{SHORT[g]}</text>'
        for k, cn in COMPS5:
            v = _b2(g, k, "share_of_edge")
            w = max(v, 0) * pw
            b += f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{rh - 7}" fill="{COL[k]}"><title>{SHORT[g]} · {cn}: {100 * v:.0f}% of the probe\'s advantage</title></rect>'
            if w > 26:
                b += f'<text x="{x + w / 2:.1f}" y="{y + 13.5}" text-anchor="middle" font-size="10.5" fill="{"#fff" if k in ("persistent", "count", "arrangement") else COL["ink"]}">{100 * v:.0f}%</text>'
            x += w
    for t in (0, .25, .5, .75, 1):
        b += f'<text x="{left + t * pw}" y="{H - 8}" text-anchor="middle" font-size="10" fill="{COL["mute"]}">{int(100 * t)}%</text>'
    return svg(W, H, b, label)

CA_COL, CD_COL = COL["persistent"], "#b9812c"
DEP4 = COMPS5[1:]

def _seg(x, y, w, h, c, title, txt=None, light=True):
    b = f'<rect x="{x:.1f}" y="{y}" width="{max(w, 0):.1f}" height="{h}" fill="{c}"><title>{esc(title)}</title></rect>'
    if txt and w > 30:
        b += f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + 4:.1f}" text-anchor="middle" font-size="10.5" fill="{"#fff" if light else COL["ink"]}">{txt}</text>'
    return b

def coarse(label):
    """Stage 1. Per model, on ONE denominator (the total real task-instruction effect): the effect, what the probe captures
    and what the text captures, each split into context-averaged and context-dependent (= count + slot + companions +
    arrangement); the rest of a predictor bar is not captured. A fourth bar, on its own 100% scale, splits the probe's
    advantage (probe captured minus text captured) the same way."""
    left, pw, top, rh, blk = 196, 480, 44, 22, 118
    W, H = left + pw + 64, top + 3 * blk + 22
    b, x = "", left
    for c, nm in ((CA_COL, "Context-averaged"), (CD_COL, "Context-dependent"), ("#e9ecef", "Not captured")):
        b += f'<rect x="{x}" y="6" width="11" height="11" fill="{c}" stroke="{COL["grid"]}"/><text x="{x + 15}" y="16" font-size="11" fill="{COL["ink"]}">{nm}</text>'
        x += 28 + 6.6 * len(nm)
    rows = (("share_of_signal", "Actual task effect"), ("captured_H2_of_total", PN("probe", 1) + " captures"), ("captured_B2_of_total", PN("text", 1) + " captures"))
    for i, g in enumerate(G):
        y0 = top + i * blk
        b += f'<text x="8" y="{y0 + 12}" font-size="12.5" font-weight="600" fill="{COL["ink"]}">{SHORT[g]}</text>'
        for j, (q, nm) in enumerate(rows):
            y = y0 + j * rh
            ca = _b2(g, "persistent", q)
            cd = sum(_b2(g, k, q) for k, _ in DEP4)
            b += f'<text x="{left - 8}" y="{y + 13}" text-anchor="end" font-size="11" fill="{COL["mute"]}">{nm}</text>'
            b += f'<rect x="{left}" y="{y}" width="{pw}" height="{rh - 5}" fill="#e9ecef"/>'
            b += _seg(left, y, ca * pw, rh - 5, CA_COL, f"{SHORT[g]} · {nm} · context-averaged: {100 * ca:.1f}% of the real task effect", f"{100 * ca:.0f}%")
            b += _seg(left + max(ca, 0) * pw, y, cd * pw, rh - 5, CD_COL, f"{SHORT[g]} · {nm} · context-dependent: {100 * cd:.1f}% of the real task effect", f"{100 * cd:.0f}%")
            if j:
                xx = left + (max(ca, 0) + max(cd, 0)) * pw
                b += f'<text x="{(xx + left + pw) / 2:.1f}" y="{y + 12.5}" text-anchor="middle" font-size="10.5" fill="{COL["mute"]}">{100 * (1 - ca - cd):.0f}% not captured</text>'
                b += f'<text x="{left + pw + 8}" y="{y + 13}" font-size="11.5" font-weight="600" fill="{COL["ink"]}">{100 * (ca + cd):.1f}%</text>'
        y = y0 + 3 * rh + 6
        ea = _b2(g, "persistent", "share_of_edge")
        b += f'<text x="{left - 8}" y="{y + 13}" text-anchor="end" font-size="11" fill="{COL["ink"]}">Probe\'s advantage (own 100%)</text>'
        b += _seg(left, y, ea * pw, rh - 5, CA_COL, f"{SHORT[g]} · context-averaged share of the probe's advantage: {100 * ea:.0f}%", f"{100 * ea:.0f}%")
        b += _seg(left + ea * pw, y, (1 - ea) * pw, rh - 5, CD_COL, f"{SHORT[g]} · context-dependent share of the probe's advantage: {100 * (1 - ea):.0f}%", f"{100 * (1 - ea):.0f}%")
        b += f'<line x1="{left}" x2="{left + pw}" y1="{y - 4}" y2="{y - 4}" stroke="{COL["grid"]}" stroke-dasharray="3 3"/>'
    for t in (0, .25, .5, .75, 1):
        b += f'<text x="{left + t * pw}" y="{H - 6}" text-anchor="middle" font-size="10" fill="{COL["mute"]}">{int(100 * t)}%</text>'
    return svg(W, H, b, label)

def drill(label):
    """Stage 2. Within the context-dependent modulation only: which contextual dimension it comes from. Two bars per model,
    each rescaled to 100% of its own context-dependent part: the real effect, and the probe's advantage."""
    left, pw, top, rh, blk = 196, 480, 52, 22, 78
    W, H = left + pw + 110, top + 3 * blk + 10
    b, x = "", left
    for k, nm in DEP4:
        b += f'<rect x="{x}" y="6" width="11" height="11" fill="{COL[k]}"/><text x="{x + 15}" y="16" font-size="11" fill="{COL["ink"]}">{nm}</text>'
        x += 28 + 6.6 * len(nm)
    for i, g in enumerate(G):
        y0 = top + i * blk
        b += f'<text x="8" y="{y0 - 6}" font-size="12.5" font-weight="600" fill="{COL["ink"]}">{SHORT[g]}</text>'
        for j, (q, nm) in enumerate((("share_of_signal", "Actual effect"), ("share_of_edge", "Probe's advantage"))):
            y = y0 + j * rh
            v = {k: max(_b2(g, k, q), 0) for k, _ in DEP4}
            tot = sum(v.values())
            b += f'<text x="{left - 8}" y="{y + 13}" text-anchor="end" font-size="11" fill="{COL["mute"]}">{nm}</text>'
            xx = left
            for k, cn in DEP4:
                w = v[k] / tot * pw
                b += _seg(xx, y, w, rh - 5, COL[k], f"{SHORT[g]} · {nm} · {cn}: {100 * v[k] / tot:.0f}% of the context-dependent part ({100 * _b2(g, k, q):.1f}% of the whole)", f"{100 * v[k] / tot:.0f}%", light=k in ("count", "arrangement"))
                xx += w
            b += f'<text x="{left + pw + 8}" y="{y + 13}" font-size="10.5" fill="{COL["mute"]}">{100 * sum(_b2(g, k, q) for k, _ in DEP4):.0f}% of the whole</text>'
    for t in (0, .25, .5, .75, 1):
        b += f'<text x="{left + t * pw}" y="{H - 6}" text-anchor="middle" font-size="10" fill="{COL["mute"]}">{int(100 * t)}%</text>'
    return svg(W, H, b, label)

def lines(series, xs, ylab, xlab, label, ymin=None, ymax=None, band=None):
    """series: {gen: [values]}; band: {gen: ([lo], [hi])}."""
    vals = [v for s in series.values() for v in s] + ([x for lo, hi in band.values() for x in lo + hi] if band else [])
    lo = min(vals) if ymin is None else ymin
    hi = max(vals) if ymax is None else ymax
    left, top, pw, ph = 54, 30, 470, 200
    W, H = left + pw + 110, top + ph + 44
    X = lambda i: left + i / (len(xs) - 1) * pw
    Y = lambda v: top + ph - (v - lo) / (hi - lo) * ph
    b = ""
    for i in range(5):
        tv = lo + i * (hi - lo) / 4
        b += f'<line x1="{left}" x2="{left + pw}" y1="{Y(tv):.1f}" y2="{Y(tv):.1f}" stroke="{COL["grid"]}"/><text x="{left - 6}" y="{Y(tv) + 3:.1f}" text-anchor="end" font-size="10" fill="{COL["mute"]}">{tv:.2f}</text>'
    for i, xv in enumerate(xs):
        b += f'<text x="{X(i):.1f}" y="{top + ph + 14}" text-anchor="middle" font-size="10" fill="{COL["mute"]}">{xv}</text>'
    for g in G:
        if band:
            l, h = band[g]
            pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(h)) + " " + " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in reversed(list(enumerate(l))))
            b += f'<polygon points="{pts}" fill="{MCOL[g]}" fill-opacity="0.12"/>'
        s = series[g]
        b += f'<polyline fill="none" stroke="{MCOL[g]}" stroke-width="2" points="' + " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(s)) + '"/>'
        for i, v in enumerate(s):
            b += f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3" fill="{MCOL[g]}"><title>{SHORT[g]}, {xlab} {xs[i]}: {v:.2f}</title></circle>'
    ends = sorted(G, key=lambda g: series[g][-1])
    yy = None
    for g in ends[::-1]:
        y = Y(series[g][-1]) + 4
        y = y if yy is None or y - yy > 12 else yy + 12
        yy = y
        b += f'<text x="{left + pw + 8}" y="{y:.1f}" font-size="11" font-weight="600" fill="{MCOL[g]}">{SHORT[g]}</text>'
    b += f'<text x="{left + pw / 2}" y="{H - 6}" text-anchor="middle" font-size="11" fill="{COL["mute"]}">{esc(xlab)}</text>'
    b += f'<text x="{left - 44}" y="16" font-size="11" fill="{COL["mute"]}">{esc(ylab)}</text>'
    return svg(W, H, b, label)

def R(file, **where):
    return L.resolve({"file": file, "where": where})

def clip(r, lo=-0.6, hi=1.6):
    return {g: tuple(None if x is None else min(max(x, lo), hi) for x in t) for g, t in r.items()}

def chart(name):
    global SP, REG
    if name.endswith("_reg"):
        REG = True
        try:
            return chart(name[:-4])
        finally:
            REG = False
    if name.endswith("_corrected"):
        SP = "test_corrected"
        try:
            return chart(name[:-10]).replace("(TRAIN)", "(held-out pools; POST-HOC CORRECTED scaling)")
        finally:
            SP = "train"
    if name.endswith("_test"):
        SP = "test"
        try:
            return chart(name[:-5]).replace("(TRAIN)", "(held-out pools; coefficients from TRAIN)")
        finally:
            SP = "train"
    sp_ = SP.replace("_corrected", "")
    B2, GT, B1 = b2file(), gfile(), (f"P/explain_b1_{sp_}.csv" if REG else f"P/explain_b1_{sp_}_tbl.csv")
    TP = [(PN("text"), COL["text"]), (PN("probe"), COL["probe"])]
    ENC = ("P/encompassing_test.csv", "r2true_within_B2", "r2true_within_H2") if REG else ("P/explain_e1_test.csv", "r2true_within_B2+T", "r2true_within_H2+T")
    if name == "allfollowed":
        d = L.table("RT/failure_by_k.csv")
        d = d[d.quantity == "all_rules_followed"]
        return lines({g: list(d[d.generator == g].sort_values("k").pct) for g in G}, list(range(1, 11)), "responses following every instruction (%)",
                     "instructions in the prompt", "All-followed rate by instruction count", ymin=0, ymax=100)
    if name == "encompassing":
        rows = [(nm, {TP[0][0]: R(ENC[0], factor=f, control="type_risk", quantity=ENC[1]),
                      TP[1][0]: R(ENC[0], factor=f, control="type_risk", quantity=ENC[2])})
                for f, nm in (("position", "Position"), ("append", "Appending"), ("companion", "Companions"), ("task", "Task"))]
        return forest(rows, TP, "share of the noise-free shift explained, same type and same text-predicted risk (TEST)", "Encompassing shares by factor", pct=True)
    if name == "coarse":
        return coarse("Stage 1: context-averaged and context-dependent parts of the task effect, and how much of each the predictors capture")
    if name == "drill":
        return drill("Stage 2: what the context-dependent modulation consists of")
    if name == "split":
        return stacked("What the task effect consists of and how much of each part each predictor captures")
    if name == "percomp":
        return percomp("Actual size and captured amount of each part, per model")
    if name == "edge":
        return edgebars("Where the probe's additional captured effect sits")
    if name == "captured":
        rows = [(nm, {TP[0][0]: R(B2, support="all_types", component=k, quantity="captured_B2"), TP[1][0]: R(B2, support="all_types", component=k, quantity="captured_H2")})
                for k, nm in (("persistent", "Context-averaged"), ("count", "Count"), ("slot", "Target slot"), ("companions", "Which companions"), ("arrangement", "Arrangement"))]
        return forest(rows, TP, "share of each part of the real task effect that the predictor captures (TRAIN)", "Captured share by component", pct=True)
    if name == "blocks":
        A, Bq, J = ("Natural-response property (pre-generation)", COL["persistent"]), ("Generation-assisted reference", COL["ref"]), ("All four jointly", COL["ink"])
        g = lambda b: clip(R(GT, component="persistent", block=b, quantity="share_of_edge"))
        rows = [("Natural response length", {A[0]: g("L")}), ("Natural response organisation", {A[0]: g("F")}),
                ("Natural propensity", {A[0]: g("N")}), ("Single-instruction compliance", {Bq[0]: g("S")}), ("All four jointly", {J[0]: g("L+F+N+S")})]
        return forest(rows, [A, Bq, J], "share of the context-averaged edge that disappears when both predictors are given the property (TRAIN)", "Four properties and their joint overlap with the context-averaged edge", pct=True)
    if name == "increments":
        A, Bq = ("Natural-response property (pre-generation)", COL["persistent"]), ("Generation-assisted reference", COL["ref"])
        g = lambda b: clip(R(GT, component="persistent", block=b, quantity="share_of_edge_increment"))
        rows = [("Length", {A[0]: g("L_beyond_other_three")}), ("Organisation", {A[0]: g("F_beyond_other_three")}),
                ("Natural propensity", {A[0]: g("N_beyond_other_three")}), ("Single-instruction compliance", {Bq[0]: g("S_beyond_other_three")})]
        return forest(rows, [A, Bq], "additional share of the context-averaged edge removed when the property is added to the other three (TRAIN)", "Incremental overlap of each property beyond the other three", pct=True)
    if name == "interactions":
        rows = [(nm, {TP[0][0]: R(B1, factor=f, quantity="r2true_within_B2"), TP[1][0]: R(B1, factor=f, quantity="r2true_within_H2")})
                for f, nm in (("position", "Position x task"), ("append", "Appending x task"), ("companion", "Companions x task"))]
        return forest(rows, TP, "share of the task-dependent part of the shift explained (TRAIN)", "Task-by-factor interactions", pct=True)
    if name == "stepwise":
        TR, HO = ("Training pools", COL["persistent"]), ("Held-out pools (post-hoc corrected scaling)", COL["ref"])
        gt, gh = "P/explain_g_train_corrected_tbl.csv", "P/explain_g_test_corrected_tbl.csv"
        r = lambda f, b, q: clip(R(f, component="persistent", block=b, quantity=q))
        rows = [(nm, {TR[0]: r(gt, b, q), HO[0]: r(gh, b, q)}) for nm, b, q in
                (("Three natural, jointly", "L+F+N", "share_of_edge"), ("Single-instruction increment", "S_beyond_other_three", "share_of_edge_increment"),
                 ("All four jointly", "L+F+N+S", "share_of_edge"))]
        return forest(rows, [TR, HO], "share of the context-averaged advantage removed when both predictors are given the properties", "Natural tendencies jointly, then single-instruction compliance beyond them", pct=True)
    if name in ("gains", "gains_test"):
        f = "P/explain_g_test_corrected_tbl.csv" if name.endswith("_test") else "P/explain_g_train_corrected_tbl.csv"
        rows = [(nm, {TP[0][0]: R(f, component="persistent", block=b, quantity="gain_B2_x1e3"), TP[1][0]: R(f, component="persistent", block=b, quantity="gain_H2_x1e3")})
                for nm, b in (("Three natural, jointly", "L+F+N"), ("Single-instruction alone", "S"), ("All four jointly", "L+F+N+S"))]
        return forest(rows, TP, "each predictor's own improvement when given the properties (noise-corrected squared error x1e3; " + ("held-out pools)" if name.endswith("_test") else "training pools)"),
                      "Each predictor's own gain from the properties")
    if name == "adapt":
        A, Bq, J = ("Natural tendency", COL["persistent"]), ("Instruction-conditioned (generation-assisted)", COL["ref"]), ("Joint", COL["ink"])
        f = "P/explain_g_train_corrected_tbl_adapt05.csv"
        r = lambda b, q="share_of_edge": clip(R(f, component="persistent", block=b, quantity=q))
        rows = [("Natural response length", {A[0]: r("L")}), ("Natural response organisation", {A[0]: r("F")}), ("Natural propensity", {A[0]: r("N")}),
                ("Single-instruction compliance", {Bq[0]: r("S")}), ("Three natural, jointly", {J[0]: r("L+F+N")}),
                ("Single-instruction increment", {Bq[0]: r("S_beyond_other_three", "share_of_edge_increment")}), ("All four jointly", {J[0]: r("L+F+N+S")})]
        return forest(rows, [A, Bq, J], "share of the advantage INSIDE the adaptation-required subset that is removed (training pools)", "Four properties on the adaptation-required subset", pct=True)
    if name == "adaptlevel":
        f = "P/explain_adapt_where_bins_train_tbl.csv"
        S1 = ("Advantage per unit of task effect", COL["probe"])
        rows = [(nm, {S1[0]: clip(R(f, by="level", bin=b, quantity="edge_per_signal"), -0.2, 0.8)}) for nm, b in
                (("Adapts fully", "adapts fully"), ("Adapts mostly", "adapts mostly"), ("Partial", "partial"), ("Mostly fails", "mostly fails"))]
        return forest(rows, [S1], "probe's advantage divided by the size of the task effect, by single-instruction adaptation level (training pools)", "Advantage per unit of task effect by adaptation level")
    if name == "rho":
        d = L.table("P/explain_g6_support_train.csv")
        d = d[(d.scope == "ALL") & (d.k.astype(str) != "1")]
        ks = list(range(2, 11))
        get = lambda g, c: [float(d[(d.model == g) & (d.k.astype(str) == str(k))][c].iloc[0]) for k in ks]
        return lines({g: get(g, "rho_k1") for g in G}, ks, "correlation with the single-instruction pattern", "instructions in the list",
                     "Correlation of the task pattern with the single-instruction pattern", ymin=0, ymax=1, band={g: (get(g, "rho_lo"), get(g, "rho_hi")) for g in G})
    if name == "decoding":
        T2 = "P/explain_t2_train.csv"
        TT = [("Task text embedding", COL["text"]), ("Task-only hidden state", COL["probe"])]
        def r(scope, target, pred):
            return L.resolve({"file": T2, "where": {"scope": scope, "q": 10, "target": target, "predictor": pred}, "cols": ["r2", "lo", "hi"]})
        rows = [(nm, {TT[0][0]: r(sc, t, "PT"), TT[1][0]: r(sc, t, "HT")}) for sc, t, nm in
                (("across_tasks", "L", "Length"), ("across_tasks", "F1", "Opens with a heading"), ("across_tasks", "F2", "List share"),
                 ("across_tasks", "F3", "Sentence length"), ("within_instruction", "N|ALL", "Propensity (all types)"))]
        return forest(rows, TT, "held-out R2 for a property of the natural, instruction-free answer (TRAIN tasks)", "Decoding natural-response properties")
    raise KeyError(name)

def fig(arg):
    stem, _, cap = arg.partition("|")
    p = L.ROOT / "pilots/results_page_v2/page/figures/v36" / f"{stem}.png"
    b = base64.b64encode(p.read_bytes()).decode()
    return f'<figure class="pfig"><img alt="{esc(cap)}" src="data:image/png;base64,{b}"><figcaption>{esc(cap)} <span class="src">Existing paper figure <code>{stem}.png</code>, TEST pools; any predictor shown is the registered pair (B2, H2), not the table-augmented pair; uses the paper wording "rule" for "instruction".</span></figcaption></figure>'

def inventory():
    names = {0: "The failure", 1: "RQ1 Prediction", 2: "RQ2 Four factors", 3: "RQ3 Task", 4: "RQ4 Representation", 5: "RQ5 Difficulty dataset"}
    rows = ""
    for e in E["experiments"]:
        rows += (f'<tr><td>{names[e["rq"]]}</td><th scope="row">{esc(e["name"])}<div class="q">{esc(e["question"])}</div></th><td><span class="st st-{e["status"]}">{e["status"]}</span></td>'
                 f'<td>{tier_badge(e["tier"])}</td><td><code>{esc(e["script"])}</code>' + (f'<div class="q">{esc(e["note"])}</div>' if e.get("note") else "") + "</td></tr>")
    return '<div class="tw"><table class="inv"><thead><tr><th>Question</th><th>Experiment</th><th>Status</th><th>Evidence</th><th>Code and notes</th></tr></thead><tbody>' + rows + "</tbody></table></div>"

def open_items():
    out = ""
    for c in C:
        if c["evidence"] in ("inconclusive", "unsupported", "partial"):
            out += f'<li><b>{c["id"]} ({c["evidence"]}).</b> {esc(c["claim"])} <span class="q">{esc(c.get("limits", ""))}</span></li>'
    return "<ul>" + out + "</ul>"

def audit():
    p = L.path("P/explain_audit_modes_train.csv")
    if not p.exists():
        return '<p class="note">The wider failure-mode audit (bullets, quotation, title; every failing TRAIN response classified by fixed text rules) is still running. This block fills in on the next build.</p>'
    d = pd.read_csv(p)
    if set(d.model) != set(G):
        return '<p class="note">The wider failure-mode audit (bullets, quotation, title; every failing TRAIN response classified by fixed text rules) is still running for some models. This block fills in when all three are done.</p>'
    d = d[d.band == "k5_10"].copy()
    d["m"] = d["mode"].str.replace("_", " ") + d["sub"].fillna("").map(lambda s: f" ({s})" if s else "")
    out = ""
    for ty in ("quotation", "title", "bullets"):
        x = d[d.type == ty].pivot_table(index="m", columns="model", values="share_of_failures", aggfunc="sum").reindex(columns=G).fillna(0)
        x = x.loc[x.max(axis=1).sort_values(ascending=False).index]
        fr = d[d.type == ty].drop_duplicates("model").set_index("model").fail_rate.reindex(G)
        rows = "".join(f"<tr><th scope='row'>{esc(i)}</th>" + "".join(f'<td class="num">{100 * v:.0f}%</td>' for v in r) + "</tr>" for i, r in x.iterrows() if r.max() >= 0.02)
        out += (f'<div class="tw"><table class="vt"><thead><tr><th>{ty}: how failures happen, lists of 5-10 instructions</th>' + "".join(f"<th>{SHORT[g]}</th>" for g in G)
                + "</tr></thead><tbody><tr><th scope='row'><i>violation rate</i></th>" + "".join(f'<td class="num"><i>{100 * v:.0f}%</i></td>' for v in fr) + "</tr>" + rows + "</tbody></table></div>")
    return out + '<p class="src">' + tier_badge("C") + ' · source: <code>P/explain_audit_modes_train.csv</code> · shares of failing responses; modes under 2% omitted; descriptive, no intervals</p>'

def render(src):
    def sub(m):
        k, _, a = m.group(1).partition(":")
        if k == "t": return value_table(a)
        if k == "v": return inline(*a.split(":"))
        if k == "w": return esc(CL[a]["wording"])
        if k == "chart": return chart(a)
        if k == "fig": return fig(a)
        if k == "tier": return tier_badge(a)
        if k == "inventory": return inventory()
        if k == "open": return open_items()
        if k == "audit": return audit()
        raise KeyError(m.group(0))
    return re.sub(r"\{\{([^{}]+)\}\}", sub, src)

def claims_md():
    names = {0: "The failure", 1: "RQ1 Prediction", 2: "RQ2 Four controlled factors", 3: "RQ3 Why the probe is better on task", 4: "RQ4 Representation", 5: "RQ5 Difficulty dataset"}
    o = ["# Research findings and claims ledger (K10)", "",
         "GENERATED by `research_master/build_master.py` from `claims.yaml` and the saved tables. Do not edit; edit `claims.yaml`.",
         "Numbers are Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B with 95% pool-bootstrap intervals in brackets where the table has them.",
         "Evidence tiers: " + "; ".join(f"**{k}** = {v}" for k, v in E["tiers"].items()) + ".", ""]
    for rq in sorted(names):
        o += [f"## {names[rq]}", ""]
        for c in [c for c in C if c["rq"] == rq]:
            e = EX[c["experiment"]]
            o += [f"### {c['id']}  {c['claim']}", "",
                  f"- **Strongest defensible wording:** {c['wording']}",
                  f"- **Evidence:** {c['evidence']} · tier {e['tier']} ({E['tiers'][e['tier']]}) · placement: {c['placement']}",
                  f"- **Experiment:** {e['name']} (`{e['id']}`) · code `{e['script']}` · spec: {e.get('spec', 'none')}",
                  f"- **Limits and assumptions:** {c.get('limits', '-')}"]
            if c.get("values"):
                o += ["", "| Quantity | Llama | Gemma-2B | Gemma-9B | Source |", "|---|---|---|---|---|"]
                for v in c["values"]:
                    r = L.resolve(v); dp = v.get("dp", 2)
                    cell = lambda t: f"{t[0]:.{dp}f}" + (f" [{t[1]:.{dp}f}, {t[2]:.{dp}f}]" if t[1] is not None else "")
                    o.append(f"| {v['label']} | " + " | ".join(cell(r[g]) for g in G) + f" | `{v['file']}` |")
            o.append("")
    o += ["## What would be needed for a causal or mechanistic claim", "",
          "None of the claims above is causal. Each kind of evidence licenses a different sentence:", "",
          "| Evidence in hand | What it licenses | What it does not |", "|---|---|---|",
          "| The probe predicts held-out violations and shifts better than text (C1.1, C2.1) | The hidden state carries predictive information the text embedding does not | That the model uses this information |",
          "| A property is decodable from the hidden state better than from text (C4.1) | The information is linearly available | That it is what the probe relies on (C4.2 shows it need not be) |",
          "| Giving a property to both predictors shrinks the edge (C3.4, C3.6) | The probe's edge overlaps with that property's predictive content | That the property is the mechanism; overlap is symmetric and correlational |",
          "| Single-instruction outcomes predict the multi-instruction pattern (C3.6) | The pattern is partly present without other instructions | Why the task affects the instruction |",
          "| A contextual interaction exists and the probe predicts part of it (C3.10) | The probe is sensitive to context-dependent task effects | Which feature of the context it responds to |",
          "| Not in hand: interventions on the hidden state (patching, steering) with behavioural readout | Would be required for 'the model uses' or 'because' | - |", ""]
    (HERE / "CLAIMS.md").write_text("\n".join(o))

if __name__ == "__main__":
    claims_md()
    out = render((HERE / "page_src.html").read_text())
    (HERE / "page").mkdir(exist_ok=True)
    (HERE / "page" / "index.html").write_text(out)
    print("CLAIMS.md written;", "page/index.html", len(out) // 1024, "KB")
