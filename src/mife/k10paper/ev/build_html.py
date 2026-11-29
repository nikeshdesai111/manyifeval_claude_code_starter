"""Clean HTML overview of the K10 held-out (TEST) controlled-factor effects; predictor results left as placeholders.
Reads only results/k10_paper/test/tables/*.csv and figures/*.png. Writes results/k10_paper/test/html/index.html."""
from __future__ import annotations

import html
import shutil

import pandas as pd

from ...config import ROOT

BASE = ROOT / "results" / "k10_paper" / "test"
T, FIGS, OUT = BASE / "tables", BASE / "figures", BASE / "html"
import os
G = tuple(os.environ.get("MIFE_K10_GENS", "llama,gemma2b").split(","))
GL = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
GS = {"llama": "Llama", "gemma2b": "Gemma-2B", "gemma9b": "Gemma-9B"}
FIXED = {"change_case:english_capital", "change_case:english_lowercase", "detectable_format:title",
         "punctuation:no_comma", "startend:quotation"}


EXTRA = [ROOT / "results" / "k10_paper" / "test_obs9b" / "tables"]  # observed-only tables for generators scored separately


def r(n):
    d = pd.read_csv(T / f"{n}.csv")
    if "generator" in d.columns:
        for e in EXTRA:
            if (e / f"{n}.csv").exists():
                x = pd.read_csv(e / f"{n}.csv")
                x = x[~x.generator.isin(d.generator.unique())]
                d = pd.concat([d, x], ignore_index=True)
    return d


def f1(x):
    return f"{x:+.1f}" if pd.notna(x) else "–"


def ci(e, lo, hi, signed=True, d=1):
    fmt = (lambda v: f"{v:+.{d}f}") if signed else (lambda v: f"{v:.{d}f}")
    cls = "pos" if signed and lo > 0 else "neg" if signed and hi < 0 else ""
    return f'<span class="{cls}">{fmt(e)}</span> <span class="iv">[{fmt(lo)}, {fmt(hi)}]</span>'


def short(t):
    return t.split(":")[1].replace("_", " ")


def types_sorted(ts):
    return [t for t in sorted(ts) if t in FIXED] + [t for t in sorted(ts) if t not in FIXED]


def kchart(F):
    """Inline SVG: per-rule violation (solid) and all-followed (dashed) by k, both generators."""
    W, H, l, rgt, top, bot = 760, 300, 52, 150, 16, 40
    xs = lambda k: l + (k - 1) * (W - l - rgt) / 9
    ys = lambda v: top + (100 - v) * (H - top - bot) / 100
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Violation rate and share of fully compliant responses by number of rules">']
    for v in range(0, 101, 20):
        out.append(f'<line x1="{l}" x2="{W - rgt}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{l - 8}" y="{ys(v) + 4:.1f}" text-anchor="end" font-size="11" fill="var(--muted)">{v}%</text>')
    for k in range(1, 11):
        out.append(f'<text x="{xs(k):.1f}" y="{H - bot + 18}" text-anchor="middle" font-size="11" fill="var(--muted)">{k}</text>')
    out.append(f'<text x="{(l + W - rgt) / 2:.0f}" y="{H - 4}" text-anchor="middle" font-size="12" fill="var(--muted)">rules in the prompt (k)</text>')
    for g, col in ((g_, {"llama": "var(--gL)", "gemma2b": "var(--gG)", "gemma9b": "var(--g9)"}[g_]) for g_ in G):
        for q, dash in (("rule_violation_rate", ""), ("all_rules_followed", ' stroke-dasharray="6 5"')):
            s = F[(F.generator == g) & (F.quantity == q)].sort_values("k")
            band = " ".join(f"{xs(k):.1f},{ys(h):.1f}" for k, h in zip(s.k, s.hi)) + " " + " ".join(
                f"{xs(k):.1f},{ys(lo):.1f}" for k, lo in zip(s.k[::-1], s.lo[::-1]))
            out.append(f'<polygon points="{band}" fill="{col}" fill-opacity="0.13"/>')
            pts = " ".join(f"{xs(k):.1f},{ys(p):.1f}" for k, p in zip(s.k, s.pct))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"{dash}/>')
            for k, p in zip(s.k, s.pct):
                out.append(f'<circle cx="{xs(k):.1f}" cy="{ys(p):.1f}" r="3" fill="{col}"/>')
            last = s.iloc[-1]
            lab = ("violated" if q == "rule_violation_rate" else "all followed")
            out.append(f'<text x="{xs(10) + 8:.1f}" y="{ys(last.pct) + 4 + ({"llama": 10, "gemma2b": 0, "gemma9b": -10}[g] if q == "all_rules_followed" else {"llama": 0, "gemma2b": 0, "gemma9b": 10}[g]):.1f}" font-size="11.5" fill="{col}">'
                       f'{GS[g]} {lab} {last.pct:.0f}%</text>')
    out.append("</svg>")
    return "".join(out)


def fig(name, cap):
    return f'<figure><img src="figures/{name}.png" alt="{html.escape(cap)}" loading="lazy"><figcaption>{cap}</figcaption></figure>'


def table(head, rows, cls=""):
    h = "".join(f"<th{' class=n' if i else ''}>{x}</th>" for i, x in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td{' class=n' if i else ''}>{c}</td>" for i, c in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def factor(letter, title, fixed, varies, data, reported, body):
    return f'''<div class="factor"><div class="fh"><span class="letter">{letter}</span><h3>{title}</h3></div>
<div class="fv"><div><b>Held fixed</b>{fixed}</div><div><b>Varies</b>{varies}</div><div><b>Test data per model</b>{data}</div><div><b>Reported</b>{reported}</div></div>
{body}</div>'''


APP_SHAPE = ('<div class="say"><b>Answer differs by model.</b> Gemma-2B rises and then levels off: +0.87 pts per step early '
             '(significant), flat late (−0.11), difference significant. Llama keeps rising the whole way (+0.34 early, +0.20 late, '
             'both significant; no significant difference), so for Llama it is not levelling off. Gemma-9B is flat from the start: '
             'about +1.3 pts per added rule at every step from 2→3 on, with no significant slope early or late.</div>')
POS_TEXT = ('<div class="say"><b>Shared:</b> in all three models the two ends of the rule list are riskier than the middle, '
            'at every k from 3 to 10 (all 24 model × k intervals above zero), and the last slot is riskier than the middle '
            'everywhere. <b>Which end dominates depends on the model.</b> Llama: both ends, with the first slot growing with k '
            '(+3.0 pts over the middle at k = 10) and the last about +2. Gemma-2B: the last slot only (about +2); its first '
            'slot is, if anything, slightly safer than the middle. Gemma-9B: mainly the first slot (+2.5 to +3 at k ≥ 7), '
            'then risk falls steadily down the list to its lowest just before the last slot, which jumps back up. '
            'These shape effects are small (1–3 pts) next to the rule-specific effects: per rule type, position moves risk '
            'by 8–13 pts on average, and the permutation test confirms a real position effect for most types but not for '
            'letter frequency in any model, nor forbidden words, number words or title in some. Pooled over k, ends − middle, last − all others and last − second-to-last are each significant in all three models (sign-flip permutation, Holm-adjusted p ≤ 0.012).</div>')


def build() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    for p in FIGS.glob("*.png"):
        shutil.copy(p, OUT / "figures" / p.name)
    import json
    cov = json.loads((T / "match_coverage.json").read_text())
    F, TT = r("failure_by_k"), r("failure_type_k1_k10")
    ob = r("observed_rate_by_type")
    k1 = {g: F[(F.generator == g) & (F.quantity == "rule_violation_rate") & (F.k == 1)].pct.iloc[0] for g in G}
    k10 = {g: F[(F.generator == g) & (F.quantity == "rule_violation_rate") & (F.k == 10)].pct.iloc[0] for g in G}
    a10 = {g: F[(F.generator == g) & (F.quantity == "all_rules_followed") & (F.k == 10)].pct.iloc[0] for g in G}
    a1 = {g: F[(F.generator == g) & (F.quantity == "all_rules_followed") & (F.k == 1)].pct.iloc[0] for g in G}
    overall = {g: 100 * (ob[ob.generator == g].viol_rate * ob[ob.generator == g].n_rows).sum() / ob[ob.generator == g].n_rows.sum() for g in G}
    # ---- k
    krows = []
    for k in range(1, 11):
        row = [k]
        for g in G:
            for q in ("rule_violation_rate", "all_rules_followed"):
                x = F[(F.generator == g) & (F.quantity == q) & (F.k == k)].iloc[0]
                row.append(ci(x.pct, x.lo, x.hi, signed=False))
        krows.append(row)
    ktab = table(["k"] + [f"{GS[g]}: {q}" for g in G for q in ("rule violated %", "all followed %")], krows)
    types = types_sorted(TT.type_id.unique())
    trows = []
    for t in types:
        row = [f"<code>{short(t)}</code>"]
        for g in G:
            s = TT[(TT.generator == g) & (TT.type_id == t)].set_index("k")
            a, b = s.pct.get(1), s.pct.get(10)
            row.append(f"{a:.0f}% → {b:.0f}%" if pd.notna(a) and pd.notna(b) else "–")
            row.append(f'<span class="{"neg" if b - a > 0 else "posg"}">{b - a:+.0f}</span>' if pd.notna(a) and pd.notna(b) else "–")
        trows.append(row)
    dec = {}
    for g in G:
        p = TT[TT.generator == g].pivot(index="type_id", columns="k", values="pct")
        dec[g] = [short(t) for t in p.index if p.loc[t, 10] < p.loc[t, 1]]
    tnote = ("Most types get worse as rules are added, but not all. Lower at k = 10 than alone: "
             + "; ".join(f"{GS[g]}: {', '.join(dec[g]) or 'none'}" for g in G)
             + ". So a single 'more rules, more risk' rule is not enough to say which rule will break.")
    col = {"llama": "L", "gemma2b": "G", "gemma9b": "N"}
    tiles = "".join(
        f'<div class="tile"><div class="big"><span class="{col[g]}">{k1[g]:.0f}% → {k10[g]:.0f}%</span></div>'
        f'<div class="lab">{GL[g]}: rule checks violated, 1 rule vs 10 rules</div></div>' for g in G) + "".join(
        f'<div class="tile"><div class="big"><span class="{col[g]}">{a1[g]:.0f}% → {a10[g]:.1f}%</span></div>'
        f'<div class="lab">{GL[g]}: responses that follow every rule, 1 vs 10 rules</div></div>' for g in G)
    overall_txt = ", ".join(f"{GS[g]} {overall[g]:.1f}%" for g in G)
    models_txt = " and ".join(GL[g] + ("-Instruct" if g == "llama" else "-it") for g in G) if len(G) < 3 else (
        ", ".join(GL[g] + ("-Instruct" if g == "llama" else "-it") for g in G[:-1]) + " and " + GL[G[-1]] + "-it")
    ttab = table(["Rule type"] + [x for g in G for x in (f"{GS[g]} k=1 → 10", "Δ pts")], trows)
    # ---- position
    K2 = r("pos2_ends_by_k")
    CN = [("ends_mid", "ends − middle"), ("first_mid", "first − middle"), ("last_mid", "last − middle"),
          ("last_others", "last − all others"), ("last_prev", "last − second-to-last")]
    ptab = ""
    for g in G:
        prow = []
        for k in range(2, 11):
            row = [k]
            for cn, _ in CN:
                x = K2[(K2.generator == g) & (K2.contrast == cn) & (K2.k == k)]
                row.append(ci(x.pp.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) if len(x) else "–")
            prow.append(row)
        ptab += f"<h3>{GL[g]}</h3>" + table(["k"] + [lab + " (pts)" for _, lab in CN], prow)
    PT = r("pos2_perm_test")
    prms0 = r("eval2_position_rms_by_type")
    permrows = []
    for t in types_sorted(PT.type_id.unique()):
        row = [f"<code>{short(t)}</code>"]
        for g in G:
            x = PT[(PT.generator == g) & (PT.type_id == t)].iloc[0]
            rr = prms0[(prms0.generator == g) & (prms0.type_id == t)].iloc[0]
            sig = x.q_bh < 0.05
            row.append(f'<span class="{"sig" if sig else "ns"}">{rr.rms_pp:.1f}</span> <span class="iv">p={x.p_perm:.3f}, q={x.q_bh:.3f}</span>')
        permrows.append(row)
    permtab = table(["Rule type"] + [f"{GS[g]}: RMS (pts), permutation p, BH q" for g in G], permrows)
    nsig = {g: int((PT[PT.generator == g].q_bh < 0.05).sum()) for g in G}
    SP = r("sig_position_pooled")
    lab = {"ends_mid": "ends − middle (k ≥ 3)", "last_others": "last − all others", "last_prev": "last − second-to-last"}
    sprow = []
    for cn in ("ends_mid", "last_others", "last_prev"):
        row = [lab[cn]]
        for g in G:
            x = SP[(SP.generator == g) & (SP.contrast == cn)].iloc[0]
            pstr = "p &lt; 0.001" if x.p_holm < 0.001 else f"p = {x.p_holm:.3f}"
            row.append(ci(x.pp, x.lo, x.hi, d=2) + f' <span class="iv">{pstr}; {int(x.pools_positive)}/{int(x.pools)} pools &gt; 0</span>')
        sprow.append(row)
    sptab = table(["Contrast, pooled over k"] + [GS[g] for g in G], sprow)
    AS = r("sig_append_shape")
    qlab = {"early_slope_1to5": "early slope, 1→2 … 4→5", "late_slope_4to9": "late slope, 4→5 … 8→9", "early_minus_late": "early − late (levelling off)"}
    asrow = []
    for qn in ("early_slope_1to5", "late_slope_4to9", "early_minus_late"):
        row = [qlab[qn]]
        for g in G:
            x = AS[(AS.generator == g) & (AS.quantity == qn)].iloc[0]
            pstr = "p &lt; 0.001" if x.p_boot < 0.001 else f"p = {x.p_boot:.3f}"
            row.append(ci(x.pp_per_step, x.lo, x.hi, d=2) + f' <span class="iv">{pstr}</span>')
        asrow.append(row)
    astab = table(["Change in the append effect per step (pts)"] + [GS[g] for g in G], asrow)
    prms = r("eval2_position_rms_by_type")
    def top3(df, g, col="rms_pp"):
        x = df[(df.generator == g) & (df.status == "ok")].sort_values(col, ascending=False).head(3)
        return ", ".join(f"<code>{short(t)}</code> {v:.0f}" for t, v in zip(x.type_id, x[col]))
    # ---- append
    ap = r("eval2_append_by_transition")
    arows = []
    trs = [f"{k}->{k + 1}" for k in range(1, 9)]
    for tr in trs:
        row = [tr.replace("->", " → ")]
        for g in G:
            x = ap[(ap.generator == g) & (ap.transition == tr)]
            row.append((ci(x.effect_pp.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) + (" ✓" if (x.lo.iloc[0] > 0 or x.hi.iloc[0] < 0) else " <span class=\"iv\">n.s.</span>")) if len(x) else "–")
        x = ap[(ap.generator == "llama") & (ap.transition == tr)]
        row.append(f"{int(x.n_prompt_pairs.iloc[0]):,}" if len(x) else "–")
        arows.append(row)
    atab = table(["Transition"] + [f"{GS[g]}: Δ retained risk (pts)" for g in G] + ["Prompt pairs"], arows)
    sigtr = {g: [t.replace("->", "→") for t in trs if len(ap[(ap.generator == g) & (ap.transition == t)])
                 and (ap[(ap.generator == g) & (ap.transition == t)].lo.iloc[0] > 0)] for g in G}
    nst = {g: [t.replace("->", "→") for t in trs if t.replace("->", "→") not in sigtr[g]] for g in G}
    APP_TEXT = ('<div class="say">Is each step k → k+1 significant? Adding a rule raises the risk of the rules already there at '
                + "; ".join(f"{len(sigtr[g])} of {len(trs)} transitions for {GS[g]}" + (f" (not significant: {', '.join(nst[g])})" if nst[g] else "") for g in G)
                + ". Intervals are pointwise 95% pool-bootstrap intervals. From 3 → 4 onward every step is significant in all three models; only the first one or two steps are unclear.</div>")
    # ---- companion
    co = r("eval2_companion_rms_k_order")
    crows = []
    for k in [str(k) for k in range(2, 9)] + ["macro"]:
        row = [k if k != "macro" else "all k"]
        for g in G:
            for ro in ("earlier", "later"):
                x = co[(co.generator == g) & (co.k.astype(str) == k) & (co.relative_order == ro)]
                row.append(ci(x.rms_pp.iloc[0], x.lo.iloc[0], x.hi.iloc[0], signed=False) if len(x) else "–")
        crows.append(row)
    ctab = table(["k"] + [f"{GS[g]}: swap {o}" for g in G for o in ("earlier", "later")], crows)
    crms = r("eval2_companion_rms_by_type")
    # ---- task
    tf = r("eval2_task_family")
    fams = sorted(tf.family.unique())
    frows = []
    for fam in fams:
        row = [fam.title()]
        for g in G:
            x = tf[(tf.generator == g) & (tf.family == fam)].iloc[0]
            row.append(ci(x.effect_pp, x.lo, x.hi))
        row.append(int(tf[tf.family == fam].n_pools.iloc[0]))
        frows.append(row)
    ftab = table(["Task family"] + [f"{GS[g]} (pts)" for g in G] + ["Pools"], frows)
    trms = r("eval2_task_rms_by_type")
    # ---- rule type / difficulty
    fe = r("factor_e_terciles")
    erows = []
    for g in G:
        for terc in ("easy", "medium", "hard"):
            x = fe[(fe.generator == g) & (fe.tercile == terc)]
            erows.append([GL[g] if terc == "easy" else "", terc, ", ".join(short(t) for t in x.type_id),
                          f"{100 * x.rate_all_k.mean():.1f}", f"{x.position_rms.median():.1f}", f"{x.companion_rms.median():.1f}",
                          f"{x.task_rms.median():.1f}"])
    etab = table(["Generator", "Tercile (train k=1 rate)", "Rule types", "Test violation %", "Position RMS", "Companion RMS", "Task RMS"], erows)
    overall = {g: 100 * (ob[ob.generator == g].viol_rate * ob[ob.generator == g].n_rows).sum() / ob[ob.generator == g].n_rows.sum() for g in G}

    def gsum(df, g, col="rms_pp"):
        x = df[(df.generator == g) & (df.status == "ok")]
        return f"{x[col].median():.0f}"
    k1 = {g: F[(F.generator == g) & (F.quantity == "rule_violation_rate") & (F.k == 1)].pct.iloc[0] for g in G}
    k10 = {g: F[(F.generator == g) & (F.quantity == "rule_violation_rate") & (F.k == 10)].pct.iloc[0] for g in G}
    a10 = {g: F[(F.generator == g) & (F.quantity == "all_rules_followed") & (F.k == 10)].pct.iloc[0] for g in G}
    a1 = {g: F[(F.generator == g) & (F.quantity == "all_rules_followed") & (F.k == 1)].pct.iloc[0] for g in G}

    pend_rows = [[c, "—", "—", "—", "—"] for c in ("#1 B1 → H1", "#2 B2 → H2", "#3 B2 → A2", "#4 H2 → A2", "#5 B1 → B1+H",
                                                  "#6 B2 → B2+H", "#7 B2 → B2+A", "#8 B2+H → B2+H+A")]
    pend1 = table(["Comparison"] + [f"{GS[g]} {m}" for g in G for m in ("NLL reduction", "AUROC gain")], [[r[0]] + ["—"] * (2 * len(G)) for r in pend_rows], "pending")
    pend2 = table(["Comparison", "Position", "Append", "Companion", "Task"], [[c[0]] + ["—"] * 4 for c in pend_rows], "pending")

    page = TEMPLATE.format(
        L10=k10["llama"], L1=k1["llama"], G10=k10["gemma2b"], G1=k1["gemma2b"], La1=a1["llama"], La10=a10["llama"],
        Ga1=a1["gemma2b"], Ga10=a10["gemma2b"], Lo=overall["llama"], Go=overall["gemma2b"], kchart=kchart(F), ktab=ktab, ttab=ttab,
        figfail=fig("f0_failure_by_k", "A: per-rule violation by k. B: responses that follow every rule. C: each rule type alone (open) vs among 10 rules (filled). 95% pool-bootstrap bands."),
        pos=factor("A", "Position: move the target rule, keep everything else",
                   "Task, k, the exact target rule, the exact set of companion rules.",
                   "Only the order. Risk at slot j averages the orders that put the target in slot j, so where the other rules sit is balanced.",
                   f"{cov['position_contexts']:,} contexts (task × subset × target), k = 2–10; {cov['position_pairs']:,} slot-pair contrasts.",
                   "Ends vs middle (first, last and both ends minus the mean of the middle slots), by k and by rule type; the slot shape after removing each k's overall level; noise-adjusted RMS by rule type with a permutation test.",
                   POS_TEXT
                   + fig("e2_posA_slot_curves", "Violation risk at every slot, k = 2–10, for each model, with the paired last − first difference.")
                   + fig("pos2_rms_sig", "Position sensitivity by rule type: noise-adjusted RMS change over all slot pairs (95% interval). Filled dots: a real position effect (permutation test, Benjamini–Hochberg q < 0.05); open dots: not significant.")
                   + '<h3>Is each contrast significant overall?</h3><p class="note">Each contrast is averaged over k (equal weight per k) and tested two ways: a 95% interval from resampling the 22 test pools, and a sign-flip permutation test on the 22 pool-level values (100,000 flips; p is Holm-adjusted across all 9 tests). Pools &gt; 0 counts the pools whose own average contrast is positive.</p>'
                   + sptab
                   + '<p class="note">Contrasts by k (95% pool-bootstrap intervals; coloured = interval excludes zero). Middle = slots 2 to k−1 (k ≥ 3). All others = every slot except the last. Second-to-last = slot k−1.</p>'
                   + ptab
                   + f'<p class="note">Permutation test per rule type and model: slot labels are shuffled among each context\'s prompts 1,000 times and the between-slot variance recomputed; q = Benjamini–Hochberg across all {len(PT)} tests. Significant (q &lt; 0.05): {", ".join(f"{GS[g]} {nsig[g]} of 15" for g in G)}.</p>'
                   + permtab),
        app=factor("B", "Append: add one more rule at the end",
                   "Task and the exact ordered prefix of k rules; the new rule itself is excluded from the score.",
                   "One rule appended (k → k+1).",
                   f"{cov['append_prompt_pairs']:,} strict prefix pairs; {cov['append_targets']:,} retained-rule contrasts.",
                   "Mean change in the violation risk of the rules that were already there.",
                   APP_TEXT + atab + fig("e2_append_figure", "Mean change in the retained rules' violation risk when one rule is appended, by transition. Filled: 95% pool-bootstrap interval excludes zero; open: not significant.")
                   + '<h3>Does the effect rise early and then level off?</h3><p class="note">Slope of the append effect across transitions (points per step), fitted separately to the early transitions (1→2 to 4→5) and the late ones (4→5 to 8→9), with intervals and two-sided p-values from the same 22-pool bootstrap. A positive early slope with a flat late slope, and a positive early − late difference, means rise-then-plateau.</p>'
                   + astab + APP_SHAPE),
        comp=factor("C", "Companion: swap one neighbouring rule",
                    "Task, k, the target rule and its slot, every other slot.",
                    "Exactly one companion rule (earlier or later than the target) is replaced by another.",
                    f"{cov['companion_targets']:,} retained-target contrasts at k = 2–8.",
                    "Noise-adjusted RMS change by k and side; signed target × companion effects.",
                    ctab + f'<p class="note">Most companion-sensitive types (RMS, pts): {"; ".join(GS[g] + " " + top3(crms, g) for g in G)}.</p>'
                    + fig("e2_companion_figure", "A: noise-adjusted RMS change when one companion is replaced, by target type. B: signed target × companion effects (named companion minus the other eligible companions, pts).")),
        task=factor("D", "Task: same rules, different task",
                    "The exact ordered rule configuration.",
                    "The task text (three tasks per pool, from three different families).",
                    f"{cov['task_targets']:,} exact-rule task-pair contrasts.",
                    "Noise-adjusted RMS change by type; signed family effects (descriptive: family is confounded with task text).",
                    fig("e2_task_strip", "Same exact rule, different task. Each row group is one rule type; each thin line is one exact rule (same wording and parameters) in one pool, and its three dots are that rule's violation rate under the pool's three tasks, averaged over every prompt containing it (colour = task family). Long lines mean the task alone moves the rule's risk. Right: median spread between a rule's best and worst task (pts). Rows sorted by that spread.")
                    + f'<p class="note">Median task sensitivity over types: {", ".join(GS[g] + " " + gsum(trms, g) for g in G)} pts. Largest: {"; ".join(GS[g] + " " + top3(trms, g) for g in G)}.</p>'
                    + ftab + fig("e2_task_figure", "A: noise-adjusted RMS change when the same rule configuration is attached to another task, by type. B: family task minus the mean of the other two matched tasks.")
                    + fig("e2_taskDB_type_family_heatmap", "Signed family effect by rule type × task family (pts).")),
        typ=factor("E", "Rule type and difficulty",
                   "Everything; this is a stratification, not an intervention.",
                   "Which rule type it is; types grouped by their training k = 1 violation rate (5 per tercile).",
                   "All 4,526,940 test prompt–rule rows.",
                   "Violation rate and the median sensitivity to position, companion and task within each tercile.",
                   etab),
        pend1=pend1, pend2=pend2, tnote=tnote, legend="".join(f'<span><i style="background:var(--{ {"llama": "gL", "gemma2b": "gG", "gemma9b": "g9"}[g]})"></i>{GS[g]}</span>' for g in G), tiles=tiles, overall_txt=overall_txt, models_txt=models_txt)
    (OUT / "index.html").write_text(page)
    return str(OUT / "index.html")


TEMPLATE = r'''<title>10-Rule ManyIFEval Effects</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
/* Layout: one reading column; sticky section bar; each controlled factor is a card with fixed / varies / data / reported, then numbers, then figures. */
:root{{--bg:#F4F6F9;--surface:#FFFFFF;--sunk:#EAEEF4;--ink:#172131;--muted:#576377;--line:#D7DDE7;--accent:#1F5FAD;--accent-soft:#E3ECF8;
--viol:#C2410C;--ok:#2E7D57;--gL:#2563EB;--gG:#0E9F8E;--g9:#7C3AED;--pend:#A16207;--pend-soft:#FBF1DC;
--display:"Space Grotesk","Segoe UI",system-ui,sans-serif;--body:"Inter",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"JetBrains Mono",ui-monospace,Menlo,monospace}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#0E131A;--surface:#161D27;--sunk:#1C2531;--ink:#E3E8EF;--muted:#97A3B6;--line:#2A3544;--accent:#78AEF0;--accent-soft:#1B2B42;--viol:#F2925F;--ok:#6CCB98;--gL:#7DA7F7;--gG:#4FD1C0;--g9:#B79CF7;--pend:#E7B556;--pend-soft:#33291A;color-scheme:dark}}}}
:root[data-theme="dark"]{{--bg:#0E131A;--surface:#161D27;--sunk:#1C2531;--ink:#E3E8EF;--muted:#97A3B6;--line:#2A3544;--accent:#78AEF0;--accent-soft:#1B2B42;--viol:#F2925F;--ok:#6CCB98;--gL:#7DA7F7;--gG:#4FD1C0;--g9:#B79CF7;--pend:#E7B556;--pend-soft:#33291A;color-scheme:dark}}
*{{box-sizing:border-box}}
body{{background:var(--bg);color:var(--ink);font:15px/1.6 var(--body);margin:0}}
body::before{{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--surface)}}
.wrap{{max-width:1040px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
h1,h2,h3{{font-family:var(--display);line-height:1.2;text-wrap:balance;margin:0}}
h1{{font-size:clamp(28px,4.6vw,42px);font-weight:700}} h2{{font-size:clamp(22px,3vw,28px);font-weight:600}} h3{{font-size:17px;font-weight:600}}
p{{margin:0;max-width:72ch}} code{{font-family:var(--mono);font-size:.86em}}
.bar{{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--surface);border-bottom:1px solid var(--line)}}
.bar .wrap{{display:flex;gap:6px;overflow-x:auto;padding-block:8px}}
.bar a{{flex:0 0 auto;text-decoration:none;color:var(--muted);font-size:12.5px;padding:4px 10px;border-radius:999px;border:1px solid var(--line);white-space:nowrap}}
.bar a:hover{{border-color:var(--accent);color:var(--accent)}}
header{{padding-block:36px 24px}} header .wrap{{display:grid;gap:14px}}
.eyebrow{{font:600 12px/1 var(--body);letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}}
.lede{{font-size:17px;color:var(--muted)}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}}
.tile{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 14px;min-width:0}}
.tile .big{{font:700 26px/1.1 var(--display);font-variant-numeric:tabular-nums}} .tile .lab{{font-size:12.5px;color:var(--muted)}}
.L{{color:var(--gL)}} .G{{color:var(--gG)}} .N{{color:var(--g9)}}
section{{padding-block:28px;border-top:1px solid var(--line)}} section .wrap{{display:grid;gap:16px}}
.say{{background:var(--sunk);border-radius:10px;padding:12px 16px;font-size:14.5px;max-width:none}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums;background:var(--surface);border-radius:10px}}
th,td{{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font-weight:600;color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.04em}}
td.n,th.n{{text-align:right;white-space:nowrap}}
.iv{{color:var(--muted);font-size:.9em}} .pos{{color:var(--viol);font-weight:600}} .neg{{color:var(--ok);font-weight:600}}
td .neg{{color:var(--viol)}} .sig{{font-weight:600}} .ns{{color:var(--muted)}} td .posg{{color:var(--ok);font-weight:600}}
.note{{font-size:13px;color:var(--muted)}}
figure{{margin:0;background:#fff;border:1px solid var(--line);border-radius:12px;padding:10px;overflow-x:auto}}
figure img{{display:block;max-width:100%;height:auto}} figcaption{{font-size:12.5px;color:#4b5563;margin-top:6px}}
.chart{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:10px 12px;overflow-x:auto}}
.legend{{display:flex;flex-wrap:wrap;gap:14px;font-size:12.5px;color:var(--muted)}} .legend i{{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:6px}}
.factor{{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:18px;display:grid;gap:14px;min-width:0}}
.fh{{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}}
.letter{{font:700 22px/1 var(--display);color:var(--surface);background:var(--accent);border-radius:8px;padding:6px 10px}}
.fv{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}}
.fv>div{{background:var(--sunk);border-radius:10px;padding:10px 12px;font-size:13.5px;min-width:0}}
.fv b{{display:block;font:600 11px/1.3 var(--body);text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:4px}}
.pendbox{{border:1px dashed var(--pend);background:var(--pend-soft);border-radius:12px;padding:12px 16px;font-size:14px}}
table.pending td{{color:var(--muted)}}
.yes{{display:inline-block;font:600 12px/1 var(--body);padding:4px 8px;border-radius:6px;background:var(--accent-soft);color:var(--accent);white-space:nowrap}}
table.verdict td{{font-size:13.5px}}
footer{{padding-block:28px 48px;color:var(--muted);font-size:13px}}
</style>
<nav class="bar" aria-label="Sections"><div class="wrap">
<a href="#verdict">Verdict</a><a href="#k">More rules</a><a href="#why">Why predict</a><a href="#pos">A Position</a><a href="#app">B Append</a><a href="#comp">C Companion</a><a href="#task">D Task</a><a href="#type">E Rule type</a><a href="#pred">Predictors (pending)</a>
</div></nav>
<header><div class="wrap">
<div class="eyebrow">ManyIFEval · 10 rules per prompt · 22 held-out test groups</div>
<h1>When the rules pile up, models break them</h1>
<p class="lede">Every prompt is one task plus 1 to 10 automatically checked formatting rules. Each prompt was answered 5 times by {models_txt}, and every rule in every response was checked by its official verifier. This page shows what the models did. Which rules a probe could have flagged in advance comes next, once the predictors are fitted.</p>
<div class="tiles">{tiles}</div>
</div></header>


<section id="verdict"><div class="wrap">
<h2>Verdict: which controlled factors change violation risk?</h2>
<p class="note">Sizes are noise-adjusted RMS changes in violation probability (points), median over the 15 rule types, Llama / Gemma-2B / Gemma-9B; per-type values and intervals are in the cards below. On these 22 test groups an RMS near 1&ndash;2 points cannot be told from no effect.</p>
<div class="scroll"><table class="verdict">
<thead><tr><th>Factor</th><th>Effect?</th><th>How big</th><th>Which rules</th></tr></thead><tbody>
<tr><td><b>More rules (k)</b></td><td><span class="yes">Yes, all three</span></td><td>Per-rule violation from 1 to 10 rules: 16% &rarr; 30% (Llama), 26% &rarr; 46% (Gemma-2B), 13% &rarr; 26% (Gemma-9B). Each appended rule adds about +1 to +2 pts to the rules already there (Gemma-9B a steady +1.2 to +1.4)</td><td>Most types, not all: the rate among 10 rules is lower than alone for a few types (listed under the failure figure)</td></tr>
<tr><td><b>Position</b></td><td><span class="yes">Yes, rule-specific</span></td><td>7.6 / 13.4 / 10.8 pts</td><td>Shared shape: both ends of the list are riskier than the middle in all three models (by 0.5&ndash;3 pts, growing with k for Llama and Gemma-9B); the dominant end differs (Llama both, Gemma-2B last, Gemma-9B first). A real per-type effect (permutation test, BH q &lt; 0.05) for 13 / 13 / 11 of 15 types. Riskier when last for all three: uppercase-word count (+17 to +21 pts last &minus; first). Model-specific: <code>quotation</code> riskier last for Llama (+13) but safer last for both Gemmas (&minus;28, &minus;33); <code>title</code> much safer last for Llama (&minus;29), flat for the Gemmas; <code>no comma</code> riskier last for Gemma-2B (+31) and Gemma-9B (+6), flat for Llama. No position effect: forbidden words, letter frequency, mostly sentence and paragraph counts</td></tr>
<tr><td><b>Companion rules</b></td><td><span class="yes">Yes, all three</span></td><td>13.9 / 18.3 / 14.2 pts</td><td>Almost every type. Largest for all three: quotation (30&ndash;37). Smallest: forbidden words (3&ndash;6), and title for Gemma-9B (2; it never breaks title)</td></tr>
<tr><td><b>Task</b></td><td><span class="yes">Yes, the largest</span></td><td>24.9 / 32.1 / 27.6 pts</td><td>Every type except the ones a model almost never breaks (forbidden words; title for Gemma-9B). Largest: sentence count and placeholders (up to 45&ndash;48). The specific task matters far more than its family: most family averages are within &plusmn;2 pts; the clearest exceptions are analytical tasks (+8 Gemma-2B, +4 Gemma-9B) and persuasive tasks (&minus;6, &minus;5)</td></tr>
<tr><td><b>Rule type</b></td><td><span class="yes">Yes</span></td><td>Base rates from about 0&ndash;2% (forbidden words; title for Gemma-9B) to 55&ndash;78% (paragraph count)</td><td>Gemma-2B breaks case and punctuation rules far more than the other two (all-uppercase 71% vs 13% Llama and 29% Gemma-9B; no comma 62% vs 9% and 8%). Easy rules are also the least sensitive to the other factors (card E)</td></tr>
</tbody></table></div>
<div class="say"><b>Pattern.</b> Violations are not just "more rules, more risk". The same rule's risk moves a lot with the task it is attached to, which neighbouring rules surround it and, for some rule types, where it sits; the direction of the position effect can flip between models (quotation marks). Forbidden-word rules are almost never broken and barely react to anything; counting and format rules (paragraphs, sentences, quotation marks, bullet lists, uppercase words, placeholders) react to everything. The bigger Gemma breaks fewer rules but shows the same sensitivities. This is why a forecast has to be per rule and per prompt.</div>
</div></section>
<section id="k"><div class="wrap">
<h2>The failure: more rules, more violations</h2>
<p>On the test groups every rule appears in every subset size, so this compares the same rules, only surrounded by more of them. Overall violation rate: {overall_txt}.</p>
<div class="chart">{kchart}
<div class="legend">{legend}<span>solid: % of rule checks violated · dashed: % of responses that follow every rule · bands: 95% pool-bootstrap intervals</span></div></div>
{ktab}
{figfail}
<h3>Rule by rule: alone vs among 10</h3>
{ttab}
<p class="note">{tnote}</p>
</div></section>

<section id="why"><div class="wrap">
<h2>Why predict violations before generating</h2>
<div class="say"><b>The problem.</b> Checking after generation and regenerating is expensive: the whole response is written first, some checks need a second model call, and the retry can fail again. <b>The opportunity.</b> If we knew beforehand which rules are at risk, we could reorder or restate them, split the request, route it to a stronger model, or check only where needed. <b>The question.</b> Does the model's own state at the end of the prompt (its hidden state, or its attention to each rule) tell us when a given rule will be followed, beyond what the visible factors below already explain and beyond a strong text encoder?</div>
<p>The five cards below are those visible factors. Each one is measured on matched prompt pairs that differ in exactly one controlled way, so its effect is not confounded with the others. Values are in percentage points (pts) of violation probability; intervals are paired 95% intervals from resampling the 22 test pools; matches were built from prompt metadata before any outcome was read.</p>
</div></section>

<section id="pos"><div class="wrap">{pos}</div></section>
<section id="app"><div class="wrap">{app}</div></section>
<section id="comp"><div class="wrap">{comp}</div></section>
<section id="task"><div class="wrap">{task}</div></section>
<section id="type"><div class="wrap">{typ}</div></section>

<section id="pred"><div class="wrap">
<h2>Can a probe tell which rules will break? (pending)</h2>
<div class="pendbox">These results need the fitted predictors (text baselines B1/B2, hidden-state probes H1/H2, attention probe A2), which are being trained on the 50 training groups. They will be scored once on these same 22 test groups.</div>
<h3>Evaluation 1: who will break which rule</h3>
{pend1}
<h3>Evaluation 2: does the predictor forecast how risk changes under A–D?</h3>
{pend2}
</div></section>
<footer><div class="wrap">Source: results/k10_paper/test/tables (held-out test groups, opened 2026-11-27 under a frozen pre-specification). Generators: Llama-3.1-8B-Instruct and Gemma-2-2B-it, 5 responses per prompt. Noise-adjusted RMS subtracts each comparison's binomial sampling noise before averaging.</div></footer>
'''

if __name__ == "__main__":
    print(build())
