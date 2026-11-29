"""'Failure first' exhibit: violations rise with the number of rules (held-out TEST groups unless MIFE_K10_SPLIT=train).
Writes tables/failure_by_k.csv, tables/failure_type_k1_k10.csv and figures/f0_failure_by_k.png.
Pool-level means (equal weight per pool, then rule/prompt within pool); 95% intervals from the paired pool bootstrap
(10,000 draws, seed 20261203). On TEST every rule appears in every subset size, so the by-k curve compares the same rules."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import kdata  # noqa: E402
from .common import GEN_LABEL, GENS, short_type  # noqa: E402
from .figures import BASE, COL, GRID, INK2, _save, _types  # noqa: E402
from .paths import EVAL_DIR, SPLIT  # noqa: E402
from .stats import Boot  # noqa: E402

T = EVAL_DIR / "tables"


def _ci(tab: pd.DataFrame, boot: Boot):
    """tab: rows = strata, cols = pools (NaN = absent). Equal-weight pool mean per stratum with bootstrap interval."""
    X = tab.reindex(columns=boot.groups).to_numpy(float)
    S = ~np.isnan(X)
    out = []
    for W in (boot.one, boot.M):
        out.append((W @ np.nan_to_num(X).T) / (W @ S.T.astype(float)))
    pt, bt = out[0][0], out[1]
    return pt, np.nanquantile(bt, 0.025, axis=0), np.nanquantile(bt, 0.975, axis=0)


def run():
    rows, trows = [], []
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT).merge(kdata.prompts(SPLIT)[["prompt_id", "group_id", "k"]], on="prompt_id")
        boot = Boot(sorted(L.group_id.unique()))
        L["r"] = L.v / L.n
        rule = L.groupby(["k", "group_id", "rule_id"]).r.mean().groupby(["k", "group_id"]).mean().unstack("group_id")
        V = kdata._labels.__wrapped__(gen, SPLIT) if False else None  # noqa: F841
        R = pd.read_parquet(kdata.VERIF / f"{gen}_{SPLIT}.parquet", columns=["response_id", "prompt_id", "violated"])
        allok = (R.groupby("response_id").violated.max() == 0).rename("ok").reset_index()
        allok["prompt_id"] = allok.response_id.str.split(":").str[1]
        pr = allok.groupby("prompt_id").ok.mean().reset_index().merge(kdata.prompts(SPLIT)[["prompt_id", "group_id", "k"]], on="prompt_id")
        allp = pr.groupby(["k", "group_id"]).ok.mean().unstack("group_id")
        for name, tab in (("rule_violation_rate", rule), ("all_rules_followed", allp)):
            pt, lo, hi = _ci(tab, boot)
            for k, a, b, c in zip(tab.index, pt, lo, hi):
                rows.append({"generator": gen, "quantity": name, "k": int(k), "pct": 100 * a, "lo": 100 * b, "hi": 100 * c,
                             "n_pools": int(tab.loc[k].notna().sum())})
        for t, x in L[L.k.isin([1, 10])].groupby("type_id"):
            tab = x.groupby(["k", "group_id"]).r.mean().unstack("group_id")
            pt, lo, hi = _ci(tab, boot)
            for k, a, b, c in zip(tab.index, pt, lo, hi):
                trows.append({"generator": gen, "type_id": t, "k": int(k), "pct": 100 * a, "lo": 100 * b, "hi": 100 * c})
    F, TT = pd.DataFrame(rows), pd.DataFrame(trows)
    T.mkdir(parents=True, exist_ok=True)
    F.to_csv(T / "failure_by_k.csv", index=False)
    TT.to_csv(T / "failure_type_k1_k10.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, q, lab in ((axes[0], "rule_violation_rate", "A. Each rule is violated more often as rules are added"),
                       (axes[1], "all_rules_followed", "B. Responses that follow every rule")):
        for i, gen in enumerate(GENS):
            s = F[(F.generator == gen) & (F.quantity == q)].sort_values("k")
            x = s.k + (i - 0.5) * 0.12
            ax.fill_between(s.k, s.lo, s.hi, color=COL[gen], alpha=0.15, lw=0)
            ax.plot(s.k, s.pct, "-o", color=COL[gen], lw=2.2, ms=5, label=GEN_LABEL[gen])
            e = s.set_index("k")
            dy = 0 if q == "rule_violation_rate" else (14 if i == 0 else 2)
            ax.annotate(f"{e.pct[1]:.0f}% → {e.pct[10]:.0f}%", (10, e.pct[10]), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=8.5, color=COL[gen])
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("number of rules in the prompt (k)")
        ax.set_ylabel("% of rule checks violated" if q == "rule_violation_rate" else "% of responses with zero violations")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlim(0.6, 11.4)
        ax.set_title(lab, loc="left")
        if q == "rule_violation_rate":
            ax.legend(loc="upper left", fontsize=8.5)
    ax = axes[2]
    types = _types(TT)
    y = np.arange(len(types))
    for i, gen in enumerate(GENS):
        s = TT[TT.generator == gen].pivot(index="type_id", columns="k", values="pct").reindex(types)
        off = (i - (len(GENS) - 1) / 2) * 0.25
        ax.hlines(y + off, s[1], s[10], color=COL[gen], lw=1.6, alpha=0.7)
        ax.plot(s[1], y + off, "o", mfc="white", mec=COL[gen], ms=5)
        ax.plot(s[10], y + off, "o", color=COL[gen], ms=5, label=f"{GEN_LABEL[gen].split('-it')[0]}")
    ax.set_yticks(y, [short_type(t) for t in types], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("% violated: k = 1 (open) → k = 10 (filled)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_title("C. The same rule types alone vs among 10 rules", loc="left")
    path = _save(fig, "f0_failure_by_k")
    print(F.pivot_table(index="k", columns=["generator", "quantity"], values="pct").round(1).to_string())
    return path


if __name__ == "__main__":
    run()


def latex() -> str:
    """The 'failure first' section for the results document (empty if the table is missing)."""
    f = T / "failure_by_k.csv"
    if not f.exists():
        return ""
    F = pd.read_csv(f)
    gl = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B"}
    rows = []
    for k in range(1, 11):
        r = [str(k)]
        for g in ("llama", "gemma2b"):
            for q in ("rule_violation_rate", "all_rules_followed"):
                x = F[(F.generator == g) & (F.quantity == q) & (F.k == k)].iloc[0]
                r.append(f"{x.pct:.1f} [{x.lo:.1f}, {x.hi:.1f}]")
        rows.append(" & ".join(r) + r" \\")
    where = "22 held-out test groups" if SPLIT == "test" else "50 training groups"
    tab = "\n".join([
        r"\begin{table}[H]\centering\footnotesize",
        r"\caption*{Violations by number of rules $k$ (" + where + r", 5 responses per prompt; equal weight per pool; "
        r"95\% pool-bootstrap intervals). Rule violated: share of response $\times$ rule checks violated. All followed: "
        r"share of responses that satisfy every rule in the prompt.}",
        r"\begin{tabular}{ccccc}\toprule",
        r" & \multicolumn{2}{c}{" + gl["llama"] + r"} & \multicolumn{2}{c}{" + gl["gemma2b"] + r"} \\",
        r"$k$ & Rule violated (\%) & All followed (\%) & Rule violated (\%) & All followed (\%) \\ \midrule",
        *rows, r"\bottomrule\end{tabular}\end{table}"])
    return "\n".join([
        r"\section*{The failure: more rules, more violations}",
        r"Every prompt asks for one task plus $k$ automatically checkable rules. As $k$ grows from 1 to 10, each "
        r"individual rule is broken more often, and the chance that a response follows all of them collapses. On the "
        r"test groups every rule appears in every subset size, so panel A compares the same rules, only surrounded by "
        r"more of them; panel C shows the same pattern rule type by rule type. Forecasting which rules will be broken, "
        r"before generation, is what the rest of this document is about.",
        r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{figures_k10/f0_failure_by_k.png}"
        r"\caption*{The failure that motivates this work (" + where + r"). (A) Per-rule violation rate by $k$. (B) Share "
        r"of responses that follow every rule. (C) Violation rate of each rule type when it is the only rule (open) and "
        r"when it is one of 10 (filled). Shaded bands: 95\% pool-bootstrap intervals.}\end{figure}",
        tab, MOTIVATION, r"\clearpage", ""])


MOTIVATION = "\n".join([
    r"\section*{Why predict violations before generating}",
    r"\paragraph{The problem.} With many rules in the context, models break rules often and unpredictably: at $k=10$ "
    r"nearly every response breaks at least one rule. The usual remedy is to check afterwards (run a verifier, or ask "
    r"another model to judge) and regenerate when something fails. That is expensive: every response must be generated "
    r"in full before anything is known, checks for open-ended rules can need a second model call, and a failed response "
    r"costs a whole new generation, which may fail again.",
    r"\paragraph{The opportunity.} If we could tell, \emph{before} generating, which rules in a prompt are likely to be "
    r"broken, we could act at the source: reorder or restate the risky rules, split the request, route it to a stronger "
    r"model, or spend extra checking only where it is needed. This asks for a forecast per rule, not just per prompt, "
    r"because different rules in the same prompt fail at very different rates (panel C above).",
    r"\paragraph{The question.} Does the model's own internal state at the end of the prompt (its final hidden state, or "
    r"how strongly it attends to each rule's words) tell us when a given rule will or will not be followed? A rule's risk "
    r"also depends on visible, measurable factors: how many rules there are, where the rule sits, which other rules "
    r"surround it, which task it is attached to, and how hard the rule type is. So the test is whether the internal "
    r"signals add information \emph{beyond} these factors and beyond what a strong text encoder reads from the same prompt. "
    r"Every predictor below therefore gets the same structure block (the number of rules, the rule's position, the types "
    r"of the other rules, prompt and rule lengths), the same heads, labels and tuning budget, and differs only in how the "
    r"prompt is represented: a frozen text embedding (B1, B2), the generator's hidden state (H1, H2), or its attention to "
    r"the rule (A2).",
    r"\paragraph{How the results answer it.} Two tests, both on the 22 held-out test groups. (1) \emph{Who will break "
    r"which rule?} Table~4 (and Tables~8, 10--12, Figures~7--8) scores each predictor's per-rule violation probability "
    r"against what the model actually did. (2) \emph{Do the predictors understand why risk changes?} Figures~1--4 measure "
    r"how much a rule's risk moves when only one factor changes (its position, appending another rule, swapping one "
    r"companion rule, or swapping the task), and Table~5 (with Tables~9, 14, 18, 21, 25) asks whether each predictor "
    r"forecasts those changes, not just the average level. A probe that only learned ``more rules, more risk'' would pass "
    r"neither test well.",
])
