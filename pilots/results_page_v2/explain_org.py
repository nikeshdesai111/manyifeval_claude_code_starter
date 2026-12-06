"""How does the organisation of a task's natural response relate to positional sensitivity? (TRAIN only, exploratory;
observed violation rates, no predictor involved.)

Instructions: bullet lists and paragraphs (named in advance from C2.17); lists of three or more instructions.
Organisation features of the TASK's natural responses (METHODOLOGY 3.5): F2 = mean share of lines that are list
items, headings or table rows ("list-like"; primary), F1 = share opening with a heading-like line, F3 = mean log words
per sentence. The three tasks of a pool see the SAME exact instruction in the SAME lists, so every comparison is within
pool: tasks ranked 1 (least) to 3 (most) by the feature, and a within-pool regression on the feature.

Per (pool, task, instruction), mean over k = 3..10 of per-k rates:
  first / interior / last     violation rate when the instruction is in the first slot, an interior slot, the last slot
  last_excess  = last - interior        first_excess = first - interior
  interior_slope   slope of the rate on the relative slot among interior slots (k >= 4)
  overall_slope    slope on the relative slot over all slots
  lo_last_excess, lo_first_excess   the same two contrasts on the log-odds scale (counts pooled over k, +0.5 smoothing)
Analyses (pool bootstrap 2,000 draws, seed 20261203; two-sided p = 2 x min(share <= 0, share >= 0)):
  profile    mean first / interior / last rate by within-pool rank
  contrast   most minus least list-like task of the pool, for every measure
  slope      within-pool regression coefficient of the measure on the feature; "adjusted" adds the task's interior
             rate m and m(1 - m) (starting risk and the room a probability has to move)
  k bands    the last_excess contrast for k = 3-5 and k = 6-9
What a violation is (explain_org_text.py): share of responses with no bullets / too few / too many, by rank and slot.
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_org.py
Writes tables/explain_org_train.csv, explain_org_text_train.csv, explain_org_examples_train.csv
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_guard
explain_guard.require_named(os.environ.get("MIFE_K10_SPLIT", "train"), "PRESPEC_position_explanations")   # before any data import
import numpy as np, pandas as pd
import explain_t3 as T3
from mife.k10paper import kdata
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
# Held-out pools only under the hashed PRESPEC_position_explanations (guard above); the original chain lists only
# unless MIFE_EXPLAIN_LISTS=all. The response-text table and the example pools are TRAIN only.
LISTS = os.environ.get("MIFE_EXPLAIN_LISTS", "original")
OSFX = "" if LISTS == "original" else "_alllists"
FEAT, TB = T3.FEAT, HERE / "tables"
TYPES = {"detectable_format:number_bullet_lists": "bullet list", "length_constraints:number_paragraphs": "paragraphs"}
MEAS = ["first", "interior", "last", "last_excess", "first_excess", "interior_slope", "overall_slope", "lo_last_excess", "lo_first_excess"]
BOOT, SEED = (2000 if SPLIT == "train" else 10000), 20261203
lg = lambda p: np.log(p / (1 - p))


def measures(x):
    """x: rows (prompt, instruction) of one type with v, n, position, k. -> per (pool, task, instruction) measures."""
    x = x.assign(cls=np.where(x.position == 1, "first", np.where(x.position == x.k, "last", "interior")),
                 u=(x.position - 1) / (x.k - 1))
    key = ["group_id", "task_key", "rule_id"]
    c = x.groupby(key + ["k", "cls"]).agg(v=("v", "sum"), n=("n", "sum"))
    r = (c.v / c.n).unstack("cls")
    out = r.groupby(level=[0, 1, 2]).mean()
    out["last_excess"], out["first_excess"] = out["last"] - out["interior"], out["first"] - out["interior"]
    tot = c.groupby(level=[0, 1, 2, 4]).sum()
    sm = lg((tot.v + 0.5) / (tot.n + 1)).unstack("cls")
    out["lo_last_excess"], out["lo_first_excess"] = sm["last"] - sm["interior"], sm["first"] - sm["interior"]
    def slope(d):
        g = [d[c_].values for c_ in key + ["k"]]
        y = d.v / d.n
        yc, uc = y - y.groupby(g).transform("mean"), d.u - d.u.groupby(g).transform("mean")
        s = pd.DataFrame({"a": uc * yc, "b": uc * uc}).groupby(g).sum()
        return (s.a / s.b).groupby(level=[0, 1, 2]).mean()
    out["overall_slope"] = slope(x)
    out["interior_slope"] = slope(x[(x.cls == "interior") & (x.k >= 4)])
    out.index.names = key
    for b, (k0, k1) in {"k3_5": (3, 5), "k6_9": (6, 9)}.items():
        rb = r[(r.index.get_level_values("k") >= k0) & (r.index.get_level_values("k") <= k1)].groupby(level=[0, 1, 2]).mean()
        out["last_excess_" + b] = rb["last"] - rb["interior"]
    return out.reset_index()


def boot(groups):
    rng = np.random.default_rng(SEED)
    G = len(groups)
    idx = rng.integers(0, G, size=(BOOT, G))
    M = np.zeros((BOOT, G))
    np.add.at(M, (np.repeat(np.arange(BOOT), G), idx.ravel()), 1.0)
    return np.vstack([np.ones((1, G)), M])


def summ(v):
    bt = v[1:][np.isfinite(v[1:])]
    return dict(est=float(v[0]), lo=float(np.quantile(bt, 0.025)), hi=float(np.quantile(bt, 0.975)),
                p_two=float(min(1.0, 2 * min(((bt <= 0).sum() + 1) / (len(bt) + 1), ((bt >= 0).sum() + 1) / (len(bt) + 1)))))


def analyse(Mx, feat, cols, tag):
    """Within-pool analyses of the columns `cols` against feature `feat`. Returns rows."""
    groups = sorted(Mx.group_id.unique())
    gi = Mx.group_id.map({g: i for i, g in enumerate(groups)}).values
    m = boot(groups)
    G = len(groups)
    rk = Mx.groupby("group_id")[feat].rank(method="first").astype(int).values
    rows = []
    def mean_by_pool(v, mask):
        s, n = np.bincount(gi[mask], v[mask], G), np.bincount(gi[mask], minlength=G).astype(float)
        return (m @ s) / (m @ n)
    for c in cols:
        v = Mx[c].values.astype(float)
        ok = np.isfinite(v)
        for r in (1, 2, 3):
            rows.append(dict(analysis="profile", feature=feat, measure=c, level=f"rank {r}", **summ(mean_by_pool(v, ok & (rk == r))), **tag))
        hi, lo = v[rk == 3], v[rk == 1]                 # one task per rank per pool, same pool order
        g3, g1 = gi[rk == 3], gi[rk == 1]
        d = np.zeros(G); d[g3] += hi; d[g1] -= lo
        okp = np.isfinite(d)
        rows.append(dict(analysis="contrast", feature=feat, measure=c, level="most minus least", **summ((m[:, okp] @ d[okp]) / m[:, okp].sum(1)), **tag))
        # within-pool regression (unadjusted; adjusted for interior rate m and m(1 - m))
        f = Mx[feat].values
        base = Mx["interior"].values
        for nm, Z in (("slope", np.column_stack([f])), ("slope adjusted for starting risk", np.column_stack([f, base, base * (1 - base)]))):
            if nm != "slope" and c in ("interior", "first", "last"):
                continue
            use = ok & np.isfinite(Z).all(1)
            cen = lambda a: a - (np.bincount(gi[use], a, G) / np.maximum(np.bincount(gi[use], minlength=G), 1))[gi[use]]
            Zc, yc = np.column_stack([cen(Z[use][:, j]) for j in range(Z.shape[1])]), cen(v[use])
            p = Z.shape[1]
            XtX = np.zeros((G, p, p)); Xty = np.zeros((G, p))
            for j in range(p):
                Xty[:, j] = np.bincount(gi[use], Zc[:, j] * yc, G)
                for l in range(p):
                    XtX[:, j, l] = np.bincount(gi[use], Zc[:, j] * Zc[:, l], G)
            A, b = np.einsum("rg,gjl->rjl", m, XtX), m @ Xty
            beta = np.array([np.linalg.lstsq(A[i], b[i], rcond=None)[0][0] for i in range(len(m))])
            rows.append(dict(analysis=nm, feature=feat, measure=c, level="per unit of the feature", **summ(beta), **tag))
    return rows


def main():
    PM = kdata.prompts(SPLIT)[["prompt_id", "task_key", "task_text", "is_original"]]
    if LISTS == "original":
        PM = PM[PM.is_original]            # TRAIN: every list
    rows, trows, ex = [], [], []
    for gen in common.GENS:
        d = common.data(gen)[["prompt_id", "position", "rule_id", "type_id", "group_id", "k", "v", "n"]]
        d = d[d.type_id.isin(TYPES) & (d.k >= 3)].merge(PM[["prompt_id", "task_key"]], on="prompt_id", validate="many_to_one")
        TK = pd.read_parquet(FEAT / f"t1_task_{gen}.parquet")
        TK = TK[TK.split == SPLIT][["task_key", "F1", "F2", "F3"]]
        txt = PM.drop_duplicates("task_key").set_index("task_key").task_text
        for ty, nm in TYPES.items():
            Mx = measures(d[d.type_id == ty]).merge(TK, on="task_key", validate="many_to_one")
            tag = dict(split=SPLIT, generator=gen, instruction=nm, n_pools=Mx.group_id.nunique())
            rows += analyse(Mx, "F2", MEAS + ["last_excess_k3_5", "last_excess_k6_9"], tag)
            for f in ("F1", "F3"):
                rows += analyse(Mx, f, ["last_excess", "first_excess", "interior", "lo_last_excess"], tag)
            sdw = (Mx.F2 - Mx.groupby("group_id").F2.transform("mean")).std()
            rows.append(dict(analysis="descriptive", feature="F2", measure="within-pool SD of the feature", level="", est=float(sdw), lo=np.nan, hi=np.nan, p_two=np.nan, **tag))
            for r_, q in ((1, "F2 of the least list-like task"), (3, "F2 of the most list-like task")):
                rk = Mx.groupby("group_id").F2.rank(method="first")
                rows.append(dict(analysis="descriptive", feature="F2", measure=q, level="", est=float(Mx.F2[rk == r_].mean()), lo=np.nan, hi=np.nan, p_two=np.nan, **tag))
            pd.DataFrame(rows).to_csv(TB / f"explain_org_{SPLIT}{OSFX}.csv", index=False)
            if SPLIT != "train":
                continue
            # what a violation is
            tp = FEAT / f"org_text_{gen}.parquet"
            if tp.exists():
                A = pd.read_parquet(tp)
                A = A[A.type_id == ty].merge(TK[["task_key", "F2"]], on="task_key")
                A["rank"] = A.groupby(["group_id", "k", "cls"]).F2.rank(method="first").astype(int)
                groups = sorted(A.group_id.unique()); gi = A.group_id.map({g: i for i, g in enumerate(groups)}).values
                m = boot(groups); G = len(groups)
                for r_ in (1, 2, 3):
                    for cl in ("first", "interior", "last"):
                        mk = ((A["rank"] == r_) & (A.cls == cl)).values
                        den = m @ np.bincount(gi[mk], A.n.values[mk], G)
                        for kind in ("viol", "none", "few", "many", "other"):
                            trows.append(dict(kind=kind, rank=r_, slot=cl, **summ((m @ np.bincount(gi[mk], A[kind].values[mk], G)) / den), **tag))
                pd.DataFrame(trows).drop(columns="p_two").to_csv(TB / "explain_org_text_train.csv", index=False)
            # representative pools: among the ten pools with the widest spread of F2, the three whose
            # most-minus-least last_excess difference is closest to the mean difference over all pools
            rk = Mx.groupby("group_id").F2.rank(method="first")
            hi, lo = Mx[rk == 3].set_index("group_id"), Mx[rk == 1].set_index("group_id")
            diff = hi.last_excess - lo.last_excess
            wide = (hi.F2 - lo.F2).sort_values(ascending=False).index[:10]
            pick = (diff[wide] - diff.mean()).abs().sort_values().index[:3]
            for g in pick:
                for _, r in Mx[Mx.group_id == g].sort_values("F2").iterrows():
                    ex.append(dict(split="train", generator=gen, instruction=nm, group_id=g, task=txt[r.task_key][:110], F2=r.F2,
                                   first=r["first"], interior=r["interior"], last=r["last"], last_excess=r.last_excess))
            pd.DataFrame(ex).to_csv(TB / "explain_org_examples_train.csv", index=False)
            q = pd.DataFrame(rows); q = q[(q.generator == gen) & (q.instruction == nm) & (q.feature == "F2")]
            g_ = lambda a, me, lv: q[(q.analysis == a) & (q.measure == me) & (q.level == lv)].est.iloc[0]
            print(gen, nm, "profile last/interior/first by rank:", [(round(g_("profile", "first", f"rank {r}"), 3), round(g_("profile", "interior", f"rank {r}"), 3), round(g_("profile", "last", f"rank {r}"), 3)) for r in (1, 2, 3)],
                  "contrast last_excess", round(g_("contrast", "last_excess", "most minus least"), 3), flush=True)


if __name__ == "__main__":
    main()
