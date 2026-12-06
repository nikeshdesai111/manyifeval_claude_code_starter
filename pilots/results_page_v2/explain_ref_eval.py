"""E2 / E3 of PLAN_factor_explanations_2026-12-04 (TRAIN only, exploratory): do references built from one- and
two-instruction behaviour (explain_ref_build.py) predict the controlled shifts in lists of THREE OR MORE instructions,
and do they account for the probe's advantage there?

Row-level reference features for every (prompt, target A) with k >= 3 (references come from k <= 2 only, so scored
outcomes and reference responses are disjoint):
  exact level (the pool's own instructions; generation-assisted; deviations beyond the instruction type)
    P  placement       pi_dev(A) x [A is last],  pi_dev(A) x (slot - 1) / (k - 1)
    O  order           sum over companions B with a reference of +/- rO(A,B) / 2   (+ if B is before A)
    L  load            v_dev(A) x (k - 1)
    D  disruptiveness  sum over companions B of d_dev(B)
    G  compatibility   sum over companions B with a reference of rI(A,B)
  type level (instruction types, cross-fitted from other pools; what a per-type structural table can already learn)
    tALL  the same five constructions with the type-level tables
A reference that fails the 0.70 reliability gate for its instruction type is set to zero (MIFE_REF_GATE=0: no gate,
sensitivity). Augmented predictor  base + X, built on the SHIFT (the registered estimand): the base's predicted shift
plus a per-type linear combination of the block's feature shifts, fitted by weighted least squares within the engine's
cells to (observed shift - base's predicted shift), out of fold by pool. (A first version fitted the combination on
row-level residuals; that degraded every predictor, including with type-level features, because level residuals carry
between-prompt variation unrelated to the contrast. It is not used.) Bases: 0 (the reference alone), T (structure +
table, no text, no state), B2+T, H2+T; and B2, H2 for the joint exact block.
Scoring: the encompassing engine unchanged (registered matched contrasts, weights, noise correction, cells = `type`),
restricted to contrasts among lists of three or more. Pool bootstrap 2,000 draws, seed 20261203 (features and
augmentation coefficients are held fixed across draws: intervals are conditional on them).
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_ref_eval.py
Writes tables/explain_ref_eval_train[_ungated].csv
"""
import gc, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import encompassing as ENC
from mife.k10paper import kdata
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
from mife.k10paper.paths import OUT as KOUT
assert SPLIT == "train", "TRAIN only (no hashed specification for held-out pools)"
GATE = os.environ.get("MIFE_REF_GATE", "1") == "1"
SFX = "" if GATE else "_ungated"
REFS = KOUT / "explain" / "refs"
BOOT = 2000
BLOCKS = {"P": ["eP_last", "eP_rel"], "O": ["eO"], "L": ["eL"], "D": ["eD"], "G": ["eG"],
          "ALLx": ["eP_last", "eP_rel", "eO", "eL", "eD", "eG"], "tALL": ["tP_last", "tP_rel", "tO", "tL", "tD", "tG"]}
BASES = ["T", "B2+T", "H2+T"]
lst = lambda o: list(o) if not isinstance(o, str) else (o.split("|") if "|" in o else list(eval(o)))


def features(gen, fog):
    inst, pr, TT = (pd.read_parquet(REFS / f"{n}_{gen}.parquet") for n in ("inst", "pair", "type"))
    for q in ("pi_dev", "v_dev", "d_dev"):
        inst[q] = np.where(inst["ok_" + q] | (not GATE), inst[q], 0.0)
    for q in ("rI", "rO"):
        pr[q] = np.where(pr["ok_" + q] | (not GATE), pr[q], 0.0)
    P = kdata.prompts("train")
    P = P[P.k >= 3][["prompt_id", "group_id", "k", "ordered_rule_ids"]]
    tt = {f: d.set_index(["tA", "tB"]) for f, d in TT.groupby("fold")}
    out_pid, out_rule, F = [], [], []
    for g, Pg in P.groupby("group_id", sort=False):
        ig = inst[inst.group_id == g].reset_index(drop=True)
        rid = {r: i for i, r in enumerate(ig.A)}
        n = len(ig)
        ty = ig.tA.values
        t = tt[fog[g]]
        key = pd.MultiIndex.from_product([ty, ty])
        g_ = lambda c: t[c].reindex(key).values.reshape(n, n)
        TG, TO = g_("I_tt") - g_("I_add"), (g_("O_tt") - g_("O_row")) / 2
        tDv = g_("I_col")[0] - g_("I_grand")[0]
        tLv, tPv = g_("I_row")[:, 0], g_("O_row")[:, 0]
        RI, RO = np.zeros((n, n)), np.zeros((n, n))
        pg = pr[pr.group_id == g]
        ia, ib = pg.A.map(rid).values, pg.B.map(rid).values
        RI[ia, ib], RO[ia, ib] = pg.rI.values, pg.rO.values / 2
        piv, vv, dv = ig.pi_dev.values, ig.v_dev.values, ig.d_dev.fillna(0).values
        np.fill_diagonal(TG, 0); np.fill_diagonal(TO, 0)
        for pid, k, o in zip(Pg.prompt_id.values, Pg.k.values, Pg.ordered_rule_ids.values):
            rules = lst(o)
            ix = np.array([rid[r] for r in rules])
            s = np.arange(k)
            last, relp = (s == k - 1).astype(float), s / (k - 1)
            sub = np.ix_(ix, ix)
            ord_ = lambda M: np.tril(M[sub], -1).sum(1) - np.triu(M[sub], 1).sum(1)
            F.append(np.column_stack([piv[ix] * last, piv[ix] * relp, ord_(RO), vv[ix] * (k - 1), dv[ix].sum() - dv[ix], RI[sub].sum(1),
                                      tPv[ix] * last, tPv[ix] * relp, ord_(TO), tLv[ix] * (k - 1), tDv[ix].sum() - tDv[ix], TG[sub].sum(1)]))
            out_pid += [pid] * k
            out_rule += rules
    cols = ["eP_last", "eP_rel", "eO", "eL", "eD", "eG", "tP_last", "tP_rel", "tO", "tL", "tD", "tG"]
    X = pd.DataFrame(np.vstack(F), columns=cols)
    X["prompt_id"], X["rule_id"] = out_pid, out_rule
    return X, cols


def augment(D, base, feats, cells, fog):
    """x_base + per-type OOF combination of the feature shifts, fitted within cells to (y - x_base)."""
    xb = D[f"x_{base}"].values if base != "0" else np.zeros(len(D))
    out = xb.copy()
    r = D.y.values - xb
    X = D[[f"x_{f}" for f in feats]].values
    w = D.w.values
    cell = pd.factorize(pd.MultiIndex.from_frame(D[cells].astype(str)))[0]
    fold = D.group_id.map(fog).values
    # Type-level tables are cross-fitted, so they differ slightly between folds. Inside a cell that would look like
    # variation in the feature although it is only the fold. Features are therefore centred within cell x fold.
    cf = pd.factorize(pd.Series(cell).astype(str) + "|" + pd.Series(fold).astype(str))[0]
    sw_cf = np.bincount(cf, w)
    X = X - np.column_stack([(np.bincount(cf, w * X[:, j]) / sw_cf)[cf] for j in range(X.shape[1])])
    ty = D.type_id.values
    for t in np.unique(ty):
        m = ty == t
        Xt, rt, wt, ct, ft = X[m], r[m], w[m], cell[m], fold[m]
        live = Xt.std(0) > 0
        if not live.any():
            continue
        Xt = Xt[:, live]
        add = np.zeros(m.sum())
        for ff in np.unique(ft):
            tr = ft != ff
            c_, inv = np.unique(ct[tr], return_inverse=True)
            sw = np.bincount(inv, wt[tr])
            dm = lambda v: v - (np.bincount(inv, wt[tr] * v) / sw)[inv]
            Xd = np.column_stack([dm(Xt[tr][:, j]) for j in range(Xt.shape[1])])
            rd = dm(rt[tr])
            # a feature that is (nearly) constant inside the cells carries no within-cell information: drop it
            ok = (Xd ** 2 * wt[tr, None]).sum(0) > 1e-3 * ((Xt[tr] - Xt[tr].mean(0)) ** 2 * wt[tr, None]).sum(0)
            if not ok.any():
                continue
            Xd = Xd[:, ok]
            A = (Xd * wt[tr, None]).T @ Xd
            beta = np.linalg.solve(A + 1e-4 * np.trace(A) / len(A) * np.eye(len(A)), (Xd * wt[tr, None]).T @ rd)
            add[~tr] = Xt[~tr][:, ok] @ beta
        out[m] += add
    return out


class Engine(ENC.Engine):
    def solve(self, m):
        out = super().solve(m)
        g0 = out["r2true_within_gain_#gap"]
        for x in BLOCKS:
            gx = out[f"r2true_within_gain_#gap|{x}"]
            out[f"gap_closed_abs|{x}"] = g0 - gx
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"gap_closed_share|{x}"] = 1 - gx / g0
        r0 = out["r2true_within_gain_#reg"]
        out["gap_closed_abs_registered|ALLx"] = r0 - out["r2true_within_gain_#reg|ALLx"]
        return out

    def run(self, b=BOOT, seed=ENC.SEED, batch=None):
        """As ENC.Engine.run, tolerating quantities that are undefined (e.g. the slope between two identical predictors)."""
        G = len(self.groups)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, G, size=(b, G))
        M = np.zeros((b, G))
        np.add.at(M, (np.repeat(np.arange(b), G), idx.ravel()), 1.0)
        pt = self.solve(np.ones((1, G)))
        batch = max(1, int(2e8 / max(1, self.n_multi * len(self.names) * 8)))
        res = {k: [] for k in pt}
        for s_ in range(0, b, batch):
            for k_, v in self.solve(M[s_:s_ + batch]).items():
                res[k_].append(v)
        rows = []
        for k_, v in pt.items():
            if k_.startswith(("beta_", "calib_", "rtrue_")):
                continue
            bt = np.concatenate(res[k_])
            bt = bt[np.isfinite(bt)]
            rows.append({"quantity": k_, "est": float(v[0]), "lo": float(np.quantile(bt, 0.025)) if len(bt) else np.nan,
                         "hi": float(np.quantile(bt, 0.975)) if len(bt) else np.nan, "p_le0": float(np.mean(bt <= 0)) if len(bt) else np.nan})
        return pd.DataFrame(rows)


def main():
    fog = kdata.fold_of_group()
    orig = common.data
    rows = []
    for gen in common.GENS:
        d = orig(gen)
        for name in BASES:
            x = pd.read_parquet(KOUT / "explain" / "predictions" / gen / f"{name}.parquet", columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": name})
            d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
            assert d[name].notna().all()
        X, cols = features(gen, fog)
        d = d.merge(X, on=["prompt_id", "rule_id"], how="left", validate="one_to_one")
        assert d.loc[d.k >= 3, cols].notna().all().all()
        d[cols] = d[cols].fillna(0.0)
        ENC.PREDS, ENC.COMPS = BASES + ["B2", "H2"] + cols, []          # features ride through build() as pseudo-predictors
        common.data = lambda g, _d=d: _d
        F = ENC.build(gen)
        common.data = orig
        del d, X; gc.collect()
        F.pop("task")
        keep = {"position": lambda D: D[D.k >= 3], "position_matched": lambda D: D[D.k >= 3], "append": lambda D: D[D.k_before >= 3], "companion": lambda D: D[D.k >= 3]}
        for factor, (D, ctl) in F.items():
            D = keep[factor](D).copy()
            preds = BASES + ["B2", "H2"]
            comps = [("#gap", "B2+T", "H2+T"), ("#reg", "B2", "H2")]
            for xn, feats in BLOCKS.items():
                for b in ["0"] + BASES:
                    D[f"x_{b}+{xn}"] = augment(D, b, feats, ctl["type"], fog)
                    preds.append(f"{b}+{xn}")
                comps += [(f"#own_T|{xn}", "T", f"T+{xn}"), (f"#own_text|{xn}", "B2+T", f"B2+T+{xn}"), (f"#own_probe|{xn}", "H2+T", f"H2+T+{xn}"),
                          (f"#gap|{xn}", f"B2+T+{xn}", f"H2+T+{xn}")]
            for b in ("B2", "H2"):
                D[f"x_{b}+ALLx"] = augment(D, b, BLOCKS["ALLx"], ctl["type"], fog)
                preds.append(f"{b}+ALLx")
            comps.append(("#reg|ALLx", "B2+ALLx", "H2+ALLx"))
            ENC.PREDS, ENC.COMPS = preds, comps
            groups = sorted(D.group_id.unique())
            eng = Engine(D, ctl["type"], groups)
            r = eng.run(b=BOOT)
            r.insert(0, "n_contrasts", len(D)); r.insert(0, "factor", factor); r.insert(0, "generator", gen); r.insert(0, "split", "train")
            rows.append(r)
            q = r.set_index("quantity").est
            print(gen, factor, "gap", round(q["r2true_within_gain_#gap"], 4), {x: (round(q[f"r2true_within_0+{x}"], 4), round(q[f"r2true_within_gain_#own_T|{x}"], 4), round(q[f"gap_closed_abs|{x}"], 4)) for x in BLOCKS}, flush=True)
            del eng, D; gc.collect()
            pd.concat(rows, ignore_index=True).to_csv(HERE / "tables" / f"explain_ref_eval_train{SFX}.csv", index=False)


if __name__ == "__main__":
    main()
