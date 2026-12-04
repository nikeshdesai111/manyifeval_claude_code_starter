"""Held-out application of the table-augmented predictors (PRESPEC_table_baseline_ADDENDUM.md, POST HOC).

Fits REF_check (structure only; path check), T, B2+T and H2+T once on all 50 TRAIN pools with the recorded K10 recipe
(same code path as cv.refit, but written under results/k10_paper/explain/, never under the frozen v2 tree) and applies
them to the 22 held-out pools. One model at a time (one MPS job at a time):
  PYTHONPATH=src MIFE_V2_HESS=mps .venv/bin/python pilots/results_page_v2/explain_fit_test.py <model>
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_fit as XF  # noqa: E402
from mife.k10paper import cv, predict  # noqa: E402
from mife.k10paper.paths import OUT  # noqa: E402
from mife.probing.v2 import ridge  # noqa: E402

EXPL = OUT / "explain"
NAMES = ["REF_check", "T", "B2+T", "H2+T"]


def guard():
    spec, sha = HERE / "PRESPEC_table_baseline_ADDENDUM.md", HERE / "PRESPEC_table_baseline_ADDENDUM.sha256"
    if not (spec.exists() and sha.exists()) or hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit("refused: PRESPEC_table_baseline_ADDENDUM.md is not hashed or has changed")


def main(model: str):
    guard()
    cv.Data = XF.XData
    E = cv.Engine(model, 1)
    S = XF.specs_for(model)
    mdir = EXPL / "models" / model
    pdir = EXPL / "predictions_test" / model
    mdir.mkdir(parents=True, exist_ok=True); pdir.mkdir(parents=True, exist_ok=True)
    B = predict.TestBlocks(model)  # checks the K10 TEST pre-specification
    Ttest = XF.build_T("test")
    assert Ttest.shape[0] == len(B.PR)
    types = B.PR["type_id"].values
    def rows_of(bl, r):
        return np.asarray(Ttest[r], dtype=np.float64) if bl == "T" else B.rows(bl, r)
    for name in NAMES:
        if (pdir / f"{name}.parquet").exists():
            print(model, name, "exists", flush=True); continue
        spec, st = S[name]
        blocks = [b for b, _ in spec.blocks]
        widths = E.D.widths(blocks)
        t0, nconv, fbt = time.time(), [], []
        p = np.full(len(B.PR), np.nan)
        save = {}
        for t in E.units():
            fit, _ = E.rows("final", t)
            rows = np.nonzero(types == t)[0]
            if E.fallback[("final", t)][0]:
                _, v, n = E.fallback[("final", t)]
                p[rows] = (v + 0.5) / (n + 1); fbt.append(t); save[f"{t}__p"] = (v + 0.5) / (n + 1)
                continue
            Xf, _, mu, sd, weff, bases = E.prepare(blocks, widths, fit, np.zeros(0, int), ("final", t))
            h = ridge.fit(Xf, E.D.v[fit], E.D.n[fit], E.lam_vector(spec, st, weff), mu, sd)
            del Xf
            w, c = [], 0
            for V, we in zip(bases, weff):
                a = h.w[c:c + we]
                w.append(a if V is None else V @ a)
                c += we
            w = np.concatenate(w)
            if not h.converged:
                nconv.append(t)
            save.update({f"{t}__mean": mu, f"{t}__scale": sd, f"{t}__w": w, f"{t}__b": h.b})
            for s in range(0, len(rows), predict.CH):
                r = rows[s:s + predict.CH]
                X = np.concatenate([rows_of(bl, r) for bl in blocks], 1)
                p[r] = ridge.expit(((X - mu) / sd) @ w + h.b)
        assert np.isfinite(p).all()
        df = B.PR[["prompt_id", "position", "rule_id", "type_id"]].copy()
        df["selected"] = p
        if name == "REF_check":
            ref = pd.read_parquet(OUT / "test" / "predictions" / model / "obj1" / "REF_structure.parquet", columns=["prompt_id", "position", "rule_id", "selected"])
            m = df.merge(ref, on=["prompt_id", "position", "rule_id"], validate="one_to_one", suffixes=("", "_saved"))
            dmax = float(np.abs(m.selected - m.selected_saved).max())
            print(model, "REF_check max |diff| vs saved held-out REF_structure:", dmax, flush=True)
            assert len(m) == len(df) and dmax < 1e-6, "the all-TRAIN refit path does not reproduce the saved held-out structure-only predictions"
        np.savez(mdir / f"{name}.npz", **{k: np.asarray(v) for k, v in save.items()})
        df.to_parquet(pdir / f"{name}.parquet")
        (pdir / f"{name}.json").write_text(json.dumps({"model": model, "spec": name, "blocks": [list(b) for b in spec.blocks], "setting": st,
                                                       "n_fitting_groups": 50, "not_converged": nconv, "fallback_types": fbt,
                                                       "wall_s": round(time.time() - t0, 1), "prespec": "PRESPEC_table_baseline_ADDENDUM.md"}))
        print(model, name, "done; not converged:", nconv, "wall_s", round(time.time() - t0, 1), flush=True)
        E.D.drop(keep={"S", "T", "ER", "EP"})


if __name__ == "__main__":
    main(sys.argv[1])
