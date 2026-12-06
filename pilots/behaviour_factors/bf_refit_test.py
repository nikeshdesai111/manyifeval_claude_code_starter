"""Secondary robustness check of PRESPEC_ordered_relationships: full refits with the ordered-companion block.
Two phases, so that nothing held-out is touched before the specification is hashed:
  fit    TRAINING POOLS ONLY. REF_check (structure only), B2+O and H2+O fitted once on all 50 training pools with the
         recorded K10 recipe (same code path as pilots/results_page_v2/explain_fit_test.py); heads saved under
         pilots/behaviour_factors/refits/models/<model>/.
  apply  held-out pools, only under the hashed specification (bf_guard): saved heads applied to the 22 held-out pools;
         REF_check must reproduce the saved held-out structure-only predictions to below 1e-6 before anything is written.
  PYTHONPATH=src MIFE_V2_HESS=mps .venv/bin/python pilots/behaviour_factors/bf_refit_test.py fit|apply <model>
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NAMES = ["REF_check", "B2+O", "H2+O"]


def fit(model):
    import bf_refit as BR          # installs the O / Bd / N blocks on explain_fit's data class
    EF = BR.EF
    from mife.k10paper import cv
    from mife.probing.v2 import ridge
    cv.Data = BR.BData
    E = cv.Engine(model, 1)
    S = dict(BR.specs_for(model)); S["REF_check"] = (cv.Spec("REF_check", (("S", "S"),)), {})
    mdir = HERE / "refits" / "models" / model
    mdir.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        if (mdir / f"{name}.npz").exists():
            print(model, name, "exists", flush=True); continue
        spec, st = S[name]
        blocks = [b for b, _ in spec.blocks]
        widths = E.D.widths(blocks)
        t0, nconv, save = time.time(), [], {}
        for t in E.units():
            fitr, _ = E.rows("final", t)
            if E.fallback[("final", t)][0]:
                _, v, n = E.fallback[("final", t)]
                save[f"{t}__p"] = (v + 0.5) / (n + 1); continue
            Xf, _, mu, sd, weff, bases = E.prepare(blocks, widths, fitr, np.zeros(0, int), ("final", t))
            h = ridge.fit(Xf, E.D.v[fitr], E.D.n[fitr], E.lam_vector(spec, st, weff), mu, sd)
            del Xf
            w, c = [], 0
            for V, we in zip(bases, weff):
                a = h.w[c:c + we]; w.append(a if V is None else V @ a); c += we
            if not h.converged: nconv.append(t)
            save.update({f"{t}__mean": mu, f"{t}__scale": sd, f"{t}__w": np.concatenate(w), f"{t}__b": h.b})
        np.savez(mdir / f"{name}.npz", **{k: np.asarray(v) for k, v in save.items()})
        (mdir / f"{name}.json").write_text(json.dumps({"model": model, "spec": name, "blocks": [list(b) for b in spec.blocks], "setting": st,
                                                       "n_fitting_groups": 50, "not_converged": nconv, "wall_s": round(time.time() - t0, 1)}))
        print(model, name, "fitted; not converged:", nconv, "wall_s", round(time.time() - t0, 1), flush=True)
        E.D.drop(keep={"S", "O", "ER", "EP"})


def apply(model):
    import bf_guard
    bf_guard.require("test")       # before any held-out import
    import bf_refit as BR
    EF = BR.EF
    from mife.k10paper import predict
    from mife.k10paper.paths import OUT
    from mife.probing.v2 import ridge
    B = predict.TestBlocks(model)
    Ttest = np.asarray(EF.build_T("test"))
    assert Ttest.shape[0] == len(B.PR)
    types = B.PR["type_id"].values
    mdir, pdir = HERE / "refits" / "models" / model, HERE / "refits" / "predictions_test" / model
    pdir.mkdir(parents=True, exist_ok=True)
    rows_of = lambda bl, r: np.asarray(Ttest[r][:, BR.SEL[bl]], dtype=np.float64) if bl in BR.SEL else B.rows(bl, r)
    for name in NAMES:
        meta = json.loads((mdir / f"{name}.json").read_text()); blocks = [b for b, _ in meta["blocks"]]
        z = np.load(mdir / f"{name}.npz")
        p = np.full(len(B.PR), np.nan)
        for t in np.unique(types):
            rows = np.nonzero(types == t)[0]
            if f"{t}__p" in z:
                p[rows] = float(z[f"{t}__p"]); continue
            mu, sd, w, b = z[f"{t}__mean"], z[f"{t}__scale"], z[f"{t}__w"], float(z[f"{t}__b"])
            for s in range(0, len(rows), predict.CH):
                r = rows[s:s + predict.CH]
                p[r] = ridge.expit(((np.concatenate([rows_of(bl, r) for bl in blocks], 1) - mu) / sd) @ w + b)
        assert np.isfinite(p).all()
        df = B.PR[["prompt_id", "position", "rule_id", "type_id"]].copy(); df["selected"] = p
        if name == "REF_check":
            ref = pd.read_parquet(OUT / "test" / "predictions" / model / "obj1" / "REF_structure.parquet", columns=["prompt_id", "position", "rule_id", "selected"])
            m = df.merge(ref, on=["prompt_id", "position", "rule_id"], validate="one_to_one", suffixes=("", "_saved"))
            dmax = float(np.abs(m.selected - m.selected_saved).max())
            print(model, "REF_check max |diff| vs saved held-out structure-only predictions:", dmax, flush=True)
            assert len(m) == len(df) and dmax < 1e-6
        df.to_parquet(pdir / f"{name}.parquet")
        print(model, name, "applied", flush=True)


if __name__ == "__main__":
    {"fit": fit, "apply": apply}[sys.argv[1]](sys.argv[2])
