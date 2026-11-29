"""Task-strength analysis on SYNTHETIC data: the logit AME recovers an injected effect; the rule needs >= 5 pp."""
import numpy as np
import pandas as pd

from mife.difficulty import taskstrength as TS


def _synth(effect_logit: float, n_seed: int = 7, rng_seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    rows = []
    for s in range(n_seed):
        for t in range(14):
            for m in ("a", "b", "c"):
                for lvl in ("easy", "medium", "hard"):
                    for _ in range(5):
                        eta = -0.3 + 0.1 * t - 0.2 * (m == "b") + (effect_logit if lvl == "hard" else 0.0)
                        rows.append({"seed": f"s{s}", "type_id": f"t{t}", "model_key": m, "tlev": lvl,
                                     "prompt_tokens": 300 + rng.normal(0, 10), "response_tokens": 400 + rng.normal(0, 50),
                                     "viol": float(rng.random() < 1 / (1 + np.exp(-eta)))})
    return pd.DataFrame(rows)


def test_ame_recovers_effect_and_rule():
    big = TS.evaluate(_synth(0.8), n_boot=200)
    assert big["ame"] > 0.12 and big["ci90"][0] > 0 and big["passes"]
    null = TS.evaluate(_synth(0.0, rng_seed=3), n_boot=200)
    assert abs(null["ame"]) < 0.05 and not null["passes"]
