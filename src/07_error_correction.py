import numpy as np
import pandas as pd
from helpers import TYPES

SEED = 2026
N_BOOT = 1000

# The mean reaction of a predicted type k mixes the true types j:  m_k = sum_j P(true j | predicted k) * mu_j
# With P estimated from the hand labels, the true reactions are mu = P^-1 m.


def corrected(lab, m):
    t = pd.crosstab(lab["pred_rules"], lab["label"], values=lab["w"], aggfunc="sum")
    t = t.reindex(index=TYPES, columns=TYPES).fillna(0) + 0.01  # avoids empty rows
    P = (t.T / t.sum(axis=1)).T.to_numpy()
    return np.linalg.solve(P, m)


def main():
    lab = pd.read_csv("labels/labels_with_predictions.csv")
    es = pd.read_csv("results/event_study_by_type.csv")
    m = es[es["window"] == "main"].set_index("type").reindex(TYPES)["mean"].to_numpy()
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        draw = lab.sample(len(lab), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
        boot.append(corrected(draw, m))
    out = pd.DataFrame({"observed": m, "corrected": corrected(lab, m), "low": np.percentile(boot, 5, axis=0),
                        "high": np.percentile(boot, 95, axis=0)}, index=TYPES)
    out.round(4).to_csv("results/error_correction_main.csv")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
