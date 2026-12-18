import time
import numpy as np
import pandas as pd
import pysentiment2 as ps
from sklearn.metrics import roc_auc_score
from transformers import pipeline
from helpers import group_means

N = 10000
SEED = 2026
# Headlines that report the price move itself ("shares are trading higher") describe the return,
# they do not predict it
MOVE = (
    r"(?:shares|stock)s? (?:are |is |were |was )?(?:trading |moving )?(?:higher|lower|up|down)"
    r"|trading (?:higher|lower)"
    r"|\b(?:jumps?|soars?|plunges?|tumbles?|slides?|surges?|sinks?|spikes?|rall(?:y|ies)|gains?"
    r"|drops?|falls?|rises?)\b"
)


def lm_score(titles):
    lm = ps.LM()
    return np.array([lm.get_score(lm.tokenize(t))["Polarity"] for t in titles])


def finbert_score(titles):
    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True, device=-1)
    probs = [{d["label"]: d["score"] for d in out} for out in clf(titles, batch_size=64)]
    return np.array([p["positive"] - p["negative"] for p in probs])


def group(score, cut):
    return np.where(score > cut, "positive", np.where(score < -cut, "negative", "neutral"))


def main():
    ev = pd.read_parquet("data/clean/events_with_cars.parquet")
    earn = ev[ev["single_type"] & (ev["type"] == "earnings")]
    earn = earn.sample(N, random_state=SEED).reset_index(drop=True)
    titles = earn["title"].tolist()
    for name, score in [("lm", lm_score), ("finbert", finbert_score)]:
        t0 = time.time()
        earn[name] = score(titles)
        print(name, "headlines per second:", round(N / (time.time() - t0)))
    earn["lm_group"] = group(earn["lm"], 0)
    earn["finbert_group"] = group(earn["finbert"], 0.5)
    earn["describes_move"] = earn["title"].str.contains(MOVE, case=False, regex=True)
    print("share describing the move:", round(earn["describes_move"].mean(), 3))

    parts = []
    for subset, d in [("all", earn), ("no move words", earn[~earn["describes_move"]])]:
        for model in ["lm", "finbert"]:
            auc = roc_auc_score(d["car_main"] > 0, d[model])
            n = d[f"{model}_group"].value_counts()
            for window in ["pre", "main", "drift"]:
                m = group_means(d, f"car_{window}", group=f"{model}_group")
                parts.append(m.assign(n=n, subset=subset, model=model, auc=round(auc, 3), window=window))
    table = pd.concat(parts).rename_axis("group").reset_index()
    table.to_csv("results/sentiment_earnings.csv", index=False)
    print(table[table["window"] == "main"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
