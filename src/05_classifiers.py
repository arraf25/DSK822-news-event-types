import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from helpers import TYPES, classify

SEED = 2026

# Type descriptions for the zero shot classifier (cosine similarity, as in coding challenge 4)
DESCRIPTIONS = {
    "analyst_up": "An analyst upgrades the stock rating to buy or outperform.",
    "analyst_down": "An analyst downgrades the stock rating to sell or underperform.",
    "analyst_other": "An analyst initiates coverage, maintains a rating or changes the price target.",
    "earnings": "The company reports quarterly earnings, revenue, EPS or guidance.",
    "mna": "A merger or acquisition: the company buys another company or is acquired.",
    "legal": "A lawsuit, class action, investigation, fine, settlement or regulatory decision such "
             "as the FDA.",
    "other": "General stock market news, opinion or commentary about investing.",
}


def load_labels():
    lab = pd.read_excel("labels/label_sheet_filled.xlsx", sheet_name="Labels")
    key = pd.read_csv("labels/sample_key.csv")
    lab = lab[["label_id", "about_firm", "label", "unsure"]].merge(key, on="label_id")
    lab = lab.dropna(subset=["label"])
    lab["label"] = lab["label"].str.strip()
    lab["rule_type"] = lab["title"].map(classify)
    return lab


def design_weights(kept, news):
    # One over the probability that a kept headline entered the sample, given its keyword type
    all_kept = news[news["kept"]]
    n_type = all_kept["title"].map(classify).value_counts()
    n_rand = (kept["stratum"] == "kept_random").sum()
    n_strat = kept.loc[kept["stratum"] == "kept_by_type", "rule_type"].value_counts()
    p = kept["rule_type"].map(lambda t: n_strat.get(t, 0) / n_type[t] + n_rand / len(all_kept))
    return 1 / p


def scores(y, pred, w):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=TYPES, sample_weight=w, zero_division=0)
    acc = np.average(np.array(y) == np.array(pred), weights=w)
    return acc, f.mean(), pd.DataFrame({"precision": p, "recall": r, "f1": f}, index=TYPES)


def firm_filter_check(kept, dropped, news):
    # Share of headlines about the tagged firm among kept and dropped headlines
    share_kept = np.average(kept["about_firm"] == "yes", weights=kept["w"])
    share_dropped = (dropped["about_firm"] == "yes").mean()
    rel_kept = share_kept * news["kept"].sum()
    rel_dropped = share_dropped * (~news["kept"]).sum()
    before = (rel_kept + rel_dropped) / len(news)
    keeps = rel_kept / (rel_kept + rel_dropped)
    print(f"about the tagged firm: kept {share_kept:.3f}, dropped {share_dropped:.3f}")
    print(f"before filter {before:.3f}, filter keeps {keeps:.3f}")


def main():
    news = pd.read_parquet("data/clean/news_flagged.parquet", columns=["title", "kept"])
    lab = load_labels()
    kept = lab[lab["stratum"] != "dropped_random"].copy()
    dropped = lab[lab["stratum"] == "dropped_random"]
    kept["w"] = design_weights(kept, news)
    firm_filter_check(kept, dropped, news)

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    t0 = time.time()
    X = model.encode(kept["title"].tolist(), normalize_embeddings=True, batch_size=64)
    print("embedding speed, headlines per second:", round(len(kept) / (time.time() - t0)))
    X_dropped = model.encode(dropped["title"].tolist(), normalize_embeddings=True, batch_size=64)
    y = kept["label"].to_numpy()

    kept["pred_rules"] = kept["title"].map(classify)

    d = model.encode([DESCRIPTIONS[t] for t in TYPES], normalize_embeddings=True)
    kept["pred_zeroshot"] = [TYPES[i] for i in (X @ d.T).argmax(1)]

    # Logistic regression with 5 fold cross validation, the dropped headlines only add training data
    pred = np.empty(len(kept), dtype=object)
    for train, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y):
        clf = LogisticRegression(max_iter=2000, C=4, class_weight="balanced")
        clf.fit(np.vstack([X[train], X_dropped]), np.concatenate([y[train], dropped["label"].to_numpy()]))
        pred[test] = clf.predict(X[test])
    kept["pred_logreg"] = pred

    rows = []
    for name in ["rules", "zeroshot", "logreg"]:
        acc, macro_f1, _ = scores(y, kept[f"pred_{name}"], kept["w"])
        rows.append({"classifier": name, "accuracy": acc, "macro_f1": macro_f1})
    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    print(scores(y, kept["pred_rules"], kept["w"])[2].round(3).to_string())
    cm = pd.DataFrame(confusion_matrix(y, kept["pred_rules"], labels=TYPES), index=TYPES, columns=TYPES)
    table.to_csv("results/classifier_comparison.csv", index=False)
    cm.to_csv("results/confusion_matrix_rules.csv")
    kept.to_csv("labels/labels_with_predictions.csv", index=False)


if __name__ == "__main__":
    main()
