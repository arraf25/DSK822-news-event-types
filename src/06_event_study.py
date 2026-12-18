import numpy as np
import pandas as pd
from helpers import TYPES, classify, group_means

OUT = "data/clean"
WINDOWS = {"pre": (-5, -2), "main": (-1, 1), "day0": (0, 0), "day0_1": (0, 1), "drift": (2, 10)}
FIRST, LAST = -5, 10


def load_events(ar):
    news = pd.read_parquet(f"{OUT}/news_flagged.parquet", columns=["Date", "Stock_symbol", "title", "kept"])
    news = news[news["kept"]]
    ev = pd.DataFrame({"ticker": news["Stock_symbol"], "date": news["Date"].str[:10],
                       "type": news["title"].map(classify), "title": news["title"]})
    # Day 0 is the first trading day on or after the news date (timestamps carry only the date)
    ev["day0"] = ar.index.searchsorted(pd.to_datetime(ev["date"]), side="left")
    ev = ev[(ev["day0"] + FIRST >= 0) & (ev["day0"] + LAST < len(ar)) & ev["ticker"].isin(ar.columns)]
    # One event per firm, day and type, and firm days with several types are kept apart
    ev = ev.drop_duplicates(["ticker", "day0", "type"])
    ev["single_type"] = ev.groupby(["ticker", "day0"])["type"].transform("nunique") == 1
    return ev


def add_cars(ev, ar):
    values = ar.to_numpy(dtype=np.float64)
    c = ev["ticker"].map({t: i for i, t in enumerate(ar.columns)}).to_numpy()
    d = ev["day0"].to_numpy()
    path = np.stack([values[d + k, c] for k in range(FIRST, LAST + 1)], axis=1)
    keep = ~np.isnan(path).any(axis=1)
    ev, path = ev[keep].copy(), path[keep]
    for k in range(FIRST, LAST + 1):
        ev[f"ar_{k}"] = path[:, k - FIRST]
    for name, (a, b) in WINDOWS.items():
        ev[f"car_{name}"] = path[:, a - FIRST : b - FIRST + 1].sum(axis=1)
    ev["date_cluster"] = ev["day0"]
    return ev


def main():
    ar = pd.read_parquet(f"{OUT}/abnormal_returns.parquet")
    ev = add_cars(load_events(ar), ar)
    print("events", len(ev), "single type", int(ev["single_type"].sum()))
    main_ev = ev[ev["single_type"]].copy()

    parts = []
    for name in WINDOWS:
        car = f"car_{name}"
        m = group_means(main_ev, car)
        a = group_means(main_ev.assign(abs_car=main_ev[car].abs()), "abs_car").add_suffix("_abs")
        v = group_means(main_ev, car, base="other").add_suffix("_vs_other")
        parts.append(pd.concat([m, a, v], axis=1).reindex(TYPES).assign(window=name))
    table = pd.concat(parts).rename_axis("type").reset_index()
    table["n"] = table["type"].map(main_ev["type"].value_counts())
    table.to_csv("results/event_study_by_type.csv", index=False)
    print(table[table["window"] == "main"].round(3).to_string(index=False))

    path = []
    for k in range(FIRST, LAST + 1):
        main_ev["cum"] = main_ev[[f"ar_{j}" for j in range(FIRST, k + 1)]].sum(axis=1)
        path.append(group_means(main_ev, "cum").reindex(TYPES).assign(day=k))
    pd.concat(path).rename_axis("type").reset_index().to_csv("results/event_path_by_type.csv", index=False)
    ev.to_parquet(f"{OUT}/events_with_cars.parquet")


if __name__ == "__main__":
    main()
