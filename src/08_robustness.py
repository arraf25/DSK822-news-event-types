import pandas as pd
from helpers import TYPES, group_means


def main():
    ev = pd.read_parquet("data/clean/events_with_cars.parquet")
    year = pd.to_datetime(ev["date"]).dt.year
    single = ev["single_type"]
    samples = {
        "main sample": ev[single],
        "all firm days": ev,
        "without 2023": ev[single & (year != 2023)],
        "2009 to 2019": ev[single & (year <= 2019)],
        "2020 to 2023": ev[single & (year >= 2020)],
    }
    parts = [
        group_means(d, f"car_{window}").reindex(TYPES).assign(sample=name, window=window)
        for name, d in samples.items()
        for window in ["main", "day0", "day0_1", "drift"]
    ]
    out = pd.concat(parts).rename_axis("type").reset_index()
    out.to_csv("results/robustness.csv", index=False)
    print(out[out["window"] == "main"].pivot(index="type", columns="sample", values="mean").round(2))


if __name__ == "__main__":
    main()
