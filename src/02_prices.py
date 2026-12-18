import zipfile
import pandas as pd

DATA = "data/fnspid"
OUT = "data/clean"
START, END = "2008-12-01", "2023-12-31"


def load_prices(tickers):
    z = zipfile.ZipFile(f"{DATA}/full_history.zip")
    series = {}
    for t in tickers:
        name = f"full_history/{t}.csv"
        try:
            p = pd.read_csv(z.open(name), usecols=["date", "adj close"])
        except KeyError:
            continue
        p = p[(p["date"] >= START) & (p["date"] <= END)]
        series[t] = p.set_index("date")["adj close"]
    px = pd.DataFrame(series)
    px.index = pd.to_datetime(px.index)
    return px.sort_index()


def main():
    news = pd.read_parquet(f"{OUT}/news_clean.parquet", columns=["Stock_symbol"])
    tickers = sorted(news["Stock_symbol"].unique()) + ["SPY"]
    px = load_prices(tickers)
    px = px[px["SPY"].notna()]
    px = px.where(px > 0)

    # Simple returns, since log returns of volatile stocks drift below the index
    ret = px.pct_change(fill_method=None) * 100
    ar = ret.drop(columns="SPY").sub(ret["SPY"], axis=0)

    # Very large daily moves are usually data errors (splits, ticker reuse)
    ar = ar.where(ar.abs() <= 50)
    ar.astype("float32").to_parquet(f"{OUT}/abnormal_returns.parquet")
    print("trading days", len(ar), "tickers", ar.shape[1], "SPY first day", px.index[0].date())
    stock = ret.drop(columns="SPY")
    print("share of returns removed:", round((stock.abs() > 50).sum().sum() / stock.notna().sum().sum(), 5))


if __name__ == "__main__":
    main()
