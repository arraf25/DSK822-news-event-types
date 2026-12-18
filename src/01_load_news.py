import os
import re
import zipfile
import pandas as pd

DATA = "data/fnspid"
OUT = "data/clean"

# Headlines that list many stocks are not news about the tagged firm
LIST_RE = re.compile(
    r"^\d+ (?:stocks|biggest|companies|mid-day|large-cap|mid-cap)|stocks (?:that hit|moving|to watch)"
    r"|biggest (?:movers|price target changes)|52-week (?:high|low)"
    r"|(?:pre-market|after-hours|mid-day) (?:session|movers)|earnings scheduled for"
    r"|^(?:us|u\.s\.) stocks|market update",
    re.IGNORECASE,
)


def price_tickers():
    z = zipfile.ZipFile(f"{DATA}/full_history.zip")
    names = [n for n in z.namelist() if n.startswith("full_history/") and n.endswith(".csv")]
    return set(n.split("/")[-1][:-4].upper() for n in names)


def clean_file(path, tickers):
    parts = []
    counts = {"rows": 0, "ticker": 0, "price": 0, "list": 0}
    reader = pd.read_csv(
        path,
        usecols=["Date", "Article_title", "Stock_symbol"],
        dtype=str,
        chunksize=500_000,
        on_bad_lines="skip",
    )
    for ch in reader:
        counts["rows"] += len(ch)
        ch = ch.dropna(subset=["Date", "Article_title", "Stock_symbol"])
        counts["ticker"] += len(ch)
        ch["Stock_symbol"] = ch["Stock_symbol"].str.upper().str.strip()
        ch = ch[ch["Stock_symbol"].isin(tickers)]
        counts["price"] += len(ch)
        is_list = ch["Article_title"].str.contains(LIST_RE)
        counts["list"] += int(is_list.sum())
        parts.append(ch[~is_list])
    return pd.concat(parts, ignore_index=True), counts


def main():
    os.makedirs(OUT, exist_ok=True)
    tickers = price_tickers()
    frames = []
    for name in ["All_external.csv", "nasdaq_exteral_data.csv"]:
        df, counts = clean_file(f"{DATA}/{name}", tickers)
        print(name, counts, "kept", len(df))
        frames.append(df)
    news = pd.concat(frames, ignore_index=True)
    news["title"] = news["Article_title"].str.strip()
    news["day_raw"] = news["Date"].str[:10]
    news = news[(news["day_raw"] >= "2009-01-01") & (news["day_raw"] <= "2023-12-31")]
    before = len(news)
    news = news.drop_duplicates(subset=["Stock_symbol", "title", "day_raw"])
    print("duplicates removed", before - len(news), "final", len(news))
    news[["Date", "Stock_symbol", "title"]].to_parquet(f"{OUT}/news_clean.parquet")


if __name__ == "__main__":
    main()
