import re
import pandas as pd
from helpers import load_directory

OUT = "data/clean"

LEGAL_WORDS = set(
    "inc corp corporation co company ltd limited plc holdings holding group lp llc nv sa ag "
    "se incorporated the and &".split()
)
GENERIC_FIRST = set(
    "american first united general national global international new great southern northern "
    "western eastern pacific atlantic central us u.s. community capital royal china bank "
    "energy health home".split()
)
# Tickers that are also ordinary English words are only matched inside brackets
WORD_TICKERS = set(
    "A ALL ON IT ARE BE CAN NOW GO ONE BIG NEW KEY OUT LOW FOR SEE TWO CAR AI AN AS AT BY DO "
    "HAS HE IS OR SO UP WELL LIFE TRUE REAL GOOD FAST LOVE PLAY RUN SAFE TECH EDIT SNOW WORK".split()
)


def name_core(name):
    name = re.split(r" - | Common Stock| Class [A-Z]| Ordinary Shares| American Depositary| Depositary",
                    name)[0]
    words = [w for w in re.sub(r"[^\w&' -]", " ", name).lower().split() if w not in LEGAL_WORDS]
    if not words:
        return None
    if words[0] in GENERIC_FIRST or len(words[0]) < 3:
        return " ".join(words[:2]) if len(words) > 1 else None
    return words[0]


def firm_pattern(ticker, core):
    t = re.escape(ticker)
    parts = [rf"\({t}\)", rf"(?:nasdaq|nyse|amex)\s*:\s*{t}\b"]
    if ticker not in WORD_TICKERS and len(ticker) >= 2:
        parts.append(rf"(?<![\w$]){t}(?![\w-])")
    pattern = "|".join(parts)
    if core:
        pattern = rf"(?:{pattern})|(?i:\b{re.escape(core)}\b)"
    return re.compile(pattern)


def main():
    news = pd.read_parquet(f"{OUT}/news_clean.parquet")
    d = load_directory()
    news["common"] = news["Stock_symbol"].map(d["common"]).fillna(False).astype(bool)
    news["names_firm"] = False
    for ticker, idx in news[news["common"]].groupby("Stock_symbol").groups.items():
        pat = firm_pattern(ticker, name_core(d.loc[ticker, "name"]))
        news.loc[idx, "names_firm"] = news.loc[idx, "title"].str.contains(pat)
    news["kept"] = news["common"] & news["names_firm"]
    kept = news[news["kept"]]
    print("headlines", len(news), "common stock", news["common"].sum(), "kept", len(kept),
          "firms", kept["Stock_symbol"].nunique())
    news.to_parquet(f"{OUT}/news_flagged.parquet")


if __name__ == "__main__":
    main()
