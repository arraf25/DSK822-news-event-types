import re
import pandas as pd
import statsmodels.formula.api as smf

TYPES = ["analyst_up", "analyst_down", "analyst_other", "earnings", "mna", "legal", "other"]

# Keyword rules, checked in this order: the first rule that matches decides the type
RULES = [
    ("analyst_up", r"\bupgrade[sd]?\b|\bupgrading\b"),
    ("analyst_down", r"\bdowngrade[sd]?\b|\bdowngrading\b"),
    (
        "analyst_other",
        r"\b(?:initiates?|reiterates?|maintains?|resumes?|assumes?)\b.*\b(?:coverage|rating|buy"
        r"|sell|hold|neutral|outperform|underperform|overweight|underweight|perform)\b"
        r"|\bprice target\b|\banalyst rating\b",
    ),
    (
        "legal",
        r"\b(?:lawsuit|class action|sues|sued|suing|settles?|settlement|investigation|investigates"
        r"|probe|subpoena"
        r"|antitrust|fined?|fines|penalty|court|judge|verdict|fda|recall|shareholder alert|investor "
        r"alert|law firm)\b",
    ),
    (
        "mna",
        r"\b(?:acquires?|acquired|acquiring|acquisition|merger|merges?|merged|takeover|buyout|tender offer"
        r"|to be acquired|agrees to buy|deal to buy|bid for|divests?|divestiture|spin-?off)\b",
    ),
    (
        "earnings",
        r"\b(?:earnings|eps|q[1-4]|quarterly results|quarter results|revenue|guidance|outlook"
        r"|beats?|misses|missed"
        r"|fiscal|first quarter|second quarter|third quarter|fourth quarter|full-year|full year results)\b",
    ),
]
COMPILED = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in RULES]

NOT_COMMON = re.compile(
    r"warrant|\bunits?\b|\brights?\b|preferred|\bnotes?\b|debenture|\bfund\b|\betn\b|exchange "
    r"traded|\bindex\b|%",
    re.IGNORECASE,
)


def classify(headline):
    for name, pattern in COMPILED:
        if pattern.search(headline):
            return name
    return "other"


def load_directory():
    nas = pd.read_csv("data/symbols/nasdaqlisted.txt", sep="|", dtype=str)
    oth = pd.read_csv("data/symbols/otherlisted.txt", sep="|", dtype=str)
    nas, oth = nas.rename(columns={"Symbol": "symbol"}), oth.rename(columns={"ACT Symbol": "symbol"})
    cols = ["symbol", "Security Name", "ETF", "Test Issue"]
    d = pd.concat([nas[cols], oth[cols]]).rename(columns={"Security Name": "name"})
    d = d.dropna(subset=["symbol", "name"])
    d = d[~d["symbol"].str.startswith("File Creation")]
    d["symbol"] = d["symbol"].str.replace(r"[./]", "-", regex=True).str.upper()
    d["common"] = (d["ETF"] == "N") & (d["Test Issue"] == "N") & ~d["name"].str.contains(NOT_COMMON)
    return d.drop_duplicates("symbol").set_index("symbol")


def group_means(df, outcome, group="type", base=None):
    # Mean per group, or difference to a base group, with standard errors clustered by event date
    levels = sorted(df[group].unique())
    if base is None:
        fit = smf.ols(f"{outcome} ~ 0 + C({group})", data=df)
        names = levels
    else:
        fit = smf.ols(f"{outcome} ~ C({group}, Treatment('{base}'))", data=df)
        names = ["Intercept"] + [g for g in levels if g != base]
    fit = fit.fit(cov_type="cluster", cov_kwds={"groups": df["date_cluster"]})
    return pd.DataFrame({"mean": fit.params.values, "se": fit.bse.values}, index=names)
