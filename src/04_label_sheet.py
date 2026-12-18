import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from helpers import TYPES, classify, load_directory

SEED = 2026
N_KEPT, N_DROPPED = 240, 60

CODEBOOK = [
    ("analyst_up", "An analyst or bank raises its rating of the stock (upgrade).",
     "Goldman Sachs Upgrades Apple to Buy"),
    ("analyst_down", "An analyst or bank lowers its rating of the stock (downgrade).",
     "Morgan Stanley Downgrades Tesla to Underweight"),
    ("analyst_other", "Other analyst actions: initiates or resumes coverage, keeps the rating, or only "
     "changes the price target.",
     "UBS Maintains Neutral on Agilent, Raises Price Target to $87"),
    ("earnings", "Earnings and guidance: quarterly or annual results, beats or misses, guidance, earnings "
     "previews and calls.",
     "Agilent shares are trading higher after the company reported better than expected Q2 EPS"),
    ("mna", "Mergers and acquisitions: the firm buys, is bought, merges, gets a bid, sells or spins off a "
     "unit.",
     "Gilead to Acquire Immunomedics for $21 Billion"),
    ("legal", "Legal or regulatory: lawsuits, class actions, law firm alerts, investigations, fines, "
     "settlements, court rulings, FDA and other regulator decisions, recalls.",
     "Rosen Law Firm Announces Investigation of Securities Claims Against XYZ"),
    ("other", "Everything else: products, management changes, dividends, buybacks, options activity, price "
     "moves with no stated cause, general commentary.",
     "3 Dividend Stocks to Buy Right Now"),
]
RULES_TEXT = [
    "about_firm: yes if the headline is mainly about the company in the 'company' column, no if it "
    "is about another firm, a fund or the market in general.",
    "If about_firm is no, still give the event type of the headline.",
    "Label the underlying event, not the price move. 'Shares up after earnings beat' is earnings.",
    "If a headline has two events, pick the one that is the main news (usually the first named).",
    "Only use the headline. Do not look the story up.",
    "Use the column 'unsure' (x) when you hesitate, and pick your best guess anyway.",
]


def draw_sample(news):
    news["rule_type"] = news["title"].map(classify)
    kept, dropped = news[news["kept"]], news[~news["kept"]]
    # Half of the kept sample is spread equally over keyword types so rare types are present, half is random
    per_type = (N_KEPT // 2) // len(TYPES)
    groups = kept.groupby("rule_type")
    strat = pd.concat([g.sample(min(per_type, len(g)), random_state=SEED) for _, g in groups])
    rest = kept.drop(strat.index).sample(N_KEPT - len(strat), random_state=SEED)
    # Dropped headlines only measure how often the filter throws away relevant headlines
    drop = dropped.sample(N_DROPPED, random_state=SEED)
    sample = pd.concat([strat.assign(stratum="kept_by_type"), rest.assign(stratum="kept_random"),
                        drop.assign(stratum="dropped_random")])
    sample = sample.sample(frac=1, random_state=SEED).reset_index(names="news_row")
    sample.insert(0, "label_id", range(1, len(sample) + 1))
    return sample


def write_sheet(sample):
    wb = Workbook()
    ws = wb.active
    ws.title = "Labels"
    ws.append(["label_id", "ticker", "company", "headline", "about_firm", "label", "unsure", "comment"])
    for _, r in sample.iterrows():
        ws.append([r["label_id"], r["Stock_symbol"], r["company"], r["title"]])
    # Drop down lists for the two columns to fill in
    for options, col in [("yes,no", "E"), (",".join(TYPES), "F")]:
        dv = DataValidation(type="list", formula1=f'"{options}"')
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(sample) + 1}")
    cb = wb.create_sheet("Codebook")
    cb.append(["label", "definition", "example"])
    for row in CODEBOOK:
        cb.append(row)
    for rule in RULES_TEXT:
        cb.append(["rule", rule])
    wb.save("labels/label_sheet.xlsx")


def main():
    news = pd.read_parquet("data/clean/news_flagged.parquet")
    sample = draw_sample(news)
    sample["company"] = sample["Stock_symbol"].map(load_directory()["name"]).fillna("(not in today's list)")
    cols = ["label_id", "news_row", "Stock_symbol", "Date", "title", "rule_type", "stratum", "kept"]
    sample[cols].to_csv("labels/sample_key.csv", index=False)
    write_sheet(sample)
    print(sample["stratum"].value_counts().to_dict())


if __name__ == "__main__":
    main()
