# Which news moves Nasdaq stock prices?

Code for my exam project in News and Market Sentiment Analytics (SDU, December 2026).
Aras Rafati, arraf25@student.sdu.dk

The project classifies FNSPID news headlines (2009 to 2023) into seven event types, checks the classifiers
against 300 hand labelled headlines, measures the abnormal stock return around each type in an event study,
and tests whether sentiment (Loughran and McDonald word list and FinBERT) tells the direction of earnings news.
All results and their discussion are in the paper. This repository holds the code and the small data files.

## Folders

```
src/        the code, run in order from the repository folder
labels/     the hand labelled sample (label_sheet_filled.xlsx) and the sample key
results/    the result tables and Figure 1 made by the code
data/       data/symbols has the Nasdaq symbol directory, the FNSPID files go in data/fnspid
```

## Data

The FNSPID files are too large for GitHub. Download them from https://huggingface.co/datasets/Zihan1004/FNSPID
and put these three files in `data/fnspid`:

- `All_external.csv` and `nasdaq_exteral_data.csv` from Stock_news
- `full_history.zip` from Stock_price

FNSPID is licensed for non commercial use (CC BY-NC 4.0). The symbol directory files in `data/symbols` come from
https://www.nasdaqtrader.com/trader.aspx?id=symboldirdefs.

## How to run

```
pip install -r requirements.txt
python src/01_load_news.py
python src/02_prices.py
...
python src/10_sentiment_earnings.py
```

| File | What it does |
|---|---|
| helpers.py | event types, keyword rules, Nasdaq symbol directory and clustered means used by several steps |
| 01_load_news.py | reads both news files in chunks, keeps rows with a ticker and a price file, drops list headlines and duplicates |
| 02_prices.py | daily abnormal returns: stock simple return minus SPY |
| 03_firm_filter.py | keeps common stocks whose headline names the firm |
| 04_label_sheet.py | draws the 300 headlines for hand labelling and writes the label sheet |
| 05_classifiers.py | keyword rules, zero shot and logistic regression on MiniLM embeddings against the hand labels |
| 06_event_study.py | classifies all kept headlines and computes the event study by type |
| 07_error_correction.py | corrects the event study for classification errors with a bootstrap |
| 08_robustness.py | other windows, all firm days and time periods |
| 09_figure.py | Figure 1 |
| 10_sentiment_earnings.py | word list and FinBERT sentiment inside earnings news |

Step 04 overwrites `labels/label_sheet.xlsx` with an empty sheet. The labelled version used in the paper is
`labels/label_sheet_filled.xlsx`. Steps 01 to 03 take about 10 minutes on a normal laptop, the FinBERT step about 8 minutes.
