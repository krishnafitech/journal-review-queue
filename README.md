# Journal Review Queue

Controllers cannot review every manual journal before close. Random sampling misses the risky ones, and a pure ML score is hard to explain to an auditor.

Journal Review Queue ranks journal lines for review. Every flagged line has a plain reason. An Isolation Forest adds an anomaly score for lines that look unusual overall, so the queue catches patterns the rules do not name.

## How it scores

Rule points:

- Created and approved by the same user (manual): 3
- Manual revenue entry in the last 3 business days of the period: 3
- Same account, amount and date as another journal: 2
- Manual amount above the 99th percentile of manual amounts: 2
- Posted on a weekend: 2
- Large round amount (100,000 or more, multiple of 10,000): 1
- No memo: 1

Anomaly: the Isolation Forest marks the most unusual 2% of lines and adds 2 points. The 0 to 1 anomaly score is also kept for sorting.

Risk score = rule points + anomaly points. Weights and thresholds sit in `Settings` in `journal_review_queue/core.py`.

## Install

```
pip install -e .
```

## Run the demo

```
journal-review-queue demo --out demo_data
```

## Demo output

`docs/demo` holds the output of `journal-review-queue demo --out docs/demo`: the synthetic input files, the reports, and `demo_output.txt` with what the command prints. All names and numbers are invented.

## Run on your file

```
journal-review-queue run --journals journals.csv --out outputs --top 50
```

Input columns: `Journal_ID, Line, Posted_Date, Ledger_Account, Amount, Source, Created_By, Approved_By, Memo`.

Use `--revenue-prefix` if revenue accounts do not start with 4 (for example `--revenue-prefix 4,7`).

Output:

- `review_queue.csv`: flagged lines, riskiest first, with rule points, anomaly score, risk score and reasons
- `summary.md`: counts and the top lines

## Known limits

- Rule weights and thresholds are starting values. Tune them on your own closed periods.
- The anomaly score marks unusual lines, not wrong lines. Every flag still needs a reviewer.
- It is a review aid. It does not replace journal approval controls.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest -q
```

## Notes

- Demo data is synthetic, with planted risky entries.
- This is a review aid. It does not replace journal approval controls.
- Workday is a trademark of Workday, Inc. This project is not affiliated with Workday.

## License

MIT
