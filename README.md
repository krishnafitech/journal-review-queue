# Journal Review Queue

Controllers cannot review every manual journal before close. Random sampling misses the risky ones, and a pure ML score is hard to explain to an auditor.

Journal Review Queue ranks journal lines for review. Every flagged line has a plain reason. An Isolation Forest adds an anomaly score for lines that look unusual overall, so the queue catches patterns the rules do not name.

## How it scores

Rule points:

- Created and approved by the same user (manual): 3
- Manual revenue entry in the last 3 business days of the period: 3
- Same account, amount and date as one other journal, with at least one manual line: 2
- Manual amount above the 99th percentile of manual amounts: 2
- Manual entry posted on a weekend: 2
- Large round amount (100,000 or more, multiple of 10,000): 1
- No memo: 1

Anomaly: the Isolation Forest marks the most unusual 5% of lines and adds 1 point. The 0 to 1 anomaly score is also kept for sorting, so among lines with the same points the more unusual one comes first.

A named rule is stronger evidence than "looks unusual", so the anomaly point is smaller than any rule except round amount and blank memo. Recurring batches (more than two identical journals on one day, such as several leases at the same rent) and automated weekend runs are not flagged.

Risk score = rule points + anomaly points. Weights and thresholds sit in `Settings` in `journal_review_queue/core.py`.

## Benchmark

The demo plants 8 risky journals and all 8 come out on top. That only shows the rules fire on what they were written for. `bench/benchmark.py` is a harder test:

- One month of about 800 balanced journals per seed, with the noise real ledgers have: automated weekend batch runs, round rent amounts posted on the same day, a few blank memos, month-end manual accruals.
- 16 planted risky journals per seed. 8 are of types the rules name (self-approved, period-end manual revenue, duplicate, weekend manual). 8 are of types no rule names (manual entry to a rarely used account, a user who posts nothing else that month, an expense account credited instead of debited, an amount far outside the account's range).
- Ranking is by journal. Precision at k is the share of the top k journals that are planted.

```
python bench/benchmark.py --seeds 100 --start 101
python bench/benchmark.py --seeds 100 --start 101 --legacy   # 1.0.0 behaviour
```

Settings were chosen on seeds 1-30. Results below are on seeds 101-200, which were not used to choose them.

| Method | Precision@10 | Precision@20 | Precision@50 | Recall@50 |
|---|---|---|---|---|
| Random sample | 2% | 2% | 2% | 6% |
| Largest amount first | 20% | 12% | 6% | 18% |
| Rules only | 91% | 49% | 20% | 62% |
| Anomaly score only | 28% | 25% | 19% | 60% |
| Queue 1.1.0 (rules + anomaly) | 80% | 43% | 26% | 82% |
| Queue 1.0.0 | 14% | 25% | 15% | 47% |

Share of each planted type in the top 50 journals:

| Method | Self approved | Period end revenue | Duplicate | Weekend manual | Rare account | New user | Reversed sign | Extreme amount |
|---|---|---|---|---|---|---|---|---|
| Rules only | 100% | 100% | 100% | 100% | 5% | 4% | 4% | 82% |
| Anomaly score only | 13% | 82% | 8% | 94% | 76% | 57% | 56% | 90% |
| Queue 1.1.0 | 100% | 100% | 100% | 100% | 68% | 48% | 50% | 92% |
| Queue 1.0.0 | 90% | 100% | 4% | 66% | 16% | 12% | 11% | 74% |

What this shows:

- In 1.0.0 the top of the queue was full of recurring rent entries flagged as duplicates and round amounts. Only 14% of the top 10 journals were planted.
- For the first 10 journals, rules alone are a little better than the queue (91% against 80%). The queue earns its place further down: it finds about half of the risks no rule names, where rules alone find almost none.
- The anomaly score alone finds more of the unnamed types than the queue (76% against 68% for rare accounts). The queue gives up some of that to keep every named risk at the top.
- This is synthetic data. The planted types and the noise are my assumptions about a ledger. Run it on closed periods with known findings before trusting the numbers.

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
