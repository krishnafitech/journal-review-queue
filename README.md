# Journal Review Queue

Controllers cannot review every manual journal before close. Random sampling misses the risky ones, and a pure ML score is hard to explain to an auditor.

Journal Review Queue ranks journal lines for review. Every flagged line has a plain reason. An Isolation Forest adds an anomaly score for lines that look unusual overall, so the queue catches patterns the rules do not name. If you have results of past reviews, a supervised model adds a learned score for journals that look like past findings.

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

Learned score (optional): if you give it past journal lines with a `Finding` column, a random forest learns what past reviews found. The 2% of lines that look most like past findings get 2 points.

Risk score = rule points + anomaly points + learned points. Weights and thresholds sit in `Settings` in `journal_review_queue/core.py`.

## Benchmark

The demo plants 8 risky journals and all 8 come out on top. That only shows the rules fire on what they were written for. `bench/benchmark.py` is a harder test: about 800 journals a month with realistic noise, 16 planted risky journals of 8 types, 4 of which no rule names. Ranking is by journal.

Held-out seeds 101-200:

| Method | Precision@10 | Precision@20 | Recall@50 |
|---|---|---|---|
| Random sample | 2% | 2% | 6% |
| Largest amount first | 20% | 12% | 18% |
| Rules only | 91% | 49% | 62% |
| Queue (rules + anomaly) | 80% | 43% | 82% |
| Queue + learned, history found all types | 89% | 75% | 97% |
| Queue + learned, history found named types only | 87% | 52% | 80% |

The learned score helps when past reviews covered the risks you care about. When past reviews only caught the named types, it adds little and finds fewer of the new types. It learns what reviewers found before; it does not find new kinds of risk. This is synthetic data. Full results, the setup and the limits are in [docs/benchmark.md](docs/benchmark.md).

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

Use `--revenue-prefix` if revenue accounts do not start with 4 (for example `--revenue-prefix 4,7`), and `--manual-sources` if your manual entries have other source names.

Output:

- `review_queue.csv`: flagged lines, riskiest first, with rule points, anomaly score, risk score and reasons
- `journal_queue.csv`: one row per flagged journal, riskiest first
- `summary.md`: counts and the top lines

With past review results (same columns plus `Finding`):

```
journal-review-queue run --journals journals.csv --history past_reviews.csv --out outputs
```

To measure precision at k on a closed period where the findings are known:

```
journal-review-queue evaluate --journals closed_month.csv --k 10,20,50
```

Details, options and tuning: [docs/guide.md](docs/guide.md).

## Known limits

- Rule weights and thresholds are starting values. Tune them on your own closed periods.
- The anomaly score marks unusual lines, not wrong lines. Every flag still needs a reviewer.
- The learned score only knows what past reviews found. It is as good as the history it is given.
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

Copyright (c) 2026 Krishna Singh. All rights reserved.

You may read this code and run it for your own learning and evaluation. You may not redistribute it, sell it or reuse it in other software without written permission. See [LICENSE](LICENSE).
