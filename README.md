# Journal Review Queue

Controllers cannot review every manual journal before close. Random sampling misses the risky ones, and a pure ML score is hard to explain to an auditor.

Journal Review Queue ranks journal lines for review. Every flagged line has a plain reason. An Isolation Forest adds an anomaly score for lines that look unusual overall. If you have results of past reviews, a supervised model adds a learned score for journals that look like past findings.

## How it scores

Rules that look at the journal alone:

- Created and approved by the same user (manual): 3
- Manual revenue entry in the last 3 business days of the period: 3
- Manual amount above the 99th percentile of manual amounts: 2
- Manual entry posted on a weekend: 2
- Large round amount (100,000 or more, multiple of 10,000): 1
- No memo: 1

Rules that compare a manual journal with the rest of the file:

- Same account, amount and date as one other journal: 3
- Same account and amount as one other journal, up to 35 days apart: 3
- Same account and memo number as another journal, with nearly the same amount (within 5%): 3
- Several similar large entries by one user on one account within 4 days: 3. With `--approval-limit` only amounts just below the limit count
- Debit and credit the other way round for this account: 3
- Two accounts that are hardly ever used together: 3
- A user who hardly ever posts to this account: 3
- An amount far above what is usual for this account: 3
- An approver who hardly ever approves: 3
- A user who posts almost nothing: 2

A rule that hits more than 8 journals in the file counts less, in proportion. When 16 journals are posted on a weekend, weekend work is normal there. Self approval, paid twice and the same memo number always count in full. When the memo explains an entry on the other side ("reversal") or a large amount ("full year"), 40% of the points stay. Two equal journals of one user with memos such as "site A" and "site B" are no duplicate.

Anomaly: the Isolation Forest marks the most unusual 5% of lines and adds 1 point. The 0 to 1 anomaly score is also kept for sorting. Recurring batches (more than two identical journals on one day) and automated weekend runs are not flagged.

Learned score (optional): if you give it past journal lines with a `Finding` column, a random forest learns what past reviews found. The 2% of lines that look most like past findings get 2 points.

Risk score = rule points + anomaly points + learned points. Weights and thresholds sit in `Settings` in `journal_review_queue/core.py`.

## Benchmark

The [journal review benchmark](https://github.com/krishnafitech/browser-lab-runner/tree/main/benchmarks/journal_review) has about 1,030 journals in each file. 33 of them are risks of eleven kinds, and 88 are honest work that looks like a risk: weekend close work, round accruals, reversals, yearly payments, a new colleague. Somebody has time to read 50 journals. Average of 20 test files:

| Method | Risks found in the first 50 | Worst to best file |
|---|---|---|
| Random order | 4% | 0% to 15% |
| Largest amount first | 5% | 0% to 9% |
| This queue, 1.2.0 | 15% | 12% to 18% |
| A common checklist | 18% | 12% to 27% |
| This queue, 1.3.0 | 74% | 64% to 85% |
| This queue, 1.3.0, with the approval limit | 78% | 67% to 91% |

```
python bench/public_benchmark.py --lab ../browser-lab-runner
```

- 1.2.0 did worse than a plain checklist here, although it looked good on its own benchmark. It had never seen honest weekend work or two equal invoices for two sites, and both filled the top of the list.
- The author of this tool wrote the benchmark too, and most new rules were written for kinds of risk that are in it. When the rules were frozen and new kinds were added to the benchmark, the queue found 61% on the practice files and none of the new kinds. Two of these got a rule after that.
- The third, a memo that belongs to another account, was left without a rule on purpose. The queue finds 2% of them, which is not better than chance. So the anomaly score does not find what no rule describes.

On the older benchmark of this repository, held-out seeds 101-200, recall at 50 goes from 82% to 100%, and precision at 10 falls from 80% to 77%. All results, the learned score and the limits are in [docs/benchmark.md](docs/benchmark.md).

## Install

```
pip install -e .
```

## Run the demo

```
journal-review-queue demo --out demo_data
```

## Demo output

![First journals of the demo run, with points and reasons](docs/demo/output.png)

`docs/demo` holds the output of `journal-review-queue demo --out docs/demo`: the synthetic input files, the reports, and `demo_output.txt` with what the command prints. All names and numbers are invented.

## Run on your file

```
journal-review-queue run --journals journals.csv --out outputs --top 50
```

Input columns: `Journal_ID, Line, Posted_Date, Ledger_Account, Amount, Source, Created_By, Approved_By, Memo`.

Use `--approval-limit 50000` if your company needs a second approval from an amount on. Use `--revenue-prefix` if revenue accounts do not start with 4 (for example `--revenue-prefix 4,7`), and `--manual-sources` if your manual entries have other source names.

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
- The rules learn what is usual from the file itself. In a small file, or with one user, they have little to compare with. A month or more works best.
- An entry that is wrong every month looks usual.
- A risk of a kind that no rule describes is found by chance only.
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
