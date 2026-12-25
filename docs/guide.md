# Guide

How to run Journal Review Queue on your own journal lines, how to add past review results, and how to check the queue before you rely on it.

## 1. Export journal lines

One row per journal line, as CSV, with these columns:

| Column | What it holds |
|---|---|
| Journal_ID | Journal number. All lines of a journal share it. |
| Line | Line number within the journal |
| Posted_Date | Posting date, any format pandas can read (2026-06-30 is safest) |
| Ledger_Account | Account, for example `4000 Revenue`. Revenue accounts are found by their first characters. |
| Amount | Signed amount: debits positive, credits negative, so a journal sums to zero |
| Source | How the journal was made. `Manual` and `Spreadsheet Upload` count as manual by default. |
| Created_By | User who created the journal |
| Approved_By | User who approved it |
| Memo | Journal or line memo. Blank counts as no memo. |

User names and sources are compared without case or outer spaces, so `User_A ` and `user_a` are the same person.

A file with an amount that is not a number or a date that is not a date stops with an error that shows the first bad value. The tool does not guess.

## 2. Run the queue

```
journal-review-queue run --journals journals.csv --out outputs --top 50
```

Options:

- `--revenue-prefix 4,7` if revenue accounts start with 4 or 7
- `--approval-limit 50000` if amounts from 50,000 on need a second approval. The split rule then looks for several entries just below it.
- `--manual-sources "Manual,Spreadsheet Upload,Journal Import"` if your manual sources have other names

Output in `outputs`:

- `review_queue.csv`: every flagged line, riskiest first, with rule points, anomaly score, risk score and reasons
- `journal_queue.csv`: one row per flagged journal, riskiest first. This is the list to review from.
- `summary.md`: counts and the top lines

The result does not depend on the order of rows in the file. The same file always gives the same queue.

## 3. Add past review results (optional)

If you keep results of past journal reviews, the queue can learn from them. Make a CSV of earlier months in the same layout, with one more column:

| Column | What it holds |
|---|---|
| Finding | `1` or `yes` where review found an issue in the journal, blank or `0` where it did not |

A journal counts as a finding if any of its lines is marked. Then:

```
journal-review-queue run --journals journals.csv --history past_reviews.csv --out outputs
```

A random forest is trained on the history. It sees the rule flags, the same line facts the anomaly score uses (size, sign, day, source, how common the account and user are in their month) and how many business days are left in the month. The 2% of lines that look most like past findings get 2 points and the reason "Like past review findings (learned score)". The 0 to 1 `Learned_Score` is added to the output.

What to expect:

- It learns what past reviewers found. If past reviews only caught certain kinds of problem, it ranks those higher and does not find new kinds. The benchmark shows this.
- The history needs some journals with findings and some without. More months and more findings give a steadier model.
- It is trained each time you run, from the history file. Nothing is saved.

## 4. Check the queue on a closed period

Before relying on the queue, run it on a closed month where you already know which journals had findings:

```
journal-review-queue evaluate --journals closed_month.csv --k 10,20,50
journal-review-queue evaluate --journals closed_month.csv --history earlier_months.csv
```

`closed_month.csv` needs the Finding column. The command prints precision at k (share of the top k journals that had findings) and recall at k (share of all findings in the top k) for the queue, for picking the largest amounts first, and for a random sample. Do not include the closed month itself in `--history`.

## 5. Tune

Weights and thresholds sit in `Settings` in `journal_review_queue/core.py`:

- `weights`: points per rule
- `period_end_days`: how many business days before month end count as period end (default 3)
- `round_unit`, `round_min`: what counts as a large round amount
- `large_manual_quantile`: the large manual entry cut-off (default the 99th percentile of manual amounts)
- `anomaly_share`, `anomaly_points`: how many lines the anomaly score marks and what it adds
- `learned_share`, `learned_points`: the same for the learned score
- `paid_twice_days`, `reference_band`: how far apart, and how close in amount, two payments of the same thing can be
- `split_count`, `split_days`, `split_band`, `split_min_ratio`, `approval_limit`: what counts as a purchase in parts
- `side_share`: from which share an account has a usual side
- `pair_max`, `rare_approver_max`, `rare_user_max`, `user_min_journals`: what counts as hardly ever
- `account_z`: how far above usual an amount must be for its account
- `common_after`: a rule that hits more journals than this counts less. Set it to 0 to switch this off
- `explained_share`: what stays of the points when the memo explains the entry
- `duplicate_max_group`: more identical journals on one day than this is treated as a recurring batch

Change one at a time and check the effect with `evaluate` on a closed period.

## Use from Python

```python
import pandas as pd
from journal_review_queue import Settings, journal_queue, precision_at_k, review_queue, train

lines = pd.read_csv("journals.csv")
model = train(pd.read_csv("past_reviews.csv"))      # optional
queue, flags = review_queue(lines, Settings(), model)
journals = journal_queue(queue[queue["Risk_Score"] > 0])
```
