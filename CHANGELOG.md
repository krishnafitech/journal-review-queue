# Changelog

## 1.2.0 (17 Dec 2026)

- New: supervised learned score. `run --history past_reviews.csv` trains a random forest on earlier months with a `Finding` column. The 2% of lines most like past findings get 2 points and their own reason.
- New: `evaluate` command for precision and recall at k on a closed period with known findings, against largest amount first and a random sample.
- New: `journal_queue.csv`, one row per flagged journal, riskiest first.
- New: `--manual-sources` option.
- Fix: the period-end revenue rule missed the third-last business day when the month ends on a Saturday or Sunday.
- Fix: the queue changed with the row order of the input file. Lines are now put in Journal_ID and Line order before scoring, and ties sort the same way every time.
- Fix: `manual` in lower case was not treated as manual, and `User_A ` and `user_a` were not seen as the same user.
- Fix: an amount that is not a number became 0 without warning. It is now an error that shows the value.
- Fix: an empty file crashed. It now gives an empty queue.
- New tests written from the README (59 in all). Benchmark extended with the learned score; results in docs/benchmark.md. New docs/guide.md.
- Results for the rules and the anomaly score are the same as 1.1.0 on the benchmark and the demo.

## 1.1.0 (17 Dec 2026)

- New `bench/benchmark.py`: about 800 journals a month with realistic noise, 16 planted risky journals of 8 types, compared with random sampling, largest amount first, rules only and anomaly only. Results in the README.
- Fix: recurring batches (more than two identical journals on one day) and integration-only pairs are no longer flagged as duplicates. In the benchmark they filled the top of the queue.
- Fix: weekend postings are flagged only for manual entries. Automated weekend runs are normal.
- Change: the anomaly model marks 5% of lines (was 2%) and adds 1 point (was 2), so a named rule outranks "looks unusual" on its own. New settings: `weekend_manual_only`, `duplicate_manual_only`, `duplicate_max_group`, `anomaly_weight`. The 1.0.0 behaviour can be set back through `Settings`.
- Fix: planted demo journals now balance (only line 1 was changed before), and no demo journal debits and credits the same account.
- Result on held-out seeds 101-200: precision at 10 journals 80% (1.0.0: 14%), recall at 50 journals 82% (1.0.0: 47%).
- CI on Python 3.10, 3.12 and 3.13, with a check that the demo output matches docs/demo.

## 1.0.0 (16 Dec 2026)

- First release. Tested on the synthetic sample data in this repository. Not yet run on live data.
- Demo output saved in docs/demo.
