# Changelog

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
