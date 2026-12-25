# Benchmark

This page records how well the queue ranks risky journals on synthetic data, and how it compares with simple ways of picking journals for review. The script is `bench/benchmark.py`. Every number below comes from running it.

## Setup

- One month of about 800 balanced journals per seed, with noise that real ledgers have: automated weekend batch runs, round rent amounts posted on the same day, a few blank memos, month-end manual accruals.
- 16 planted risky journals per seed, 2 of each of 8 types. 4 types are ones the rules name (self approved, period-end manual revenue, duplicate, weekend manual). 4 are types that no rule named before 1.3.0 (manual entry to a rarely used account, a user who posts nothing else that month, an expense account credited instead of debited, an amount far outside the account's range).
- Ranking is by journal. A journal's score is the highest score of its lines.
- Precision at k is the share of the top k journals that are planted. Recall at 50 is the share of planted journals that are in the top 50.

Supervised mode (the learned score) is trained on 12 earlier months (seeds 1001-1012) with known review results, in two cases:

- **All types:** past reviews found every planted journal.
- **Named only:** past reviews found only the 4 rule-named types. The other 4 were missed, so the history labels them as clean. This is the more realistic case.

Settings were chosen on seeds 1-30. The learned score was tried with 2% and 5% of lines marked and 1 or 2 points; 2% and 2 points was kept. The results below are on seeds 101-200, which were not used to choose anything.

## Commands

```
python bench/benchmark.py --seeds 100 --start 101 --supervised
python bench/benchmark.py --seeds 100 --start 101 --legacy   # 1.0.0 rules, for comparison
```

## Results, seeds 101-200

| Method | Precision@10 | Precision@20 | Precision@50 | Recall@50 |
|---|---|---|---|---|
| Random sample | 2% | 2% | 2% | 6% |
| Largest amount first | 20% | 12% | 6% | 18% |
| Rules only | 76% | 69% | 32% | 100% |
| Anomaly score only | 28% | 25% | 19% | 60% |
| Queue (rules + anomaly) | 77% | 73% | 32% | 100% |
| Learned score only (all types) | 95% | 73% | 31% | 97% |
| Queue + learned (all types) | 94% | 76% | 32% | 100% |
| Learned score only (named only) | 68% | 37% | 17% | 54% |
| Queue + learned (named only) | 92% | 72% | 32% | 100% |

Share of each planted type found in the top 50 journals:

| Method | self approved | period end revenue | duplicate | weekend manual | rare account | new user | reversed sign | extreme amount |
|---|---|---|---|---|---|---|---|---|
| Random sample | 6% | 5% | 6% | 7% | 4% | 6% | 6% | 7% |
| Largest amount first | 6% | 0% | 7% | 4% | 4% | 5% | 20% | 96% |
| Rules only | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 96% |
| Anomaly score only | 13% | 82% | 8% | 94% | 76% | 57% | 56% | 90% |
| Queue (rules + anomaly) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 97% |
| Learned score only (all types) | 100% | 100% | 100% | 78% | 100% | 100% | 100% | 98% |
| Queue + learned (all types) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 97% |
| Learned score only (named only) | 100% | 100% | 100% | 78% | 28% | 12% | 8% | 4% |
| Queue + learned (named only) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 97% |

For comparison, the 1.0.0 rules on the same seeds reach 14% precision at 10 and 47% recall at 50.

## What this shows

- Version 1.3.0 has a rule for each of the eight types, so 100% recall at 50 says that this benchmark is used up. It no longer tells which version is better. The public benchmark in the README is harder.
- Precision at 10 was 80% in 1.2.0 and is 77% now. More rules fire, so more honest journals get points too.
- The learned score still helps at the top of the list: with history that covers every type, precision at 10 is 94%.
- The learned score alone, trained on named types only, finds 28% or fewer of each unnamed type. It learns what past reviewers found and does not find new kinds of risk. Do not use it without the rules.

## Limits

- This is synthetic data. The planted types, the noise and the history are my assumptions about a ledger.
- In the benchmark the history and the test month come from the same generator, so the learned score sees the same patterns it was trained on. Real history will be smaller, noisier and less complete.
- Before trusting the queue on live data, run `journal-review-queue evaluate` on a closed period where the review results are known, as described in `docs/guide.md`.
