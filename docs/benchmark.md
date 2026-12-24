# Benchmark

This page records how well the queue ranks risky journals on synthetic data, and how it compares with simple ways of picking journals for review. The script is `bench/benchmark.py`. Every number below comes from running it.

## Setup

- One month of about 800 balanced journals per seed, with noise that real ledgers have: automated weekend batch runs, round rent amounts posted on the same day, a few blank memos, month-end manual accruals.
- 16 planted risky journals per seed, 2 of each of 8 types. 4 types are ones the rules name (self approved, period-end manual revenue, duplicate, weekend manual). 4 are types no rule names (manual entry to a rarely used account, a user who posts nothing else that month, an expense account credited instead of debited, an amount far outside the account's range).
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
| Rules only | 91% | 49% | 20% | 62% |
| Anomaly score only | 28% | 25% | 19% | 60% |
| Queue (rules + anomaly) | 80% | 43% | 26% | 82% |
| Learned score only (all types) | 91% | 68% | 31% | 95% |
| Queue + learned (all types) | 89% | 75% | 31% | 97% |
| Learned score only (named only) | 74% | 41% | 20% | 62% |
| Queue + learned (named only) | 87% | 52% | 26% | 80% |

Share of each planted type found in the top 50 journals:

| Method | self approved | period end revenue | duplicate | weekend manual | rare account | new user | reversed sign | extreme amount |
|---|---|---|---|---|---|---|---|---|
| Random sample | 6% | 5% | 6% | 7% | 4% | 6% | 6% | 7% |
| Largest amount first | 6% | 0% | 7% | 4% | 4% | 5% | 20% | 96% |
| Rules only | 100% | 100% | 100% | 100% | 5% | 4% | 4% | 82% |
| Anomaly score only | 13% | 82% | 8% | 94% | 76% | 57% | 56% | 90% |
| Queue (rules + anomaly) | 100% | 100% | 100% | 100% | 68% | 48% | 50% | 92% |
| Learned score only (all types) | 100% | 100% | 100% | 76% | 100% | 100% | 96% | 92% |
| Queue + learned (all types) | 100% | 100% | 100% | 100% | 100% | 100% | 87% | 92% |
| Learned score only (named only) | 100% | 100% | 100% | 96% | 38% | 42% | 16% | 6% |
| Queue + learned (named only) | 100% | 100% | 100% | 100% | 68% | 53% | 32% | 87% |

For comparison, the 1.0.0 rules on the same seeds reach 14% precision at 10 and 47% recall at 50.

## What this shows

- Without history, the queue (rules plus anomaly score) puts 80% planted journals in its top 10 and finds 82% of them in the top 50. Rules alone are better in the top 10 (91%) but find almost none of the types no rule names.
- With history that covers every type, the learned score helps a lot: recall at 50 goes from 82% to 97%, and precision at 20 from 43% to 75%.
- With history that only covers the named types, the learned score adds little: recall at 50 goes from 82% to 80%, and the share of reversed-sign entries found drops from 50% to 32%. The model learns what past reviewers found, so it pushes those types up and the unnamed types down. It does not find new kinds of risk. The anomaly score is still what does that.
- The learned score alone, trained on named types only, finds 42% or fewer of each unnamed type. Do not use it without the rules and the anomaly score.

## Limits

- This is synthetic data. The planted types, the noise and the history are my assumptions about a ledger.
- In the benchmark the history and the test month come from the same generator, so the learned score sees the same patterns it was trained on. Real history will be smaller, noisier and less complete.
- Before trusting the queue on live data, run `journal-review-queue evaluate` on a closed period where the review results are known, as described in `docs/guide.md`.
