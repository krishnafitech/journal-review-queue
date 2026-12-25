"""Benchmark: how well does the queue rank risky journals, compared with simple baselines?

Usage (from the repo root):
    python bench/benchmark.py --seeds 30

Each seed builds one month of synthetic balanced journals. The clean data includes the
kind of noise real ledgers have: some legitimate weekend batch postings, round rent and
lease amounts, a few blank memos, and month-end manual accruals.

16 risky journals are planted per seed (2 of each type), of two kinds:

  Rule-named (the rules are written for these):
    self_approved        manual, created and approved by the same user
    period_end_revenue   manual revenue in the last 2 business days
    duplicate            same account, amount and date as another journal
    weekend_manual       manual entry posted on a weekend

  Unnamed (no rule names them; only the anomaly score can see them):
    rare_account         manual entry to an account used a handful of times a month
    new_user             entry created by a user who posts nothing else that month
    reversed_sign        an expense account credited instead of debited, larger than usual
    extreme_amount       amount far outside the account's usual range, not round

Planted amounts are drawn from the normal range and are not rounded, unless the type
itself is about the amount, so the round-amount rule gets no free hits.

Supervised mode is tested with a history of 12 earlier months (seeds 1001-1012) whose
review results are known, in two cases:

  all types    past reviews found every planted journal
  named only   past reviews found only the 4 rule-named types; the 4 unnamed types were
               missed, so they are labelled as clean in the history

Ranking is at journal level: a journal's score is the highest score of its lines.
Metrics: precision at k (share of the top k journals that are planted) and recall at k
(share of planted journals in the top k), averaged over seeds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from journal_review_queue.core import (Settings, anomaly_scores, model_features, prepare,  # noqa: E402
                                       review_queue, rule_flags, rule_points, train)

EXPENSE = ["5000 Cost of Sales", "6100 Salaries", "6200 Travel", "6300 Software", "6400 Rent"]
REVENUE = ["4000 Revenue", "4100 Services Revenue"]
RARE = ["1950 Suspense", "7900 Other Income"]
USERS = ["user_a", "user_b", "user_c", "user_d", "user_e", "user_f"]
NAMED = ["self_approved", "period_end_revenue", "duplicate", "weekend_manual"]
UNNAMED = ["rare_account", "new_user", "reversed_sign", "extreme_amount"]
COLS = ["Journal_ID", "Line", "Posted_Date", "Ledger_Account", "Amount", "Source",
        "Created_By", "Approved_By", "Memo"]


def _journal(jid, date, debit, credit, amt, src, creator, approver, memo):
    return [[jid, 1, date, debit, amt, src, creator, approver, memo],
            [jid, 2, date, credit, -amt, src, creator, approver, memo]]


def make_month(seed: int, n: int = 800, planted_per_type: int = 2):
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2026-06-01", "2026-06-30")
    weekends = [d for d in pd.date_range("2026-06-01", "2026-06-30") if d.day_of_week >= 5]
    rows, labels = [], {}

    def amount(account):
        mu = {"6100 Salaries": 11.5, "6400 Rent": 11.0}.get(account, 10.0)
        return float(np.round(rng.lognormal(mu, 0.9), 2))

    for j in range(n):
        jid = f"JE-{10000 + j}"
        src = rng.choice(["Integration", "Manual"], p=[0.7, 0.3])
        creator = "integration" if src == "Integration" else rng.choice(USERS)
        approver = "auto" if src == "Integration" else rng.choice([u for u in USERS if u != creator])
        memo = f"Entry {j}"
        kind = rng.random()
        if kind < 0.15:                                   # revenue from billing, integration
            debit, credit = "1200 Accounts Receivable", rng.choice(REVENUE)
            src, creator, approver = "Integration", "integration", "auto"
            date = rng.choice(bdays)
        elif kind < 0.20:                                 # rent and leases: round, monthly
            debit, credit = "6400 Rent", "2000 Accounts Payable"
            amt = float(rng.choice([150_000, 200_000, 250_000]))
            date = bdays[0]
            rows += _journal(jid, date, debit, credit, amt, src, creator, approver, memo)
            continue
        elif kind < 0.24:                                 # month-end manual accruals
            debit, credit = rng.choice(EXPENSE[:4]), "2100 Accrued Liabilities"
            src = "Manual"
            creator = rng.choice(USERS)
            approver = rng.choice([u for u in USERS if u != creator])
            date = bdays[-1]
        else:
            debit, credit = rng.choice(EXPENSE[:4]), "2100 Accrued Liabilities"
            date = rng.choice(bdays)
        if src == "Integration" and rng.random() < 0.03:  # weekend batch runs
            date = rng.choice(weekends)
        if rng.random() < 0.01:
            memo = ""
        rows += _journal(jid, date, debit, credit, amount(debit), src, creator, approver, memo)

    df = pd.DataFrame(rows, columns=COLS)
    df["Posted_Date"] = pd.to_datetime(df["Posted_Date"])

    # Plant: pick journals that are plain expense accruals and rewrite both lines.
    plain = df[(df["Line"] == 1) & df["Ledger_Account"].isin(EXPENSE[:4])]["Journal_ID"].unique()
    picks = list(rng.choice(plain, len(NAMED + UNNAMED) * planted_per_type + planted_per_type, replace=False))
    dup_sources = [picks.pop() for _ in range(planted_per_type)]  # one source per planted duplicate

    def rewrite(jid, label, **v):
        m = df["Journal_ID"] == jid
        for k, val in v.items():
            if k == "Amount":
                df.loc[m & (df["Line"] == 1), "Amount"] = val
                df.loc[m & (df["Line"] == 2), "Amount"] = -val
            elif k in ("Debit",):
                df.loc[m & (df["Line"] == 1), "Ledger_Account"] = val
            elif k in ("Credit",):
                df.loc[m & (df["Line"] == 2), "Ledger_Account"] = val
            else:
                df.loc[m, k] = val
        labels[jid] = label

    def manual_people():
        c = rng.choice(USERS)
        return c, rng.choice([u for u in USERS if u != c])

    i = 0
    for label in NAMED + UNNAMED:
        for _ in range(planted_per_type):
            jid = picks[i]; i += 1
            acct = df.loc[(df["Journal_ID"] == jid) & (df["Line"] == 1), "Ledger_Account"].iloc[0]
            c, a = manual_people()
            if label == "self_approved":
                rewrite(jid, label, Source="Manual", Created_By=c, Approved_By=c)
            elif label == "period_end_revenue":
                rewrite(jid, label, Source="Manual", Created_By=c, Approved_By=a,
                        Debit="1200 Accounts Receivable", Credit=rng.choice(REVENUE),
                        Posted_Date=bdays[-int(rng.integers(1, 3))], Amount=amount("4000 Revenue"))
            elif label == "duplicate":
                src = df[(df["Journal_ID"] == dup_sources.pop()) & (df["Line"] == 1)].iloc[0]
                rewrite(jid, label, Source="Manual", Created_By=c, Approved_By=a, Debit=src.Ledger_Account,
                        Posted_Date=src.Posted_Date, Amount=src.Amount)
            elif label == "weekend_manual":
                rewrite(jid, label, Source="Manual", Created_By=c, Approved_By=a,
                        Posted_Date=rng.choice(weekends))
            elif label == "rare_account":
                rewrite(jid, label, Source="Manual", Created_By=c, Approved_By=a, Debit=rng.choice(RARE))
            elif label == "new_user":
                rewrite(jid, label, Source="Manual", Created_By=f"user_new{i}", Approved_By=a)
            elif label == "reversed_sign":
                amt = df.loc[(df["Journal_ID"] == jid) & (df["Line"] == 1), "Amount"].iloc[0]
                rewrite(jid, label, Source="Manual", Created_By=c, Approved_By=a, Amount=-round(amt * 3, 2))
            elif label == "extreme_amount":
                rewrite(jid, label, Source="Manual", Created_By=c, Approved_By=a,
                        Amount=round(amount(acct) * float(rng.uniform(40, 80)), 2))
    return df, labels


def journal_rank(line_scores: pd.Series, df: pd.DataFrame, tiebreak: pd.Series | None = None) -> list[str]:
    t = pd.DataFrame({"j": df["Journal_ID"].values, "s": line_scores.values,
                      "t": (tiebreak.values if tiebreak is not None else np.zeros(len(df)))})
    g = t.groupby("j").agg(s=("s", "max"), t=("t", "max"))
    return g.sort_values(["s", "t"], ascending=False).index.tolist()


HISTORY_SEEDS = range(1001, 1013)


def history(labelled_types) -> pd.DataFrame:
    """Earlier months with a Finding column. Months are moved back so each seed is its own month."""
    parts = []
    for i, seed in enumerate(HISTORY_SEEDS):
        df, labels = make_month(seed)
        df["Posted_Date"] = df["Posted_Date"] - pd.DateOffset(months=len(HISTORY_SEEDS) - i)
        df["Journal_ID"] = f"H{seed}-" + df["Journal_ID"]
        found = {f"H{seed}-" + j for j, lab in labels.items() if lab in labelled_types}
        df["Finding"] = df["Journal_ID"].isin(found).astype(int)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def models(settings: Settings) -> dict:
    return {"all types": train(history(NAMED + UNNAMED), settings),
            "named only": train(history(NAMED), settings)}


def _aligned(q: pd.DataFrame, df: pd.DataFrame, col: str) -> pd.Series:
    return q.set_index(["Journal_ID", "Line"]).loc[list(zip(df["Journal_ID"], df["Line"])), col]


def methods(df: pd.DataFrame, seed: int, settings: Settings, trained: dict | None = None):
    rng = np.random.default_rng(seed + 99)
    out = {}
    out["Random sample"] = list(rng.permutation(df["Journal_ID"].unique()))
    out["Largest amount first"] = journal_rank(df["Amount"].abs(), df)
    flags = rule_flags(df, settings)
    points = rule_points(df, flags, settings)
    score, _ = anomaly_scores(df, settings)
    out["Rules only"] = journal_rank(points, df, pd.Series(score))
    out["Anomaly score only"] = journal_rank(pd.Series(score), df)
    q, _ = review_queue(df, settings)
    out["Queue (rules + anomaly)"] = journal_rank(_aligned(q, df, "Risk_Score"), df, _aligned(q, df, "Anomaly_Score"))
    for name, model in (trained or {}).items():
        learned = model.classifier.predict_proba(model_features(prepare(df), settings))[:, 1]
        learned = pd.Series(learned, index=prepare(df).set_index(["Journal_ID", "Line"]).index)
        learned = learned.loc[list(zip(df["Journal_ID"], df["Line"]))]
        out[f"Learned score only ({name})"] = journal_rank(learned, df)
        q, _ = review_queue(df, settings, model)
        out[f"Queue + learned ({name})"] = journal_rank(_aligned(q, df, "Risk_Score"), df,
                                                        _aligned(q, df, "Learned_Score"))
    return out


def evaluate(seeds: int, ks=(10, 20, 50), settings: Settings | None = None, start: int = 1,
             supervised: bool = False):
    s = settings or Settings()
    trained = models(s) if supervised else None
    res: dict[str, dict] = {}
    by_type: dict[str, dict[str, list]] = {}
    for seed in range(start, start + seeds):
        df, labels = make_month(seed)
        for name, ranking in methods(df, seed, s, trained).items():
            r = res.setdefault(name, {k: [] for k in ks})
            for k in ks:
                hits = sum(j in labels for j in ranking[:k])
                r[k].append(hits)
            top = set(ranking[:50])
            bt = by_type.setdefault(name, {})
            for j, lab in labels.items():
                bt.setdefault(lab, []).append(j in top)
    return res, by_type, len(labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--start", type=int, default=1, help="first seed")
    ap.add_argument("--legacy", action="store_true", help="1.0.0 rule behaviour, for comparison")
    ap.add_argument("--supervised", action="store_true", help="also train on 12 months of past review results")
    ap.add_argument("--learned-share", type=float, default=None)
    ap.add_argument("--learned-points", type=float, default=None)
    a = ap.parse_args()
    ks = (10, 20, 50)
    first_rules = {"self_approved": 3, "period_end_manual_revenue": 3, "possible_duplicate": 2, "large_manual": 2,
                   "weekend_posting": 2, "round_amount": 1, "missing_memo": 1}
    st = (Settings(weights=first_rules, common_after=0, explained_share=1.0, weekend_manual_only=False, duplicate_manual_only=False, duplicate_max_group=0,
                   anomaly_share=0.02, anomaly_points=2.0) if a.legacy else Settings())
    if a.learned_share is not None:
        st.learned_share = a.learned_share
    if a.learned_points is not None:
        st.learned_points = a.learned_points
    res, by_type, planted = evaluate(a.seeds, ks, st, a.start, a.supervised)
    print(f"Seeds {a.start}-{a.start + a.seeds - 1}{' (1.0.0 rules)' if a.legacy else ''}. About 800 journals a month, {planted} planted risky journals each.\n")
    print("| Method | " + " | ".join(f"Precision@{k}" for k in ks) + " | Recall@50 |")
    print("|---|" + "---|" * (len(ks) + 1))
    for name, r in res.items():
        prec = [np.mean(r[k]) / k for k in ks]
        rec = np.mean(r[50]) / planted
        print(f"| {name} | " + " | ".join(f"{p:.0%}" for p in prec) + f" | {rec:.0%} |")
    print("\nShare of each planted type found in the top 50 journals:\n")
    types = NAMED + UNNAMED
    print("| Method | " + " | ".join(t.replace("_", " ") for t in types) + " |")
    print("|---|" + "---|" * len(types))
    for name, bt in by_type.items():
        print(f"| {name} | " + " | ".join(f"{np.mean(bt[t]):.0%}" for t in types) + " |")


if __name__ == "__main__":
    main()
