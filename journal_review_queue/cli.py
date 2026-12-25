"""Command line entry point.

  journal-review-queue demo --out demo_data
  journal-review-queue run --journals journals.csv --out outputs --top 50
  journal-review-queue run --journals journals.csv --history past_reviews.csv --out outputs
  journal-review-queue evaluate --journals closed_period.csv
"""
import argparse
import os
import sys

import pandas as pd

from .core import Settings, journal_queue, precision_at_k, review_queue, summarize, train
from .demo import synthetic_data


def _settings(a):
    s = Settings()
    s.revenue_prefixes = tuple(x.strip() for x in a.revenue_prefix.split(",") if x.strip())
    if a.manual_sources:
        s.manual_sources = tuple(x.strip() for x in a.manual_sources.split(",") if x.strip())
    s.approval_limit = a.approval_limit
    return s


def _read(path):
    return pd.read_csv(path, dtype={"Journal_ID": str, "Ledger_Account": str, "Created_By": str,
                                    "Approved_By": str, "Memo": str, "Source": str})


def main(argv=None):
    p = argparse.ArgumentParser(prog="journal-review-queue",
                                description="Rank journal lines for review with plain reasons and an anomaly score.")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="write a synthetic journal file and rank it")
    d.add_argument("--out", default="demo_data")
    r = sub.add_parser("run", help="rank your journal lines")
    r.add_argument("--journals", required=True, help="journal line export (CSV)")
    r.add_argument("--out", default="outputs")
    r.add_argument("--top", type=int, default=50, help="lines to show in the summary")
    r.add_argument("--history", help="past journal lines with a Finding column, to add a learned score")
    e = sub.add_parser("evaluate", help="measure precision at k on a closed period with known findings")
    e.add_argument("--journals", required=True, help="journal lines with a Finding column (CSV)")
    e.add_argument("--k", default="10,20,50", help="cut-offs, for example 10,20,50")
    e.add_argument("--history", help="past journal lines with a Finding column, from earlier periods")
    for sp in (r, e):
        sp.add_argument("--revenue-prefix", default="4", help="account prefix that marks revenue accounts")
        sp.add_argument("--manual-sources", default="",
                        help="Source values that mean a manual entry (default: Manual,Spreadsheet Upload)")
        sp.add_argument("--approval-limit", type=float, default=0.0,
                        help="amount from which a second approval is needed; finds purchases split in parts below it")
    a = p.parse_args(argv)

    try:
        if a.cmd == "evaluate":
            s = _settings(a)
            model = train(_read(a.history), s) if a.history else None
            ks = tuple(int(x) for x in a.k.split(",") if x.strip())
            table, total, n = precision_at_k(_read(a.journals), s, ks, model)
            print(f"Journals: {n}. Journals with findings: {total}.\n")
            cols = list(table.columns)
            print("| " + " | ".join(cols) + " |")
            print("|" + "---|" * len(cols))
            for _, row in table.iterrows():
                print("| " + " | ".join([row["Method"]] + [f"{row[c]:.0%}" for c in cols[1:]]) + " |")
            return 0

        if a.cmd == "demo":
            settings = Settings()
            journals = synthetic_data()
            os.makedirs(a.out, exist_ok=True)
            journals.drop(columns=["Planted"]).to_csv(os.path.join(a.out, "journals.csv"), index=False)
            out_dir, top, model = os.path.join(a.out, "outputs"), 25, None
        else:
            settings = _settings(a)
            journals = _read(a.journals)
            model = train(_read(a.history), settings) if a.history else None
            out_dir, top = a.out, a.top
        queue, _ = review_queue(journals, settings, model)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    flagged = queue[queue["Risk_Score"] > 0]
    flagged.to_csv(os.path.join(out_dir, "review_queue.csv"), index=False)
    journal_queue(flagged).to_csv(os.path.join(out_dir, "journal_queue.csv"), index=False)
    text = summarize(queue, top)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
