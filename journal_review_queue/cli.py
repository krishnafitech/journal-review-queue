"""Command line entry point.

  journal-review-queue demo --out demo_data
  journal-review-queue run --journals journals.csv --out outputs --top 50
"""
import argparse
import os
import sys

import pandas as pd

from .core import Settings, review_queue, summarize
from .demo import synthetic_data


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
    r.add_argument("--revenue-prefix", default="4", help="account prefix that marks revenue accounts")
    a = p.parse_args(argv)

    settings = Settings()
    if a.cmd == "demo":
        journals = synthetic_data()
        os.makedirs(a.out, exist_ok=True)
        journals.drop(columns=["Planted"]).to_csv(os.path.join(a.out, "journals.csv"), index=False)
        out_dir, top = os.path.join(a.out, "outputs"), 25
    else:
        journals = pd.read_csv(a.journals)
        settings.revenue_prefixes = tuple(x.strip() for x in a.revenue_prefix.split(","))
        out_dir, top = a.out, a.top
    try:
        queue, _ = review_queue(journals, settings)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    queue[queue["Risk_Score"] > 0].to_csv(os.path.join(out_dir, "review_queue.csv"), index=False)
    text = summarize(queue, top)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
