"""Scores the queue on the public journal review benchmark: eleven kinds of risk among honest work that looks like a risk.

The benchmark is in https://github.com/krishnafitech/browser-lab-runner, folder benchmarks/journal_review.

    git clone https://github.com/krishnafitech/browser-lab-runner ../browser-lab-runner
    python bench/public_benchmark.py --lab ../browser-lab-runner            the 20 test files
    python bench/public_benchmark.py --lab ../browser-lab-runner --practice the 20 practice files

--no-limit leaves out the approval limit of 50,000 that the benchmark gives to every method.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from journal_review_queue import Settings, __version__, journal_queue, review_queue  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True, help="folder with a copy of browser-lab-runner")
    ap.add_argument("--practice", action="store_true")
    ap.add_argument("--no-limit", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.lab) / "benchmarks" / "journal_review"))
    import score

    settings = Settings(approval_limit=0.0 if a.no_limit else 50000.0)

    def queue(lines):
        return journal_queue(review_queue(pd.DataFrame(lines), settings)[0])["Journal_ID"].tolist()

    print(f"Version {__version__}")
    print(score.table({"queue": score.score_method(queue, score.PRACTICE if a.practice else score.TEST)}))


if __name__ == "__main__":
    main()
