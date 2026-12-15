import pandas as pd
import pytest

from journal_review_queue.cli import main
from journal_review_queue.core import Settings, review_queue, rule_flags
from journal_review_queue.demo import synthetic_data


def line(**kw):
    base = dict(Journal_ID="JE-1", Line=1, Posted_Date=pd.Timestamp("2026-06-10"), Ledger_Account="6200 Travel",
                Amount=1234.56, Source="Manual", Created_By="a", Approved_By="b", Memo="ok")
    base.update(kw)
    return base


def flags_for(rows):
    df = pd.DataFrame(rows)
    return rule_flags(df, Settings())


def test_self_approval_rule():
    f = flags_for([line(Created_By="a", Approved_By="a"), line(Journal_ID="JE-2")])
    assert f["self_approved"].tolist() == [True, False]


def test_period_end_manual_revenue_rule():
    f = flags_for([line(Ledger_Account="4000 Revenue", Posted_Date=pd.Timestamp("2026-06-30")),
                   line(Ledger_Account="4000 Revenue", Posted_Date=pd.Timestamp("2026-06-10")),
                   line(Ledger_Account="4000 Revenue", Posted_Date=pd.Timestamp("2026-06-30"), Source="Integration")])
    assert f["period_end_manual_revenue"].tolist() == [True, False, False]


def test_weekend_round_and_memo_rules():
    f = flags_for([line(Posted_Date=pd.Timestamp("2026-06-13"), Amount=200000.0, Memo="")])
    assert f.loc[0, "weekend_posting"] and f.loc[0, "round_amount"] and f.loc[0, "missing_memo"]


def test_duplicate_rule_needs_two_journals():
    f = flags_for([line(Journal_ID="JE-1"), line(Journal_ID="JE-2"), line(Journal_ID="JE-3", Amount=99.0)])
    assert f["possible_duplicate"].tolist() == [True, True, False]


def test_planted_lines_rank_at_the_top():
    df = synthetic_data()
    queue, _ = review_queue(df)
    planted = set(df.loc[df["Planted"] != "", "Journal_ID"])
    top = set(queue.head(15)["Journal_ID"])
    assert len(planted & top) >= len(planted) - 1
    assert queue.loc[0, "Planted"] == "self approved revenue at period end"


def test_every_flagged_line_has_a_reason():
    queue, _ = review_queue(synthetic_data())
    flagged = queue[queue["Risk_Score"] > 0]
    assert (flagged["Reasons"].str.len() > 0).all()


def test_results_are_repeatable():
    a, _ = review_queue(synthetic_data())
    b, _ = review_queue(synthetic_data())
    pd.testing.assert_frame_equal(a, b)


def test_missing_column():
    with pytest.raises(ValueError, match="Memo"):
        review_queue(synthetic_data().drop(columns=["Memo"]))


def test_cli(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    assert main(["run", "--journals", str(tmp_path / "journals.csv"), "--out", str(tmp_path / "o")]) == 0
    q = pd.read_csv(tmp_path / "o" / "review_queue.csv")
    assert len(q) > 0 and "Reasons" in q.columns
