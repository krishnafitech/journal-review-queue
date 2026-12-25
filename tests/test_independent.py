"""Tests written from the README, one claim at a time, plus edge cases found while reviewing."""
import pandas as pd
import pytest

from journal_review_queue.cli import main
from journal_review_queue.core import (Settings, business_days_after, journal_queue, precision_at_k,
                                       review_queue, rule_flags, train)
from journal_review_queue.demo import synthetic_data


def line(**kw):
    base = dict(Journal_ID="JE-1", Line=1, Posted_Date=pd.Timestamp("2026-06-10"), Ledger_Account="6200 Travel",
                Amount=1234.56, Source="Manual", Created_By="a", Approved_By="b", Memo="ok")
    base.update(kw)
    return base


def journal(jid, date="2026-06-10", acct="6200 Travel", amt=1234.56, src="Manual", c="a", a="b", memo="ok"):
    return [line(Journal_ID=jid, Line=1, Posted_Date=pd.Timestamp(date), Ledger_Account=acct, Amount=amt,
                 Source=src, Created_By=c, Approved_By=a, Memo=memo),
            line(Journal_ID=jid, Line=2, Posted_Date=pd.Timestamp(date), Ledger_Account="2100 Accrued Liabilities",
                 Amount=-amt, Source=src, Created_By=c, Approved_By=a, Memo=memo)]


def flags(rows, **settings):
    return rule_flags(pd.DataFrame(rows), Settings(**settings))


# Rule points as listed in the README

def test_default_points_match_readme():
    assert Settings().weights == {"self_approved": 3, "paid_twice": 3, "same_reference": 3, "unusual_approver": 3,
                                  "wrong_side": 3, "split_amounts": 3, "unusual_pair": 3, "unusual_account_for_user": 3,
                                  "rare_user": 2, "large_for_account": 3, "period_end_manual_revenue": 3, "possible_duplicate": 3,
                                  "large_manual": 2, "weekend_posting": 2, "round_amount": 1, "missing_memo": 1}


def test_anomaly_marks_5_percent_and_adds_1_point():
    s = Settings()
    assert (s.anomaly_share, s.anomaly_points) == (0.05, 1.0)
    q, _ = review_queue(synthetic_data())
    outliers = q["Reasons"].str.contains("anomaly score")
    assert outliers.sum() == round(len(q) * 0.05)
    assert (q["Risk_Score"] - q["Rule_Points"] - outliers.astype(int)).abs().max() < 0.011


def test_self_approval_counts_only_for_manual_entries():
    f = flags([line(Created_By="a", Approved_By="a"), line(Source="Integration", Created_By="a", Approved_By="a")])
    assert f["self_approved"].tolist() == [True, False]


def test_self_approval_ignores_case_and_spaces():
    f = flags([line(Created_By="User_A", Approved_By=" user_a ")])
    assert f.loc[0, "self_approved"]


def test_blank_creator_and_approver_is_not_self_approval():
    f = flags([line(Created_By="", Approved_By="")])
    assert not f.loc[0, "self_approved"]


def test_source_match_ignores_case():
    f = flags([line(Source="manual", Created_By="a", Approved_By="a")])
    assert f.loc[0, "self_approved"]


def test_spreadsheet_upload_counts_as_manual():
    f = flags([line(Source="Spreadsheet Upload", Created_By="a", Approved_By="a")])
    assert f.loc[0, "self_approved"]


@pytest.mark.parametrize("day,expected", [("2026-06-25", False), ("2026-06-26", True),
                                          ("2026-06-29", True), ("2026-06-30", True)])
def test_period_end_revenue_last_3_business_days(day, expected):
    # June 2026 ends on Tuesday 30: the last 3 business days are 26, 29 and 30.
    f = flags([line(Ledger_Account="4000 Revenue", Posted_Date=pd.Timestamp(day))])
    assert f.loc[0, "period_end_manual_revenue"] == expected


@pytest.mark.parametrize("day,expected", [("2026-01-27", False), ("2026-01-28", True), ("2026-01-29", True),
                                          ("2026-01-30", True), ("2026-01-31", True)])
def test_period_end_when_month_ends_on_a_weekend(day, expected):
    # January 2026 ends on Saturday 31: the last 3 business days are 28, 29 and 30.
    f = flags([line(Ledger_Account="4000 Revenue", Posted_Date=pd.Timestamp(day))])
    assert f.loc[0, "period_end_manual_revenue"] == expected


def test_business_days_after():
    days = pd.Series(pd.to_datetime(["2026-06-30", "2026-06-26", "2026-01-30", "2026-01-31"]))
    assert business_days_after(days).tolist() == [0, 2, 0, 0]


def test_period_end_rule_is_for_revenue_only():
    f = flags([line(Ledger_Account="6200 Travel", Posted_Date=pd.Timestamp("2026-06-30"))])
    assert not f.loc[0, "period_end_manual_revenue"]


def test_revenue_prefix_setting():
    f = flags([line(Ledger_Account="7100 Other Revenue", Posted_Date=pd.Timestamp("2026-06-30"))],
              revenue_prefixes=("4", "7"))
    assert f.loc[0, "period_end_manual_revenue"]


def test_duplicate_is_one_other_journal_with_a_manual_line():
    rows = [line(Journal_ID="JE-1"), line(Journal_ID="JE-2", Source="Integration")]
    assert flags(rows)["possible_duplicate"].all()


def test_three_identical_journals_are_a_batch_not_a_duplicate():
    rows = [line(Journal_ID=f"JE-{i}") for i in range(3)]
    assert not flags(rows)["possible_duplicate"].any()


def test_same_journal_twice_is_not_a_duplicate():
    rows = [line(Journal_ID="JE-1", Line=1), line(Journal_ID="JE-1", Line=2)]
    assert not flags(rows)["possible_duplicate"].any()


def test_large_manual_is_above_99th_percentile_of_manual_amounts():
    rows = [line(Journal_ID=f"JE-{i}", Amount=float(i + 1)) for i in range(200)]
    rows.append(line(Journal_ID="JE-int", Amount=10_000.0, Source="Integration"))
    f = flags(rows)
    hit = pd.DataFrame(rows)[f["large_manual"]]
    assert set(hit["Amount"]) == {199.0, 200.0}


def test_round_amount_rule():
    f = flags([line(Amount=100_000.0), line(Amount=90_000.0), line(Amount=105_000.0), line(Amount=-250_000.0)])
    assert f["round_amount"].tolist() == [True, False, False, True]


def test_missing_memo_counts_blank_and_spaces():
    f = flags([line(Memo=""), line(Memo="   "), line(Memo=None), line(Memo="x")])
    assert f["missing_memo"].tolist() == [True, True, True, False]


# The queue as a whole

def test_risk_is_rule_points_plus_anomaly_points():
    q, _ = review_queue(synthetic_data())
    expected = q["Rule_Points"] + q["Reasons"].str.contains("anomaly").astype(int)
    assert (q["Risk_Score"] - expected).abs().max() < 0.011


def test_queue_is_sorted_riskiest_first_then_by_anomaly():
    q, _ = review_queue(synthetic_data())
    pairs = list(zip(q["Risk_Score"], q["Anomaly_Score"]))
    assert pairs == sorted(pairs, reverse=True)


def test_result_does_not_depend_on_row_order():
    df = synthetic_data().drop(columns=["Planted"])
    a, _ = review_queue(df)
    b, _ = review_queue(df.sample(frac=1, random_state=7))
    pd.testing.assert_frame_equal(a, b)


def test_amount_that_is_not_a_number_is_an_error():
    rows = [line(Amount="12,5x")] + [line(Journal_ID=f"K{i}") for i in range(5)]
    with pytest.raises(ValueError, match="Amount"):
        review_queue(pd.DataFrame(rows))


def test_date_that_is_not_a_date_is_an_error():
    with pytest.raises(ValueError, match="Posted_Date"):
        review_queue(pd.DataFrame([line(Posted_Date="not a date")]))


def test_empty_file_gives_empty_queue():
    q, _ = review_queue(pd.DataFrame(columns=list(line().keys())))
    assert q.empty
    assert journal_queue(q).empty


def test_one_line_file_works():
    q, _ = review_queue(pd.DataFrame([line()]))
    assert len(q) == 1


def test_journal_queue_has_one_row_per_journal():
    q, _ = review_queue(synthetic_data())
    j = journal_queue(q)
    assert j["Journal_ID"].is_unique
    assert len(j) == q["Journal_ID"].nunique()
    assert (j["Risk_Score"].diff().dropna() <= 0).all()
    top = q.groupby("Journal_ID")["Risk_Score"].max()
    assert (j.set_index("Journal_ID")["Risk_Score"] == top.loc[j["Journal_ID"]]).all()


def test_journal_queue_puts_planted_journals_first():
    df = synthetic_data()
    j = journal_queue(review_queue(df)[0])
    planted = set(df.loc[df["Planted"] != "", "Journal_ID"])
    assert planted <= set(j["Journal_ID"].head(len(planted) + 1))   # one honest large journal ties with the last one


# Supervised mode: learning from past review results

def history(seed, labelled=("self approved", "weekend no memo")):
    df = synthetic_data(seed=seed)
    hit = df.groupby("Journal_ID")["Planted"].transform(lambda s: any(p in labelled for p in s))
    return df.drop(columns=["Planted"]).assign(Finding=hit.map({True: "yes", False: ""}))


def test_train_needs_a_finding_column():
    with pytest.raises(ValueError, match="Finding"):
        train(synthetic_data().drop(columns=["Planted"]))


def test_train_needs_findings_and_non_findings():
    df = synthetic_data().drop(columns=["Planted"]).assign(Finding=0)
    with pytest.raises(ValueError, match="some journals with findings"):
        train(df)


def test_learned_score_adds_points_and_a_reason():
    model = train(pd.concat([history(11), history(12)]))
    q, _ = review_queue(synthetic_data().drop(columns=["Planted"]), model=model)
    learned = q["Reasons"].str.contains("past review findings")
    assert learned.sum() == pytest.approx(len(q) * Settings().learned_share, abs=2)
    assert ((q["Learned_Score"] >= 0) & (q["Learned_Score"] <= 1)).all()
    outlier = q["Reasons"].str.contains("anomaly")
    assert (q["Risk_Score"] - q["Rule_Points"] - outlier.astype(int) - 2 * learned.astype(int)).abs().max() < 0.011


def test_without_history_there_is_no_learned_score():
    q, _ = review_queue(synthetic_data())
    assert "Learned_Score" not in q.columns


def test_precision_at_k_on_known_findings():
    df = synthetic_data()
    labelled = df.assign(Finding=(df.groupby("Journal_ID")["Planted"].transform(lambda s: (s != "").any())))
    table, total, n = precision_at_k(labelled.drop(columns=["Planted"]), ks=(8, 50))
    assert total == 8 and n == df["Journal_ID"].nunique()
    queue_row = table.set_index("Method").loc["Review queue"]
    assert queue_row["Precision@8"] >= 7 / 8 and queue_row["Recall@50"] == 1.0
    assert table.set_index("Method").loc["Random sample (expected)", "Precision@8"] == pytest.approx(8 / n)


def test_precision_at_k_needs_a_finding():
    df = synthetic_data().drop(columns=["Planted"]).assign(Finding="")
    with pytest.raises(ValueError, match="No journal"):
        precision_at_k(df)


# Command line

def test_cli_writes_line_and_journal_files(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    out = tmp_path / "outputs"
    for name in ("review_queue.csv", "journal_queue.csv", "summary.md"):
        assert (out / name).exists()


def test_cli_run_with_history_and_evaluate(tmp_path, capsys):
    hist = tmp_path / "history.csv"
    pd.concat([history(11), history(12)]).to_csv(hist, index=False)
    cur = tmp_path / "current.csv"
    history(13).to_csv(cur, index=False)
    assert main(["run", "--journals", str(cur), "--history", str(hist), "--out", str(tmp_path / "o")]) == 0
    assert "Learned_Score" in pd.read_csv(tmp_path / "o" / "review_queue.csv").columns
    capsys.readouterr()
    assert main(["evaluate", "--journals", str(cur), "--history", str(hist), "--k", "5,10"]) == 0
    out = capsys.readouterr().out
    assert "Precision@5" in out and "Review queue" in out


def test_cli_manual_sources_option(tmp_path):
    rows = journal("JE-1", src="Hand Entry", c="a", a="a") + journal("JE-2")
    p = tmp_path / "j.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    assert main(["run", "--journals", str(p), "--out", str(tmp_path / "o"), "--manual-sources", "Hand Entry"]) == 0
    q = pd.read_csv(tmp_path / "o" / "review_queue.csv")
    assert q.loc[q["Journal_ID"] == "JE-1", "Reasons"].str.contains("same user").all()


def test_cli_bad_file_returns_error_code(tmp_path, capsys):
    p = tmp_path / "j.csv"
    pd.DataFrame([line()]).drop(columns=["Memo"]).to_csv(p, index=False)
    assert main(["run", "--journals", str(p), "--out", str(tmp_path / "o")]) == 2
    assert "Memo" in capsys.readouterr().err
