"""Tests for the rules of 1.3.0, which compare a journal with the rest of the file. Each has a case that must stay quiet."""
import random

import pandas as pd
import pytest

from journal_review_queue.cli import main
from journal_review_queue.core import Settings, journal_queue, prepare, review_queue, rule_flags, rule_points

COLS = ["Journal_ID", "Line", "Posted_Date", "Ledger_Account", "Amount", "Source", "Created_By", "Approved_By", "Memo"]
NEW = ["paid_twice", "same_reference", "unusual_approver", "wrong_side", "split_amounts", "unusual_pair",
       "unusual_account_for_user", "rare_user", "large_for_account"]


def ledger():
    """120 quiet manual journals: two users, two accounts each, two approvers."""
    rng, rows = random.Random(4), []
    for n in range(120):
        user = ["ann", "ben"][n % 2]
        account = {"ann": ["6200 Travel", "6300 Software"], "ben": ["6500 Marketing", "6800 Utilities"]}[user][n // 2 % 2]
        amount = round(5000 * rng.uniform(0.7, 1.4), 2)
        day = f"2026-06-{[1, 2, 3, 4, 5, 8, 9, 10, 11, 12][n % 10]:02d}"
        rows += entry(f"A{n:03d}", day, account, amount, user, ["lea", "leo"][n % 4 // 2], f"Bill {5000 + n}")
    return rows


def entry(jid, day, account, amount, user="ann", approver="lea", memo="Bill 9999", credit="2000 Accounts Payable", source="Manual"):
    return [[jid, 1, day, account, amount, source, user, approver, memo], [jid, 2, day, credit, -amount, source, user, approver, memo]]


def hits(extra, **settings):
    """Which new rules fire on which of the added journals."""
    d = prepare(pd.DataFrame(ledger() + extra, columns=COLS))
    f = rule_flags(d, Settings(**settings))
    return {k: sorted(set(d.loc[f[k], "Journal_ID"])) for k in NEW if f[k].any()}


def test_quiet_ledger_has_no_flags():
    assert hits([]) == {}


def test_paid_twice():
    a, b = entry("X1", "2026-06-02", "6200 Travel", 5111.11, memo="Bill 7001"), entry("X2", "2026-06-10", "6200 Travel", 5111.11, memo="Inv 7001")
    assert hits(a + b) == {"paid_twice": ["X1", "X2"]}


def test_a_monthly_entry_and_a_reversal_are_not_paid_twice():
    three = [r for i in range(3) for r in entry(f"X{i}", f"2026-06-{2 + i * 4:02d}", "6200 Travel", 5111.11, memo=f"Bill {7001 + i}")]
    assert "paid_twice" not in hits(three)
    back = entry("X1", "2026-06-02", "6200 Travel", 5111.11) + entry("X2", "2026-06-03", "6200 Travel", -5111.11, memo="Reversal")
    assert "paid_twice" not in hits(back)


def test_same_reference_with_a_slightly_different_amount():
    a, b = entry("X1", "2026-06-02", "6200 Travel", 5111.11, memo="Bill 7001"), entry("X2", "2026-06-10", "6200 Travel", 5131.11, memo="Bill 7001")
    assert hits(a + b) == {"same_reference": ["X1", "X2"]}
    c = entry("X2", "2026-06-10", "6200 Travel", 6500.0, memo="Bill 7001")           # a part payment, not the same bill
    assert hits(a + c) == {}


def test_unusual_approver():
    assert hits(entry("X1", "2026-06-02", "6200 Travel", 5000.5, approver="ben")) == {"unusual_approver": ["X1"]}


def test_wrong_side_and_a_reversal_that_counts_less():
    plain = entry("X1", "2026-06-02", "6200 Travel", -5000.5, memo="Bill 1")
    back = entry("X2", "2026-06-02", "6200 Travel", -5000.6, memo="Reversal of May accrual")
    assert hits(plain + back)["wrong_side"] == ["X1", "X2"]
    d = prepare(pd.DataFrame(ledger() + plain + back, columns=COLS))
    p = rule_points(d, rule_flags(d, Settings()), Settings()).groupby(d["Journal_ID"]).max()
    assert p["X1"] == 3 and p["X2"] == pytest.approx(1.2)


def test_split_in_parts():
    parts = [r for i, a in enumerate([48000, 46500, 49100]) for r in entry(f"X{i}", f"2026-06-{2 + i:02d}", "6300 Software", a)]
    assert hits(parts)["split_amounts"] == ["X0", "X1", "X2"]
    assert hits(parts, approval_limit=50000)["split_amounts"] == ["X0", "X1", "X2"]
    assert "split_amounts" not in hits(parts, approval_limit=200000)
    assert "split_amounts" not in hits(parts[:4])


def test_unusual_pair_of_accounts():
    assert hits(entry("X1", "2026-06-02", "6200 Travel", 5000.5, credit="4000 Revenue")).get("unusual_pair") == ["X1"]


def test_account_that_is_not_the_users():
    assert hits(entry("X1", "2026-06-02", "6500 Marketing", 5000.5, user="ann")) == {"unusual_account_for_user": ["X1"]}
    many = [r for i in range(4) for r in entry(f"X{i}", "2026-06-02", "6500 Marketing", 5000.5 + i, user="ann")]
    assert hits(many) == {}                                                             # a stand-in for a colleague


def test_user_who_posts_almost_nothing():
    assert hits(entry("X1", "2026-06-02", "6200 Travel", 5000.5, user="eve")) == {"rare_user": ["X1"]}


def test_large_for_its_account():
    assert hits(entry("X1", "2026-06-02", "6800 Utilities", 60000.5, user="ben")) == {"large_for_account": ["X1"]}


def test_two_sites_on_purpose_are_no_duplicate_but_two_numbers_are():
    f = lambda m1, m2: rule_flags(prepare(pd.DataFrame(entry("X1", "2026-06-02", "6200 Travel", 5000.5, memo=m1)
                                                       + entry("X2", "2026-06-02", "6200 Travel", 5000.5, memo=m2), columns=COLS)), Settings())
    assert not f("Rent site A", "Rent site B")["possible_duplicate"].any()
    assert f("Bill 71", "Bill 72")["possible_duplicate"].all()


def test_a_rule_that_hits_many_journals_counts_less():
    many = [r for i in range(16) for r in entry(f"X{i:02d}", "2026-06-06", "6200 Travel", 5000.5 + i, memo=f"Bill {i}")]
    d = prepare(pd.DataFrame(ledger() + many, columns=COLS))
    p = rule_points(d, rule_flags(d, Settings()), Settings())
    assert p[d["Journal_ID"] == "X00"].max() == pytest.approx(1.0)                      # 2 points x 8 / 16


def test_only_manual_journals():
    assert hits(entry("X1", "2026-06-02", "6200 Travel", -90000, user="bot", approver="auto", credit="4000 Revenue", source="Integration")) == {}


def test_row_order_and_reasons():
    df = pd.DataFrame(ledger() + entry("X1", "2026-06-02", "6500 Marketing", -5000.5, approver="ben"), columns=COLS)
    a, _ = review_queue(df)
    b, _ = review_queue(df.sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(a, b)
    top = journal_queue(a).iloc[0]
    assert top["Journal_ID"] == "X1" and "other way round" in top["Reasons"] and "approver" in top["Reasons"]


def test_command_line_approval_limit(tmp_path):
    parts = [r for i, a in enumerate([48000, 46500, 49100]) for r in entry(f"X{i}", f"2026-06-{2 + i:02d}", "6300 Software", a)]
    pd.DataFrame(ledger() + parts, columns=COLS).to_csv(tmp_path / "j.csv", index=False)
    assert main(["run", "--journals", str(tmp_path / "j.csv"), "--out", str(tmp_path / "o"), "--approval-limit", "50000"]) == 0
    assert "Several similar large entries" in (tmp_path / "o" / "summary.md").read_text()
