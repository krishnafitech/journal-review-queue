"""Synthetic journal lines with planted risky entries."""
import numpy as np
import pandas as pd

ACCOUNTS = ["4000 Revenue", "4100 Services Revenue", "5000 Cost of Sales", "6100 Salaries",
            "6200 Travel", "6300 Software", "1200 Accounts Receivable", "2100 Accrued Liabilities"]
USERS = ["user_a", "user_b", "user_c", "user_d"]


def synthetic_data(seed=3, n_journals=750):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-06-01", "2026-06-24")
    rows = []
    for j in range(n_journals):
        jid = f"JE-{10000 + j}"
        acct = rng.choice(ACCOUNTS[2:-1])  # the offset account is 2100, so never pick it here
        amt = float(np.round(rng.lognormal(10, 0.9), 2))
        date = rng.choice(days)
        src = rng.choice(["Integration", "Manual"], p=[0.7, 0.3])
        creator = "integration" if src == "Integration" else rng.choice(USERS)
        approver = "auto" if src == "Integration" else rng.choice([u for u in USERS if u != creator])
        memo = f"Entry {j}"
        rows.append([jid, 1, date, acct, amt, src, creator, approver, memo])
        rows.append([jid, 2, date, "2100 Accrued Liabilities", -amt, src, creator, approver, memo])
    df = pd.DataFrame(rows, columns=["Journal_ID", "Line", "Posted_Date", "Ledger_Account", "Amount",
                                     "Source", "Created_By", "Approved_By", "Memo"])
    df["Planted"] = ""

    def plant(jid, label, **values):
        # Change the whole journal so it still balances: the account and amount go on line 1,
        # the offsetting amount on line 2, and date, source, users and memo on both lines.
        journal = df["Journal_ID"] == jid
        line1 = journal & (df["Line"] == 1)
        for k, v in values.items():
            if k == "Ledger_Account":
                df.loc[line1, k] = v
            elif k == "Amount":
                df.loc[line1, k] = v
                df.loc[journal & (df["Line"] == 2), k] = -v
            else:
                df.loc[journal, k] = v
        df.loc[line1, "Planted"] = label

    targets = [f"JE-{10000 + j}" for j in rng.choice(n_journals, 16, replace=False)]
    plant(targets[0], "self approved revenue at period end", Ledger_Account="4000 Revenue", Source="Manual",
          Created_By="user_c", Approved_By="user_c", Posted_Date=pd.Timestamp("2026-06-30"), Amount=850000.0)
    plant(targets[1], "period end manual revenue", Ledger_Account="4100 Services Revenue", Source="Manual",
          Created_By="user_a", Approved_By="user_b", Posted_Date=pd.Timestamp("2026-06-29"), Amount=420000.0)
    plant(targets[2], "weekend large round", Source="Manual", Created_By="user_d", Approved_By="user_a",
          Posted_Date=pd.Timestamp("2026-06-13"), Amount=2000000.0)
    plant(targets[3], "self approved", Source="Manual", Created_By="user_b", Approved_By="user_b", Amount=310000.0)
    plant(targets[4], "weekend no memo", Source="Manual", Created_By="user_a", Approved_By="user_c",
          Posted_Date=pd.Timestamp("2026-06-14"), Memo="", Amount=275000.0)
    base = df[(df["Journal_ID"] == targets[5]) & (df["Line"] == 1)].iloc[0]
    plant(targets[6], "duplicate", Ledger_Account=base.Ledger_Account, Amount=base.Amount,
          Posted_Date=base.Posted_Date, Source="Manual", Created_By="user_d", Approved_By="user_b")
    plant(targets[7], "very large manual", Source="Manual", Created_By="user_c", Approved_By="user_d",
          Amount=6500000.0, Ledger_Account="6300 Software")
    plant(targets[8], "self approved round", Source="Manual", Created_By="user_a", Approved_By="user_a",
          Amount=500000.0)
    return df
