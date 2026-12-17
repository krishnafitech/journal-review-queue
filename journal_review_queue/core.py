"""Rank journal lines for review with plain reasons and an anomaly score.

Rules give the reasons. An Isolation Forest adds a score for lines that look
unusual overall. The final risk score is rule points plus an anomaly bonus.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

REQUIRED = ["Journal_ID", "Line", "Posted_Date", "Ledger_Account", "Amount",
            "Source", "Created_By", "Approved_By", "Memo"]

DEFAULT_WEIGHTS = {
    "self_approved": 3,
    "period_end_manual_revenue": 3,
    "possible_duplicate": 2,
    "large_manual": 2,
    "weekend_posting": 2,
    "round_amount": 1,
    "missing_memo": 1,
}

REASONS = {
    "self_approved": "Created and approved by the same user",
    "period_end_manual_revenue": "Manual revenue entry in the last days of the period",
    "possible_duplicate": "Same account, amount and date as another journal",
    "large_manual": "Manual amount above the large-entry threshold",
    "weekend_posting": "Posted on a weekend",
    "round_amount": "Large round amount",
    "missing_memo": "No memo",
}


@dataclass
class Settings:
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    revenue_prefixes: tuple = ("4",)
    manual_sources: tuple = ("Manual", "Spreadsheet Upload")
    period_end_days: int = 3
    round_unit: float = 10_000
    round_min: float = 100_000
    large_manual_quantile: float = 0.99
    anomaly_share: float = 0.05       # share of lines the Isolation Forest marks as unusual
    anomaly_points: float = 1.0       # added when the line is in the most unusual anomaly_share
    anomaly_weight: float = 0.0       # plus this many points times the 0-1 anomaly score
    weekend_manual_only: bool = True  # automated weekend batch runs are not flagged
    duplicate_manual_only: bool = True  # a duplicate needs at least one manual line in the group
    duplicate_max_group: int = 2      # more identical journals than this is a recurring batch
    seed: int = 0


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Journal file is missing columns: {', '.join(missing)}")


def rule_flags(df, s):
    """Return a boolean DataFrame, one column per rule."""
    d = df
    date = d["Posted_Date"]
    manual = d["Source"].isin(s.manual_sources)
    amount = d["Amount"].abs()
    month_end = date + pd.offsets.MonthEnd(0)
    bdays_left = np.array([np.busday_count(a.date(), b.date()) for a, b in zip(date, month_end)])
    revenue = d["Ledger_Account"].astype(str).str.startswith(s.revenue_prefixes)

    dup_key = ["Ledger_Account", "Amount", "Posted_Date"]
    journals_per_key = d.groupby(dup_key)["Journal_ID"].transform("nunique")
    manual_in_group = manual.groupby([d[k] for k in dup_key]).transform("any")
    duplicate = journals_per_key > 1
    if s.duplicate_max_group:
        duplicate &= journals_per_key <= s.duplicate_max_group
    if s.duplicate_manual_only:
        duplicate &= manual_in_group
    weekend = date.dt.day_of_week >= 5
    if s.weekend_manual_only:
        weekend &= manual

    manual_amounts = amount[manual]
    large_cut = manual_amounts.quantile(s.large_manual_quantile) if len(manual_amounts) else np.inf

    memo = d["Memo"].fillna("").astype(str).str.strip()
    return pd.DataFrame({
        "self_approved": (d["Created_By"] == d["Approved_By"]) & manual,
        "period_end_manual_revenue": manual & revenue & (bdays_left < s.period_end_days),
        "possible_duplicate": duplicate,
        "large_manual": manual & (amount > large_cut),
        "weekend_posting": weekend,
        "round_amount": (amount >= s.round_min) & (np.mod(amount, s.round_unit) == 0),
        "missing_memo": memo == "",
    }, index=d.index)


def anomaly_scores(df, s):
    """Isolation Forest score in 0..1, higher is more unusual."""
    amount = df["Amount"].astype(float)
    acct_freq = df["Ledger_Account"].map(df["Ledger_Account"].value_counts(normalize=True))
    user_freq = df["Created_By"].map(df["Created_By"].value_counts(normalize=True))
    x = np.column_stack([
        np.log1p(amount.abs()),
        np.sign(amount),
        df["Posted_Date"].dt.day_of_week,
        df["Posted_Date"].dt.day,
        df["Source"].isin(s.manual_sources).astype(int),
        acct_freq,
        user_freq,
    ])
    model = IsolationForest(n_estimators=200, contamination=s.anomaly_share, random_state=s.seed)
    model.fit(x)
    raw = -model.score_samples(x)
    span = raw.max() - raw.min()
    score = (raw - raw.min()) / span if span > 0 else np.zeros(len(raw))
    return score, model.predict(x) == -1


def review_queue(journals, settings=None):
    """Return every line with flags, reasons, anomaly score and risk score, riskiest first."""
    s = settings or Settings()
    validate(journals)
    d = journals.copy()
    d["Posted_Date"] = pd.to_datetime(d["Posted_Date"], errors="coerce")
    if d["Posted_Date"].isna().any():
        raise ValueError("Posted_Date has values that are not dates")
    d["Amount"] = pd.to_numeric(d["Amount"], errors="coerce").fillna(0.0)

    flags = rule_flags(d, s)
    score, outlier = anomaly_scores(d, s)
    points = sum(flags[k].astype(int) * w for k, w in s.weights.items())

    reasons = []
    for (_, row), is_outlier in zip(flags.iterrows(), outlier):
        parts = [REASONS[k] for k in flags.columns if row[k]]
        if is_outlier:
            parts.append("Unusual pattern (anomaly score)")
        reasons.append("; ".join(parts))
    d["Rule_Points"] = points
    d["Anomaly_Score"] = score.round(3)
    d["Risk_Score"] = (points + s.anomaly_points * outlier + s.anomaly_weight * score).round(2)
    d["Reasons"] = reasons
    d["Flag_Count"] = flags.sum(axis=1) + outlier.astype(int)
    d = d.sort_values(["Risk_Score", "Anomaly_Score"], ascending=False)
    return d.reset_index(drop=True), flags


def summarize(queue, top=25):
    flagged = queue[queue["Risk_Score"] > 0]
    lines = ["# Journal review queue", "",
             f"Lines checked: {len(queue)}. Lines with at least one flag: {len(flagged)}.",
             f"Journals to review: {flagged['Journal_ID'].nunique()}.", ""]
    if flagged.empty:
        return "\n".join(lines + ["Nothing to review."]) + "\n"
    lines += [f"Top {min(top, len(flagged))} lines:", "",
              "| Journal | Line | Account | Amount | Risk | Reasons |", "|---|---|---|---|---|---|"]
    for _, r in flagged.head(top).iterrows():
        lines.append(f"| {r.Journal_ID} | {r.Line} | {r.Ledger_Account} | {r.Amount:,.2f} | "
                     f"{r.Risk_Score:g} | {r.Reasons} |")
    return "\n".join(lines) + "\n"
