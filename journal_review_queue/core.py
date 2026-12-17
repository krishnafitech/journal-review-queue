"""Rank journal lines for review with plain reasons and an anomaly score.

Rules give the reasons. An Isolation Forest adds a score for lines that look
unusual overall. If past review results are given, a supervised model adds a
learned score for journals that look like past findings. The final risk score
is rule points plus the anomaly and learned points.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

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
    learned_share: float = 0.02      # share of lines the learned model marks as like past findings
    learned_points: float = 2.0       # added when the line is in the top learned_share
    seed: int = 0


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Journal file is missing columns: {', '.join(missing)}")


def _key(series):
    """Text compared without case or outer spaces, so 'User_A ' and 'user_a' match."""
    return series.fillna("").astype(str).str.strip().str.casefold()


def prepare(journals):
    """Check columns, parse dates and amounts, and put lines in a fixed order.

    The order is Journal_ID then Line, so the result does not depend on the row order of the file.
    """
    validate(journals)
    d = journals.copy()
    raw_dates = d["Posted_Date"]
    d["Posted_Date"] = pd.to_datetime(raw_dates, errors="coerce")
    if d["Posted_Date"].isna().any():
        bad = raw_dates[d["Posted_Date"].isna()].iloc[0]
        raise ValueError(f"Posted_Date has values that are not dates, for example {bad!r}")
    raw_amounts = d["Amount"]
    d["Amount"] = pd.to_numeric(raw_amounts, errors="coerce")
    if d["Amount"].isna().any():
        bad = raw_amounts[d["Amount"].isna()].iloc[0]
        raise ValueError(f"Amount has values that are not numbers, for example {bad!r}")
    d["Amount"] = d["Amount"].astype(float)
    order = np.lexsort((d["Line"].astype(str).str.zfill(12).to_numpy(), d["Journal_ID"].astype(str).to_numpy()))
    return d.iloc[order].reset_index(drop=True)


def business_days_after(dates):
    """Business days (Monday to Friday) left in the month after each date.

    The last business day of the month gives 0, so "last 3 business days" is a value below 3.
    This holds when the month ends on a Saturday or Sunday too.
    """
    day_after = (dates + pd.Timedelta(days=1)).dt.date.to_numpy().astype("datetime64[D]")
    after_month_end = (dates + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).dt.date.to_numpy().astype("datetime64[D]")
    return np.busday_count(day_after, after_month_end)


def rule_flags(df, s):
    """Return a boolean DataFrame, one column per rule."""
    d = df
    date = d["Posted_Date"]
    manual = _key(d["Source"]).isin([m.strip().casefold() for m in s.manual_sources])
    amount = d["Amount"].abs()
    bdays_left = business_days_after(date)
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
        "self_approved": (_key(d["Created_By"]) == _key(d["Approved_By"])) & (_key(d["Created_By"]) != "") & manual,
        "period_end_manual_revenue": manual & revenue & (bdays_left < s.period_end_days),
        "possible_duplicate": duplicate,
        "large_manual": manual & (amount > large_cut),
        "weekend_posting": weekend,
        "round_amount": (amount >= s.round_min) & (np.mod(amount, s.round_unit) == 0),
        "missing_memo": memo == "",
    }, index=d.index)


def line_features(df, s):
    """Numeric description of each line: size, sign, timing, source, how common the account and user are."""
    amount = df["Amount"].astype(float)
    acct_freq = df["Ledger_Account"].map(df["Ledger_Account"].value_counts(normalize=True))
    user_freq = df["Created_By"].map(df["Created_By"].value_counts(normalize=True))
    return np.column_stack([
        np.log1p(amount.abs()),
        np.sign(amount),
        df["Posted_Date"].dt.day_of_week,
        df["Posted_Date"].dt.day,
        _key(df["Source"]).isin([m.strip().casefold() for m in s.manual_sources]).astype(int),
        acct_freq,
        user_freq,
    ])


def anomaly_scores(df, s):
    """Isolation Forest score in 0..1, higher is more unusual."""
    if len(df) == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    x = line_features(df, s)
    model = IsolationForest(n_estimators=200, contamination=s.anomaly_share, random_state=s.seed)
    model.fit(x)
    raw = -model.score_samples(x)
    span = raw.max() - raw.min()
    score = (raw - raw.min()) / span if span > 0 else np.zeros(len(raw))
    return score, model.predict(x) == -1


TRUE_WORDS = {"1", "1.0", "y", "yes", "true", "t", "x", "finding"}


def finding_labels(df):
    """Journal-level 0/1 label from the Finding column: a journal is a finding if any of its lines is."""
    if "Finding" not in df.columns:
        raise ValueError("History file needs a Finding column (1 or yes for journals where review found an issue)")
    line_hit = _key(df["Finding"]).isin(TRUE_WORDS)
    return line_hit.groupby(df["Journal_ID"]).transform("any").astype(int).to_numpy()


def model_features(df, s):
    """Rule flags, line features and business days left, worked out within each calendar month.

    Working per month means a history file of many months and a file of one month are described the
    same way (for example, how rare an account is within its month).
    """
    if len(df) == 0:
        return np.zeros((0, len(DEFAULT_WEIGHTS) + 8))
    parts = []
    for _, g in df.groupby(df["Posted_Date"].dt.to_period("M"), sort=False):
        flags = rule_flags(g, s)[list(DEFAULT_WEIGHTS)].astype(int).to_numpy()
        x = np.column_stack([flags, line_features(g, s), business_days_after(g["Posted_Date"])])
        parts.append(pd.DataFrame(x, index=g.index))
    return pd.concat(parts).loc[df.index].to_numpy(dtype=float)


@dataclass
class LearnedModel:
    """A random forest trained on past reviews. Build it with train()."""
    classifier: RandomForestClassifier
    journals: int
    findings: int


def train(history, settings=None):
    """Train the supervised model on past journal lines with a Finding column."""
    s = settings or Settings()
    d = prepare(history)
    y = finding_labels(d)
    journals = d["Journal_ID"].nunique()
    findings = d.loc[y == 1, "Journal_ID"].nunique()
    if findings == 0 or findings == journals:
        raise ValueError("History needs some journals with findings and some without")
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                 random_state=s.seed, n_jobs=1)
    clf.fit(model_features(d, s), y)
    return LearnedModel(clf, journals, findings)


def review_queue(journals, settings=None, model=None):
    """Return every line with flags, reasons, scores and risk score, riskiest first.

    model is an optional LearnedModel from train(). Without it the queue uses rules and the anomaly score.
    """
    s = settings or Settings()
    d = prepare(journals)
    flags = rule_flags(d, s)
    score, outlier = anomaly_scores(d, s)
    points = sum(flags[k].astype(int) * w for k, w in s.weights.items())
    risk = points + s.anomaly_points * outlier + s.anomaly_weight * score

    learned_hit = np.zeros(len(d), dtype=bool)
    if model is not None and len(d):
        learned = model.classifier.predict_proba(model_features(d, s))[:, 1]
        cut = np.quantile(learned, 1 - s.learned_share)
        learned_hit = (learned >= cut) & (learned > 0)
        risk = risk + s.learned_points * learned_hit
        d["Learned_Score"] = learned.round(3)

    reasons = []
    for (_, row), is_outlier, is_learned in zip(flags.iterrows(), outlier, learned_hit):
        parts = [REASONS[k] for k in flags.columns if row[k]]
        if is_outlier:
            parts.append("Unusual pattern (anomaly score)")
        if is_learned:
            parts.append("Like past review findings (learned score)")
        reasons.append("; ".join(parts))
    d["Rule_Points"] = points
    d["Anomaly_Score"] = np.asarray(score).round(3)
    d["Risk_Score"] = np.asarray(risk, dtype=float).round(2)
    d["Reasons"] = reasons
    d["Flag_Count"] = flags.sum(axis=1) + np.asarray(outlier, dtype=int) + learned_hit.astype(int)
    keys = ["Risk_Score"] + (["Learned_Score"] if "Learned_Score" in d else []) + ["Anomaly_Score"]
    d = d.sort_values(keys + ["Journal_ID", "Line"], ascending=[False] * len(keys) + [True, True],
                      kind="mergesort")
    return d.reset_index(drop=True), flags


def journal_queue(queue):
    """One row per journal, riskiest first: a journal's risk is the highest risk of its lines."""
    if queue.empty:
        return pd.DataFrame(columns=["Journal_ID", "Risk_Score", "Lines", "Posted_Date", "Accounts",
                                     "Largest_Amount", "Created_By", "Reasons"])
    rows = []
    for jid, g in queue.groupby("Journal_ID", sort=False):
        by_line = g.sort_values("Line", kind="mergesort")
        seen = []
        for text in g["Reasons"]:
            for part in filter(None, text.split("; ")):
                if part not in seen:
                    seen.append(part)
        rows.append({
            "Journal_ID": jid,
            "Risk_Score": g["Risk_Score"].max(),
            "Lines": len(g),
            "Posted_Date": g["Posted_Date"].min().date().isoformat(),
            "Accounts": "; ".join(dict.fromkeys(by_line["Ledger_Account"].astype(str))),
            "Largest_Amount": g["Amount"].abs().max(),
            "Created_By": "; ".join(dict.fromkeys(by_line["Created_By"].astype(str))),
            "Reasons": "; ".join(seen),
            "_tie": g["Anomaly_Score"].max(),
        })
    j = pd.DataFrame(rows)
    j = j.sort_values(["Risk_Score", "_tie", "Journal_ID"], ascending=[False, False, True], kind="mergesort")
    return j.drop(columns="_tie").reset_index(drop=True)


def precision_at_k(journals, settings=None, ks=(10, 20, 50), model=None):
    """Check the queue on a closed period where review results are known.

    journals needs a Finding column. Returns one row per method with precision at k (share of the top k
    journals that had findings) and recall at k (share of all findings that are in the top k).
    """
    s = settings or Settings()
    d = prepare(journals)
    y = pd.Series(finding_labels(d), index=d["Journal_ID"]).groupby(level=0).max()
    total, n = int(y.sum()), len(y)
    if total == 0:
        raise ValueError("No journal in this file has a finding, so precision cannot be measured")
    queue, _ = review_queue(d, s, model)
    ranked = journal_queue(queue)["Journal_ID"].tolist()
    largest = d.assign(a=d["Amount"].abs()).groupby("Journal_ID")["a"].max()
    by_amount = largest.sort_values(ascending=False, kind="mergesort").index.tolist()
    out = []
    for name, order in [("Review queue", ranked), ("Largest amount first", by_amount)]:
        row = {"Method": name}
        for k in ks:
            hits = int(y.loc[order[:k]].sum())
            row[f"Precision@{k}"] = hits / min(k, n)
            row[f"Recall@{k}"] = hits / total
        out.append(row)
    row = {"Method": "Random sample (expected)"}
    for k in ks:
        row[f"Precision@{k}"] = total / n
        row[f"Recall@{k}"] = min(k, n) / n
    out.append(row)
    return pd.DataFrame(out), total, n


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
