"""Local helpers: column profile, unusual rows and a strict question box.

Everything here stays on the machine and may show raw values to the person who
owns the file. What an external AI may see is decided in ``privacy.py``.
"""
from __future__ import annotations

import re

import pandas as pd
from sklearn.ensemble import IsolationForest

from .privacy import Prepared


def column_roles(prep: Prepared) -> pd.DataFrame:
    roles = [(c, "outcome", "") for c in prep.metrics] + [(c, "segment", "") for c in prep.segments]
    roles += [(c, "date" if c == prep.date else "used locally, not sent to the AI", "")
              for c in prep.df.columns if c not in prep.metrics + prep.segments]
    roles += [(c, "not used", why) for c, why in prep.withheld.items()]
    return pd.DataFrame(roles, columns=["column", "role", "why"])


def most_unusual_rows(raw: pd.DataFrame, prep: Prepared, top: int = 10) -> pd.DataFrame:
    """The rows most unlike the others. A ranking, not a finding: some row is always first."""
    numeric = prep.df.select_dtypes("number").dropna()
    if len(numeric) < 50 or numeric.shape[1] < 2:
        return raw.iloc[0:0].copy()
    model = IsolationForest(random_state=42).fit(numeric)
    score = pd.Series(model.score_samples(numeric), index=numeric.index)
    return raw.loc[score.nsmallest(top).index]


_AGG = {"average": "mean", "mean": "mean", "avg": "mean", "sum": "sum", "total": "sum",
        "max": "max", "min": "min", "median": "median",
        "ממוצע": "mean", "סכום": "sum", "מקסימום": "max", "מינימום": "min", "חציון": "median"}
_ALIAS = {"הכנסה": "monthly_revenue", "נטישה": "churned", "פניות": "support_calls",
          "אזור": "region", "טכנולוגיה": "technology", "חוזה": "contract", "מסלול": "plan",
          "ערוץ": "channel", "קמפיין": "campaign"}
HELP = "Try: 'average <metric> by <segment>' / 'ממוצע <מדד> לפי <חתך>' / 'how many rows'"


def ask(df: pd.DataFrame, question: str) -> dict:
    """Strict question box: <aggregate> <metric> [by <segment>], Hebrew or English.

    If any word is not understood it refuses. A wrong answer that looks right is
    worse than no answer.
    """
    q = re.sub(r"[?!.,]", " ", question.lower()).strip()
    if re.fullmatch(r"(how many|count)( rows| customers)?|כמה (שורות|לקוחות)", q):
        return {"answer": f"{len(df):,} rows", "table": None}
    cols = {str(c).lower(): c for c in df.columns}

    def column(word: str):
        return cols.get(word) or cols.get(_ALIAS.get(word, "")) or cols.get(_ALIAS.get(word[1:], ""))

    m = re.fullmatch(r"(\S+)\s+(?:of\s+)?(\S+)(?:\s+(?:by|לפי)\s+(\S+))?", q)
    if not m or m.group(1) not in _AGG:
        return {"answer": HELP, "table": None}
    agg, metric = _AGG[m.group(1)], column(m.group(2))
    group = column(m.group(3)) if m.group(3) else None
    if metric is None or not pd.api.types.is_numeric_dtype(df[metric]) or (m.group(3) and group is None):
        return {"answer": f"I could not match every word to a column. {HELP}", "table": None}
    if group is None:
        return {"answer": f"{agg} of {metric} = {df[metric].agg(agg):,.3f}", "table": None}
    table = df.groupby(group)[metric].agg([agg, "count"]).sort_values(agg, ascending=False).round(3)
    return {"answer": f"{agg} of {metric} by {group}", "table": table}
