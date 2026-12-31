"""AI Data Copilot core engine.

Design idea: deterministic data analysis first, AI explanation second.
The engine profiles any CSV, detects anomalies and patterns with pandas /
scikit-learn, and produces a structured brief that an LLM (Claude, GPT, ...)
can turn into a business story. An optional LLM adapter is included, but the
system works fully offline without any API key.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    missing_pct: float
    unique: int
    mean: float | None = None
    median: float | None = None
    top_value: str | None = None


def profile_dataframe(df: pd.DataFrame) -> list[ColumnProfile]:
    profiles = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        profiles.append(ColumnProfile(
            name=str(col), dtype=str(s.dtype),
            missing_pct=round(float(s.isna().mean() * 100), 2),
            unique=int(s.nunique(dropna=True)),
            mean=round(float(s.mean()), 3) if numeric else None,
            median=round(float(s.median()), 3) if numeric else None,
            top_value=None if numeric or s.dropna().empty else str(s.mode().iloc[0]),
        ))
    return profiles


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    """Flag unusual rows with Isolation Forest on numeric columns."""
    numeric = df.select_dtypes(include="number").dropna()
    if len(numeric) < 50 or numeric.shape[1] < 2:
        return df.iloc[0:0].copy()
    model = IsolationForest(contamination=contamination, random_state=42)
    labels = model.fit_predict(numeric)
    out = df.loc[numeric.index[labels == -1]].copy()
    if out.empty:
        out["anomaly_score"] = []
        return out
    out["anomaly_score"] = model.decision_function(numeric[labels == -1]).round(3)
    return out.sort_values("anomaly_score")


def strongest_correlations(df: pd.DataFrame, top: int = 5) -> list[dict]:
    corr = df.select_dtypes(include="number").corr().abs()
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pairs.append({"a": a, "b": b, "abs_corr": round(float(corr.loc[a, b]), 3)})
    return sorted(pairs, key=lambda p: p["abs_corr"], reverse=True)[:top]


def segment_insights(df: pd.DataFrame, group_col: str, metric_col: str) -> pd.DataFrame:
    """Compare a metric across segments, ranked by deviation from overall mean."""
    overall = df[metric_col].mean()
    seg = (df.groupby(group_col)[metric_col]
             .agg(["count", "mean", "median"]).round(3)
             .assign(vs_overall_pct=lambda d: ((d["mean"] / overall - 1) * 100).round(1))
             .sort_values("vs_overall_pct", ascending=False))
    return seg


def ask(df: pd.DataFrame, question: str) -> dict:
    """Tiny natural-language query layer (Hebrew + English keywords).

    Examples: "average revenue by city", "ממוצע הכנסה לפי עיר",
    "how many rows", "top 5 plan by churned".
    This is intentionally rule-based and transparent; an LLM adapter can
    extend it to free-form questions (see docs/ROADMAP.md).
    """
    q = question.lower()
    cols = {c.lower(): c for c in df.columns}
    mentioned = [cols[c] for c in cols if c in q]
    hebrew_alias = {"עיר": "city", "הכנסה": "monthly_revenue_ils", "נטישה": "churned",
                    "ממוצע": "average", "סכום": "sum", "כמה": "count", "לפי": "by"}
    for he, en in hebrew_alias.items():
        if he in q:
            q = q.replace(he, en)
            if en in cols and cols[en] not in mentioned:
                mentioned.append(cols[en])
    if "count" in q or "how many" in q:
        return {"answer": f"{len(df):,} rows", "table": None}
    agg = "mean" if "average" in q or "mean" in q else "sum" if "sum" in q or "total" in q else "mean"
    group = None
    m = re.search(r"by\s+(\w+)", q)
    if m and m.group(1) in cols:
        group = cols[m.group(1)]
    metric = next((c for c in mentioned if c != group and pd.api.types.is_numeric_dtype(df[c])), None)
    if group and metric:
        table = df.groupby(group)[metric].agg(agg).sort_values(ascending=False).round(3)
        return {"answer": f"{agg} of {metric} by {group}", "table": table}
    if metric:
        value = df[metric].agg(agg)
        return {"answer": f"{agg} of {metric} = {value:,.3f}", "table": None}
    return {"answer": "Try: 'average <metric> by <segment>' / 'ממוצע <מדד> לפי <חתך>'", "table": None}


def build_ai_brief(df: pd.DataFrame) -> dict:
    """Structured brief an LLM can narrate. Facts first, story second."""
    anomalies = detect_anomalies(df)
    return {
        "rows": int(len(df)), "columns": list(df.columns),
        "profile": [asdict(p) for p in profile_dataframe(df)],
        "strongest_correlations": strongest_correlations(df),
        "anomaly_count": int(len(anomalies)),
        "llm_prompt": (
            "You are a senior data analyst. Using ONLY the facts in this JSON brief, "
            "write: 1) three key insights, 2) one risk, 3) one recommended next analysis. "
            "Do not invent numbers."
        ),
    }


def brief_to_json(df: pd.DataFrame) -> str:
    return json.dumps(build_ai_brief(df), ensure_ascii=False, indent=2)
