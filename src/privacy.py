"""Privacy gate: turns a raw table into what an external AI model may see.

The model receives group averages only. Group labels are replaced by codes
("region #2") unless the owner reveals a column, so a name, a diagnosis or an
instruction hidden in a cell never reaches the model. Column names are sent.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIN_GROUP = 30
MAX_CATEGORIES = 30
MAX_LABEL = 40
MAX_LOCAL = 100  # categories kept when a column is only used locally for adjustment
LEAK = 0.8  # a column explaining this much of a yes/no outcome is probably its consequence

_YES_NO = {"yes": 1.0, "no": 0.0, "true": 1.0, "false": 0.0, "y": 1.0, "n": 0.0, "כן": 1.0, "לא": 0.0}
_OUTCOME = re.compile(r"churn|attrition|cancel|exited|נטיש|נטש|ביטול", re.I)
_ID_NAME = re.compile(r"(^|_)(id|uuid|guid|key)(_|$)|(customer|client|subscriber|user|phone|mobile|account|card)_?(no|num|number)?$|זהות|טלפון|ת\.?ז", re.I)
_DATE_FORMATS = ("ISO8601", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%Y", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S",
                 "%d/%m/%y", "%m/%d/%Y")


@dataclass
class Prepared:
    """A table ready for examination, plus the only payload an AI may see."""
    df: pd.DataFrame
    metrics: list[str]
    segments: list[str]
    flags: list[str]                                   # yes/no columns that could be the outcome
    date: str | None
    withheld: dict[str, str]
    labels: dict[tuple[str, str], str]                 # (segment, code) -> real label, local only
    warnings: list[str] = field(default_factory=list)
    repeated_rows: bool = False
    local: list[str] = field(default_factory=list)     # used for adjustment, never shown to the AI
    brief: dict = field(default_factory=dict)

    def real(self, segment: str, group: str) -> str:
        return self.labels.get((segment, group), group)


def safe_text(value: object) -> str:
    """Strip markup from a label or column name before it reaches a prompt or a page."""
    text = unicodedata.normalize("NFKC", str(value))
    text = "".join(c if c.isalnum() or c in " _-+./&" else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()[:MAX_LABEL] or "blank"


def _unique(names) -> list[str]:
    out: list[str] = []
    for name in map(safe_text, names):
        candidate, i = name, 2
        while candidate in out:
            candidate, i = f"{name} {i}", i + 1
        out.append(candidate)
    return out


def _as_flag(s: pd.Series) -> pd.Series | None:
    """Yes/No, True/False, כן/לא and 0/1 columns as 1.0/0.0."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float) if set(s.dropna().unique()) == {0, 1} else None
    mapped = s.astype("object").map(lambda v: v if pd.isna(v) else _YES_NO.get(str(v).strip().lower(), "?"))
    if (mapped == "?").any() or mapped.dropna().nunique() != 2:
        return None
    return mapped.astype(float)


def _as_number(s: pd.Series) -> pd.Series | None:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float).replace([np.inf, -np.inf], np.nan)
    number = pd.to_numeric(s.astype("object").where(s.notna()), errors="coerce")
    return number if number.notna().sum() >= .95 * s.notna().sum() else None


def _as_date(s: pd.Series) -> tuple[pd.Series, str] | None:
    text = s.dropna().astype(str)
    if not text.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", regex=True).mean() > .95:
        return None
    for fmt in _DATE_FORMATS:
        parsed = pd.to_datetime(s.astype("object").where(s.notna()).astype("string"),
                                format=fmt, errors="coerce", utc=True)
        if parsed.notna().sum() > .95 * len(text):
            return parsed, fmt
    return None


def _explained(y: pd.Series, by: pd.Series) -> float:
    """Share of the variance of y explained by the groups of a column."""
    ok = y.notna() & by.notna()
    y, by = y[ok], by[ok]
    if len(y) < MIN_GROUP or y.var() == 0:
        return 0.0
    return float(((y.groupby(by).transform("mean") - y.mean()) ** 2).mean() / y.var(ddof=0))


def prepare(raw: pd.DataFrame, outcomes: list[str] | None = None, exclude: list[str] = (),
            after: list[str] = (), reveal: list[str] = ()) -> Prepared:
    """Give each column a role and build the AI payload.

    outcomes: what to explain. exclude: hidden from the AI, still used locally. after: recorded after
    the outcome, so it can explain nothing. reveal: columns whose real labels the AI may see.
    """
    source = raw.copy()
    source.columns = _unique(raw.columns)
    df = pd.DataFrame(index=source.index)
    numbers, segments, flags, local = [], [], [], []
    withheld, labels, warnings = {}, {}, []
    date, repeated = None, False

    for col in source.columns:
        s = source[col]
        snake = re.sub(r"[\s\-]+", "_", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", col))
        if col in after:
            withheld[col] = "recorded after the outcome"
            continue
        if s.nunique() < 2:
            withheld[col] = "constant or empty"
            continue
        flag = _as_flag(s)
        if flag is not None:
            df[col] = flag
            flags.append(col)
            continue
        if _ID_NAME.search(snake):
            withheld[col] = "identifier"
            if s.nunique() < .8 * s.notna().sum() and s.nunique() > MAX_CATEGORIES:
                repeated = True
                warnings.append(f"Rows repeat for the same {col}, so the luck check is too optimistic.")
            continue
        number = _as_number(s)
        if number is not None:
            whole = number.dropna()
            if (whole % 1 == 0).all() and (whole.is_unique or whole.abs().median() >= 1e7):
                withheld[col] = "looks like an identifier"
            else:
                df[col] = number
                numbers.append(col)
            continue
        parsed = _as_date(s)
        if parsed is not None:
            if date is None:
                date, (df[col], fmt) = col, parsed
                if fmt != "ISO8601":
                    warnings.append(f"{col} was read as {fmt.replace('%', '')}. Check that this is right.")
            else:
                withheld[col] = "second date column"
            continue
        text = s.astype("object").where(s.notna()).map(lambda v: v if v is None or pd.isna(v) else str(v))
        if text.nunique() > MAX_CATEGORIES:
            if text.nunique() * 5 > text.notna().sum():
                withheld[col] = "free text or almost unique values"
                continue
            common = text.value_counts().index[:MAX_LOCAL]
            text = text.where(text.isin(common) | text.isna(), "other")
            local.append(col)
        else:
            segments.append(col)
        df[col] = text

    if outcomes is None:
        outcomes = [f for f in flags if _OUTCOME.search(f)] or numbers
    metrics = [c for c in outcomes if c in numbers + flags]
    local += [c for c in exclude if c in segments + flags + numbers and c not in metrics]
    predictors = [c for c in segments + flags if c not in metrics + local]
    others = [c for c in numbers if c not in metrics]

    for metric in [m for m in metrics if m in flags]:
        for col in dict.fromkeys([*predictors, *local, *others]):
            by = df[col] if col not in numbers else pd.qcut(df[col], 10, duplicates="drop").astype(str)
            if _explained(df[metric], by) > LEAK:
                withheld[col] = f"almost the same thing as {metric}, probably recorded after it"
                warnings.append(f"{col} was left out because it is almost the same thing as {metric}. "
                                "If it is a real cause, treat every result here with care.")
    predictors = [p for p in predictors if p not in withheld]

    for col in predictors:
        values = df[col].dropna()
        order = sorted(values.unique(), key=str)
        if col in flags:
            codes = {v: "yes" if v == 1 else "no" for v in order}
        elif col in reveal:
            codes = dict(zip(order, _unique(order)))
        else:
            codes = {v: f"{col} #{i}" for i, v in enumerate(order, 1)}
        labels.update({(col, code): safe_text(v) if col not in flags else code for v, code in codes.items()})
        df[col] = df[col].map(codes)

    local = [c for c in local if c not in withheld]
    keep = dict.fromkeys(metrics + predictors + local + [c for c in others if c not in withheld]
                         + ([date] if date else []))
    prep = Prepared(df[list(keep)], metrics, predictors, flags, date, withheld, labels, warnings, repeated, local)
    prep.brief = _brief(prep)
    return prep


def _brief(prep: Prepared) -> dict:
    comparisons = []
    for seg in prep.segments:
        known = prep.df[prep.df[seg].notna()]  # a missing value is not "everyone else"
        groups = sorted(known[seg].unique())
        if len(groups) == 2:
            groups = groups[-1:]  # A vs B and B vs A are one comparison
        for group in groups:
            member = (known[seg] == group).to_numpy()
            for metric in prep.metrics:
                inside, outside = known.loc[member, metric], known.loc[~member, metric]
                if min(inside.count(), outside.count()) < MIN_GROUP:
                    continue
                comparisons.append({
                    "metric": metric, "segment": seg, "group": group, "rows": int(inside.count()),
                    "group_mean": round(float(inside.mean()), 4), "rest_mean": round(float(outside.mean()), 4),
                })
    return {"rows": len(prep.df), "metrics": prep.metrics, "segments": prep.segments,
            "comparisons_shown": len(comparisons), "comparisons": comparisons}
