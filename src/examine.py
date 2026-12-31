"""Cross-examination: tries to break each claim an AI analyst makes.

Checking that a number is correct is not enough. "The South churns 10 points
more" can be arithmetically perfect and still send the budget to the wrong
place, because the real driver is the technology installed there. The verdict
and the publishable sentence are written here, never by the model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .privacy import MIN_GROUP, Prepared

ALPHA = 0.05
KEEP = 0.5          # below half of the raw gap, the plain statement is misleading
MIN_UNIQUE = 0.1    # share of group membership the other columns must leave unexplained

SUPPORTED, REFRAMED, REJECTED = "SUPPORTED", "REFRAMED", "REJECTED"


@dataclass
class Claim:
    """The only thing an AI may submit: a typed statement, never code or prose."""
    metric: str
    segment: str
    group: str
    direction: str              # "higher" | "lower" than everyone else
    stated_effect: float        # absolute difference in means the AI believes
    causal: bool = False        # does the AI say the group *causes* the gap?
    id: str = ""


@dataclass
class Check:
    name: str
    passed: bool | None         # None: could not be tested on this file
    detail: str


@dataclass
class Result:
    claim: Claim
    verdict: str
    sentence: str
    effect: float | None = None
    adjusted: float | None = None
    p_value: float | None = None
    checks: list[Check] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _p_value(a: np.ndarray, b: np.ndarray, binary: bool) -> float:
    if binary:  # exact when events are rare; Welch is badly wrong there
        table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
        if stats.contingency.expected_freq(table).min() < 10:
            return float(stats.fisher_exact(table).pvalue)
        return float(stats.chi2_contingency(table, correction=False).pvalue)
    if a.var() == 0 or b.var() == 0:
        return float(stats.ttest_ind(a, b, equal_var=True).pvalue)
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def _dummies(df: pd.DataFrame, col: str, categorical: bool) -> np.ndarray:
    s = df[col]
    if not categorical and s.nunique() > 6:
        s = pd.qcut(s, 5, duplicates="drop").astype(str)
    return pd.get_dummies(s.astype("object").where(s.notna(), "missing"), drop_first=True).to_numpy(float)


def _gap_left(y: np.ndarray, g: np.ndarray, blocks: list[np.ndarray]) -> tuple[float, float]:
    """Gap between group and rest when comparing rows alike on the given columns
    (linear regression), and the share of group membership those columns leave open."""
    x = np.column_stack([np.ones(len(y)), *blocks])
    fitted, *_ = np.linalg.lstsq(x, np.column_stack([g, y]), rcond=None)
    rest = np.column_stack([g, y]) - x @ fitted
    unique = float(rest[:, 0] @ rest[:, 0] / np.sum((g - g.mean()) ** 2))
    if unique < 1e-9:
        return float("nan"), 0.0
    return float(rest[:, 0] @ rest[:, 1] / (rest[:, 0] @ rest[:, 0])), unique


def examine(prep: Prepared, claim: Claim, family: int) -> Result:
    """Cross-examine one claim.

    ``family`` is the number of comparisons the AI could *see*, not the number it
    chose to report. An analyst who scans 150 gaps and reports the 3 largest has
    run 150 tests; this charges for all of them.
    """
    checks: list[Check] = []

    def reject(name: str, detail: str, **kw) -> Result:
        checks.append(Check(name, False, detail))
        return Result(claim, REJECTED, f"Not publishable: {detail}", checks=checks, **kw)

    if claim.metric not in prep.metrics or claim.segment not in prep.segments:
        return reject("valid", "the claim names a column that is not available for analysis.")
    if claim.direction not in ("higher", "lower") or not np.isfinite(claim.stated_effect):
        return reject("valid", "the claim is malformed.")
    data = prep.df[prep.df[claim.metric].notna() & prep.df[claim.segment].notna()]
    y = data[claim.metric].to_numpy(float)
    g = (data[claim.segment] == claim.group).to_numpy()
    if min(g.sum(), (~g).sum()) < MIN_GROUP:
        return reject("valid", f"the group does not exist or has fewer than {MIN_GROUP} rows.")

    binary = set(np.unique(y)) <= {0.0, 1.0}
    diff = float(y[g].mean() - y[~g].mean())
    stat = {"effect": diff, "p_value": _p_value(y[g], y[~g], binary)}

    # 1. Is the number real?
    if (diff > 0) != (claim.direction == "higher") or \
            abs(abs(claim.stated_effect) - abs(diff)) > max(0.05 * abs(diff), 0.0006):
        return reject("number", "the stated number or direction does not match the data.", **stat)
    checks.append(Check("number", True, "Recomputed from the data; matches."))

    # 2. Would it survive everything the AI looked at?
    if stat["p_value"] * max(family, 1) > ALPHA:
        return reject("luck", f"with {family} comparisons on the table, "
                              "a gap this size can easily be chance.", **stat)
    checks.append(Check("luck", True, f"Significant after charging for {family} comparisons."))

    caveats: list[str] = []

    def amount(value: float) -> str:
        return f"{abs(value) * 100:.1f} percentage points" if binary else f"{abs(value):,.2f}"

    # 3. Is something else in the file the real driver? All columns together, then one by one.
    # Other yes/no outcomes are left out: they are results, not explanations.
    blocks = {c: _dummies(data, c, not pd.api.types.is_numeric_dtype(data[c])) for c in data.columns
              if c not in (claim.metric, claim.segment, prep.date)
              and not (c in prep.metrics and c in prep.flags) and data[c].nunique() > 1}
    unused = [c for c in prep.withheld if prep.withheld[c] != "constant or empty"]
    unused += [c for c in prep.metrics if c in prep.flags and c != claim.metric]
    left_out = f" Not used: {', '.join(unused)}." if unused else ""
    adjusted = None
    if not blocks:
        checks.append(Check("driver", None, "No other columns to compare against."))
    else:
        gf = g.astype(float)
        adjusted, unique = _gap_left(y, gf, list(blocks.values()))
        alone = {c: _gap_left(y, gf, [b])[0] / diff for c, b in blocks.items()}
        alone = {c: k for c, k in alone.items() if np.isfinite(k)}
        lead = min(alone, key=alone.get) if alone else None
        if unique < MIN_UNIQUE:
            adjusted = None
            caveats.append(f"this group overlaps almost completely with other columns, such as {lead}, "
                           "so the file cannot tell them apart")
            checks.append(Check("driver", False, "Cannot be separated from the other columns."))
        elif adjusted / diff < KEEP or alone[lead] < KEEP:
            suspects, left = lead, alone[lead]
            if left >= KEEP:  # no single column explains it: look for a pair, else blame them all
                pairs = {c: _gap_left(y, gf, [blocks[lead], b])[0] / diff for c, b in blocks.items() if c != lead}
                pairs = {c: k for c, k in pairs.items() if np.isfinite(k)}
                second = min(pairs, key=pairs.get) if pairs else None
                if second and pairs[second] < KEEP:
                    suspects, left = f"{lead} and {second} together", pairs[second]
                else:
                    suspects, left = "all the other columns together", adjusted / diff
            how = "reverses" if left < -0.25 else "mostly disappears"
            caveats.append(f"the gap {how} when rows alike on {suspects} are compared, so check that first")
            checks.append(Check("driver", False, f"{left:.0%} of the gap is left after matching on "
                                                 f"{suspects}, {adjusted / diff:.0%} after all other columns.{left_out}"))
        else:
            checks.append(Check("driver", True, f"{adjusted / diff:.0%} of the gap is left after "
                                                f"adjusting for {len(blocks)} other columns.{left_out}"))

    # 4. Is it a handful of extreme rows?
    if not binary:
        lo, hi = np.quantile(y, [0.01, 0.99])
        core = (y >= lo) & (y <= hi)
        kept = (y[core & g].mean() - y[core & ~g].mean()) / diff \
            if min((core & g).sum(), (core & ~g).sum()) >= MIN_GROUP else 0.0
        if kept < KEEP:
            caveats.append("the gap comes from a small number of extreme rows, not from the typical row")
        checks.append(Check("outliers", bool(kept >= KEEP),
                            f"{kept:.0%} of the gap is left without the extreme 2% of rows."))

    # 5. Is it still true?
    halves = None
    if prep.date:
        when = data[prep.date]
        late, early = (when > when.median()).to_numpy(), (when <= when.median()).to_numpy()
        cells = [y[early & g], y[early & ~g], y[late & g], y[late & ~g]]
        halves = cells if min(map(len, cells)) >= MIN_GROUP else None
    if halves:
        d1, d2 = halves[0].mean() - halves[1].mean(), halves[2].mean() - halves[3].mean()
        noise = np.sqrt(sum(c.var(ddof=1) / len(c) for c in halves))
        faded = bool(d2 / diff < KEEP and abs(d1 - d2) > 2.58 * noise)
        if faded:
            caveats.append("the gap comes from the older half of the period and has since faded")
        checks.append(Check("still true", not faded,
                            f"Gap was {d1:+.3g} in the older half, {d2:+.3g} in the recent half."))
    else:
        checks.append(Check("still true", None, "No usable date column, or too few rows per half."))

    if prep.repeated_rows:
        caveats.append("the same customer appears in several rows, so the evidence is weaker than it looks")
        checks.append(Check("independent rows", False, "Rows repeat per identifier."))
    if claim.causal:
        caveats.append("this is an association; the data cannot show what caused it")
        checks.append(Check("causal wording", False, "Causal wording needs an experiment."))

    base = (f"{claim.metric} is {amount(diff)} {claim.direction} for {claim.segment} = "
            f"{prep.real(claim.segment, claim.group)} than for everyone else")
    if adjusted is not None:
        same = (adjusted > 0) == (diff > 0)
        base += f" ({amount(adjusted)}{'' if same else ' in the other direction'} after adjusting for {len(blocks)} other columns)"
    verdict = REFRAMED if caveats else SUPPORTED
    sentence = f"{base}{', but ' + '; also, '.join(caveats) if caveats else ''}."
    return Result(claim, verdict, sentence, adjusted=adjusted, checks=checks, **stat)


def examine_all(prep: Prepared, claims: list[Claim]) -> list[Result]:
    family = max(prep.brief["comparisons_shown"], len(claims))
    for i, claim in enumerate(claims, 1):
        claim.id = f"C{i}"
    return [examine(prep, claim, family) for claim in claims]
