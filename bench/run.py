"""How many misleading claims reach the manager, with and without cross-examination?

Proposer: every gap with p < 0.05, which is what an eager analyst could defend.
Some claims also get a wrong number, to imitate hallucination.

Run:  python -m bench.run            (50 held-out seeds, about a minute)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from bench.traps import TRUTH, make
from src.examine import REJECTED, SUPPORTED, Claim, examine
from src.privacy import prepare


def run(seeds) -> dict:
    total, none_, number, luck, full, reframed = (Counter() for _ in range(6))
    for seed in seeds:
        df = make(seed)
        r = np.random.default_rng(seed + 10_000)
        prep = prepare(df, outcomes=["churned", "monthly_revenue", "support_calls"])
        brief = prep.brief
        family = brief["comparisons_shown"]
        for c in brief["comparisons"]:
            gap = c["group_mean"] - c["rest_mean"]
            claim = Claim(c["metric"], c["segment"], c["group"], "higher" if gap > 0 else "lower", abs(gap))
            honest = examine(prep, claim, 1)
            if honest.p_value is None or honest.p_value > .05:
                continue
            kind = TRUTH.get((c["segment"], c["metric"]), "noise")
            result = examine(prep, claim, family)
            if r.random() < .1:
                kind = "made-up number"
                claim.stated_effect *= float(r.choice([.6, 1.4]))
                result = examine(prep, claim, family)
            passed = {k.name for k in result.checks if k.passed}
            total[kind] += 1
            none_[kind] += 1
            number[kind] += "number" in passed
            luck[kind] += "luck" in passed
            full[kind] += result.verdict == SUPPORTED
            reframed[kind] += result.verdict not in (SUPPORTED, REJECTED)
    return {k: {"claims": total[k], "no_check": none_[k], "numbers_only": number[k],
                "plus_multiplicity": luck[k], "full": full[k], "published_with_caveat": reframed[k]}
            for k in ["real", "noise", "made-up number", "confounded", "two confounders", "outliers", "faded", "hidden"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=50)
    args = ap.parse_args()
    table = run(range(args.start, args.start + args.seeds))
    print("Claims published as plain fact, by what is really going on\n")
    print("| Claim type | Proposed | Numbers checked only | + luck check | Full examination | Published with caveat |")
    print("|---|---|---|---|---|---|")
    for k, v in table.items():
        print(f"| {k} | {v['claims']} | {v['numbers_only']} | {v['plus_multiplicity']} | {v['full']} | {v['published_with_caveat']} |")
    bad = [k for k in table if k != "real"]
    print("\nShare of plainly published claims that are misleading:")
    for stage in ("no_check", "numbers_only", "plus_multiplicity", "full"):
        wrong, right = sum(table[k][stage] for k in bad), table["real"][stage]
        print(f"  {stage:18s} {wrong / max(wrong + right, 1):6.1%}   real claims kept {right}/{table['real']['claims']}")
    with open("bench/results.json", "w") as f:
        json.dump({"seeds": [args.start, args.start + args.seeds - 1], "table": table}, f, indent=2)


if __name__ == "__main__":
    main()
