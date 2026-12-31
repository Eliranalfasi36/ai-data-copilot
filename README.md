# AI Data Copilot

**AI can now write the analysis. So what is the analyst for?**

This project is a working answer. An AI proposes findings, statistics tries to break each one, and the
analyst makes the decisions that neither can make.

![Findings after cross-examination](docs/img/app.png)

## The problem

Most tools that connect AI to data check whether the number is right. The more expensive mistake is a
right number with the wrong story:

> "Churn is 10 points higher in the South." True, so the budget goes to the South.
> But the South simply has more cable customers. Compare like with like, and the gap mostly disappears.

AI makes findings cheap. Knowing which ones deserve money becomes the scarce skill.

## Who does what

| | Does | Cannot do |
|---|---|---|
| **AI** | Scans the group averages, proposes findings, sets priorities | See rows, see group names unless you reveal them, write text in the report, publish a number |
| **Statistics** | Recalculates, tests and adjusts each finding, writes the sentence | Know what is missing from the file |
| **Analyst** | Chooses the outcome, says which columns came *after* it, decides what the AI may see, judges the result | Be replaced by a green tick |

## How a finding is examined

| Check | Question | If it fails |
|---|---|---|
| Number | Does it match a fresh calculation? | Rejected |
| Luck | Would it survive **everything the AI was shown**, not only what it chose to report? | Rejected |
| Driver | Is less than half the gap left when comparing rows alike on the other columns? | Published with a caveat |
| Outliers | Is it a handful of extreme rows? | Published with a caveat |
| Still true | Did it fade in the recent half of the period? | Published with a caveat |

Each sentence shows the raw gap next to the adjusted one whenever the two can be separated, and the evidence
lists any column that was not used. Columns hidden from the AI still take part in the local checks.

## Does it work?

**On a public file.** In IBM's Telco churn sample (7,043 customers), 37 comparisons became 2 plain
findings, 31 with caveats and 4 rejections. Month-to-month customers churn 36.0 points more, but only 9.6
points are left after adjusting for the other columns. The high caveat count is also a limitation: when
columns overlap this much, the tool is cautious and leaves the judgement to a person.

**On generated data, where the truth is known.** The benchmark plants real effects and traps in telecom
customer data. A script proposes every gap with p < 0.05, and about a tenth of the claims get a wrong
number. These are 50 datasets that were not used during development:

| Safeguard | Misleading share of plainly published claims | Real claims kept |
|---|---|---|
| None | 84.1% | 192 of 192 |
| Numbers checked | 82.2% | 192 of 192 |
| Numbers and luck | 71.8% | 172 of 192 |
| **Full examination** | **25.0%** | **171 of 192** |

Of the 57 misleading claims that still got through, 46 come from one trap: a cause that is **not recorded
in the file**. No check that only reads the file can find it.

**Read these numbers with care.** The same project planted the traps and wrote the checks, so 84% to 25% is
not a real-world error rate. The proposals came from a script. The Claude connection is tested with
simulated replies, not yet measured with a live model.

Reproduce with `python -m bench.run`.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py --server.address localhost           # opens with a synthetic example
python -m pytest -q                                       # tests
COPILOT_DATA_DIR=examples python -m src.mcp_server        # tools for Claude Desktop or another agent
```

The MCP server takes its rules from the analyst, not from the AI, through `COPILOT_OUTCOME`,
`COPILOT_AFTER` and `COPILOT_HIDE`.

The app works without an API key, using a simple non-AI baseline to propose findings. To use Claude, set
`ANTHROPIC_API_KEY` before starting it.

## Limits

- It cannot see causes missing from the file.
- It cannot tell a rival explanation from a step along the way or a consequence. That is why the analyst
  marks columns recorded after the outcome.
- It handles one kind of finding: a group compared with everyone else.
- Adjustment uses a linear model, and the 50% line for a caveat is a judgement call.
- It assumes one row per customer. It warns about repeats only when it recognises the identifier column.
- With dozens of overlapping columns or few rows it becomes too cautious and adds caveats to real effects.

Privacy and security are described in [SECURITY.md](SECURITY.md).

## Related work

The ideas have been published before; the aim here is a small, readable tool for everyday business reports.
[Proof-Carrying Numbers](https://arxiv.org/abs/2509.06902) ties an AI's numbers to verified records.
[POPPER](https://arxiv.org/abs/2502.09858) uses AI agents to falsify hypotheses.
[SignalGuard](https://arxiv.org/abs/2612.15333) counts every hypothesis an AI agent tests and corrects for it.
[HypDB](https://arxiv.org/abs/1803.04562) finds and explains bias in group-by queries.

## About

By **Eliran Alfasi**, data analyst and Industrial Engineering & Management student (Big Data & AI).
Built with AI coding assistants. A personal project: all bundled data is synthetic, generated by
[`bench/traps.py`](bench/traps.py), and it is not connected to any employer.
