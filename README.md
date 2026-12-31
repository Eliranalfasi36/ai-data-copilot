# 🤖 AI Data Copilot

**An AI system that turns any CSV into insights — deterministic analysis first,
AI explanation second.**

Built by **Eliran Alfasi**, Data Analyst and Industrial Engineering &
Management student (Big Data & AI track), to show how AI systems integrate
into real data-analysis work without hallucinating numbers.

## The idea

Most "chat with your data" demos let an LLM guess. This system flips it:

1. **Engine (pandas + scikit-learn)** profiles the data, detects anomalies
   (Isolation Forest), finds correlations and segment gaps — real computed facts.
2. **AI brief (JSON)** packages those facts with a strict prompt:
   *"Using ONLY these facts, write insights. Do not invent numbers."*
3. **LLM layer (Claude / GPT, optional)** narrates the brief into a business
   story. No API key? The system still works fully offline.

Plus a transparent natural-language query layer in **Hebrew and English**:
`average monthly_revenue_ils by city` / `ממוצע הכנסה לפי עיר`.

## Features

- 📋 Automatic column profiling (types, missing %, uniqueness, top values)
- 🚨 Anomaly detection with Isolation Forest
- 🔗 Strongest correlation pairs
- 📊 Segment comparison vs overall mean
- 💬 Ask-the-data in Hebrew / English (rule-based, explainable)
- 🧠 LLM-ready JSON brief with anti-hallucination prompt
- 🖥️ Streamlit UI — upload a CSV and explore

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
# or use the engine directly:
python -c "import pandas as pd; from src.copilot import brief_to_json; print(brief_to_json(pd.read_csv('examples/customers.csv')))"
```

Try it with `examples/customers.csv` (5,000 synthetic telecom customers —
no real company or customer data).

## Architecture

```
CSV ──► copilot.py engine ──► facts (profile / anomalies / correlations)
                                   │
                                   ▼
                          AI brief (JSON + prompt)
                                   │
                                   ▼
                     LLM narration (Claude / GPT / offline)
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) — next steps include a Claude API
adapter, automatic chart selection, and a Power BI export. Contributions and
ideas welcome.

## Skills demonstrated

Python · pandas · scikit-learn · anomaly detection · LLM integration design ·
prompt engineering · Streamlit · pytest
