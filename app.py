"""Streamlit UI: watch an AI analyst's claims get cross-examined."""
import os

import pandas as pd
import streamlit as st

from src.analyst import ClaudeAnalyst, plain_report, propose_baseline
from src.copilot import ask, column_roles, most_unusual_rows
from src.examine import REFRAMED, REJECTED, SUPPORTED, examine_all
from src.privacy import prepare

EXAMPLE = os.path.join(os.path.dirname(__file__), "examples", "customers.csv")
STYLE = {SUPPORTED: ("green", "Holds up"), REFRAMED: ("orange", "True number, needs context"),
         REJECTED: ("red", "Rejected")}

st.set_page_config(page_title="AI Data Copilot", page_icon="⚖️", layout="wide")
st.title("AI Data Copilot")
st.markdown("**The AI proposes. Statistics cross-examines. Only what survives gets published.**")

uploaded = st.file_uploader("Upload a CSV, or use the synthetic telecom example below", type="csv")
try:
    df = pd.read_csv(uploaded or EXAMPLE)
    default = prepare(df)
except Exception:
    st.error("This file could not be read as a table.")
    st.stop()

st.header("1. Set up")
choices = [c for c in default.df.columns if c != default.date]
numeric = [c for c in choices if c not in default.segments or c in default.flags]
outcomes = st.multiselect("What do you want to explain?", numeric, default=default.metrics)
after = st.multiselect("Which columns are recorded after that outcome? They cannot explain it.",
                       [c for c in choices if c not in outcomes])
hidden = st.multiselect("Hide columns from the AI (still used in the local checks)", [c for c in choices if c not in outcomes + after])
reveal = st.multiselect("Show real group names to the AI for", [c for c in default.segments
                        if c not in default.flags + outcomes + after + hidden],
                        help="Otherwise the AI sees codes such as 'region #2'.")
prep = prepare(df, outcomes, hidden, after, reveal)
brief = prep.brief
for warning in prep.warnings:
    st.warning(warning)

left, right = st.columns(2)
left.metric("Rows sent to the AI", 0)
right.metric("Group averages sent", brief["comparisons_shown"])
with st.expander("Exact payload the AI receives. Column names are included, so check them."):
    st.json(brief)
with st.expander("How each column is used"):
    st.dataframe(column_roles(prep), width="stretch", hide_index=True)
if not brief["comparisons"]:
    st.info("There is nothing to compare yet. Choose an outcome, and make sure groups have 30 or more rows.")
    st.stop()

st.header("2. Cross-examination")
has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
options = ["Simple baseline (no AI, nothing leaves this machine)"] + (["Claude"] if has_key else [])
who = st.radio("Who proposes the claims?", options, horizontal=True)
if not has_key:
    st.caption("Set ANTHROPIC_API_KEY before starting the app to let Claude propose claims.")

if st.button("Examine", type="primary"):
    analyst = ClaudeAnalyst() if who == "Claude" else None
    with st.spinner("Trying to break each claim..."):
        try:
            claims = analyst.propose(brief) if analyst else propose_baseline(brief)
            results = examine_all(prep, claims)
            report, blocked = analyst.write(results) if analyst else (plain_report(results), None)
        except Exception as err:
            st.error(f"The AI step failed ({type(err).__name__}). Nothing was published.")
            st.stop()
    cols = st.columns(3)
    for box, verdict in zip(cols, (SUPPORTED, REFRAMED, REJECTED)):
        box.metric(STYLE[verdict][1], sum(r.verdict == verdict for r in results))
    for r in sorted(results, key=lambda r: (REFRAMED, SUPPORTED, REJECTED).index(r.verdict)):
        colour, label = STYLE[r.verdict]
        with st.container(border=True):
            c = r.claim
            st.markdown(f":{colour}[**{label}**]")
            if r.verdict == REJECTED:
                st.text(f"The claim: {c.metric} is {c.direction} for {c.segment} = {prep.real(c.segment, c.group)}")
            st.markdown(r.sentence)
            with st.expander("Evidence"):
                for check in r.checks:
                    icon = {True: "✅", False: "❌", None: "➖ not tested:"}[check.passed]
                    st.write(f"{icon} **{check.name}**: {check.detail}")

    st.header("3. Publishable report")
    if blocked:
        st.warning(f"The AI's arrangement was blocked ({blocked}). Showing the approved sentences only.")
    st.markdown(report)

st.header("Explore locally")
question = st.text_input("Ask in Hebrew or English", placeholder="average monthly_revenue by region / ממוצע הכנסה לפי אזור")
if question:
    answer = ask(df, question)
    st.write(answer["answer"])
    if answer["table"] is not None:
        st.dataframe(answer["table"])
with st.expander("Most unusual rows (a ranking, not a finding)"):
    st.dataframe(most_unusual_rows(df, prep), width="stretch")
