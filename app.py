"""Streamlit UI: upload a CSV, get profile + anomalies + ask questions."""
import pandas as pd
import streamlit as st

from src.copilot import ask, build_ai_brief, detect_anomalies, profile_dataframe

st.set_page_config(page_title="AI Data Copilot", layout="wide")
st.title("🤖 AI Data Copilot")
st.caption("Deterministic analysis first, AI explanation second. Works offline, LLM-ready.")

uploaded = st.file_uploader("Upload a CSV", type="csv")
if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Column profile")
    st.dataframe(pd.DataFrame([p.__dict__ for p in profile_dataframe(df)]), use_container_width=True)

    st.subheader("Anomalies (Isolation Forest)")
    anomalies = detect_anomalies(df)
    st.write(f"{len(anomalies)} unusual rows flagged")
    if not anomalies.empty:
        st.dataframe(anomalies.head(20), use_container_width=True)

    st.subheader("Ask the data (Hebrew / English)")
    question = st.text_input("e.g. average monthly_revenue_ils by city / ממוצע הכנסה לפי עיר")
    if question:
        result = ask(df, question)
        st.success(result["answer"])
        if result["table"] is not None:
            st.dataframe(result["table"])

    st.subheader("AI brief (send this JSON to Claude / GPT)")
    st.code(build_ai_brief(df)["llm_prompt"])
    st.json(build_ai_brief(df))
else:
    st.info("No file yet? Try examples/customers.csv from this repo.")
