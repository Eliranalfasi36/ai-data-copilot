import pandas as pd

from src.copilot import ask, build_ai_brief, detect_anomalies, profile_dataframe


def sample():
    return pd.DataFrame({
        "city": ["Hadera", "Haifa"] * 60,
        "monthly_revenue_ils": [100.0, 200.0] * 60,
        "churned": [0, 1] * 60,
    })


def test_profile():
    profiles = profile_dataframe(sample())
    assert {p.name for p in profiles} == {"city", "monthly_revenue_ils", "churned"}


def test_ask_average_by_city():
    result = ask(sample(), "average monthly_revenue_ils by city")
    assert result["table"]["Haifa"] == 200.0


def test_ask_hebrew():
    result = ask(sample(), "ממוצע הכנסה לפי עיר")
    assert result["table"] is not None


def test_brief_and_anomalies():
    brief = build_ai_brief(sample())
    assert brief["rows"] == 120
    assert isinstance(detect_anomalies(sample()), pd.DataFrame)
