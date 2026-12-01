"""Smoke test: open the whole Streamlit app and check it does not crash."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def test_app_starts_with_a_hint():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Upload a CSV" in i.value for i in at.info)


def test_app_shows_report_for_a_sample_file():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox[0].select("student_performance_messy.csv").run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows"] == "312"
    assert metrics["Duplicate rows"] == "12"
    assert metrics["Quality score"] == "68/100"
