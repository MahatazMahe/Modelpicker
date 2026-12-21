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


def _prepared_page(sample="student_performance_messy.csv", target="passed"):
    """Open the app, pick a sample file and a target, and click Prepare data."""
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox[0].select(sample).run()
    at.selectbox(key=f"target_{sample}").select(target).run()
    return at, sample


def test_step2_asks_for_a_click_before_preparing():
    at, _ = _prepared_page()
    assert any("Click **Prepare data**" in i.value for i in at.info)
    assert "Train rows" not in {m.label for m in at.metric}


def test_step2_prepares_the_messy_sample():
    at, sample = _prepared_page()
    at.button(key=f"prepare_{sample}").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Task"] == "Classification"
    assert metrics["Rows used"] == "300 of 312"
    assert metrics["Train rows"] == "240"
    assert metrics["Test rows"] == "60"
    assert metrics["Columns for the model"] == "11"


def test_step2_warns_when_settings_change_after_preparing():
    at, sample = _prepared_page()
    at.button(key=f"prepare_{sample}").click().run()
    at.slider(key=f"test_{sample}").set_value(30).run()
    assert any("You changed the settings" in w.value for w in at.warning)
