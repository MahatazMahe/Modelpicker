"""Page tests: open the whole Streamlit app, click through it, and check what it shows."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture(autouse=True)
def temporary_history(tmp_path, monkeypatch):
    """Every test gets its own empty history file, so the real runs.db is never touched."""
    monkeypatch.setenv("MODELPICKER_DB", str(tmp_path / "runs.db"))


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


# ---- training and results -------------------------------------------------------------
def _trained_page(sample="student_performance_messy.csv", target="passed"):
    at, sample = _prepared_page(sample, target)
    at.button(key=f"prepare_{sample}").click().run()
    at.button(key=f"train_{sample}").click().run()
    return at, sample


def test_step3_asks_for_a_click_before_training():
    at, sample = _prepared_page()
    at.button(key=f"prepare_{sample}").click().run()
    assert any("Click **Train and compare models**" in i.value for i in at.info)


def test_training_shows_results_for_classification():
    at, _ = _trained_page()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Best model"] in {"Logistic Regression", "Random Forest", "Decision Tree",
                                     "K-Nearest Neighbors"}
    assert metrics["Test Accuracy"].endswith("%")
    assert metrics["Baseline"] == "50.0%"
    assert any("Saved to your history as run #1" in c.value for c in at.caption)
    assert [t.label for t in at.tabs][-5:] == ["Leaderboard", "How good is it?", "What matters most",
                                              "In plain English", "Use the model"]


def test_training_shows_results_for_regression():
    at, _ = _trained_page("house_prices.csv", "price_lakh")
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Task"] == "Regression"
    assert metrics["Best model"] == "Linear Regression"
    assert float(metrics["Test R²"]) > 0.9
    assert any("is the best model" in s.value for s in at.success)


def test_changing_a_setting_after_training_shows_a_warning():
    at, sample = _trained_page()
    at.slider(key=f"cv_{sample}").set_value(3).run()
    assert any("Click **Train and compare models** again" in w.value for w in at.warning)


def test_preparing_again_clears_old_results():
    at, sample = _trained_page()
    at.button(key=f"prepare_{sample}").click().run()
    assert "Best model" not in {m.label for m in at.metric}


# ---- the history page -------------------------------------------------------------------
def test_history_page_is_empty_at_first():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.radio(key="page").set_value("Past runs").run()
    assert not at.exception
    assert any("Nothing saved yet" in i.value for i in at.info)


def test_a_trained_run_appears_on_the_history_page():
    at, _ = _trained_page()
    at.radio(key="page").set_value("Past runs").run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Baseline"] == "50.0%"
    assert metrics["Data quality score"] == "68/100"
    assert len(at.dataframe) >= 2                     # the runs table and the model results


def test_a_run_can_be_deleted_from_the_history_page():
    at, _ = _trained_page()
    at.radio(key="page").set_value("Past runs").run()
    at.button(key="delete_run").click().run()
    assert any("Nothing saved yet" in i.value for i in at.info)


def test_delete_all_needs_the_confirmation_box():
    at, _ = _trained_page()
    at.radio(key="page").set_value("Past runs").run()
    assert at.button(key="clear_all").disabled
    at.checkbox(key="confirm_clear").check().run()
    at.button(key="clear_all").click().run()
    assert any("Nothing saved yet" in i.value for i in at.info)
