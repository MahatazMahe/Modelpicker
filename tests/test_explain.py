"""Tests for modelpicker/explain.py: results, importance, summary and the saved model."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelpicker.cleaner import PrepareError, prepare_data
from modelpicker.explain import (
    ModelBundle,
    actual_vs_predicted,
    column_importance,
    confusion_table,
    export_model,
    load_model,
    plain_english_summary,
)
from modelpicker.loader import load_csv
from modelpicker.trainer import train_and_compare

SAMPLE_DIR = Path(__file__).parent.parent / "sample_data"


def sample(name):
    return load_csv(SAMPLE_DIR / name).df


@pytest.fixture(scope="module")
def cls():
    df = sample("student_performance_messy.csv")
    prepared = prepare_data(df, "passed")
    return df, prepared, train_and_compare(prepared)


@pytest.fixture(scope="module")
def reg():
    df = sample("house_prices.csv")
    prepared = prepare_data(df, "price_lakh")
    return df, prepared, train_and_compare(prepared)


# ---- confusion table and actual vs predicted ----------------------------------------
def test_confusion_table_adds_up_to_the_test_rows(cls):
    _, prepared, training = cls
    table = confusion_table(prepared, training)
    assert table.to_numpy().sum() == len(prepared.y_test)
    assert list(table.index) == list(table.columns) == ["no", "yes"]


def test_confusion_diagonal_matches_the_test_accuracy(cls):
    _, prepared, training = cls
    table = confusion_table(prepared, training)
    assert np.trace(table.to_numpy()) / len(prepared.y_test) == pytest.approx(training.best.test_primary)


def test_actual_vs_predicted_error_is_predicted_minus_actual(reg):
    _, prepared, training = reg
    table = actual_vs_predicted(prepared, training)
    assert len(table) == len(prepared.y_test)
    assert (table["Error"] == table["Predicted"] - table["Actual"]).all()
    assert table["Error"].abs().mean() == pytest.approx(training.best.test_secondary)   # MAE


# ---- column importance ----------------------------------------------------------------
def test_importance_has_one_row_per_original_column(cls):
    _, prepared, training = cls
    table = column_importance(prepared, training)
    assert sorted(table["Column"]) == sorted(prepared.feature_groups)
    assert table["Importance"].is_monotonic_decreasing


def test_importance_finds_the_columns_that_drive_the_answer(cls):
    _, prepared, training = cls
    top = list(column_importance(prepared, training)["Column"].head(3))
    # the sample data was built from these three columns
    assert set(top) == {"attendance_pct", "previous_gpa", "study_hours_per_week"}


def test_the_biggest_driver_of_price_is_the_area(reg):
    _, prepared, training = reg
    assert column_importance(prepared, training)["Column"].iloc[0] == "area_sqft"


def test_category_columns_get_one_importance_number(reg):
    _, prepared, training = reg
    table = column_importance(prepared, training)
    assert (table["Column"] == "city").sum() == 1


def test_importance_is_the_same_every_time(reg):
    _, prepared, training = reg
    pd.testing.assert_frame_equal(column_importance(prepared, training), column_importance(prepared, training))


# ---- the plain English summary ----------------------------------------------------------
def test_classification_summary_quotes_the_real_numbers(cls):
    _, prepared, training = cls
    text = " ".join(plain_english_summary(prepared, training, column_importance(prepared, training)))
    assert training.best.name in text
    assert f"{training.best.test_primary:.1%}" in text
    assert f"{training.baseline.test_primary:.1%}" in text
    assert "attendance_pct" in text


def test_regression_summary_mentions_error_and_r2(reg):
    _, prepared, training = reg
    text = " ".join(plain_english_summary(prepared, training))
    assert "mean absolute error" in text
    assert f"{training.best.test_primary:.1%}" in text


def test_summary_warns_when_nothing_beats_the_baseline():
    df = sample("student_performance_messy.csv")
    prepared = prepare_data(df, "previous_gpa")      # no real pattern to find
    training = train_and_compare(prepared)
    assert not training.beats_baseline
    assert any("No model clearly beats the baseline" in p for p in plain_english_summary(prepared, training))


# ---- saving the model and using it on new rows -----------------------------------------
def test_saved_model_gives_the_same_predictions_after_loading(reg):
    df, prepared, training = reg
    assert prepared.n_rows_used == len(df)             # nothing was removed, so row labels still match
    bundle = load_model(export_model(prepared, training))
    expected = training.best.estimator.predict(prepared.X_test)          # the training-time path
    raw_test_rows = df.loc[prepared.X_test.index].drop(columns=["price_lakh"])
    got = bundle.predict(raw_test_rows)["Predicted price_lakh"].to_numpy()   # the new-rows path
    np.testing.assert_allclose(got, expected)


def test_classification_new_rows_use_the_same_path_as_training():
    df = sample("student_performance_clean.csv")
    prepared = prepare_data(df, "passed")
    training = train_and_compare(prepared)
    assert prepared.n_rows_used == len(df)
    bundle = load_model(export_model(prepared, training))
    expected = training.best.estimator.predict(prepared.X_test)
    got = bundle.predict(df.loc[prepared.X_test.index].drop(columns=["passed"]))["Predicted passed"]
    assert list(got) == list(expected)


def test_new_file_without_the_target_column_can_be_predicted(reg):
    df, prepared, training = reg
    bundle = load_model(export_model(prepared, training))
    out = bundle.predict(df.drop(columns=["price_lakh"]).head(5))
    assert list(out.columns)[0] == "Predicted price_lakh"
    assert out["Predicted price_lakh"].notna().all()


def test_predicting_on_new_rows_matches_the_training_pipeline(reg):
    df, prepared, training = reg
    bundle = load_model(export_model(prepared, training))
    # the same raw rows, pushed through the new-row path, must score like the test part did
    out = bundle.predict(df.drop(columns=["price_lakh"]))
    mae = (out["Predicted price_lakh"] - df["price_lakh"]).abs().mean()
    assert mae < 15


def test_classification_prediction_has_a_confidence(cls):
    df, prepared, training = cls
    bundle = load_model(export_model(prepared, training))
    out = bundle.predict(df.drop(columns=["passed"]).head(5))
    assert out["Confidence"].between(0, 1).all()


def test_missing_input_column_gives_a_clear_error(reg):
    df, prepared, training = reg
    bundle = load_model(export_model(prepared, training))
    with pytest.raises(PrepareError, match="area_sqft"):
        bundle.predict(df.drop(columns=["area_sqft", "price_lakh"]).head(3))


def test_unseen_category_and_gaps_in_new_rows_do_not_crash(reg):
    df, prepared, training = reg
    bundle = load_model(export_model(prepared, training))
    new = df.drop(columns=["price_lakh"]).head(3).copy()
    new.loc[0, "city"] = "Rajshahi"          # a city the model has never seen
    new.loc[1, "age_years"] = np.nan         # a gap
    assert bundle.predict(new)["Predicted price_lakh"].notna().all()


def test_loading_something_else_is_rejected():
    import io

    import joblib
    buffer = io.BytesIO()
    joblib.dump({"not": "a model"}, buffer)
    with pytest.raises(ValueError):
        load_model(buffer.getvalue())
