"""Tests for modelpicker/trainer.py: model comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelpicker.cleaner import CLASSIFICATION, REGRESSION, prepare_data
from modelpicker.loader import load_csv
from modelpicker.trainer import (
    BASELINE_NAME,
    ModelResult,
    TrainError,
    TrainingResult,
    build_models,
    make_folds,
    score_on_test,
    train_and_compare,
)

SAMPLE_DIR = Path(__file__).parent.parent / "sample_data"


def sample(name):
    return load_csv(SAMPLE_DIR / name).df


@pytest.fixture(scope="module")
def classification():
    prepared = prepare_data(sample("student_performance_messy.csv"), "passed")
    return prepared, train_and_compare(prepared)


@pytest.fixture(scope="module")
def regression():
    prepared = prepare_data(sample("house_prices.csv"), "price_lakh")
    return prepared, train_and_compare(prepared)


class FixedPredictions:
    """A fake model that always returns the predictions we give it."""

    def __init__(self, predictions):
        self.predictions = np.array(predictions)

    def predict(self, X):
        return self.predictions


def fake_result(name, cv, test, baseline=False):
    return ModelResult(name=name, is_baseline=baseline, estimator=None, cv_scores=[cv, cv],
                       test_primary=test, test_secondary=0.0, fit_seconds=0.0)


# ---- the model sets ------------------------------------------------------------
@pytest.mark.parametrize("task", [CLASSIFICATION, REGRESSION])
def test_baseline_comes_first_and_there_are_real_models(task):
    models = build_models(task, n_train=100)
    assert list(models)[0] == BASELINE_NAME
    assert {"Decision Tree", "K-Nearest Neighbors", "Random Forest"} <= set(models)
    assert len(models) == 5


def test_classification_and_regression_have_different_linear_models():
    assert "Logistic Regression" in build_models(CLASSIFICATION, 100)
    assert "Linear Regression" in build_models(REGRESSION, 100)


def test_neighbours_never_exceed_the_number_of_train_rows():
    assert build_models(CLASSIFICATION, n_train=3)["K-Nearest Neighbors"].n_neighbors == 3


def test_unknown_task_is_rejected():
    with pytest.raises(TrainError):
        build_models("clustering", 100)


# ---- classification on the messy sample ------------------------------------------
def test_classification_leaderboard_shape(classification):
    _, result = classification
    board = result.leaderboard()
    assert list(board.columns) == ["Rank", "Model", "Cross-val Accuracy", "Spread (±)",
                                   "Test Accuracy", "Test F1", "Fit time (s)", "Beats baseline"]
    assert len(board) == 5
    assert list(board["Rank"]) == [1, 2, 3, 4, 5]


def test_a_real_model_beats_the_baseline(classification):
    _, result = classification
    assert result.beats_baseline
    assert result.best.cv_mean > result.baseline.cv_mean + 0.1


def test_baseline_scores_match_the_majority_rule(classification):
    prepared, result = classification
    assert result.baseline.test_primary == pytest.approx(prepared.baseline_accuracy)


def test_best_model_is_never_the_baseline(classification):
    _, result = classification
    assert not result.best.is_baseline
    assert result.baseline.is_baseline


def test_results_are_sorted_by_cross_validation_score(classification):
    _, result = classification
    scores = [r.cv_mean for r in result.results]
    assert scores == sorted(scores, reverse=True)


def test_best_is_chosen_by_cross_validation_not_by_test_score(classification):
    _, result = classification
    real = [r for r in result.results if not r.is_baseline]
    assert result.best is max(real, key=lambda r: r.cv_mean)


def test_five_folds_are_used_on_normal_data(classification):
    _, result = classification
    assert result.cv_folds == 5
    assert all(len(r.cv_scores) == 5 for r in result.results)
    assert result.notes == []


def test_fitted_models_can_predict_the_test_rows(classification):
    prepared, result = classification
    predictions = result.best.estimator.predict(prepared.X_test)
    assert len(predictions) == len(prepared.X_test)
    assert set(predictions) <= set(prepared.y_train.unique())


def test_same_data_gives_the_same_answer_every_time():
    prepared = prepare_data(sample("student_performance_clean.csv"), "passed")
    first = train_and_compare(prepared).leaderboard().drop(columns="Fit time (s)")
    second = train_and_compare(prepared).leaderboard().drop(columns="Fit time (s)")
    pd.testing.assert_frame_equal(first, second)


# ---- regression on the house prices ----------------------------------------------
def test_regression_leaderboard_columns(regression):
    _, result = regression
    assert result.task == REGRESSION
    assert list(result.leaderboard().columns)[2:6] == ["Cross-val R²", "Spread (±)", "Test R²", "Test MAE"]


def test_regression_finds_the_pattern(regression):
    _, result = regression
    assert result.best.test_primary > 0.9               # price really depends on the columns
    assert result.baseline.test_primary < 0.05          # always guessing the average explains nothing
    assert result.best.test_secondary < result.baseline.test_secondary   # smaller error than the baseline


def test_a_straight_line_wins_on_straight_line_data(regression):
    _, result = regression
    assert result.best.name == "Linear Regression"


# ---- cross-validation folds -------------------------------------------------------
def test_folds_are_limited_by_the_smallest_class():
    y = pd.Series(["a"] * 10 + ["b"] * 3)
    splitter, folds = make_folds(CLASSIFICATION, y, requested=5, random_state=0)
    assert folds == 3
    assert type(splitter).__name__ == "StratifiedKFold"


def test_a_class_with_one_row_falls_back_to_plain_folds():
    y = pd.Series(["a"] * 10 + ["b"])
    splitter, folds = make_folds(CLASSIFICATION, y, requested=5, random_state=0)
    assert folds == 5
    assert type(splitter).__name__ == "KFold"


def test_too_few_rows_for_folds_is_an_error():
    with pytest.raises(TrainError):
        make_folds(REGRESSION, pd.Series([1.0]), requested=5, random_state=0)


def test_fewer_than_two_folds_is_an_error(classification):
    prepared, _ = classification
    with pytest.raises(TrainError):
        train_and_compare(prepared, cv_folds=1)


def test_small_data_gives_a_warning_note():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=40), "y": rng.integers(0, 100, 40) + 0.5})
    result = train_and_compare(prepare_data(df, "y"))
    assert any("rough" in note for note in result.notes)


# ---- scoring, with answers worked out by hand --------------------------------------
def test_classification_score_known_answer():
    y_test = pd.Series(["a", "a", "b", "b"])
    accuracy, f1 = score_on_test(CLASSIFICATION, FixedPredictions(["a", "a", "b", "a"]), None, y_test)
    assert accuracy == pytest.approx(0.75)
    assert f1 == pytest.approx((0.8 + 0.6667) / 2, abs=1e-3)   # F1 of a is 0.8, of b is 2/3


def test_regression_score_known_answer():
    y_test = pd.Series([10.0, 20.0, 30.0])
    r2, mae = score_on_test(REGRESSION, FixedPredictions([12.0, 18.0, 30.0]), None, y_test)
    assert mae == pytest.approx(4 / 3)
    assert r2 == pytest.approx(1 - 8 / 200)    # squared errors 4+4+0 against spread 100+0+100


# ---- the 'beats baseline' rule -------------------------------------------------------
def test_beats_baseline_needs_both_folds_and_test_rows():
    def result_of(best_cv, best_test):
        return TrainingResult(
            task=CLASSIFICATION, cv_folds=5, primary_metric="Accuracy", secondary_metric="F1",
            results=[fake_result("Good", best_cv, best_test), fake_result(BASELINE_NAME, 0.5, 0.5, True)])
    assert result_of(0.9, 0.9).beats_baseline
    assert not result_of(0.9, 0.4).beats_baseline     # good on folds but not on the test rows
    assert not result_of(0.4, 0.9).beats_baseline     # good on the test rows but not on the folds
    assert not result_of(0.5, 0.5).beats_baseline     # a tie is not a win
