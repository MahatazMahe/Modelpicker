"""Train several models and compare them fairly.

The main function is `train_and_compare(prepared)`. For the task found by the cleaner
(classification or regression) it:

  1. builds a small set of well-known models plus a BASELINE that does no learning
  2. scores every model with cross-validation on the TRAIN rows only
  3. fits every model on all train rows and scores it once on the TEST rows
  4. picks the best model by its cross-validation score (never by the test score,
     so the test rows stay an honest, untouched exam)

It returns a TrainingResult with a leaderboard the page can show directly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modelpicker.cleaner import CLASSIFICATION, REGRESSION, PreparedData

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DEFAULT_CV_FOLDS = 5          # the train rows are cut into this many parts
DEFAULT_RANDOM_STATE = 42     # a fixed number, so every run gives the same answer
BASELINE_NAME = "Baseline (no learning)"
MAX_TREE_DEPTH = 5            # stops a single tree from simply memorising the rows
FOREST_TREES = 200

# What each task is scored with. "Primary" ranks the models, "secondary" is extra information.
PRIMARY_METRIC = {CLASSIFICATION: "Accuracy", REGRESSION: "R²"}
SECONDARY_METRIC = {CLASSIFICATION: "F1", REGRESSION: "MAE"}


class TrainError(Exception):
    """Raised when models cannot be trained. The message is written for the user."""


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------
@dataclass
class ModelResult:
    name: str
    is_baseline: bool
    estimator: BaseEstimator          # fitted on all the train rows
    cv_scores: list[float]            # one score per fold
    test_primary: float               # accuracy or R² on the test rows
    test_secondary: float             # F1 or MAE on the test rows
    fit_seconds: float

    @property
    def cv_mean(self) -> float:
        return float(np.mean(self.cv_scores))

    @property
    def cv_std(self) -> float:
        return float(np.std(self.cv_scores))


@dataclass
class TrainingResult:
    task: str
    results: list[ModelResult]        # sorted: best cross-validation score first
    cv_folds: int
    primary_metric: str
    secondary_metric: str
    notes: list[str] = field(default_factory=list)

    @property
    def baseline(self) -> ModelResult:
        return next(r for r in self.results if r.is_baseline)

    @property
    def best(self) -> ModelResult:
        """The best REAL model (the baseline never wins)."""
        return next(r for r in self.results if not r.is_baseline)

    @property
    def beats_baseline(self) -> bool:
        """True if the best model is better than the baseline on the folds AND on the test rows."""
        return (self.best.cv_mean > self.baseline.cv_mean
                and self.best.test_primary > self.baseline.test_primary)

    def leaderboard(self) -> pd.DataFrame:
        """One row per model, best first, ready to show on the page."""
        primary, secondary = self.primary_metric, self.secondary_metric
        rows = []
        for rank, r in enumerate(self.results, start=1):
            rows.append({
                "Rank": rank,
                "Model": r.name,
                f"Cross-val {primary}": round(r.cv_mean, 4),
                "Spread (±)": round(r.cv_std, 4),
                f"Test {primary}": round(r.test_primary, 4),
                f"Test {secondary}": round(r.test_secondary, 4),
                "Fit time (s)": round(r.fit_seconds, 2),
                "Beats baseline": "n/a" if r.is_baseline else
                                  ("Yes" if r.cv_mean > self.baseline.cv_mean
                                   and r.test_primary > self.baseline.test_primary else "No"),
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def build_models(task: str, n_train: int, random_state: int = DEFAULT_RANDOM_STATE) -> dict[str, BaseEstimator]:
    """The models to compare. The first one is always the baseline."""
    neighbours = max(1, min(5, n_train))
    if task == CLASSIFICATION:
        return {
            BASELINE_NAME: DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Decision Tree": DecisionTreeClassifier(max_depth=MAX_TREE_DEPTH, random_state=random_state),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=neighbours),
            "Random Forest": RandomForestClassifier(n_estimators=FOREST_TREES, random_state=random_state),
        }
    if task == REGRESSION:
        return {
            BASELINE_NAME: DummyRegressor(strategy="mean"),
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=MAX_TREE_DEPTH, random_state=random_state),
            "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=neighbours),
            "Random Forest": RandomForestRegressor(n_estimators=FOREST_TREES, random_state=random_state),
        }
    raise TrainError(f"Unknown task type '{task}'.")


def make_folds(task: str, y: pd.Series, requested: int, random_state: int):
    """Choose the cross-validation splitter and say how many folds it really uses.

    For classification every fold should contain every class, so the number of folds
    cannot be larger than the size of the smallest class.
    """
    n = len(y)
    if task == CLASSIFICATION:
        smallest_class = int(y.value_counts().min())
        if smallest_class >= 2:
            k = min(requested, smallest_class)
            return StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state), k
    k = min(requested, n)
    if k < 2:
        raise TrainError("There are too few training rows to cross-validate.")
    return KFold(n_splits=k, shuffle=True, random_state=random_state), k


def score_on_test(task: str, estimator, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[float, float]:
    """(primary, secondary) scores on the rows the model has never seen."""
    predicted = estimator.predict(X_test)
    if task == CLASSIFICATION:
        accuracy = float(np.mean(predicted == y_test.to_numpy()))
        f1 = float(f1_score(y_test, predicted, average="macro", zero_division=0))
        return accuracy, f1
    return float(r2_score(y_test, predicted)), float(mean_absolute_error(y_test, predicted))


# ---------------------------------------------------------------------------
# The main function
# ---------------------------------------------------------------------------
def train_and_compare(
    prepared: PreparedData,
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> TrainingResult:
    """Train every model on the train rows and compare them. See the module docstring."""
    if cv_folds < 2:
        raise TrainError("Cross-validation needs at least 2 folds.")
    task = prepared.task
    X_train, X_test = prepared.X_train, prepared.X_test
    y_train, y_test = prepared.y_train, prepared.y_test

    splitter, folds_used = make_folds(task, y_train, cv_folds, random_state)
    scoring = "accuracy" if task == CLASSIFICATION else "r2"
    notes: list[str] = []
    if folds_used < cv_folds:
        notes.append(f"Only {folds_used} cross-validation folds could be used "
                     f"(you asked for {cv_folds}) because the data is small.")

    results: list[ModelResult] = []
    for name, model in build_models(task, len(X_train), random_state).items():
        try:
            cv_scores = cross_val_score(clone(model), X_train, y_train, cv=splitter, scoring=scoring)
            start = time.perf_counter()
            fitted = clone(model).fit(X_train, y_train)
            seconds = time.perf_counter() - start
            test_primary, test_secondary = score_on_test(task, fitted, X_test, y_test)
        except ValueError as err:
            raise TrainError(f"'{name}' could not be trained: {err}") from None
        results.append(ModelResult(
            name=name, is_baseline=(name == BASELINE_NAME), estimator=fitted,
            cv_scores=[float(v) for v in cv_scores],
            test_primary=test_primary, test_secondary=test_secondary, fit_seconds=seconds))

    # Best cross-validation score first. A tie is broken by name so the order never changes.
    results.sort(key=lambda r: (-r.cv_mean, r.name))
    result = TrainingResult(
        task=task, results=results, cv_folds=folds_used,
        primary_metric=PRIMARY_METRIC[task], secondary_metric=SECONDARY_METRIC[task], notes=notes)
    if len(X_test) < 30:
        result.notes.append(f"Only {len(X_test)} rows were kept for testing, so the test scores are rough.")
    return result
