"""Explain the results in a way a non-expert can read.

  - confusion_table / actual_vs_predicted : where does the best model get things right or wrong?
  - column_importance : which of YOUR columns does the best model rely on?
  - plain_english_summary : a few sentences built from the numbers (no AI text generation,
    just fixed sentence templates, so every claim can be traced to a number)
  - ModelBundle / export_model / load_model : save the trained model and use it on new rows
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer

from modelpicker import __version__
from modelpicker.cleaner import CLASSIFICATION, PreparedData, transform_new_rows
from modelpicker.trainer import TrainingResult, score_on_test

# A gap between cross-validation and test scores larger than this is worth a warning.
BIG_SCORE_GAP = 0.10
MIN_USEFUL_IMPORTANCE = 0.005    # smaller drops than this are treated as "no effect"


# ---------------------------------------------------------------------------
# Where does the best model go right or wrong?
# ---------------------------------------------------------------------------
def confusion_table(prepared: PreparedData, training: TrainingResult) -> pd.DataFrame:
    """Rows are the real answers, columns are what the model said (classification only)."""
    predicted = training.best.estimator.predict(prepared.X_test)
    actual = prepared.y_test.to_numpy()
    labels = sorted(set(actual) | set(predicted), key=str)
    table = pd.crosstab(pd.Series(actual, name="Actual"), pd.Series(predicted, name="Predicted"))
    return table.reindex(index=labels, columns=labels, fill_value=0)


def actual_vs_predicted(prepared: PreparedData, training: TrainingResult) -> pd.DataFrame:
    """The test rows with the real value, the predicted value and the error (regression)."""
    predicted = training.best.estimator.predict(prepared.X_test)
    actual = prepared.y_test.to_numpy()
    return pd.DataFrame({"Actual": actual, "Predicted": predicted, "Error": predicted - actual})


# ---------------------------------------------------------------------------
# Which columns matter?
# ---------------------------------------------------------------------------
def column_importance(
    prepared: PreparedData,
    training: TrainingResult,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Permutation importance, one row per ORIGINAL column.

    Idea: shuffle one column of the test rows. If the score drops a lot, the model
    relied on that column. The 0/1 columns made from one category column are shuffled
    together, so "city" gets one number instead of one per city.
    """
    model = training.best.estimator
    X = prepared.X_test.reset_index(drop=True)
    y = prepared.y_test.reset_index(drop=True)
    base = score_on_test(prepared.task, model, X, y)[0]
    rng = np.random.default_rng(random_state)

    rows = []
    for column, features in prepared.feature_groups.items():
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[features] = X[features].to_numpy()[order]
            drops.append(base - score_on_test(prepared.task, model, shuffled, y)[0])
        rows.append({"Column": column, "Importance": float(np.mean(drops)), "Spread (±)": float(np.std(drops))})
    table = pd.DataFrame(rows, columns=["Column", "Importance", "Spread (±)"])
    return table.sort_values(["Importance", "Column"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# A summary in plain English
# ---------------------------------------------------------------------------
def _join_names(names: list[str]) -> str:
    quoted = [f"'{n}'" for n in names]
    if len(quoted) <= 1:
        return "".join(quoted)
    return ", ".join(quoted[:-1]) + " and " + quoted[-1]


def plain_english_summary(
    prepared: PreparedData, training: TrainingResult, importance: pd.DataFrame | None = None
) -> list[str]:
    """A short list of sentences. Every number in them comes from the results."""
    best, baseline = training.best, training.baseline
    n_test = len(prepared.y_test)
    target = prepared.target
    points: list[str] = []

    if prepared.task == CLASSIFICATION:
        majority = prepared.y_train.mode().iloc[0]
        gain = (best.test_primary - baseline.test_primary) * 100
        points.append(
            f"The best model is **{best.name}**. On {n_test} test rows it had never seen, "
            f"it predicted '{target}' correctly **{best.test_primary:.1%}** of the time.")
        points.append(
            f"A model that always guesses '{majority}' is right {baseline.test_primary:.1%} of the time, "
            f"so {best.name} is {gain:+.1f} percentage points {'better' if gain >= 0 else 'worse'}.")
    else:
        points.append(
            f"The best model is **{best.name}**. On {n_test} test rows it had never seen, "
            f"its predictions for '{target}' were off by **{best.test_secondary:.4g}** on average "
            f"(mean absolute error).")
        points.append(
            f"It explains **{best.test_primary:.1%}** of the ups and downs in '{target}' (R²). "
            f"Always guessing the average would be off by {baseline.test_secondary:.4g} on average.")

    if importance is not None and not importance.empty:
        useful = importance[importance["Importance"] > MIN_USEFUL_IMPORTANCE]
        if useful.empty:
            points.append("No single column clearly helps the model, so its predictions rely on small "
                          "combinations of many columns.")
        else:
            top = list(useful["Column"].head(3))
            points.append(f"The model relies most on {_join_names(top)}. "
                          "Shuffling these columns hurts its score the most.")

    if not training.beats_baseline:
        points.append("**No model clearly beats the baseline.** The columns may not contain enough "
                      "information to predict this target, or there is too little data.")
    gap = best.cv_mean - best.test_primary
    if abs(gap) > BIG_SCORE_GAP:
        if prepared.task == CLASSIFICATION:
            cv_text, test_text = f"{best.cv_mean:.1%}", f"{best.test_primary:.1%}"
        else:
            cv_text, test_text = f"{best.cv_mean:.2f}", f"{best.test_primary:.2f}"
        points.append(f"The cross-validation score ({cv_text}) and the test score ({test_text}) differ "
                      "by a lot. With few rows this happens by chance, so treat the numbers as rough.")
    points.extend(training.notes)
    return points


# ---------------------------------------------------------------------------
# Save the model, and use it on new rows
# ---------------------------------------------------------------------------
@dataclass
class ModelBundle:
    """Everything needed to predict on a new file: the model AND the cleaning recipe."""
    model: BaseEstimator
    model_name: str
    task: str
    target: str
    preprocessor: ColumnTransformer
    input_columns: list[str]
    conversions: dict[str, str]
    category_columns: list[str]
    metrics: dict[str, float] = field(default_factory=dict)
    version: str = __version__

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """The new rows with a prediction column added in front (and a confidence for classification)."""
        X = transform_new_rows(df, self)       # same cleaning as the training rows
        out = df.copy()
        out.insert(0, f"Predicted {self.target}", self.model.predict(X))
        if self.task == CLASSIFICATION and hasattr(self.model, "predict_proba"):
            out.insert(1, "Confidence", np.round(self.model.predict_proba(X).max(axis=1), 3))
        return out


def make_bundle(prepared: PreparedData, training: TrainingResult) -> ModelBundle:
    best = training.best
    return ModelBundle(
        model=best.estimator, model_name=best.name, task=prepared.task, target=prepared.target,
        preprocessor=prepared.preprocessor, input_columns=list(prepared.input_columns),
        conversions=dict(prepared.conversions), category_columns=list(prepared.category_columns),
        metrics={f"test_{training.primary_metric}": best.test_primary,
                 f"test_{training.secondary_metric}": best.test_secondary,
                 f"cv_{training.primary_metric}": best.cv_mean},
    )


def export_model(prepared: PreparedData, training: TrainingResult) -> bytes:
    """The bundle as bytes, ready for a download button."""
    buffer = io.BytesIO()
    joblib.dump(make_bundle(prepared, training), buffer)
    return buffer.getvalue()


def load_model(data: bytes) -> ModelBundle:
    """Read a bundle back. Only open files you made yourself: pickle files can run code."""
    bundle = joblib.load(io.BytesIO(data))
    if not isinstance(bundle, ModelBundle):
        raise ValueError("This file is not a ModelPicker model.")
    return bundle
