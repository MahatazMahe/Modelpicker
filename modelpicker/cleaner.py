"""Prepare the data for a machine learning model.

The main function is `prepare_data(df, target)`. Given a table and the name of
the column we want to predict (the "target"), it:

  1. removes rows we cannot learn from (no target value) and duplicate rows
  2. drops columns that cannot help a model (IDs, columns that never change, ...)
  3. converts numbers and dates that are stored as text
  4. splits the rows into a TRAIN part and a TEST part
  5. fills gaps, scales numbers and turns categories into 0/1 columns, using
     rules learned from the TRAIN part only (this avoids "data leakage")

It returns a PreparedData object with the clean tables and a step-by-step log
of everything that was done, so the user can see and trust the changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelpicker.quality import (
    BOOLEAN,
    CATEGORICAL,
    DATE_TEXT,
    DATETIME,
    EMPTY,
    HIGH_CARDINALITY,
    HIGH_MISSING_PCT,
    NUMBER_CLEAN_PATTERN,
    NUMBER_TEXT,
    TEXT,
    check_quality,
    detect_column_type,
    missing_mask,
)

# ---------------------------------------------------------------------------
# Settings. Change a number here and the rule changes everywhere.
# ---------------------------------------------------------------------------
AUTO = "auto"
CLASSIFICATION = "classification"   # predict a category, e.g. pass / fail
REGRESSION = "regression"           # predict a number, e.g. a price

MAX_CLASSES_FOR_NUMBER_TARGET = 10  # whole-number target with this many values or fewer = categories
MIN_ROWS_AFTER_CLEANING = 10        # fewer rows than this: nothing reliable can be learned
DEFAULT_TEST_SIZE = 0.2             # 20% of the rows are kept back for testing
DEFAULT_RANDOM_STATE = 42           # a fixed number, so the split is the same every run


class PrepareError(Exception):
    """Raised when the data cannot be prepared. The message is written for the user."""


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------
@dataclass
class CleaningStep:
    action: str   # what was done, e.g. "Dropped column"
    where: str    # which column(s), or "(whole table)"
    detail: str   # the reason or the numbers, in plain English


@dataclass
class PreparedData:
    task: str                      # "classification" or "regression"
    target: str                    # the column we want to predict
    X_train: pd.DataFrame          # clean, numeric training inputs
    X_test: pd.DataFrame           # clean, numeric test inputs
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer   # the fitted cleaning recipe (reusable on new rows)
    feature_names: list[str]
    steps: list[CleaningStep] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)   # column -> reason
    n_rows_in: int = 0
    n_rows_used: int = 0
    stratified: bool = False
    class_balance: pd.Series | None = None   # share of each class (classification only)
    # What is needed to prepare NEW rows the same way (see transform_new_rows):
    input_columns: list[str] = field(default_factory=list)       # original columns the model needs
    conversions: dict[str, str] = field(default_factory=dict)    # column -> "number" / "true_false" / "date"
    category_columns: list[str] = field(default_factory=list)    # columns that are one-hot encoded
    # original column -> the model columns made from it (used to explain results per column)
    feature_groups: dict[str, list[str]] = field(default_factory=dict)

    @property
    def baseline_accuracy(self) -> float | None:
        """Accuracy of a 'model' that always guesses the most common class.

        Every real model must beat this number. Only for classification.
        """
        if self.task != CLASSIFICATION:
            return None
        majority_class = self.y_train.mode().iloc[0]
        return float((self.y_test == majority_class).mean())

    def log_table(self) -> pd.DataFrame:
        rows = [{"Step": s.action, "Where": s.where, "What happened": s.detail} for s in self.steps]
        return pd.DataFrame(rows, columns=["Step", "Where", "What happened"])

    def dropped_table(self) -> pd.DataFrame:
        rows = [{"Column": col, "Why it was dropped": why} for col, why in self.dropped.items()]
        return pd.DataFrame(rows, columns=["Column", "Why it was dropped"])


# ---------------------------------------------------------------------------
# Small helper functions (each one does one job)
# ---------------------------------------------------------------------------
def detect_task(y: pd.Series) -> str:
    """Decide if predicting `y` is a classification or a regression problem.

    Text or true/false values are categories, so: classification.
    Numbers are a regression problem, unless they are whole numbers with only a
    few different values (like 0 / 1 / 2), which are really category labels.
    """
    values = y.dropna()
    if values.empty:
        raise PrepareError("The target column has no values.")
    if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
        return CLASSIFICATION
    n_unique = values.nunique()
    whole_numbers = bool((values % 1 == 0).all())
    if n_unique <= 2 or (whole_numbers and n_unique <= MAX_CLASSES_FOR_NUMBER_TARGET):
        return CLASSIFICATION
    return REGRESSION


def _to_numbers(series: pd.Series) -> pd.Series:
    """'45,000' -> 45000.0. Anything that is not a number becomes missing."""
    text = series.astype("string").str.strip()
    cleaned = text.str.replace(NUMBER_CLEAN_PATTERN, "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _true_false_to_numbers(series: pd.Series) -> pd.Series:
    """'True' / 'False' (or real booleans) -> 1.0 / 0.0."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("float64")
    text = series.astype("string").str.strip().str.lower()
    return pd.to_numeric(text.map({"true": 1.0, "false": 0.0}), errors="coerce").astype("float64")


def _as_text_labels(series: pd.Series) -> pd.Series:
    """Make every value a piece of text (missing stays missing) for the category encoder."""
    text = series.astype("string")
    return text.astype(object).where(text.notna(), np.nan)


def _join(names: Iterable[str]) -> str:
    return ", ".join(names)


def convert_columns(table: pd.DataFrame, conversions: dict[str, str]) -> pd.DataFrame:
    """Apply the conversions (column -> kind) and return a new table.

    Used both when learning from the data and when preparing new rows, so the two
    can never disagree. A date column gets two new columns: `<col>_year` and `<col>_month`.
    """
    table = table.copy()
    for col, kind in conversions.items():
        if kind == "true_false":
            table[col] = _true_false_to_numbers(table[col])
        elif kind == "number":
            table[col] = _to_numbers(table[col])
        elif kind == "date":
            dates = pd.to_datetime(table[col], errors="coerce", format="mixed")
            table[f"{col}_year"] = dates.dt.year.astype("float64")
            table[f"{col}_month"] = dates.dt.month.astype("float64")
    return table


# ---------------------------------------------------------------------------
# The main function
# ---------------------------------------------------------------------------
def prepare_data(
    df: pd.DataFrame,
    target: str,
    task: str = AUTO,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    keep_columns: Iterable[str] = (),
    drop_columns: Iterable[str] = (),
) -> PreparedData:
    """Clean `df` and split it into train and test parts, ready for a model.

    keep_columns: columns the user wants to keep even if we would drop them
                  (this only overrides the ID-like, many-missing and
                  many-categories rules)
    drop_columns: extra columns the user wants to drop
    """
    # --- 0. check the inputs ---------------------------------------------------
    if target not in df.columns:
        raise PrepareError(f"The column '{target}' does not exist in this file.")
    if task not in (AUTO, CLASSIFICATION, REGRESSION):
        raise PrepareError(f"Unknown task type '{task}'.")
    if not 0.05 <= test_size <= 0.5:
        raise PrepareError("The test share must be between 5% and 50%.")

    keep_columns, drop_columns = set(keep_columns), set(drop_columns)
    steps: list[CleaningStep] = []
    dropped: dict[str, str] = {}
    n_rows_in = len(df)

    # --- 1. blank text counts as missing --------------------------------------
    blanks = missing_mask(df) & ~df.isna()
    n_blank = int(blanks.sum().sum())
    work = df.mask(missing_mask(df))
    if n_blank:
        steps.append(CleaningStep("Treated blank text as missing", "(whole table)",
                                  f"{n_blank} cell(s) held only spaces."))

    # --- 2. the target column --------------------------------------------------
    target_type = detect_column_type(work[target])
    if target_type == EMPTY:
        raise PrepareError(f"The target column '{target}' is empty.")
    if target_type in (DATE_TEXT, DATETIME):
        raise PrepareError(f"The target column '{target}' holds dates. "
                           "Predicting dates is not supported. Pick another column.")
    if target_type == NUMBER_TEXT:
        work[target] = _to_numbers(work[target])
        steps.append(CleaningStep("Converted to numbers", target,
                                  "The target held numbers stored as text."))

    n_no_target = int(work[target].isna().sum())
    if n_no_target:
        work = work[work[target].notna()]
        steps.append(CleaningStep("Removed rows without an answer", target,
                                  f"{n_no_target} row(s) had no value to learn from."))

    # --- 3. duplicate rows (removed BEFORE splitting, so a row cannot be in both parts)
    n_before = len(work)
    work = work.drop_duplicates().reset_index(drop=True)
    if len(work) < n_before:
        steps.append(CleaningStep("Removed duplicate rows", "(whole table)",
                                  f"{n_before - len(work)} duplicate row(s) removed "
                                  f"({n_before} to {len(work)} rows)."))

    if len(work) < MIN_ROWS_AFTER_CLEANING:
        raise PrepareError(f"Only {len(work)} usable rows are left. "
                           f"At least {MIN_ROWS_AFTER_CLEANING} are needed.")

    # Look at the table again now that we know which rows we will really use.
    # (Checking before removing duplicates would miss ID columns: a repeated row
    # repeats its ID, so the IDs would no longer look all different.)
    report = check_quality(work)
    types = report.column_types

    # --- 4. classification or regression? ---------------------------------------
    detected = detect_task(work[target])
    if task == AUTO:
        task = detected
        steps.append(CleaningStep("Chose the task type", target,
                                  f"{task.title()} (detected automatically)."))
    else:
        if task == REGRESSION and not pd.api.types.is_numeric_dtype(work[target]):
            raise PrepareError(f"Regression needs a number to predict, but '{target}' holds text.")
        steps.append(CleaningStep("Chose the task type", target, f"{task.title()} (chosen by you)."))

    if work[target].nunique() < 2:
        raise PrepareError(f"The target column '{target}' has only one value, so there is nothing to learn.")

    # --- 5. drop columns that cannot help a model --------------------------------
    summary = report.column_summary.set_index("Column")
    for col in df.columns:
        if col == target:
            continue                       # we never drop the target
        reason = None
        if col in drop_columns:
            reason = "You chose to drop it."
        elif col in report.empty_columns:
            reason = "The column is completely empty."
        elif col in report.constant_columns:
            reason = "Every value is the same, so it cannot help a model."
        elif types[col] == TEXT:
            reason = "Free text is not supported yet."
        elif col in report.id_like_columns and col not in keep_columns:
            reason = "Looks like an ID (every value is different), so it predicts nothing."
        elif summary.loc[col, "Missing %"] > HIGH_MISSING_PCT and col not in keep_columns:
            reason = f"{summary.loc[col, 'Missing %']}% of its values are missing."
        elif (types[col] == CATEGORICAL and summary.loc[col, "Unique values"] > HIGH_CARDINALITY
              and col not in keep_columns):
            reason = (f"{summary.loc[col, 'Unique values']} different categories "
                      "is too many to use.")
        if reason:
            dropped[col] = reason
            steps.append(CleaningStep("Dropped column", col, reason))

    features = [c for c in df.columns if c != target and c not in dropped]
    if not features:
        raise PrepareError("No usable columns are left to learn from.")

    # --- 6. fix columns stored in the wrong type ---------------------------------
    input_columns = list(features)
    conversions: dict[str, str] = {}
    for col in list(features):
        col_type = types[col]
        if col_type == BOOLEAN:
            conversions[col] = "true_false"
            steps.append(CleaningStep("Converted true/false to 1/0", col, "Numbers are easier for a model."))
        elif col_type == NUMBER_TEXT:
            conversions[col] = "number"
            steps.append(CleaningStep("Converted to numbers", col,
                                      "Removed commas and symbols from numbers stored as text."))
        elif col_type in (DATE_TEXT, DATETIME):
            conversions[col] = "date"
            features[features.index(col):features.index(col) + 1] = [f"{col}_year", f"{col}_month"]
            steps.append(CleaningStep("Split date into parts", col,
                                      f"Created {col}_year and {col}_month."))
    work = convert_columns(work, conversions)

    # A column that is still entirely empty after conversion could not be read.
    for col in list(features):
        if work[col].isna().all():
            features.remove(col)
            dropped[col] = "None of its values could be read as numbers or dates."
            steps.append(CleaningStep("Dropped column", col, dropped[col]))
    if not features:
        raise PrepareError("No usable columns are left to learn from.")

    numeric_cols = [c for c in features if pd.api.types.is_numeric_dtype(work[c])]
    category_cols = [c for c in features if c not in numeric_cols]
    for col in category_cols:
        work[col] = _as_text_labels(work[col])

    # --- 7. split into TRAIN and TEST BEFORE learning any cleaning rule ------------
    X, y = work[features], work[target]
    stratify, stratified = None, False
    if task == CLASSIFICATION:
        counts = y.value_counts()
        n_test = math.ceil(test_size * len(work))
        if counts.min() >= 2 and n_test >= len(counts) and len(work) - n_test >= len(counts):
            stratify, stratified = y, True        # keep the same class mix in both parts
        else:
            steps.append(CleaningStep("Split without balancing classes", target,
                                      "Some classes have too few rows to keep the same mix in both parts."))
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify)
    except ValueError as err:
        raise PrepareError(f"The data could not be split into train and test parts: {err}") from None
    steps.append(CleaningStep(
        "Split into train and test", "(whole table)",
        f"{len(X_train)} rows to train, {len(X_test)} rows to test"
        + (f", same mix of '{target}' in both parts." if stratified else ".")))

    # --- 8. the cleaning recipe, learned from the TRAIN part only ------------------
    number_recipe = Pipeline([
        ("fill", SimpleImputer(strategy="median")),     # gaps -> middle value
        ("scale", StandardScaler()),                    # average 0, spread 1
    ])
    category_recipe = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),                          # gaps -> most common
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),    # category -> 0/1 columns
    ])
    parts = []
    if numeric_cols:
        parts.append(("numbers", number_recipe, numeric_cols))
    if category_cols:
        parts.append(("categories", category_recipe, category_cols))
    recipe = ColumnTransformer(parts, verbose_feature_names_out=False).set_output(transform="pandas")

    gaps_train = X_train[numeric_cols].isna().sum() if numeric_cols else pd.Series(dtype=int)
    cat_gaps_train = X_train[category_cols].isna().sum() if category_cols else pd.Series(dtype=int)
    try:
        X_train_clean = recipe.fit_transform(X_train)     # learn from TRAIN ...
        X_test_clean = recipe.transform(X_test)           # ... then only apply to TEST
    except ValueError as err:
        raise PrepareError(f"Could not prepare the data: {err}") from None

    # --- 9. describe what the recipe did -------------------------------------------
    if numeric_cols:
        medians = recipe.named_transformers_["numbers"].named_steps["fill"].statistics_
        if len(medians) == len(numeric_cols):
            for col, median in zip(numeric_cols, medians):
                if gaps_train[col] > 0:
                    steps.append(CleaningStep("Filled gaps with the median", col,
                                              f"{int(gaps_train[col])} gap(s) in the train rows "
                                              f"filled with {median:.4g}."))
        steps.append(CleaningStep("Scaled numbers", f"{len(numeric_cols)} column(s)",
                                  f"{_join(numeric_cols)}: average 0 and spread 1 (StandardScaler), "
                                  "learned from the train rows only."))
    if category_cols:
        encoder = recipe.named_transformers_["categories"].named_steps["encode"]
        for col, cats, gaps in zip(category_cols, encoder.categories_, cat_gaps_train[category_cols]):
            if gaps > 0:
                steps.append(CleaningStep("Filled gaps with the most common value", col,
                                          f"{int(gaps)} gap(s) in the train rows."))
            steps.append(CleaningStep("Turned categories into 0/1 columns", col,
                                      f"{len(cats)} different values became {len(cats)} columns."))

    class_balance = None
    if task == CLASSIFICATION:
        class_balance = y.value_counts(normalize=True).round(4).rename("share")

    # Which model columns came from which original column?
    feature_groups: dict[str, list[str]] = {col: [col] for col in numeric_cols}
    if category_cols:
        position = len(numeric_cols)
        for col, cats in zip(category_cols, encoder.categories_):
            feature_groups[col] = list(X_train_clean.columns[position:position + len(cats)])
            position += len(cats)

    return PreparedData(
        task=task, target=target,
        X_train=X_train_clean, X_test=X_test_clean,
        y_train=y_train, y_test=y_test,
        preprocessor=recipe, feature_names=list(X_train_clean.columns),
        steps=steps, dropped=dropped,
        n_rows_in=n_rows_in, n_rows_used=len(work),
        stratified=stratified, class_balance=class_balance,
        input_columns=input_columns, conversions=conversions,
        category_columns=list(category_cols), feature_groups=feature_groups,
    )


def transform_new_rows(df: pd.DataFrame, prepared: PreparedData) -> pd.DataFrame:
    """Prepare NEW rows (for example a file without the target column) for the model.

    It repeats exactly what was done to the training rows: blank text becomes missing,
    the same columns are converted, and the already-learned cleaning recipe is applied.
    Nothing is learned from the new rows.
    """
    missing = [c for c in prepared.input_columns if c not in df.columns]
    if missing:
        raise PrepareError("The new file is missing these columns that the model needs: "
                           + _join(missing) + ".")
    work = df[prepared.input_columns]
    work = work.mask(missing_mask(work))
    work = convert_columns(work, prepared.conversions)
    X = work[list(prepared.preprocessor.feature_names_in_)].copy()
    for col in prepared.category_columns:
        X[col] = _as_text_labels(X[col])
    try:
        return prepared.preprocessor.transform(X)
    except ValueError as err:
        raise PrepareError(f"The new rows could not be prepared: {err}") from None
