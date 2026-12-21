"""Step 2 of the pipeline: check the quality of the data.

The main function is `check_quality(df)`. It looks at the table and returns a
QualityReport with:
  - a type for every column (numeric, categorical, ...)
  - a list of issues written in plain English
  - a quality score from 0 to 100, with the exact reasons for the score

There is no machine learning here. Every rule is a simple, visible calculation,
so the score is easy to explain and easy to test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

# ---------------------------------------------------------------------------
# Settings (thresholds). Change a number here and the rules change everywhere.
# ---------------------------------------------------------------------------
HIGH_MISSING_PCT = 50       # a column missing more than this is a "high" issue
MEDIUM_MISSING_PCT = 20     # ... more than this is a "medium" issue
MIN_ROWS_FOR_ID_CHECK = 10  # we only call a column "ID-like" if there are enough rows
HIGH_CARDINALITY = 50       # a text column with more unique values than this is a problem
SMALL_DATASET_ROWS = 50     # fewer rows than this: models are unreliable
TINY_DATASET_ROWS = 10      # fewer rows than this: serious problem
MIN_ROWS_FOR_OUTLIERS = 8   # IQR needs a few values to mean anything
OUTLIER_IQR_FACTOR = 1.5    # the classic rule: beyond 1.5 x IQR is an outlier

DATE_PATTERN = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
NUMBER_CLEAN_PATTERN = r"[,\s$£€৳%]"  # characters we ignore when testing "is this a number?"

# Column type names used in the whole project
NUMERIC = "numeric"
BOOLEAN = "boolean"
DATETIME = "datetime"
DATE_TEXT = "date stored as text"
NUMBER_TEXT = "number stored as text"
CATEGORICAL = "categorical"
TEXT = "free text"
EMPTY = "empty"

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------
@dataclass
class Issue:
    severity: str          # "high", "medium" or "low"
    column: str | None     # None means the issue is about the whole table
    problem: str           # short title
    advice: str            # what to do about it


@dataclass
class QualityReport:
    n_rows: int
    n_cols: int
    missing_cells: int
    missing_cell_pct: float
    duplicate_rows: int
    column_types: dict[str, str]
    column_summary: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)
    penalties: dict[str, float] = field(default_factory=dict)
    score: int = 100
    # Lists of column names. The cleaning step (cleaner.py) reads these to decide
    # which columns are useless for a model.
    empty_columns: list[str] = field(default_factory=list)
    constant_columns: list[str] = field(default_factory=list)
    id_like_columns: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.score >= 85:
            return "Good"
        if self.score >= 65:
            return "Fair"
        return "Needs work"

    def issues_table(self) -> pd.DataFrame:
        """The issues as a table, most serious first."""
        rows = [
            {"Severity": i.severity.title(), "Column": i.column or "(whole table)",
             "Problem": i.problem, "Advice": i.advice}
            for i in self.issues
        ]
        return pd.DataFrame(rows, columns=["Severity", "Column", "Problem", "Advice"])


# ---------------------------------------------------------------------------
# Small helper functions (each one does exactly one job)
# ---------------------------------------------------------------------------
def missing_mask(df: pd.DataFrame) -> pd.DataFrame:
    """True where a cell is missing. Blank text such as '   ' also counts as missing."""
    mask = df.isna()
    for col in df.columns:
        if not (pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col])
                or pd.api.types.is_datetime64_any_dtype(df[col])):
            as_text = df[col].astype("string")
            mask[col] = mask[col] | as_text.str.strip().eq("").fillna(False)
    return mask


def _non_missing_text(series: pd.Series) -> pd.Series:
    text = series.dropna().astype("string").str.strip()
    return text[text != ""]


def detect_column_type(series: pd.Series) -> str:
    """Decide what kind of data a column holds."""
    if series.isna().all():
        return EMPTY
    if pd.api.types.is_bool_dtype(series):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return DATETIME
    if pd.api.types.is_numeric_dtype(series):
        return NUMERIC

    # From here on the column holds text. Look closer at what the text means.
    text = _non_missing_text(series)
    if text.empty:
        return EMPTY

    if text.str.lower().isin(["true", "false"]).all():
        return BOOLEAN

    if text.str.match(DATE_PATTERN).mean() >= 0.9:
        return DATE_TEXT

    cleaned = text.str.replace(NUMBER_CLEAN_PATTERN, "", regex=True)
    if pd.to_numeric(cleaned, errors="coerce").notna().mean() >= 0.9:
        return NUMBER_TEXT

    unique_ratio = text.nunique() / len(text)
    if text.str.len().mean() > 40 and unique_ratio > 0.5:
        return TEXT
    return CATEGORICAL


def count_outliers(series: pd.Series) -> int:
    """Count values outside the IQR fences. Returns 0 if the rule cannot be used."""
    values = series.dropna()
    if len(values) < MIN_ROWS_FOR_OUTLIERS:
        return 0
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    low, high = q1 - OUTLIER_IQR_FACTOR * iqr, q3 + OUTLIER_IQR_FACTOR * iqr
    return int(((values < low) | (values > high)).sum())


def _is_id_like(series: pd.Series, col_type: str, n_rows: int) -> bool:
    """A column where every value is different, such as student_id or email."""
    if n_rows < MIN_ROWS_FOR_ID_CHECK or series.isna().any():
        return False
    all_unique = series.nunique() == n_rows
    integer_like = pd.api.types.is_integer_dtype(series)
    return all_unique and (integer_like or col_type in (CATEGORICAL, TEXT))


# ---------------------------------------------------------------------------
# The main function
# ---------------------------------------------------------------------------
def check_quality(df: pd.DataFrame) -> QualityReport:
    n_rows, n_cols = df.shape
    mask = missing_mask(df)
    missing_per_col = mask.sum()
    missing_cells = int(missing_per_col.sum())
    total_cells = max(n_rows * n_cols, 1)
    missing_cell_pct = round(100 * missing_cells / total_cells, 2)
    duplicate_rows = int(df.duplicated().sum())

    issues: list[Issue] = []
    column_types: dict[str, str] = {}
    summary_rows = []
    constant_or_empty = 0
    empty_columns: list[str] = []
    constant_columns: list[str] = []
    id_like_columns: list[str] = []
    wrong_type_cols = 0
    numeric_cols = 0
    numeric_cols_with_outliers = 0

    for col in df.columns:
        # Blank cells count as missing everywhere below, so hide them from the series.
        series = df[col].mask(mask[col])
        col_type = detect_column_type(series)
        column_types[col] = col_type
        miss_n = int(missing_per_col[col])
        miss_pct = round(100 * miss_n / max(n_rows, 1), 1)
        unique_n = int(series.nunique(dropna=True))

        summary_rows.append({
            "Column": col, "Type": col_type, "Missing": miss_n,
            "Missing %": miss_pct, "Unique values": unique_n,
            "Example": "" if series.dropna().empty else str(series.dropna().iloc[0]),
        })

        # --- missing values -------------------------------------------------
        if col_type == EMPTY:
            issues.append(Issue("high", col, "Column is completely empty", "Drop this column."))
            constant_or_empty += 1
            empty_columns.append(col)
            continue
        if miss_pct > HIGH_MISSING_PCT:
            issues.append(Issue("high", col, f"{miss_pct}% of values are missing",
                                "Consider dropping this column."))
        elif miss_pct > MEDIUM_MISSING_PCT:
            issues.append(Issue("medium", col, f"{miss_pct}% of values are missing",
                                "Fill the gaps (median for numbers, most common value for categories)."))
        elif miss_n > 0:
            issues.append(Issue("low", col, f"{miss_n} missing value(s) ({miss_pct}%)",
                                "Fill the gaps automatically during cleaning."))

        # --- columns with only one value ------------------------------------
        if unique_n <= 1:
            issues.append(Issue("medium", col, f"Every value is the same ({series.dropna().iloc[0]!r})",
                                "Drop it. A column that never changes cannot help a model."))
            constant_or_empty += 1
            constant_columns.append(col)
            continue

        # --- wrong type -----------------------------------------------------
        if col_type == NUMBER_TEXT:
            issues.append(Issue("medium", col, "Numbers are stored as text",
                                "Convert to numbers (remove commas and symbols)."))
            wrong_type_cols += 1
        elif col_type == DATE_TEXT:
            issues.append(Issue("low", col, "Dates are stored as text",
                                "Convert to dates, or split into year / month / day."))
            wrong_type_cols += 1

        # --- ID-like and very-many-values columns ---------------------------
        if _is_id_like(series, col_type, n_rows):
            issues.append(Issue("medium", col, "Looks like an ID (every value is different)",
                                "Exclude it from training. IDs do not predict anything."))
            id_like_columns.append(col)
        elif col_type in (CATEGORICAL, TEXT) and unique_n > HIGH_CARDINALITY:
            issues.append(Issue("low", col, f"{unique_n} different categories",
                                "Too many categories for most models. Group rare ones or drop it."))

        # --- outliers -------------------------------------------------------
        if col_type == NUMERIC:
            numeric_cols += 1
            n_out = count_outliers(series)
            if n_out > 0:
                numeric_cols_with_outliers += 1
                pct = 100 * n_out / max(series.notna().sum(), 1)
                severity = "medium" if pct > 5 else "low"
                issues.append(Issue(severity, col, f"{n_out} possible outlier(s) ({pct:.1f}%)",
                                    "Check if they are typing mistakes. Tree models handle them well."))

    # --- whole-table issues -------------------------------------------------
    if duplicate_rows > 0:
        dup_pct = 100 * duplicate_rows / n_rows
        issues.append(Issue("high" if dup_pct > 5 else "medium", None,
                            f"{duplicate_rows} duplicate row(s) ({dup_pct:.1f}%)",
                            "Remove duplicates so the model does not see the same row twice."))

    if n_rows < TINY_DATASET_ROWS:
        issues.append(Issue("high", None, f"Only {n_rows} rows",
                            "Far too small for reliable results. Add more data."))
    elif n_rows < SMALL_DATASET_ROWS:
        issues.append(Issue("medium", None, f"Only {n_rows} rows",
                            "Small dataset: results may change a lot from run to run."))

    # --- the score: start at 100 and subtract capped penalties --------------
    penalties = {
        "Missing values": min(35.0, missing_cell_pct * 3.0),
        "Duplicate rows": min(15.0, 100 * duplicate_rows / max(n_rows, 1) * 2.0),
        "Empty or constant columns": min(15.0, 5.0 * constant_or_empty),
        "Numbers/dates stored as text": min(10.0, 2.0 * wrong_type_cols),
        "Outliers": 10.0 * numeric_cols_with_outliers / numeric_cols if numeric_cols else 0.0,
        "Small dataset": 10.0 if n_rows < SMALL_DATASET_ROWS else (5.0 if n_rows < 200 else 0.0),
    }
    penalties = {k: round(v, 1) for k, v in penalties.items()}
    score = max(0, round(100 - sum(penalties.values())))

    issues.sort(key=lambda i: SEVERITY_ORDER[i.severity])

    return QualityReport(
        n_rows=n_rows, n_cols=n_cols,
        missing_cells=missing_cells, missing_cell_pct=missing_cell_pct,
        duplicate_rows=duplicate_rows,
        column_types=column_types,
        column_summary=pd.DataFrame(summary_rows),
        issues=issues, penalties=penalties, score=score,
        empty_columns=empty_columns, constant_columns=constant_columns,
        id_like_columns=id_like_columns,
    )
