"""Tests for modelpicker/quality.py

We build small DataFrames where we know the right answer in advance,
then check that the quality checker finds the same answer.
"""

import numpy as np
import pandas as pd
import pytest

from modelpicker import quality
from modelpicker.quality import check_quality, count_outliers, detect_column_type


def tidy_frame(n: int = 200) -> pd.DataFrame:
    """A clean table with no problems, used as the starting point.

    'score' uses evenly spaced values, so no two rows are the same and there
    are no outliers. That makes the table clean by construction, not by luck.
    """
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age": rng.integers(18, 60, n),
        "score": rng.permutation(np.linspace(30, 70, n).round(2)),
        "city": rng.choice(["Dhaka", "Chattogram", "Sylhet"], n),
    })


def problems(report, column=None):
    """List the problem texts, optionally only for one column."""
    return [i.problem for i in report.issues if column is None or i.column == column]


# ---- column types ----------------------------------------------------------
@pytest.mark.parametrize("values, expected", [
    ([1, 2, 3], quality.NUMERIC),
    ([1.5, 2.5, 3.5], quality.NUMERIC),
    ([True, False, True], quality.BOOLEAN),
    (["true", "false", "true"], quality.BOOLEAN),
    (["a", "b", "a", "c"], quality.CATEGORICAL),
    (["2024-01-05", "2024-02-10", "2024-03-15"], quality.DATE_TEXT),
    (["1,200", "3,400", "5,000"], quality.NUMBER_TEXT),
    (["$10", "$20", "$30"], quality.NUMBER_TEXT),
    ([None, None, None], quality.EMPTY),
])
def test_detect_column_type(values, expected):
    assert detect_column_type(pd.Series(values)) == expected


def test_real_datetime_column():
    assert detect_column_type(pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"]))) == quality.DATETIME


# ---- missing values --------------------------------------------------------
def test_counts_missing_values():
    df = tidy_frame()
    df.loc[:9, "score"] = np.nan          # 10 of 200 = 5%
    report = check_quality(df)
    assert report.missing_cells == 10
    assert report.missing_cell_pct == round(100 * 10 / (200 * 3), 2)
    row = report.column_summary.set_index("Column").loc["score"]
    assert row["Missing"] == 10 and row["Missing %"] == 5.0


def test_blank_text_counts_as_missing():
    df = tidy_frame()
    df.loc[:4, "city"] = "   "
    report = check_quality(df)
    assert report.column_summary.set_index("Column").loc["city", "Missing"] == 5
    assert report.column_summary.set_index("Column").loc["city", "Unique values"] == 3  # blanks not counted


@pytest.mark.parametrize("n_missing, severity", [(20, "low"), (60, "medium"), (120, "high")])
def test_missing_severity_levels(n_missing, severity):
    df = tidy_frame()               # 200 rows: 10% / 30% / 60%
    df.loc[: n_missing - 1, "score"] = np.nan
    issue = next(i for i in check_quality(df).issues if i.column == "score" and "missing" in i.problem)
    assert issue.severity == severity


# ---- duplicates, constants, empties ---------------------------------------
def test_finds_duplicate_rows():
    df = pd.concat([tidy_frame(), tidy_frame().head(10)], ignore_index=True)
    assert check_quality(df).duplicate_rows == 10


def test_constant_column_is_flagged():
    df = tidy_frame()
    df["country"] = "Bangladesh"
    assert any("same" in p for p in problems(check_quality(df), "country"))


def test_empty_column_is_flagged_high():
    df = tidy_frame()
    df["nothing"] = np.nan
    issue = next(i for i in check_quality(df).issues if i.column == "nothing")
    assert issue.severity == "high"


# ---- wrong types, ids, outliers -------------------------------------------
def test_number_stored_as_text_is_flagged():
    df = tidy_frame()
    df["income"] = [f"{v:,}" for v in np.arange(1000, 1000 + 200 * 1000, 1000)]
    assert any("stored as text" in p for p in problems(check_quality(df), "income"))


def test_date_stored_as_text_is_flagged():
    df = tidy_frame()
    df["joined"] = pd.date_range("2024-01-01", periods=200).strftime("%Y-%m-%d")
    assert any("stored as text" in p for p in problems(check_quality(df), "joined"))


def test_id_column_is_flagged():
    df = tidy_frame()
    df["student_id"] = np.arange(1000, 1200)
    assert any("ID" in p for p in problems(check_quality(df), "student_id"))


def test_continuous_numbers_are_not_called_ids():
    df = tidy_frame()               # 'score' is unique-ish floats, not an ID
    assert not any("ID" in p for p in problems(check_quality(df), "score"))


def test_count_outliers_known_answer():
    values = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 18, 500])  # 500 is the only outlier
    assert count_outliers(values) == 1


def test_count_outliers_skips_tiny_or_flat_columns():
    assert count_outliers(pd.Series([1, 2, 500])) == 0       # too few values
    assert count_outliers(pd.Series([5] * 20)) == 0          # IQR is zero


def test_outlier_issue_is_reported():
    df = tidy_frame()
    df.loc[0, "score"] = 5000
    assert any("outlier" in p for p in problems(check_quality(df), "score"))


# ---- dataset size ----------------------------------------------------------
@pytest.mark.parametrize("n, severity", [(5, "high"), (30, "medium")])
def test_small_dataset_is_flagged(n, severity):
    issue = next(i for i in check_quality(tidy_frame(n)).issues if i.column is None)
    assert issue.severity == severity


# ---- the score -------------------------------------------------------------
def test_tidy_data_scores_high():
    report = check_quality(tidy_frame())
    assert report.score >= 95 and report.label == "Good"


def test_messy_data_scores_lower_than_tidy_data():
    messy = tidy_frame()
    messy.loc[:59, "score"] = np.nan
    messy["country"] = "Bangladesh"
    messy = pd.concat([messy, messy.head(20)], ignore_index=True)
    assert check_quality(messy).score < check_quality(tidy_frame()).score - 15


def test_score_always_between_0_and_100():
    awful = pd.DataFrame({"a": [np.nan] * 5, "b": [np.nan] * 5})
    assert 0 <= check_quality(awful).score <= 100


def test_penalties_add_up_to_the_score():
    messy = tidy_frame()
    messy.loc[:39, "score"] = np.nan
    report = check_quality(messy)
    assert report.score == max(0, round(100 - sum(report.penalties.values())))


def test_issues_are_sorted_most_serious_first():
    df = tidy_frame()
    df.loc[:129, "score"] = np.nan   # high
    df["country"] = "BD"             # medium
    severities = [i.severity for i in check_quality(df).issues]
    order = {"high": 0, "medium": 1, "low": 2}
    assert severities == sorted(severities, key=order.get)


def test_issues_table_has_expected_columns():
    table = check_quality(tidy_frame(5)).issues_table()
    assert list(table.columns) == ["Severity", "Column", "Problem", "Advice"]


# ---- name lists used by the cleaner (Milestone 2) ----------------------------
def test_report_lists_empty_constant_and_id_columns():
    df = tidy_frame()
    df["nothing"] = np.nan
    df["country"] = "BD"
    df["student_id"] = np.arange(1000, 1200)
    report = check_quality(df)
    assert report.empty_columns == ["nothing"]
    assert report.constant_columns == ["country"]
    assert report.id_like_columns == ["student_id"]


def test_name_lists_are_empty_for_a_tidy_table():
    report = check_quality(tidy_frame())
    assert report.empty_columns == []
    assert report.constant_columns == []
    assert report.id_like_columns == []
