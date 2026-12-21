"""Tests for modelpicker/cleaner.py

Each test builds a small table where the right answer is known in advance,
runs the cleaning step, and checks that the result matches.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelpicker.cleaner import (
    AUTO,
    CLASSIFICATION,
    REGRESSION,
    PrepareError,
    detect_task,
    prepare_data,
)
from modelpicker.loader import load_csv

SAMPLE_DIR = Path(__file__).parent.parent / "sample_data"


def students(n: int = 120) -> pd.DataFrame:
    """A small clean table. Every row is different, so there are no duplicates."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "id": np.arange(1000, 1000 + n),                      # looks like an ID
        "age": rng.integers(18, 30, n),
        "hours": rng.normal(10, 3, n).round(1),
        "city": rng.choice(["Dhaka", "Chattogram", "Sylhet"], n),
        "passed": rng.choice(["yes", "no"], n),
    })


def prepare(df, target="passed", **kwargs):
    return prepare_data(df, target, **kwargs)


# ---- deciding classification or regression -----------------------------------
@pytest.mark.parametrize("values, expected", [
    (["yes", "no", "yes", "no"], CLASSIFICATION),
    ([True, False, True, False], CLASSIFICATION),
    ([0, 1, 0, 1, 1], CLASSIFICATION),
    ([1, 2, 3, 4, 5] * 20, CLASSIFICATION),                   # whole numbers, few values
    (list(range(10)) * 5, CLASSIFICATION),                    # exactly 10 different values
    (list(range(11)) * 5, REGRESSION),                        # 11 different values
    ([0.5, 1.5, 0.5, 1.5], CLASSIFICATION),                   # only two values
    (list(np.linspace(0, 1, 100)), REGRESSION),
    (list(range(200)), REGRESSION),
])
def test_detect_task(values, expected):
    assert detect_task(pd.Series(values)) == expected


def test_detect_task_on_empty_column_fails():
    with pytest.raises(PrepareError):
        detect_task(pd.Series([np.nan, np.nan]))


# ---- the split ---------------------------------------------------------------
def test_split_sizes_and_no_overlap():
    prep = prepare(students(120), test_size=0.2)
    assert len(prep.X_train) == len(prep.y_train) == 96
    assert len(prep.X_test) == len(prep.y_test) == 24
    assert set(prep.X_train.index).isdisjoint(prep.X_test.index)


def test_split_is_reproducible_with_the_same_seed():
    a = prepare(students(), random_state=1)
    b = prepare(students(), random_state=1)
    c = prepare(students(), random_state=2)
    assert list(a.X_test.index) == list(b.X_test.index)
    assert list(a.X_test.index) != list(c.X_test.index)


def test_stratified_split_keeps_the_class_mix():
    df = students(200)
    df["passed"] = ["yes"] * 180 + ["no"] * 20                # 90% / 10%
    prep = prepare(df, test_size=0.2)
    assert prep.stratified
    assert (prep.y_test == "no").mean() == pytest.approx(0.10)
    assert (prep.y_train == "no").mean() == pytest.approx(0.10)


def test_class_with_one_row_falls_back_to_a_plain_split():
    df = students(100)
    df["passed"] = ["yes"] * 99 + ["rare"]
    prep = prepare(df)
    assert not prep.stratified
    assert any("without balancing" in s.action for s in prep.steps)


# ---- output is ready for a model ----------------------------------------------
def test_output_has_no_gaps_and_is_all_numbers():
    df = students()
    df.loc[:9, "hours"] = np.nan
    df.loc[10:19, "city"] = np.nan
    prep = prepare(df)
    for part in (prep.X_train, prep.X_test):
        assert part.isna().sum().sum() == 0
        assert all(pd.api.types.is_numeric_dtype(t) for t in part.dtypes)


def test_categories_become_one_column_each():
    prep = prepare(students())
    assert {"city_Dhaka", "city_Chattogram", "city_Sylhet"} <= set(prep.feature_names)
    assert "city" not in prep.feature_names


def test_numbers_are_scaled_using_the_train_rows():
    prep = prepare(students(), drop_columns=["city"])
    assert prep.X_train["hours"].mean() == pytest.approx(0, abs=1e-9)
    assert prep.X_train["hours"].std(ddof=0) == pytest.approx(1)


def test_no_data_leakage_gaps_are_filled_with_the_train_median():
    """The fill value must come from the TRAIN rows only, never from the test rows."""
    df = students(100).drop(columns=["id", "city"])
    df["age"] = np.arange(100)               # different in every row, so the blank-hours rows stay distinct
    df["hours"] = np.random.default_rng(1).permutation(np.arange(100)) / 4   # all different, so no duplicate rows
    df.loc[[3, 17, 42], "hours"] = np.nan
    prep = prepare(df)
    assert prep.n_rows_used == 100          # nothing removed, so row labels still match the original table
    median_used = prep.preprocessor.named_transformers_["numbers"].named_steps["fill"].statistics_[0]
    train_median = df.loc[prep.X_train.index, "hours"].median()
    assert median_used == pytest.approx(train_median)


def test_unseen_category_in_new_data_does_not_crash():
    prep = prepare(students())
    new_rows = pd.DataFrame({"age": [20], "hours": [9.5], "city": ["Rajshahi"]})
    out = prep.preprocessor.transform(new_rows)
    assert out[["city_Dhaka", "city_Chattogram", "city_Sylhet"]].sum(axis=1).iloc[0] == 0


# ---- rows --------------------------------------------------------------------
def test_duplicate_rows_are_removed_before_the_split():
    df = students(120)
    df = pd.concat([df, df.head(10)], ignore_index=True)
    prep = prepare(df)
    assert prep.n_rows_in == 130
    assert prep.n_rows_used == 120
    assert any(s.action == "Removed duplicate rows" for s in prep.steps)


def test_rows_without_a_target_value_are_removed():
    df = students(120)
    df.loc[:4, "passed"] = np.nan
    prep = prepare(df)
    assert prep.n_rows_used == 115


def test_blank_text_counts_as_missing():
    df = students()
    df.loc[:5, "city"] = "   "
    prep = prepare(df)
    assert prep.X_train.isna().sum().sum() == 0
    assert any("blank" in s.action.lower() for s in prep.steps)


# ---- dropping columns -----------------------------------------------------------
def test_id_column_is_dropped_with_a_reason():
    prep = prepare(students())
    assert "id" in prep.dropped and "ID" in prep.dropped["id"]
    assert "id" not in prep.feature_names


def test_id_column_can_be_kept_on_request():
    prep = prepare(students(), keep_columns=["id"])
    assert "id" in prep.feature_names
    assert "id" not in prep.dropped


def test_id_is_found_even_when_duplicate_rows_repeat_its_values():
    """Repeated rows repeat their ID, so the ID is only recognisable after duplicates go."""
    df = students(120)
    df = pd.concat([df, df.head(10)], ignore_index=True)
    assert "id" in prepare(df).dropped


def test_constant_and_empty_columns_are_dropped():
    df = students()
    df["country"] = "Bangladesh"
    df["nothing"] = np.nan
    prep = prepare(df)
    assert "every value is the same" in prep.dropped["country"].lower()
    assert "empty" in prep.dropped["nothing"].lower()


def test_column_with_many_gaps_is_dropped_unless_kept():
    df = students(100)
    df["mostly_empty"] = np.where(np.arange(100) < 30, np.arange(100) / 2, np.nan)   # 70% missing, 30 different values
    assert "mostly_empty" in prepare(df).dropped
    kept = prepare(df, keep_columns=["mostly_empty"])
    assert "mostly_empty" in kept.feature_names


def test_free_text_column_is_dropped():
    df = students(100)
    df["comment"] = [f"This is a long sentence number {i} written by a student about the course" for i in range(100)]
    assert "Free text" in prepare(df).dropped["comment"]


def test_column_with_too_many_categories_is_dropped():
    df = students(300)
    df["code"] = [f"c{i % 60}" for i in range(300)]            # 60 different values
    assert "too many" in prepare(df).dropped["code"]


def test_user_can_force_a_column_to_be_dropped():
    prep = prepare(students(), drop_columns=["city"])
    assert prep.dropped["city"] == "You chose to drop it."
    assert not any(n.startswith("city_") for n in prep.feature_names)


def test_target_is_never_dropped():
    df = students(100)
    df["price"] = np.arange(100) * 7                           # unique whole numbers, ID-like
    prep = prepare(df, target="price", drop_columns=["price"])
    assert prep.task == REGRESSION
    assert "price" not in prep.dropped


# ---- converting wrong types -------------------------------------------------------
def test_numbers_stored_as_text_become_numbers():
    df = students()
    df["income"] = [f"{v:,}" for v in range(10_000, 10_000 + 120 * 1_000, 1_000)]
    prep = prepare(df)
    assert "income" in prep.feature_names
    assert prep.X_train["income"].notna().all()


def test_dates_become_year_and_month():
    df = students()
    df["joined"] = pd.date_range("2023-01-01", periods=120, freq="7D").strftime("%Y-%m-%d")
    prep = prepare(df)
    assert {"joined_year", "joined_month"} <= set(prep.feature_names)
    assert "joined" not in prep.feature_names


def test_true_false_text_becomes_numbers():
    df = students()
    df["internet"] = np.where(np.arange(120) % 3 == 0, "True", "False")
    prep = prepare(df)
    assert "internet" in prep.feature_names
    assert not any(n.startswith("internet_") for n in prep.feature_names)


def test_target_stored_as_text_numbers_becomes_regression():
    df = students(150)
    df["price"] = [f"{v:,}" for v in range(1_000, 1_000 + 150 * 100, 100)]
    prep = prepare(df, target="price")
    assert prep.task == REGRESSION


# ---- task type -----------------------------------------------------------------------
def test_regression_has_no_class_balance_or_baseline():
    df = students(150)
    df["price"] = np.linspace(100, 900, 150)
    prep = prepare(df, target="price")
    assert prep.task == REGRESSION
    assert prep.class_balance is None and prep.baseline_accuracy is None


def test_task_can_be_chosen_by_the_user():
    df = students(100)
    df["grade"] = np.tile([1, 2, 3, 4, 5], 20)
    assert prepare(df, target="grade").task == CLASSIFICATION
    assert prepare(df, target="grade", task=REGRESSION).task == REGRESSION


def test_regression_on_a_text_target_is_refused():
    with pytest.raises(PrepareError, match="holds text"):
        prepare(students(), task=REGRESSION)


def test_baseline_accuracy_known_answer():
    df = students(100)
    df["passed"] = ["yes"] * 70 + ["no"] * 30
    prep = prepare(df, test_size=0.2)
    assert prep.baseline_accuracy == pytest.approx(0.70)
    assert prep.class_balance["yes"] == pytest.approx(0.70)


# ---- clear errors -------------------------------------------------------------------------
def test_unknown_target_column():
    with pytest.raises(PrepareError, match="does not exist"):
        prepare(students(), target="nope")


@pytest.mark.parametrize("bad", [0.0, 0.01, 0.9])
def test_bad_test_size(bad):
    with pytest.raises(PrepareError, match="between"):
        prepare(students(), test_size=bad)


def test_target_with_one_value_is_refused():
    df = students()
    df["passed"] = "yes"
    with pytest.raises(PrepareError, match="only one value"):
        prepare(df)


def test_too_few_rows_is_refused():
    with pytest.raises(PrepareError, match="usable rows"):
        prepare(students(6))


def test_empty_target_is_refused():
    df = students()
    df["passed"] = np.nan
    with pytest.raises(PrepareError, match="empty"):
        prepare(df)


def test_date_target_is_refused():
    df = students()
    df["when"] = pd.date_range("2024-01-01", periods=120).strftime("%Y-%m-%d")
    with pytest.raises(PrepareError, match="dates"):
        prepare(df, target="when")


def test_no_usable_columns_left_is_refused():
    df = students()[["id", "passed"]]                          # only an ID besides the target
    with pytest.raises(PrepareError, match="No usable columns"):
        prepare(df)


# ---- the log and the tables ----------------------------------------------------------------
def test_log_and_dropped_tables_have_the_expected_columns():
    prep = prepare(students())
    assert list(prep.log_table().columns) == ["Step", "Where", "What happened"]
    assert list(prep.dropped_table().columns) == ["Column", "Why it was dropped"]
    assert len(prep.log_table()) == len(prep.steps)


# ---- the sample files ------------------------------------------------------------------------
def test_messy_sample_file_known_answers():
    df = load_csv(SAMPLE_DIR / "student_performance_messy.csv").df
    prep = prepare_data(df, "passed")
    assert prep.task == CLASSIFICATION and prep.stratified
    assert (prep.n_rows_in, prep.n_rows_used) == (312, 300)         # 12 duplicates removed
    assert (len(prep.X_train), len(prep.X_test)) == (240, 60)
    assert set(prep.dropped) == {"student_id", "country"}
    assert len(prep.feature_names) == 11
    assert {"enrollment_date_year", "enrollment_date_month", "family_income"} <= set(prep.feature_names)
    assert prep.X_train.isna().sum().sum() == 0 and prep.X_test.isna().sum().sum() == 0


def test_clean_sample_file_known_answers():
    df = load_csv(SAMPLE_DIR / "student_performance_clean.csv").df
    prep = prepare_data(df, "passed")
    assert prep.n_rows_used == 300
    assert set(prep.dropped) == {"student_id"}
    assert len(prep.feature_names) == 11
