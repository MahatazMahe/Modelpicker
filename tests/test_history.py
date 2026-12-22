"""Tests for modelpicker/history.py: the SQLite run history."""

import sqlite3
from pathlib import Path

import pytest

from modelpicker import history
from modelpicker.cleaner import prepare_data
from modelpicker.explain import plain_english_summary
from modelpicker.loader import load_csv
from modelpicker.quality import check_quality
from modelpicker.trainer import train_and_compare

SAMPLE_DIR = Path(__file__).parent.parent / "sample_data"


@pytest.fixture(scope="module")
def run():
    df = load_csv(SAMPLE_DIR / "student_performance_clean.csv").df
    prepared = prepare_data(df, "passed")
    training = train_and_compare(prepared)
    return df, check_quality(df), prepared, training, plain_english_summary(prepared, training)


@pytest.fixture()
def db(tmp_path):
    return tmp_path / "runs.db"


def save(db, run, name="students.csv", settings=None):
    df, report, prepared, training, summary = run
    return history.save_run(db, name, df, report, prepared, training, summary, settings or {"test_size": 0.2})


def test_empty_history_has_the_right_columns(db):
    runs = history.list_runs(db)
    assert runs.empty
    assert "best_model" in runs.columns


def test_database_file_and_folder_are_created(tmp_path, run):
    db = tmp_path / "new_folder" / "runs.db"
    save(db, run)
    assert db.exists()


def test_save_and_list_a_run(db, run):
    run_id = save(db, run)
    runs = history.list_runs(db)
    assert list(runs["run_id"]) == [run_id]
    row = runs.iloc[0]
    _, report, prepared, training, _ = run
    assert row["dataset"] == "students.csv"
    assert row["target"] == "passed"
    assert row["task"] == "classification"
    assert row["best_model"] == training.best.name
    assert row["best_test"] == pytest.approx(training.best.test_primary)
    assert row["quality_score"] == report.score
    assert row["beats_baseline"] == 1


def test_run_details_round_trip(db, run):
    run_id = save(db, run, settings={"test_size": 0.3, "drop": ["x"]})
    details = history.get_run(db, run_id)
    _, _, prepared, training, summary = run
    assert details["settings"] == {"test_size": 0.3, "drop": ["x"]}
    assert details["summary"] == summary
    assert details["n_train"] == len(prepared.X_train)
    assert details["n_test"] == len(prepared.X_test)


def test_every_model_result_is_stored_in_rank_order(db, run):
    run_id = save(db, run)
    results = history.run_results(db, run_id)
    _, _, _, training, _ = run
    assert list(results["model"]) == [r.name for r in training.results]
    assert list(results["rank"]) == [1, 2, 3, 4, 5]
    assert results["is_baseline"].sum() == 1
    assert results["cv_mean"].iloc[0] == pytest.approx(training.results[0].cv_mean)


def test_newest_run_comes_first(db, run):
    first, second = save(db, run), save(db, run)
    assert list(history.list_runs(db)["run_id"]) == [second, first]


def test_same_file_twice_is_one_dataset_with_two_runs(db, run):
    save(db, run), save(db, run)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2
    conn.close()


def test_a_changed_file_is_a_new_dataset(db, run):
    df, report, prepared, training, summary = run
    save(db, run)
    changed = df.copy()
    changed.loc[0, "age"] = 99
    history.save_run(db, "students.csv", changed, report, prepared, training, summary, {})
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 2
    conn.close()


def test_fingerprint_is_stable_and_sensitive(run):
    df = run[0]
    assert history.fingerprint(df) == history.fingerprint(df.copy())
    changed = df.copy()
    changed.iloc[0, 1] = "different"
    assert history.fingerprint(changed) != history.fingerprint(df)


def test_delete_run_removes_its_results_too(db, run):
    keep, drop = save(db, run), save(db, run)
    assert history.delete_run(db, drop) is True
    assert list(history.list_runs(db)["run_id"]) == [keep]
    assert history.run_results(db, drop).empty          # cascade delete
    assert history.get_run(db, drop) is None


def test_deleting_a_missing_run_returns_false(db):
    assert history.delete_run(db, 123) is False


def test_get_run_for_unknown_id_is_none(db):
    assert history.get_run(db, 1) is None


def test_clear_history_empties_everything(db, run):
    save(db, run), save(db, run)
    history.clear_history(db)
    assert history.list_runs(db).empty
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0
    conn.close()


def test_history_survives_reopening_the_database(db, run):
    run_id = save(db, run)
    assert list(history.list_runs(db)["run_id"]) == [run_id]    # a fresh connection sees it
