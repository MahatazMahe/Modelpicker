"""Remember every training run in a small SQLite database.

SQLite is a database stored in one ordinary file (runs.db), so nothing needs to be installed.
There are three tables:

  datasets : one row per file that was analysed (name, size, quality score, fingerprint)
  runs     : one row per training run (target, task, best model, scores, settings)
  results  : one row per model per run (its scores), linked to the run

The functions below are the only place in the project that talks to the database.
Every function takes the database path, so tests can use a temporary file.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from modelpicker.cleaner import PreparedData
from modelpicker.quality import QualityReport
from modelpicker.trainer import TrainingResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    fingerprint   TEXT NOT NULL UNIQUE,
    n_rows        INTEGER NOT NULL,
    n_cols        INTEGER NOT NULL,
    quality_score REAL NOT NULL,
    first_seen    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id       INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    created_at       TEXT NOT NULL,
    target           TEXT NOT NULL,
    task             TEXT NOT NULL,
    primary_metric   TEXT NOT NULL,
    n_train          INTEGER NOT NULL,
    n_test           INTEGER NOT NULL,
    best_model       TEXT NOT NULL,
    best_cv          REAL NOT NULL,
    best_test        REAL NOT NULL,
    baseline_test    REAL NOT NULL,
    beats_baseline   INTEGER NOT NULL,
    settings_json    TEXT NOT NULL,
    summary_json     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    model          TEXT NOT NULL,
    rank           INTEGER NOT NULL,
    is_baseline    INTEGER NOT NULL,
    cv_mean        REAL NOT NULL,
    cv_std         REAL NOT NULL,
    test_primary   REAL NOT NULL,
    test_secondary REAL NOT NULL,
    fit_seconds    REAL NOT NULL
);
"""


@contextmanager
def connect(db_path):
    """Open the database, create the tables if needed, and always close it again."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")      # so deleting a run also deletes its results
    conn.executescript(SCHEMA)
    try:
        with conn:                                # commit if all went well, roll back if not
            yield conn
    finally:
        conn.close()


def fingerprint(df: pd.DataFrame) -> str:
    """A short code that is the same for the same table and different for a changed one."""
    return hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest()[:16]


def save_run(
    db_path,
    dataset_name: str,
    df: pd.DataFrame,
    report: QualityReport,
    prepared: PreparedData,
    training: TrainingResult,
    summary: list[str],
    settings: dict,
) -> int:
    """Store one finished run and return its id."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connect(db_path) as conn:
        # The same file analysed twice is stored once; each run points at it.
        conn.execute(
            "INSERT OR IGNORE INTO datasets (name, fingerprint, n_rows, n_cols, quality_score, first_seen) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (dataset_name, fingerprint(df), report.n_rows, report.n_cols, report.score, now))
        dataset_id = conn.execute(
            "SELECT id FROM datasets WHERE fingerprint = ?", (fingerprint(df),)).fetchone()["id"]

        best, baseline = training.best, training.baseline
        run_id = conn.execute(
            "INSERT INTO runs (dataset_id, created_at, target, task, primary_metric, n_train, n_test, "
            "best_model, best_cv, best_test, baseline_test, beats_baseline, settings_json, summary_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (dataset_id, now, prepared.target, prepared.task, training.primary_metric,
             len(prepared.X_train), len(prepared.X_test), best.name, best.cv_mean, best.test_primary,
             baseline.test_primary, int(training.beats_baseline),
             json.dumps(settings), json.dumps(summary))).lastrowid

        conn.executemany(
            "INSERT INTO results (run_id, model, rank, is_baseline, cv_mean, cv_std, test_primary, "
            "test_secondary, fit_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id, r.name, rank, int(r.is_baseline), r.cv_mean, r.cv_std, r.test_primary,
              r.test_secondary, r.fit_seconds) for rank, r in enumerate(training.results, start=1)])
    return run_id


def list_runs(db_path) -> pd.DataFrame:
    """All runs, newest first, with the dataset name."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT runs.id AS run_id, runs.created_at, datasets.name AS dataset, runs.target, runs.task, "
            "runs.best_model, runs.primary_metric, runs.best_test, runs.baseline_test, runs.beats_baseline, "
            "datasets.quality_score "
            "FROM runs JOIN datasets ON datasets.id = runs.dataset_id "
            "ORDER BY runs.id DESC").fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=[
        "run_id", "created_at", "dataset", "target", "task", "best_model", "primary_metric",
        "best_test", "baseline_test", "beats_baseline", "quality_score"])


def get_run(db_path, run_id: int) -> dict | None:
    """One run as a dictionary (settings and summary decoded), or None if it does not exist."""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT runs.*, datasets.name AS dataset, datasets.n_rows, datasets.n_cols, "
            "datasets.quality_score FROM runs JOIN datasets ON datasets.id = runs.dataset_id "
            "WHERE runs.id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    run = dict(row)
    run["settings"] = json.loads(run.pop("settings_json"))
    run["summary"] = json.loads(run.pop("summary_json"))
    return run


def run_results(db_path, run_id: int) -> pd.DataFrame:
    """The leaderboard rows of one run, best first."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT rank, model, is_baseline, cv_mean, cv_std, test_primary, test_secondary, fit_seconds "
            "FROM results WHERE run_id = ? ORDER BY rank", (run_id,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=[
        "rank", "model", "is_baseline", "cv_mean", "cv_std", "test_primary", "test_secondary", "fit_seconds"])


def delete_run(db_path, run_id: int) -> bool:
    """Delete one run (and its results). Returns False if there was no such run."""
    with connect(db_path) as conn:
        return conn.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0


def clear_history(db_path) -> None:
    """Delete everything."""
    with connect(db_path) as conn:
        conn.execute("DELETE FROM runs")
        conn.execute("DELETE FROM datasets")
