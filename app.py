"""ModelPicker: the web interface (Streamlit).

Run it with:   streamlit run app.py

The page follows the steps a person would follow:
  1. upload a CSV and read the data quality report
  2. choose the column to predict and prepare the data
  3. train several models and compare them
  4. read the results, then download the model or use it on new rows
A second page, "Past runs", shows everything that was trained before.

This file only shows things. The real work lives in the modelpicker package.
"""

import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from modelpicker import __version__, history
from modelpicker.cleaner import AUTO, CLASSIFICATION, REGRESSION, PrepareError, prepare_data
from modelpicker.explain import (
    actual_vs_predicted,
    column_importance,
    confusion_table,
    export_model,
    make_bundle,
    plain_english_summary,
)
from modelpicker.loader import DataLoadError, load_csv
from modelpicker.quality import check_quality
from modelpicker.trainer import DEFAULT_CV_FOLDS, TrainError, train_and_compare

ROOT = Path(__file__).parent
SAMPLE_DIR = ROOT / "sample_data"
DB_PATH = Path(os.environ.get("MODELPICKER_DB", ROOT / "runs.db"))   # tests use a temporary file

NO_TARGET = "(choose a column)"
TASK_CHOICES = {
    "Auto-detect": AUTO,
    "Classification (predict a category)": CLASSIFICATION,
    "Regression (predict a number)": REGRESSION,
}
STEPS = 4

st.set_page_config(page_title="ModelPicker", page_icon="🎯", layout="wide")


def show_progress(slot, step: int, text: str) -> None:
    slot.progress(step / STEPS, text=f"Step {step} of {STEPS}: {text}")


def percent_or_number(value: float, task: str) -> str:
    return f"{value:.1%}" if task == CLASSIFICATION else f"{value:.3f}"


# ===========================================================================
# Page: past runs
# ===========================================================================
def show_history() -> None:
    st.header("Past runs")
    st.caption("Every time you train models, the result is saved here (in the file runs.db).")
    runs = history.list_runs(DB_PATH)
    if runs.empty:
        st.info("Nothing saved yet. Train some models on the **Analyze a dataset** page first.")
        return

    table = pd.DataFrame({
        "Run": runs["run_id"],
        "When (UTC)": runs["created_at"].str.replace("T", " ").str[:16],
        "Dataset": runs["dataset"],
        "Predicting": runs["target"],
        "Task": runs["task"].str.title(),
        "Best model": runs["best_model"],
        "Test score": [percent_or_number(v, t) for v, t in zip(runs["best_test"], runs["task"])],
        "Baseline": [percent_or_number(v, t) for v, t in zip(runs["baseline_test"], runs["task"])],
        "Beats baseline": runs["beats_baseline"].map({1: "Yes", 0: "No"}),
    })
    st.dataframe(table, width="stretch", hide_index=True)

    st.subheader("Look at one run")
    by_id = runs.set_index("run_id")
    chosen = st.selectbox(
        "Run", list(runs["run_id"]), key="history_run",
        format_func=lambda i: f"#{i}: {by_id.loc[i, 'dataset']} → {by_id.loc[i, 'target']}")
    details = history.get_run(DB_PATH, chosen)
    task = details["task"]

    a, b, c, d = st.columns(4)
    a.metric("Best model", details["best_model"])
    b.metric(f"Test {details['primary_metric']}", percent_or_number(details["best_test"], task))
    c.metric("Baseline", percent_or_number(details["baseline_test"], task))
    d.metric("Data quality score", f"{details['quality_score']:.0f}/100")

    for sentence in details["summary"]:
        st.markdown(f"- {sentence}")

    results = history.run_results(DB_PATH, chosen)
    st.dataframe(pd.DataFrame({
        "Rank": results["rank"], "Model": results["model"],
        f"Cross-val {details['primary_metric']}": results["cv_mean"].round(4),
        f"Test {details['primary_metric']}": results["test_primary"].round(4),
        "Fit time (s)": results["fit_seconds"].round(2)}), width="stretch", hide_index=True)

    with st.expander("Settings used"):
        st.json(details["settings"])

    left, right = st.columns(2)
    if left.button("Delete this run", key="delete_run"):
        history.delete_run(DB_PATH, chosen)
        st.rerun()
    with right:
        sure = st.checkbox("I am sure I want to delete everything", key="confirm_clear")
        if st.button("Delete all history", disabled=not sure, key="clear_all"):
            history.clear_history(DB_PATH)
            st.rerun()


# ===========================================================================
# Sidebar: which page, and where does the data come from?
# ===========================================================================
st.title("🎯 ModelPicker")
st.caption("Upload a CSV, check your data, and find the best machine learning model. No code needed.")

with st.sidebar:
    page = st.radio("Page", ["Analyze a dataset", "Past runs"], key="page")
    st.divider()
    uploaded = sample_name = None
    if page == "Analyze a dataset":
        st.header("Choose your data")
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
        samples = sorted(p.name for p in SAMPLE_DIR.glob("*.csv"))
        sample_name = st.selectbox("...or try a sample file", ["(none)"] + samples)
        st.divider()
    st.caption(f"ModelPicker v{__version__}")

if page == "Past runs":
    show_history()
    st.stop()

progress_slot = st.empty()
show_progress(progress_slot, 1, "Check your data")

# ===========================================================================
# Load the data (an uploaded file wins over a sample file)
# ===========================================================================
source = None
if uploaded is not None:
    source, source_name = uploaded, uploaded.name
elif sample_name != "(none)":
    source, source_name = SAMPLE_DIR / sample_name, sample_name

if source is None:
    st.info("👈 Upload a CSV file in the sidebar, or pick a sample file to see how it works.")
    st.stop()

try:
    loaded = load_csv(source)
except DataLoadError as err:
    st.error(f"Could not open **{source_name}**: {err}")
    st.stop()

df = loaded.df
report = check_quality(df)

# ===========================================================================
# Step 1: data quality report
# ===========================================================================
st.header("Step 1: Check your data")
st.subheader(f"📄 {source_name}")
st.caption(f"{loaded.size_kb} KB · encoding: {loaded.encoding} · separator: {loaded.delimiter!r}")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{report.n_rows:,}")
c2.metric("Columns", report.n_cols)
c3.metric("Quality score", f"{report.score}/100", report.label, delta_color="off", delta_arrow="off")
c4.metric("Missing cells", f"{report.missing_cell_pct}%")
c5.metric("Duplicate rows", report.duplicate_rows)

tab_data, tab_cols, tab_issues, tab_missing, tab_score = st.tabs(
    ["Data preview", "Columns", "Issues found", "Missing values", "Why this score?"]
)

with tab_data:
    st.dataframe(df.head(50), width="stretch")
    st.caption("Showing the first 50 rows.")

with tab_cols:
    st.dataframe(report.column_summary, width="stretch", hide_index=True)

with tab_issues:
    table = report.issues_table()
    if table.empty:
        st.success("No problems found. Your data looks clean.")
    else:
        counts = table["Severity"].value_counts()
        st.write(
            f"Found **{len(table)}** issue(s): "
            f"{counts.get('High', 0)} high, {counts.get('Medium', 0)} medium, {counts.get('Low', 0)} low."
        )
        st.dataframe(table, width="stretch", hide_index=True)

with tab_missing:
    missing = report.column_summary.set_index("Column")["Missing %"]
    if missing.sum() == 0:
        st.success("No missing values.")
    else:
        st.bar_chart(missing.sort_values(ascending=False), y_label="% missing", x_label="Column")

with tab_score:
    st.write("The score starts at **100**. Each problem below removes points (with a cap), "
             "so you can see exactly where the score comes from.")
    breakdown = pd.DataFrame(
        {"Problem": list(report.penalties.keys()), "Points removed": list(report.penalties.values())}
    )
    st.dataframe(breakdown, width="stretch", hide_index=True)
    st.write(f"**Final score: {report.score}/100 ({report.label})**")
    st.caption("This is a simple rule-based score, not a scientific measure. "
               "The rules are in modelpicker/quality.py.")

# ===========================================================================
# Step 2: prepare the data
# ===========================================================================
st.divider()
st.header("Step 2: Prepare your data")
st.write("Choose the column you want to predict. ModelPicker cleans the data and keeps some rows "
         "back for testing, so a model can be judged on rows it has never seen.")

columns = list(df.columns)
key = source_name   # a new file gets new widgets, so old choices are not carried over

left, middle, right = st.columns([2, 2, 1])
target = left.selectbox("Column to predict (the target)", [NO_TARGET] + columns, key=f"target_{key}")
task_label = middle.selectbox("Task type", list(TASK_CHOICES), key=f"task_{key}")
test_pct = right.slider("Rows kept for testing", 10, 40, 20, step=5, format="%d%%", key=f"test_{key}")

with st.expander("Advanced: choose columns to drop or keep"):
    drop_cols = st.multiselect("Always drop these columns", columns, key=f"drop_{key}")
    keep_cols = st.multiselect(
        "Keep these even if ModelPicker would drop them (ID-like, many missing values, many categories)",
        columns, key=f"keep_{key}")

if target == NO_TARGET:
    st.info("Pick the column you want to predict to continue.")
    st.stop()

settings = (source_name, loaded.size_kb, target, task_label, test_pct, tuple(drop_cols), tuple(keep_cols))

if st.button("Prepare data", type="primary", key=f"prepare_{key}"):
    st.session_state.pop("trained", None)      # new preparation, so old results no longer match
    try:
        prepared = prepare_data(
            df, target, task=TASK_CHOICES[task_label], test_size=test_pct / 100,
            keep_columns=keep_cols, drop_columns=drop_cols)
    except PrepareError as err:
        st.session_state.pop("prepared", None)
        st.error(str(err))
        st.stop()
    # Streamlit reruns the script on every click, so keep the result in session_state.
    st.session_state["prepared"] = {"settings": settings, "data": prepared}

state = st.session_state.get("prepared")
if state is None or state["settings"] != settings:
    if state is None:
        st.info("Click **Prepare data** to continue.")
    else:
        st.warning("You changed the settings. Click **Prepare data** again.")
    st.stop()

prepared = state["data"]
show_progress(progress_slot, 2, "Prepare your data")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Task", prepared.task.title())
m2.metric("Rows used", f"{prepared.n_rows_used} of {prepared.n_rows_in}")
m3.metric("Train rows", len(prepared.X_train))
m4.metric("Test rows", len(prepared.X_test))
m5.metric("Columns for the model", len(prepared.feature_names))

if prepared.baseline_accuracy is not None:
    majority = prepared.y_train.mode().iloc[0]
    st.info(f'A "model" that always guesses **{majority}** would be right '
            f"**{prepared.baseline_accuracy:.1%}** of the time. Every real model has to beat that.")

tab_log, tab_drop, tab_before, tab_target = st.tabs(
    ["What was done", "Dropped columns", "Before and after", "Target column"]
)

with tab_log:
    st.dataframe(prepared.log_table(), width="stretch", hide_index=True)

with tab_drop:
    if prepared.dropped:
        st.dataframe(prepared.dropped_table(), width="stretch", hide_index=True)
    else:
        st.success("No columns were dropped.")

with tab_before:
    st.write("**Before:** your file")
    st.dataframe(df.head(5), width="stretch")
    st.write("**After:** ready for a model (first rows of the training part)")
    st.dataframe(prepared.X_train.head(5).round(3), width="stretch")
    st.caption("Numbers are scaled to an average of 0, and every category became its own 0/1 column.")

with tab_target:
    if prepared.task == CLASSIFICATION:
        st.bar_chart(prepared.class_balance, y_label="share of rows", x_label=prepared.target)
    else:
        values = pd.concat([prepared.y_train, prepared.y_test])
        counts, edges = np.histogram(values, bins=20)
        labels = [f"{(a + b) / 2:.4g}" for a, b in zip(edges[:-1], edges[1:])]
        st.bar_chart(pd.DataFrame({"rows": counts}, index=labels), y_label="rows", x_label=prepared.target)

# ===========================================================================
# Step 3: train and compare models
# ===========================================================================
st.divider()
st.header("Step 3: Train and compare models")
st.write("ModelPicker trains four models and a baseline that does no learning. Each model is scored by "
         "cross-validation on the training rows, then once on the test rows.")

with st.expander("Advanced: cross-validation"):
    cv_folds = st.slider("Number of cross-validation folds", 3, 10, DEFAULT_CV_FOLDS, key=f"cv_{key}",
                         help="The training rows are cut into this many parts. Each part takes a turn as a mini test.")

train_settings = (settings, cv_folds)

if st.button("Train and compare models", type="primary", key=f"train_{key}"):
    try:
        with st.spinner("Training models. This usually takes a few seconds..."):
            training = train_and_compare(prepared, cv_folds=cv_folds)
            importance = column_importance(prepared, training)
            summary = plain_english_summary(prepared, training, importance)
            bundle = make_bundle(prepared, training)
            model_bytes = export_model(prepared, training)
    except TrainError as err:
        st.session_state.pop("trained", None)
        st.error(str(err))
        st.stop()

    run_id = None
    try:
        run_id = history.save_run(
            DB_PATH, source_name, df, report, prepared, training, summary,
            {"test_size": test_pct / 100, "task_choice": task_label, "dropped": drop_cols,
             "kept": keep_cols, "cv_folds": cv_folds})
    except sqlite3.Error as err:
        st.warning(f"The results could not be saved to the history ({err}).")

    st.session_state["trained"] = {
        "settings": train_settings, "training": training, "importance": importance,
        "summary": summary, "bundle": bundle, "model_bytes": model_bytes, "run_id": run_id}

done = st.session_state.get("trained")
if done is None or done["settings"] != train_settings:
    if done is None:
        st.info("Click **Train and compare models** to continue.")
    else:
        st.warning("You changed the settings. Click **Train and compare models** again.")
    st.stop()

training, importance, summary = done["training"], done["importance"], done["summary"]
show_progress(progress_slot, 4, "Your results")

# ===========================================================================
# Step 4: results
# ===========================================================================
st.divider()
st.header("Step 4: Your results")
primary = training.primary_metric
best, baseline = training.best, training.baseline
board = training.leaderboard()

if training.beats_baseline:
    st.success(f"**{best.name}** is the best model for predicting **{prepared.target}**.")
else:
    st.warning(f"No model clearly beats the baseline for **{prepared.target}**. "
               "The columns may not contain enough information. See the summary below.")

r1, r2, r3, r4 = st.columns(4)
r1.metric("Best model", best.name)
r2.metric(f"Test {primary}", percent_or_number(best.test_primary, prepared.task))
r3.metric("Baseline", percent_or_number(baseline.test_primary, prepared.task))
gain = best.test_primary - baseline.test_primary
r4.metric("Improvement", f"{gain * 100:+.1f} points" if prepared.task == CLASSIFICATION else f"{gain:+.3f}",
          delta_color="off", delta_arrow="off")
if done["run_id"] is not None:
    st.caption(f"Saved to your history as run #{done['run_id']}.")

tab_board, tab_how, tab_why, tab_words, tab_use = st.tabs(
    ["Leaderboard", "How good is it?", "What matters most", "In plain English", "Use the model"]
)

with tab_board:
    st.dataframe(board, width="stretch", hide_index=True)
    chart = board.set_index("Model")[[f"Cross-val {primary}", f"Test {primary}"]]
    st.bar_chart(chart, y_label=primary, x_label="Model", stack=False)   # side by side, not stacked
    st.caption(f"Models are ranked by their cross-validation {primary}, not by the test score, so the test rows "
               f"stay an honest final exam. Cross-validation used {training.cv_folds} folds.")
    st.download_button("Download the leaderboard (CSV)", board.to_csv(index=False).encode("utf-8"),
                       file_name="leaderboard.csv", mime="text/csv")

with tab_how:
    if prepared.task == CLASSIFICATION:
        st.write(f"What **{best.name}** said about the {len(prepared.y_test)} test rows. "
                 "Rows are the real answers, columns are its predictions. The diagonal is correct.")
        st.dataframe(confusion_table(prepared, training), width="stretch")
    else:
        st.write(f"Real values against **{best.name}**'s predictions for the {len(prepared.y_test)} test rows. "
                 "Points close to a diagonal line mean good predictions.")
        st.scatter_chart(actual_vs_predicted(prepared, training), x="Actual", y="Predicted")
        st.caption(f"Average error (MAE): {best.test_secondary:.4g}")

with tab_why:
    st.write("How much the score drops when one column is shuffled. A big drop means the model relies on it.")
    st.bar_chart(importance.set_index("Column")["Importance"], y_label=f"Drop in {primary}", x_label="Column")
    st.dataframe(importance.round(4), width="stretch", hide_index=True)
    st.caption("Zero or below means the model does not need that column. It shows what the model uses, "
               "not what causes the result.")

with tab_words:
    for sentence in summary:
        st.markdown(f"- {sentence}")

with tab_use:
    st.write("Download the trained model, or use it right now on a file with new rows.")
    st.download_button("Download the model (.joblib)", done["model_bytes"],
                       file_name=f"modelpicker_{prepared.target}.joblib", mime="application/octet-stream")
    st.caption("Only open model files that you made yourself. This kind of file can run code when opened.")

    new_file = st.file_uploader(
        f"Upload a CSV with new rows (it does not need the '{prepared.target}' column)",
        type=["csv"], key=f"new_rows_{key}")
    if new_file is not None:
        try:
            new_rows = load_csv(new_file).df
            predictions = done["bundle"].predict(new_rows)
        except (DataLoadError, PrepareError) as err:
            st.error(str(err))
        else:
            st.success(f"Predicted {len(predictions)} row(s).")
            st.dataframe(predictions.head(100), width="stretch", hide_index=True)
            st.download_button("Download the predictions (CSV)", predictions.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")
