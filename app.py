"""ModelPicker: the web interface (Streamlit).

Run it with:   streamlit run app.py

Milestone 1: upload a CSV and see a data quality report.
Milestone 2: choose the column to predict and prepare the data for a model.
Later milestones add model training and the results leaderboard.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from modelpicker.cleaner import AUTO, CLASSIFICATION, REGRESSION, PrepareError, prepare_data
from modelpicker.loader import DataLoadError, load_csv
from modelpicker.quality import check_quality

SAMPLE_DIR = Path(__file__).parent / "sample_data"

NO_TARGET = "(choose a column)"
TASK_CHOICES = {
    "Auto-detect": AUTO,
    "Classification (predict a category)": CLASSIFICATION,
    "Regression (predict a number)": REGRESSION,
}

st.set_page_config(page_title="ModelPicker", page_icon="🎯", layout="wide")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎯 ModelPicker")
st.caption("Upload a CSV, check your data, and find the best machine learning model. No code needed.")
progress_slot = st.empty()   # filled in again below once Step 2 is done
progress_slot.progress(1 / 5, text="Step 1 of 5: Upload and check your data")

# ---------------------------------------------------------------------------
# Sidebar: where does the data come from?
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Choose your data")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    samples = sorted(p.name for p in SAMPLE_DIR.glob("*.csv"))
    sample_name = st.selectbox("...or try a sample file", ["(none)"] + samples)

    st.divider()
    st.caption("ModelPicker v0.2: Milestone 2 (data preparation)")

# ---------------------------------------------------------------------------
# Load the data (an uploaded file wins over a sample file)
# ---------------------------------------------------------------------------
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

st.subheader(f"📄 {source_name}")
st.caption(f"{loaded.size_kb} KB · encoding: {loaded.encoding} · separator: {loaded.delimiter!r}")

# ---------------------------------------------------------------------------
# Summary cards
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{report.n_rows:,}")
c2.metric("Columns", report.n_cols)
c3.metric("Quality score", f"{report.score}/100", report.label, delta_color="off", delta_arrow="off")
c4.metric("Missing cells", f"{report.missing_cell_pct}%")
c5.metric("Duplicate rows", report.duplicate_rows)

# ---------------------------------------------------------------------------
# Detail tabs
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Step 2: prepare the data
# ---------------------------------------------------------------------------
st.divider()
st.header("Step 2: Prepare your data")
st.write("Choose the column you want to predict. ModelPicker cleans the data and keeps some rows "
         "back for testing, so a model can later be judged on rows it has never seen.")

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
progress_slot.progress(2 / 5, text="Step 2 of 5: Prepare your data")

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

st.caption("Next (Milestone 3): train several models on the training rows and compare them "
           "on the test rows.")
