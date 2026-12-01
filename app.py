"""ModelPicker: the web interface (Streamlit).

Run it with:   streamlit run app.py

Milestone 1 (this file): upload a CSV and see a data quality report.
Later milestones add cleaning, model training and the results leaderboard.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from modelpicker.loader import DataLoadError, load_csv
from modelpicker.quality import check_quality

SAMPLE_DIR = Path(__file__).parent / "sample_data"

st.set_page_config(page_title="ModelPicker", page_icon="🎯", layout="wide")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎯 ModelPicker")
st.caption("Upload a CSV, check your data, and find the best machine learning model. No code needed.")
st.progress(1 / 5, text="Step 1 of 5: Upload and check your data")

# ---------------------------------------------------------------------------
# Sidebar: where does the data come from?
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Choose your data")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    samples = sorted(p.name for p in SAMPLE_DIR.glob("*.csv"))
    sample_name = st.selectbox("...or try a sample file", ["(none)"] + samples)

    st.divider()
    st.caption("ModelPicker v0.1: Milestone 1 (data check)")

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
