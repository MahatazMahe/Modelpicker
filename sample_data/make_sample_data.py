"""Creates two sample CSV files for testing and demos.

Run it from the project folder:   python sample_data/make_sample_data.py

- student_performance_messy.csv : a deliberately messy file (missing values,
  duplicates, outliers, numbers stored as text, a constant column...).
  Good for showing off the quality checker.
- student_performance_clean.csv : the same kind of data, but tidy.

We use a fixed random seed, so the files are identical every time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent
rng = np.random.default_rng(42)


def make_students(n: int) -> pd.DataFrame:
    study_hours = np.clip(rng.normal(12, 5, n), 0, 40).round(1)
    attendance = np.clip(rng.normal(80, 12, n), 30, 100).round(1)
    prev_gpa = np.clip(rng.normal(3.0, 0.5, n), 1.5, 4.0).round(2)
    internet = rng.choice(["yes", "no"], n, p=[0.75, 0.25])
    # Passing depends on study hours, attendance and previous GPA (plus some luck)
    score = 0.08 * study_hours + 0.03 * attendance + 0.8 * prev_gpa + rng.normal(0, 0.5, n)
    passed = np.where(score > np.median(score), "yes", "no")
    return pd.DataFrame({
        "student_id": np.arange(1001, 1001 + n),
        "gender": rng.choice(["male", "female"], n),
        "age": rng.integers(18, 26, n),
        "study_hours_per_week": study_hours,
        "attendance_pct": attendance,
        "previous_gpa": prev_gpa,
        "internet_access": internet,
        "family_income": rng.integers(15, 120, n) * 1000,
        "enrollment_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D"),
        "passed": passed,
    })


# ---- clean file ------------------------------------------------------------
clean = make_students(300)
clean["enrollment_date"] = clean["enrollment_date"].dt.strftime("%Y-%m-%d")
clean.to_csv(OUT / "student_performance_clean.csv", index=False)

# ---- messy file ------------------------------------------------------------
messy = make_students(300)
messy["enrollment_date"] = messy["enrollment_date"].dt.strftime("%Y-%m-%d")
messy["country"] = "Bangladesh"                                   # constant column
messy["family_income"] = messy["family_income"].map("{:,}".format)  # "45,000" -> text

for col, share in [("attendance_pct", 0.30), ("previous_gpa", 0.12),
                   ("study_hours_per_week", 0.05), ("gender", 0.03)]:
    idx = rng.choice(messy.index, int(share * len(messy)), replace=False)
    messy[col] = messy[col].astype(object)
    messy.loc[idx, col] = np.nan

messy.loc[rng.choice(messy.index, 3, replace=False), "study_hours_per_week"] = [120, 95, 110]  # typos
messy.loc[rng.choice(messy.index, 4, replace=False), "internet_access"] = "   "  # blank text
messy = pd.concat([messy, messy.sample(12, random_state=1)], ignore_index=True)  # duplicates
messy.to_csv(OUT / "student_performance_messy.csv", index=False)

print("Created:", *(p.name for p in sorted(OUT.glob("*.csv"))))
