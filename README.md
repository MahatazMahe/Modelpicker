# ModelPicker

A no-code AutoML assistant for CSV data. You upload a file, pick the column you want to predict, and ModelPicker checks your data, trains several machine learning models, and tells you which one works best in plain English.

Course project for CSE 466 (Python-Based Project Development).

> **Status: Milestones 1 and 2 of 5 are finished (about 45%).** The app checks the data, then cleans it and splits it into training and test rows, covered by 107 automated tests. Model training comes next. See the [roadmap](#roadmap).

![ModelPicker data quality report](docs/screenshot.png)

![ModelPicker data preparation](docs/screenshot_step2.png)

## Why this project

A machine learning model is only as good as its data. Many people have a CSV file but no experience with ML, and they never find out that their file has missing values, duplicate rows or numbers stored as text. ModelPicker looks at the data first, explains what is wrong in plain language, and gives it a score from 0 to 100. Once the data is checked, ModelPicker cleans it and keeps some rows back for testing, so later milestones can train a model and judge it fairly.

## What works today (Milestones 1 and 2)

| Feature | Details |
|---|---|
| Safe CSV loading | Detects the separator (comma, semicolon, tab, pipe), reads UTF-8 and Latin-1 files, and shows a clear message for empty or broken files |
| Column type detection | numeric, boolean, categorical, free text, plus numbers and dates that are stored as text |
| Data quality report | Missing values (blank text counts too), duplicate rows, constant and empty columns, outliers, ID-like columns, very small datasets |
| Quality score | 0 to 100, with a table that shows exactly where each point was lost |
| Web page | Upload a file or pick a sample, then browse the preview, columns, issues and charts |
| Choose the target | Pick the column to predict. ModelPicker decides classification (a category) or regression (a number), and you can override it |
| Cleaning | Removes duplicate rows and rows without a target, drops useless columns with a reason, fills gaps (median for numbers, most common value for categories), turns categories into numbers (one-hot) and scales numbers |
| Fair train/test split | 80% of the rows train, 20% are kept back. Stratified when possible, with a fixed random seed. Cleaning is learned from the training rows only, so no test information leaks in |
| Cleaning log | The page lists every step, every dropped column with its reason, a before-and-after view, and the accuracy of a model that always guesses the most common class |
| Tests | 107 pytest tests, including ones that open the whole page |

## How it works

```mermaid
flowchart LR
    A[CSV file] --> B["loader.py<br/>read the file safely"]
    B --> C["quality.py<br/>find problems, give a score"]
    C --> D["app.py<br/>show the report"]
    D --> E["cleaner.py<br/>clean, encode, split train/test"]
    E -.-> F["Milestone 3<br/>train and compare models"]
    F -.-> G["Milestone 4<br/>charts and explanation"]
    G -.-> H["Milestone 5<br/>save run history"]
    classDef done fill:#d1fae5,stroke:#059669,color:#064e3b
    classDef next fill:#f3f4f6,stroke:#9ca3af,color:#374151,stroke-dasharray: 4 3
    class A,B,C,D,E done
    class F,G,H next
```

The logic lives in the `modelpicker/` package and the page lives in `app.py`. The page only calls three functions, `load_csv()`, `check_quality()` and `prepare_data()`, and displays what they return. This keeps the logic testable without a browser.

## Quick start

You need Python 3.10 or newer. The tests pass on both pandas 2.2 and pandas 3.

```powershell
git clone https://github.com/MahatazMahe/Modelpicker.git
cd Modelpicker

python -m venv .venv
.venv\Scripts\activate          # Mac / Linux: source .venv/bin/activate

python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. Choose a sample file in the sidebar to see a report straight away.

### Use the checker from Python

```python
from modelpicker.loader import load_csv
from modelpicker.quality import check_quality

report = check_quality(load_csv("sample_data/student_performance_messy.csv").df)
print(report.score, report.label)      # 68 Fair
print(report.issues_table().head())    # the most serious problems first
```

```python
from modelpicker.cleaner import prepare_data

prep = prepare_data(load_csv("sample_data/student_performance_messy.csv").df, target="passed")
print(prep.task, len(prep.X_train), len(prep.X_test))   # classification 240 60
print(prep.log_table())                                  # what was done, step by step
print(prep.dropped_table())                              # which columns were dropped, and why
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open requirements file` | You are in the wrong folder. Run `cd Modelpicker` so that `app.py` is in the current folder. |
| PowerShell refuses to run `activate` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again. |
| `streamlit` is not recognised | The virtual environment is not active. Run the `activate` line again. |

## Sample data

Two synthetic student datasets are included in `sample_data/`. They are made up, not real people.

| File | Contents | Score |
|---|---|---|
| `student_performance_clean.csv` | 300 tidy rows | 95 |
| `student_performance_messy.csv` | 312 rows with missing values, 12 duplicate rows, outliers, numbers stored as text and a column that never changes | 68 |

`python sample_data/make_sample_data.py` recreates both files. The random seed is fixed, so the output is identical every time.

## How the quality score works

The score starts at 100. Each kind of problem removes points, up to a cap, so no single problem can wipe out the whole score.

| Problem | Points removed | Cap |
|---|---|---|
| Missing cells | 3 points for every 1% of cells missing | 35 |
| Duplicate rows | 2 points for every 1% of rows duplicated | 15 |
| Empty or constant columns | 5 per column | 15 |
| Numbers or dates stored as text | 2 per column | 10 |
| Outliers | 10 × (numeric columns with outliers ÷ all numeric columns) | 10 |
| Small dataset | 10 if under 50 rows, 5 if under 200 | 10 |

A score of 85 or more is rated Good, 65 to 84 Fair, and below 65 Needs work.

Worked example with the messy sample file:

| Problem | Calculation | Points removed |
|---|---|---|
| Missing cells | 4.6% × 3 | 13.8 |
| Duplicate rows | 12 of 312 rows (3.8%) × 2 | 7.7 |
| Constant column (`country`) | 1 × 5 | 5.0 |
| Stored as text (`family_income`, `enrollment_date`) | 2 × 2 | 4.0 |
| Outliers | 1 of 5 numeric columns has them, so 10 × 1/5 | 2.0 |
| Total | | 32.5 |

100 − 32.5 = 67.5, which rounds to **68 (Fair)**.

Outliers use the IQR rule: a value is flagged if it lies more than 1.5 × IQR below the first quartile or above the third quartile.

This is a simple rule-based score. It is not a scientific measure. The multipliers were chosen by judgement and checked against the two sample files. Every rule is in [`modelpicker/quality.py`](modelpicker/quality.py), and each one has a test.

## How the data preparation works

| Order | Step | Why |
|---|---|---|
| 1 | Treat blank text as missing | `"   "` is not a real value |
| 2 | Drop rows with no target; remove duplicate rows | Nothing can be learned from them, and duplicates would end up in both train and test |
| 3 | Decide classification or regression | Text or true/false target, or a number with few whole values, means classification |
| 4 | Drop columns that cannot help, and say why | Empty, constant, free text, ID-like, over 50% missing, over 50 categories |
| 5 | Convert text numbers, dates and true/false | Dates become `_year` and `_month` columns |
| 6 | **Split into train and test** | This happens before any statistics are calculated |
| 7 | Fit the cleaning on the training rows only | Medians, categories and scaling come from training data, then are applied to the test rows. Using test rows here would be data leakage |

Worked example with the messy sample file and target `passed`: 312 rows become 300 after the 12 duplicates are removed, 240 rows train and 60 test. `student_id` (an ID) and `country` (one value) are dropped, and 11 columns go to the model. A model that always guesses the most common answer would be right 50% of the time, which is the number a real model must beat in Milestone 3.

## Design decisions

- **Logic and page are separate.** `loader.py` and `quality.py` know nothing about Streamlit, so they can be tested directly and reused.
- **Rules instead of machine learning for the quality check.** Every point of the score can be explained and tested.
- **Friendly errors.** A bad file raises `DataLoadError`, and the page turns it into a clear message instead of a crash.
- **Nothing depends on column names.** The checks look at the data itself, so they work on any CSV.
- **All thresholds are named constants** at the top of `quality.py` and `cleaner.py`, so changing a rule means changing one number.
- **Split first, then learn the cleaning.** The cleaning pipeline is fitted on training rows only, which prevents data leakage. A test checks that the fill value really is the training median.
- **Every dropped column has a reason** that is shown on the page, so nothing disappears silently.

## Tests

```powershell
python -m pytest
```

| File | Tests | Covers |
|---|---|---|
| `tests/test_loader.py` | 16 | Separators, encodings, empty and broken files, uploads that are read twice |
| `tests/test_quality.py` | 35 | Type detection, every issue rule, the score and its limits |
| `tests/test_cleaner.py` | 51 | Classification vs regression, split sizes, no leakage, dropped columns, conversions, error cases, both sample files |
| `tests/test_app.py` | 5 | The page starts, shows the report, and runs Step 2 including the "settings changed" warning |

Each test builds a small table where the correct answer is known in advance and checks that the code finds it.

## Known limitations

- CSV files only. Excel files (`.xlsx`) are not supported yet.
- The whole file is loaded into memory, and files over 50 MB are rejected.
- Type detection uses a 90% rule. Unusual formats can be misjudged.
- Dates are detected by pattern only. The tool does not decide between day-first and month-first formats.
- The quality score is a heuristic, as explained above.
- The cleaning choices (median, most common value, one-hot, scaling) are fixed defaults. The user can only choose which columns to drop or keep.
- No models are trained yet.

## Roadmap

| Milestone | Share | What it adds | Done when |
|---|---|---|---|
| 1. Check the data | 25% | CSV loader, quality report, score, page, tests | Finished |
| 2. Prepare the data | 20% | Choose the target column, detect classification or regression, fill gaps, encode categories, scale numbers, drop useless columns | Finished. The cleaned table has no gaps and the cleaning steps are listed on screen |
| 3. Train and compare models | 25% | Several models trained with cross-validation, a baseline to beat, a leaderboard | A leaderboard ranks the models and the best one clearly beats the baseline |
| 4. Explain the results | 15% | Confusion matrix or actual-vs-predicted chart, feature importance, a plain-English summary, download of the best model | A user can read why the best model won and download it |
| 5. History and polish | 15% | SQLite run history, error handling, demo data, final report | Past runs can be compared and the app is ready to demo |

Planned new modules: `trainer.py` (Milestone 3), `explain.py` (Milestone 4) and `history.py` (Milestone 5).

- [x] Milestone 1: check the data
- [x] Milestone 2: prepare the data
- [ ] Milestone 3: train and compare models
- [ ] Milestone 4: explain the results
- [ ] Milestone 5: history and polish

## Project structure

```
modelpicker/
├── app.py                     Streamlit page
├── modelpicker/
│   ├── loader.py              Reads CSV files safely
│   ├── quality.py             Quality checks and score
│   └── cleaner.py             Cleaning, encoding and train/test split
├── tests/
│   ├── test_loader.py
│   ├── test_quality.py
│   ├── test_cleaner.py
│   └── test_app.py
├── sample_data/
│   ├── make_sample_data.py    Recreates the two sample files
│   ├── student_performance_clean.csv
│   └── student_performance_messy.csv
├── docs/screenshot.png        Step 1 page
├── docs/screenshot_step2.png  Step 2 page
├── requirements.txt
└── pytest.ini
```

## Tech stack

| Tool | Used for |
|---|---|
| Python | Everything |
| pandas, NumPy | Loading and analysing the data |
| Streamlit | The web page |
| pytest | Automated tests |
| scikit-learn | Cleaning pipeline (Milestone 2) and models (Milestone 3) |
| SQLite | Run history (Milestone 5) |

## Author

Mahataz Mahe. GitHub: [@MahatazMahe](https://github.com/MahatazMahe)
