# ModelPicker

A no-code AutoML assistant for CSV data. You upload a file and pick the column you want to predict. ModelPicker checks the data, cleans it, trains several machine learning models, ranks them fairly against a "no learning" baseline, and explains the result in plain English. You can then download the best model or use it on new rows straight away.

Course project for CSE 466 (Python-Based Project Development).

![Data quality report](docs/screenshot.png)

![Preparing the data](docs/screenshot_prepare.png)

![Results and leaderboard](docs/screenshot_results.png)

![Run history](docs/screenshot_history.png)

## Why this project

A machine learning model is only as good as its data, and a score on its own can fool you. Many people have a CSV file but no ML experience. They never find out that their file has missing values, duplicate rows or numbers stored as text, and they cannot tell whether a model with "80% accuracy" is good or just guessing the most common answer.

ModelPicker deals with both problems. It looks at the data first and explains what is wrong. It then compares every model against a baseline that does no learning, keeps some rows back as a final exam, and says clearly when nothing beats the baseline.

## What it does

| Step | What you do | What ModelPicker does |
|---|---|---|
| 1. Check | Upload a CSV or pick a sample | Reads it safely, finds problems, gives a quality score from 0 to 100 and shows where each lost point came from |
| 2. Prepare | Choose the column to predict | Decides classification or regression, removes duplicates, drops useless columns (with a reason), fills gaps, encodes categories, scales numbers and splits the rows into train and test |
| 3. Train | Click one button | Trains four models plus a baseline, scores each with cross-validation on the train rows, then once on the test rows |
| 4. Results | Read, download, predict | Leaderboard, confusion matrix or actual-vs-predicted chart, which columns matter, a plain-English summary, a downloadable model and predictions for new files |
| History | Open the "Past runs" page | Every run is saved in SQLite, so runs can be reopened, compared and deleted |

Models: Logistic Regression, Decision Tree, K-Nearest Neighbors and Random Forest for classification. Linear Regression replaces Logistic Regression for regression. The baseline always guesses the most common class (or the average, for regression).

## How it works

```mermaid
flowchart LR
    A[CSV file] --> B["loader.py<br/>read the file safely"]
    B --> C["quality.py<br/>find problems, give a score"]
    C --> D["cleaner.py<br/>clean, encode, split train/test"]
    D --> E["trainer.py<br/>cross-validate and compare models"]
    E --> F["explain.py<br/>charts, importance, summary, saved model"]
    E --> G["history.py<br/>save the run in SQLite"]
    F --> H["app.py<br/>the Streamlit page"]
    G --> H
    C --> H
```

The logic lives in the `modelpicker/` package and the page lives in `app.py`. The page only calls the package functions and displays what they return. This keeps the logic testable without a browser.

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

The app opens in your browser. Pick `house_prices.csv` in the sidebar, choose `price_lakh` as the column to predict, then click **Prepare data** and **Train and compare models**.

### Use it from Python

```python
from modelpicker.loader import load_csv
from modelpicker.cleaner import prepare_data
from modelpicker.trainer import train_and_compare

df = load_csv("sample_data/house_prices.csv").df
prepared = prepare_data(df, target="price_lakh")
result = train_and_compare(prepared)

print(result.leaderboard())            # every model, best first
print(result.best.name)                # Linear Regression
print(result.beats_baseline)           # True
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open requirements file` | You are in the wrong folder. Run `cd Modelpicker` so that `app.py` is in the current folder. |
| PowerShell refuses to run `activate` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again. |
| `streamlit` is not recognised | The virtual environment is not active. Run the `activate` line again. |
| `Fatal error in launcher` after moving the project | A virtual environment cannot be moved. Delete `.venv` and create it again. |

## Sample data

Three synthetic datasets are included in `sample_data/`. They are made up, not real people or houses.

| File | Contents | Quality score | Good for showing |
|---|---|---|---|
| `student_performance_clean.csv` | 300 tidy rows | 95 | Classification on clean data |
| `student_performance_messy.csv` | 312 rows with missing values, 12 duplicates, outliers, numbers stored as text and a column that never changes | 68 | The quality checks and cleaning |
| `house_prices.csv` | 250 rows where the price really depends on area, rooms, age and city | 96 | Regression |

`python sample_data/make_sample_data.py` recreates all three files. The random seed is fixed, so the output is identical every time.

Typical results (test rows only):

| Dataset and target | Best model | Score | Baseline |
|---|---|---|---|
| Student messy, `passed` | Logistic Regression | 75.0% accuracy | 50.0% |
| Student clean, `passed` | Logistic Regression | 86.7% accuracy | 50.0% |
| House prices, `price_lakh` | Linear Regression | R² 0.970, average error 10.2 lakh | R² -0.04, average error 65.2 lakh |

Predicting `previous_gpa` in the messy student file is a useful counter-example: no model beats the baseline, because the other columns do not contain the answer. ModelPicker says so instead of crowning a winner.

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

This is a simple rule-based score. It is not a scientific measure. The multipliers were chosen by judgement and checked against the sample files. Every rule is in [`modelpicker/quality.py`](modelpicker/quality.py), and each one has a test.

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

Worked example with the messy sample file and target `passed`: 312 rows become 300 after the 12 duplicates are removed, 240 rows train and 60 test. `student_id` (an ID) and `country` (one value) are dropped, and 11 columns go to the model. A model that always guesses the most common answer would be right 50% of the time.

## How the models are compared

1. **Cross-validation on the train rows.** The train rows are cut into 5 parts. Each part takes a turn as a mini test while the model learns from the other four. The 5 scores are averaged.
2. **One final exam on the test rows.** Each model is fitted on all train rows and scored once on the test rows it has never seen.
3. **The winner is chosen by the cross-validation score, never by the test score.** If the test rows picked the winner, they would no longer be an honest exam.
4. **The baseline can lose, but never wins.** A model "beats the baseline" only if it is better on both the folds and the test rows.

Classification is ranked by accuracy and also reports F1. Regression is ranked by R² and also reports the mean absolute error (MAE). Results use a fixed random seed, so the same data always gives the same leaderboard.

**Which columns matter** uses permutation importance on the test rows: one column is shuffled, and the drop in score shows how much the model relied on it. The 0/1 columns made from one category column are shuffled together, so a column like `city` gets one number.

**Plain-English summary** is built from fixed sentence templates filled with the real numbers. No text is generated by an AI model, so every sentence can be traced to a number.

## Design decisions

- **Logic and page are separate.** Everything in `modelpicker/` knows nothing about Streamlit, so it can be tested directly and reused.
- **Rules instead of machine learning for the quality check.** Every point of the score can be explained and tested.
- **Friendly errors.** Bad input raises `DataLoadError`, `PrepareError` or `TrainError`, and the page turns each into a clear message instead of a crash.
- **Nothing depends on column names.** The checks look at the data itself, so they work on any CSV.
- **All thresholds are named constants** at the top of each module, so changing a rule means changing one number.
- **Split first, then learn the cleaning.** The cleaning is fitted on training rows only, which prevents data leakage. A test checks that the fill value really is the training median.
- **Every dropped column has a reason** that is shown on the page, so nothing disappears silently.
- **New rows follow the same path as training rows.** The saved model carries its cleaning recipe, and a test checks that predicting from raw rows gives exactly the same answers as the training-time path.
- **The history is one SQLite file.** No server and nothing to install. Every database function takes the file path, so tests use a temporary file.

## Tests

```powershell
python -m pytest
```

| File | Tests | Covers |
|---|---|---|
| `tests/test_loader.py` | 16 | Separators, encodings, empty and broken files, uploads that are read twice |
| `tests/test_quality.py` | 35 | Type detection, every issue rule, the score and its limits |
| `tests/test_cleaner.py` | 51 | Task detection, split sizes, no leakage, dropped columns, conversions, error cases |
| `tests/test_trainer.py` | 25 | Model sets, folds, scoring with hand-worked answers, the baseline rule, repeatable results |
| `tests/test_explain.py` | 19 | Confusion table, importance, summary text, saving, loading and predicting on new rows |
| `tests/test_history.py` | 14 | Saving and listing runs, round trips, cascade delete, clearing |
| `tests/test_app.py` | 14 | The whole page: every step, regression, the history page, deleting runs |

Each test builds a small table where the correct answer is known in advance and checks that the code finds it.

## Known limitations

- CSV files only. Excel files (`.xlsx`) are not supported yet.
- The whole file is loaded into memory, and files over 50 MB are rejected.
- Type detection uses a 90% rule. Unusual formats can be misjudged.
- Dates are detected by pattern only. The tool does not decide between day-first and month-first formats.
- The quality score is a heuristic, as explained above.
- The cleaning choices (median, most common value, one-hot, scaling) and the model settings are fixed defaults. There is no hyperparameter tuning.
- Cross-validation runs on rows that were already cleaned using all train rows. This can make cross-validation scores very slightly optimistic. The test score is the honest one.
- With few rows the test score is rough, and the page warns when fewer than 30 test rows were kept.
- Free-text columns are dropped. Text models are out of scope.
- Model files are Python pickle files. Only open model files that you made yourself.
- The history is local to one computer and is not meant for several users at once.

## Ideas for the future

- Excel files and larger files (chunked reading)
- Hyperparameter search for the best model
- Gradient boosting models
- Cleaning inside each cross-validation fold
- Text columns
- Deploying a demo on Streamlit Community Cloud

## Project structure

```
modelpicker/
├── app.py                     The Streamlit page (steps 1 to 4 and Past runs)
├── modelpicker/
│   ├── loader.py              Reads CSV files safely
│   ├── quality.py             Quality checks and score
│   ├── cleaner.py             Cleaning, encoding, train/test split, preparing new rows
│   ├── trainer.py             Trains and compares models
│   ├── explain.py             Charts data, importance, summary, saved model
│   └── history.py             SQLite run history
├── tests/                     One test file per module, plus the page tests
├── sample_data/
│   ├── make_sample_data.py    Recreates the sample files
│   ├── student_performance_clean.csv
│   ├── student_performance_messy.csv
│   └── house_prices.csv
├── docs/                      Screenshots used in this README
├── requirements.txt
└── pytest.ini
```

`runs.db` (the history) is created on first use and is not stored in Git.

## Tech stack

| Tool | Used for |
|---|---|
| Python | Everything |
| pandas, NumPy | Loading and analysing the data |
| scikit-learn | Cleaning pipeline, models, cross-validation, scoring |
| Streamlit | The web page |
| SQLite | Run history |
| joblib | Saving the trained model |
| pytest | Automated tests |

## Author

Mahataz Mahe. GitHub: [@MahatazMahe](https://github.com/MahatazMahe)
