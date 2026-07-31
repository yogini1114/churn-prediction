# Customer Churn Prediction Dashboard

A beginner-level end-to-end ML mini-project: read a CSV of customer records,
train a classifier to predict churn, and view predictions in a small
Streamlit web dashboard. Built to satisfy the attached SRS (v1.0, 29 July 2026).

## What's in this project

```
churn_dashboard/
  data/
    dataset.csv       # synthetic customer dataset (1,000 rows)
  generate_data.py     # (re)creates data/dataset.csv from scratch
  train_model.py        # cleans data, trains model, evaluates it, saves model.pkl
  model.pkl              # trained model + metrics (created by train_model.py)
  app.py                  # Streamlit dashboard
  requirements.txt
  README.md
```

## About the dataset

No real customer data is used. `generate_data.py` creates a synthetic,
Telco-style dataset with realistic relationships (e.g. month-to-month
contracts and short tenure churn more, two-year contracts churn less) so the
model has genuine signal to learn from, plus a small amount of injected
missing data for cleaning practice. Columns:

| Column | Description |
| --- | --- |
| `customer_id` | Unique customer identifier |
| `age` | Customer age |
| `tenure_months` | Months as a customer (0–72) |
| `contract_type` | Month-to-month / One year / Two year |
| `monthly_charges` | Monthly bill amount ($) |
| `internet_service` | DSL / Fiber optic / No |
| `tech_support` | Yes / No |
| `payment_method` | Electronic check / Mailed check / Bank transfer / Credit card |
| `churn` | Target label: Yes / No |

You can swap this file for a real public dataset (e.g. the well-known Telco
Churn CSV) as long as you keep the same column names, or adjust
`NUMERIC_FEATURES` / `CATEGORICAL_FEATURES` in `train_model.py` and `app.py`
to match your columns.

## Setup

1. **Create a virtual environment (recommended)**

   ```bash
   python3 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Generate the dataset (already included, but you can regenerate it)

```bash
python generate_data.py
```

### 2. Train the model

```bash
python train_model.py
```

This reads `data/dataset.csv`, cleans it, does an 80/20 train/test split,
trains a Logistic Regression classifier, prints accuracy/precision/recall and
a confusion matrix, and saves everything needed for the dashboard to
`model.pkl`. Training completes in a couple of seconds on a laptop.

Typical output on the included dataset: **~77% accuracy**.

### 3. Run the dashboard

```bash
streamlit run app.py
```

This opens a browser tab at `http://localhost:8501` with:

- A CSV upload box (or it falls back to the sample dataset if you don't upload one)
- A predictions table with a churn/no-churn call and probability per row, downloadable as CSV
- Two charts: predicted churn counts, and churn rate by contract type
- The model's accuracy/precision/recall and confusion matrix in the sidebar
- A form to predict a single customer by typing in their details

To try the upload feature with new data, you can feed it any CSV that has the
same columns as `data/dataset.csv` (minus the `churn` column, since that's what
you're predicting).

## Model details

- **Algorithm:** Logistic Regression (scikit-learn), chosen for simplicity and
  interpretability over more complex models — appropriate for a first ML project.
- **Preprocessing:** numeric features are standardized; categorical features
  are one-hot encoded. Both are wrapped in a single scikit-learn `Pipeline`
  along with the classifier, so `model.pkl` contains everything needed to go
  from raw input columns to a prediction.
- **Missing values:** numeric columns are filled with the median, categorical
  columns with the mode (most frequent value).

## What I learned (fill this in as the intern)

_A few sentences on what was new or challenging — e.g. working with
scikit-learn pipelines, thinking about data leakage between train/test sets,
or building a UI around a saved model — go here._

## Out of scope (per SRS)

No deep learning, no real-time/streaming data, no cloud deployment or
containerization, no authentication, and no real/sensitive customer data.
