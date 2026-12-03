# StayWise: Predicting Airbnb Listing Prices with MLflow and AWS S3

A reproducible machine-learning pipeline that predicts the **nightly price (USD)** of a vacation-rental listing. The raw data is stored in **AWS S3**, preprocessing and modelling are done with **scikit-learn**, and every experiment is tracked, compared and registered with **MLflow**.

---

## 1. Project overview

**Business context.** StayWise hosts set their own prices, and similar properties end up with very different rates. The business team wants a model that suggests a competitive nightly price for a *new* listing from its location, room type, host and review information.

**Objectives**

1. Retrieve the Airbnb listings dataset from AWS S3 (`boto3`).
2. Clean the data, engineer features and handle outliers.
3. Train and compare several regression models.
4. Track parameters, metrics and artifacts for every run in MLflow, then register the best model in the MLflow Model Registry.
5. Document the work in this repository.

**Dataset.** [New York City Airbnb Open Data 2019](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data): 48,895 listings × 16 columns (location, room type, price, minimum nights, reviews, host listing count, availability).

---

## 2. Repository structure

```
.
├── src/
│   ├── config.py          # Paths, S3 bucket/key, MLflow settings (reads .env)
│   ├── s3_utils.py        # boto3 helpers: create bucket, upload, read CSV from S3
│   ├── upload_to_s3.py    # Step 1: upload the raw CSV to S3
│   ├── data_loader.py     # Loads the raw data from S3 (or a local fallback)
│   ├── preprocessing.py   # Cleaning, outlier handling, feature engineering, ColumnTransformer
│   ├── eda.py             # Exploratory analysis -> reports/figures/
│   ├── train.py           # Trains 5 models, logs everything to MLflow, registers the best
│   └── predict.py         # Loads the @champion model from the registry and prices new listings
├── reports/
│   ├── figures/           # EDA charts
│   ├── eda_summary.json   # Cleaning report and summary statistics
│   └── model_comparison.csv
├── docs/screenshots/      # MLflow UI screenshots used below
├── data/raw/              # Local copy of the CSV (git-ignored, the source of truth is S3)
├── .env.example           # Template for AWS credentials and bucket name
├── requirements.txt
└── .gitignore             # Excludes data, mlruns/, mlflow.db, .env, venvs
```

### Workflow

```
 local CSV ──upload_to_s3.py──► s3://<bucket>/airbnb/raw_data/listings.csv
                                          │  boto3.get_object
                                          ▼
                                   data_loader.py
                                          │
                     preprocessing.py: clean_data() → engineer_features()
                                          │
           train.py: train/test split (80/20) → 5 models × 5-fold CV → test evaluation
                                          │
       MLflow (sqlite:///mlflow.db): params, metrics, plots, model + signature, dataset
                                          │
             best CV RMSE → Model Registry "staywise-airbnb-price-model" @champion
                                          │
                              predict.py loads models:/…@champion
```

---

## 3. Setup and execution

### 3.1 Install

```bash
git clone https://github.com/ddavidestebann/staywise-airbnb-price-mlflow.git
cd staywise-airbnb-price-mlflow
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 3.2 Configure AWS

1. In the AWS console, create an IAM user (or use an existing one) with S3 access and generate an **access key**.
2. Copy `.env.example` to `.env` and fill it in (or run `aws configure` instead):

```ini
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
S3_BUCKET=your-bucket-name
S3_RAW_KEY=airbnb/raw_data/listings.csv
```

`.env` is git-ignored, so credentials never reach GitHub.

### 3.3 Run the pipeline

```bash
# 1. Upload the raw dataset to S3 (put the Kaggle CSV in data/raw/AB_NYC_2019.csv first)
python src/upload_to_s3.py --create-bucket

# 2. Exploratory analysis (reads from S3)
python src/eda.py

# 3. Train, track and register models (reads from S3)
python src/train.py

# 4. Open the MLflow UI at http://127.0.0.1:5000
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Price new listings with the registered champion model
python src/predict.py
```

Without AWS access, add `--source local` to `eda.py` and `train.py` to read the local CSV instead.

---

## 4. Data cleaning and preprocessing

| Issue found                                                                 | Treatment                                                                                                            |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `last_review` / `reviews_per_month` missing for 10,052 listings (20.6%) | These listings have **no reviews**: `reviews_per_month` → 0, plus a `has_reviews` flag                    |
| `name` (16) / `host_name` (21) missing                                  | Filled with an empty string                                                                                          |
| 11 listings with price \$0                                                  | Removed (data errors; prices below \$10 are treated as invalid)                                                      |
| Prices up to \$10,000 (long right tail)                                     | 239 listings above **\$1,000** removed (0.5%): they are rare luxury/event listings that dominate squared error |
| `minimum_nights` up to 1,250                                              | Capped at 365                                                                                                        |
| Skewed price                                                                | Model trained on `log1p(price)` with `TransformedTargetRegressor`; predictions and metrics are in dollars        |
| Identifiers (`id`, `host_id`, `host_name`)                            | Dropped, since they carry no generalizable signal                                                                    |

**Engineered features**

- `dist_times_square_km`: haversine distance to Times Square, a proxy for centrality.
- `days_since_last_review`, `has_reviews`, `is_inactive` (`availability_365 == 0`), `multi_listing_host`.
- Title features from `name`: `name_length`, `name_word_count` and keyword flags (`luxury`, `spacious`, `cozy`, `studio`, `view`, `private`, `shared`), used as a proxy for amenities.

**sklearn `ColumnTransformer`** (fitted on the training split only, so there is no leakage):
median imputation → `log1p` → scaling for skewed counts; median imputation → scaling for other numeric features; one-hot encoding for `neighbourhood_group`, `neighbourhood` (rare neighbourhoods with fewer than 20 listings are grouped) and `room_type`.

Clean dataset: **48,645 rows** (0.51% removed), 24 input features → 151 model features after encoding.

<p align="center">
  <img src="reports/figures/02_price_distribution.png" width="85%"><br>
  <img src="reports/figures/03_price_by_borough_room.png" width="85%">
</p>

---

## 5. Models and results

Five regressors share the same preprocessing pipeline. **Model selection uses 5-fold cross-validated RMSE on the training split**; the 20% test split is used only for the final, unbiased evaluation.

| Model                            |            CV RMSE (\$) |  Test RMSE (\$) | Test MAE (\$) | Test median AE (\$) |        Test R² |
| -------------------------------- | ----------------------: | --------------: | ------------: | ------------------: | --------------: |
| **HistGradientBoosting**  | **85.17 ± 2.37** | **84.36** |         43.48 |               21.88 | **0.490** |
| Random Forest                    |           85.73 ± 2.32 |           84.57 |         43.39 |               21.63 |           0.487 |
| Gradient Boosting                |           86.37 ± 2.15 |           86.02 |         44.31 |               22.53 |           0.470 |
| Linear Regression                |           90.68 ± 2.36 |           90.42 |         46.97 |               23.93 |           0.414 |
| Ridge (α = 10)                  |           90.74 ± 2.36 |           90.50 |         46.97 |               24.00 |           0.413 |

The full table is in [`reports/model_comparison.csv`](reports/model_comparison.csv).

### What is logged in MLflow for every run

- **Parameters:** model hyperparameters (`hp_*`), split and CV settings, outlier thresholds, row and feature counts.
- **Metrics:** `cv_rmse_mean/std`; `train_*` and `test_*` RMSE, MAE, median AE, R², RMSE on the log scale; fit and CV time.
- **Artifacts:** predicted-vs-actual and residual plots, permutation feature importance (CSV + PNG), cleaning report, and the full sklearn pipeline as an MLflow model with signature and input example.
- **Dataset:** the clean training data logged with `mlflow.log_input`, with its S3 URI as the source.
- **Tags:** model class, data source, target transform.

The run with the lowest CV RMSE is registered as **`staywise-airbnb-price-model`** with the alias **`@champion`**, a description and tags. `predict.py` loads it by alias, so promoting a new version needs no code change.

---

## 6. Screenshots

**Raw dataset stored in AWS S3** (`s3://demo-bucket-david-2026/airbnb/raw_data/listings.csv`)
![S3 bucket](docs/screenshots/00_s3_bucket.png)

**Pipeline execution (terminal)**

EDA reading the raw data directly from S3:
![EDA from S3](docs/screenshots/terminal_01_eda_from_s3.png)

Training the 5 models, then registering the best one as `@champion`:
![Training](docs/screenshots/terminal_02_train_models.png)

Predicting new listings with the champion model loaded from the registry:
![Prediction](docs/screenshots/terminal_03_predict_champion.png)

**Experiment runs**
![Experiment runs](docs/screenshots/01_experiment_runs.png)

**Run comparison (metrics)**
![Run comparison](docs/screenshots/02_compare_runs.png)

**Best run: metrics and artifacts**
![Run details](docs/screenshots/03_run_artifacts.png)

**Best run: overview of logged metrics**
![Run overview](docs/screenshots/03b_run_overview.png)

**Model Registry**
![Model registry](docs/screenshots/04_model_registry.png)

---

## 7. Key insights and observations

1. **Room type and location drive price.** Entire homes have a median price of \$160 versus \$70 for private rooms and \$45 for shared rooms. Manhattan's median (\$149) is about 1.7× Brooklyn's (\$90) and more than 2× the Bronx (\$65). Distance to Times Square has the strongest numeric correlation with log price (r = −0.40). In the champion model's permutation importance, shuffling `room_type` raises test RMSE by about \$27, compared with about \$10 for `dist_times_square_km`, about \$9 for `longitude` and about \$8 for `availability_365`.
2. **Non-linear models win, but not by a lot.** Tree ensembles reduce RMSE by about \$6 (−7%) and raise R² from 0.41 to 0.49 compared with linear models. Price depends on location × room-type interactions that a linear model cannot capture.
3. **HistGradientBoosting is the best trade-off.** It has the best CV and test RMSE, trains in about 9 s (Gradient Boosting takes about 49 s), and overfits much less than Random Forest (train RMSE \$78 vs \$61, with a similar test RMSE).
4. **Typical error is about \$22.** The median absolute error is about \$22, but RMSE is about \$84 because a minority of expensive listings carry large errors. The model is reliable for typical listings and less precise for high-end ones.
5. **The ceiling is the data, not the model.** An R² of about 0.5 shows that much of the price variation comes from information this dataset does not have: amenities, size, number of bedrooms, photos, seasonality. Title keywords help slightly (`luxury`, `view` push the price up; `private`, `cozy`, `shared` push it down), but adding the real amenities and bedroom/bathroom counts from the full listings feed would give the biggest improvement.
6. **Note for new listings.** Review-based features are 0 for a brand-new listing. The model handles this through `has_reviews`, but those predictions rely mostly on location and room type.

---

## 8. Tech stack

Python 3 · pandas · NumPy · scikit-learn · MLflow 3 (tracking + Model Registry, SQLite backend) · boto3 / AWS S3 · matplotlib · seaborn
