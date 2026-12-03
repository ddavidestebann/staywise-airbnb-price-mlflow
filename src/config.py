"""Central configuration for the StayWise price-prediction project.

Values that depend on the user's AWS account are read from environment
variables (or a local `.env` file, which is git-ignored).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# ---- AWS S3 -----------------------------------------------------------------
S3_BUCKET = os.getenv("S3_BUCKET", "your-bucket-name")
S3_RAW_KEY = os.getenv("S3_RAW_KEY", "airbnb/raw_data/listings.csv")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

# Local copy of the raw file (used to upload to S3, or as an offline fallback)
LOCAL_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "AB_NYC_2019.csv"

# ---- MLflow -------------------------------------------------------------------
# A SQLite backend is required for the Model Registry.
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_LOCATION = (PROJECT_ROOT / "mlruns").as_uri()
EXPERIMENT_NAME = "staywise-airbnb-price-prediction"
REGISTERED_MODEL_NAME = "staywise-airbnb-price-model"
CHAMPION_ALIAS = "champion"

# ---- Modelling ----------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
