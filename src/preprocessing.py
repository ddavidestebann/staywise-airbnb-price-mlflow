"""Data cleaning, outlier handling and feature engineering.

The flow is:
    raw df --clean_data()--> clean df --engineer_features()--> X (features), y (price)
    X --build_preprocessor() (inside the sklearn Pipeline)--> model matrix

Cleaning and feature engineering are row-wise, fixed rules (no statistics
learned from the data), so they cannot leak test information. Everything that
*is* learned (imputation medians, scaling, one-hot categories) lives in the
sklearn ColumnTransformer and is fitted on the training split only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "price"

# Business scope: nightly prices outside this range are treated as outliers
# ($0 listings are data errors; > $1,000 are luxury/event listings with very
# few examples, which dominate squared-error metrics).
PRICE_MIN = 10
PRICE_MAX = 1000
MIN_NIGHTS_CAP = 365          # 1,250-night minimums are not real nightly rentals

# Last review date in the 2019 snapshot; "days since last review" is measured
# from here so new listings at inference time use the same reference.
SNAPSHOT_DATE = pd.Timestamp("2019-07-08")

# Landmark used for a distance feature (Times Square, Manhattan)
TIMES_SQUARE = (40.7580, -73.9855)

NAME_KEYWORDS = {
    "kw_luxury": r"luxur|penthouse|deluxe|upscale",
    "kw_spacious": r"spacious|large|huge|big",
    "kw_cozy": r"cozy|cosy|small|tiny",
    "kw_studio": r"studio",
    "kw_view": r"view|skyline|rooftop|terrace|balcony",
    "kw_private": r"private",
    "kw_shared": r"shared|hostel|bunk",
}

LOG_FEATURES = [
    "minimum_nights", "number_of_reviews", "reviews_per_month",
    "calculated_host_listings_count", "days_since_last_review",
]
NUMERIC_FEATURES = [
    "latitude", "longitude", "availability_365",
    "dist_times_square_km", "name_length", "name_word_count",
]
CATEGORICAL_FEATURES = ["neighbourhood_group", "neighbourhood", "room_type"]
BINARY_FEATURES = ["has_reviews", "is_inactive", "multi_listing_host",
                   *NAME_KEYWORDS.keys()]
FEATURES = LOG_FEATURES + NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove duplicates/invalid rows and handle missing values and outliers."""
    report = {"rows_raw": len(df)}
    df = df.copy()

    df = df.drop_duplicates(subset="id")
    report["rows_after_dedup"] = len(df)

    df = df.dropna(subset=[TARGET, "latitude", "longitude", "room_type"])

    # Missing values
    report["missing_before"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    df["name"] = df["name"].fillna("")
    df["host_name"] = df["host_name"].fillna("")
    # No reviews -> no review rate; the date stays NaT and is flagged later.
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    df["last_review"] = pd.to_datetime(df["last_review"], errors="coerce")

    # Outliers - target
    report["rows_price_below_min"] = int((df[TARGET] < PRICE_MIN).sum())
    report["rows_price_above_max"] = int((df[TARGET] > PRICE_MAX).sum())
    df = df[df[TARGET].between(PRICE_MIN, PRICE_MAX)]

    # Outliers - features (capped, not removed)
    report["minimum_nights_capped"] = int((df["minimum_nights"] > MIN_NIGHTS_CAP).sum())
    df["minimum_nights"] = df["minimum_nights"].clip(upper=MIN_NIGHTS_CAP)

    report["rows_clean"] = len(df)
    report["rows_removed_pct"] = round(100 * (1 - len(df) / report["rows_raw"]), 2)
    return df.reset_index(drop=True), report


def _haversine_km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = (np.sin((lat - lat0) / 2) ** 2
         + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model features from a cleaned (or new, raw-like) listings frame."""
    out = pd.DataFrame(index=df.index)
    for col in ["minimum_nights", "number_of_reviews", "reviews_per_month",
                "calculated_host_listings_count", "latitude", "longitude",
                "availability_365", *CATEGORICAL_FEATURES]:
        out[col] = df[col]
    out["minimum_nights"] = out["minimum_nights"].clip(upper=MIN_NIGHTS_CAP)
    out["reviews_per_month"] = out["reviews_per_month"].fillna(0)

    # Reviews / activity
    last_review = pd.to_datetime(df["last_review"], errors="coerce")
    out["has_reviews"] = last_review.notna().astype(int)
    out["days_since_last_review"] = (
        (SNAPSHOT_DATE - last_review).dt.days.clip(lower=0).fillna(0)
    )
    out["is_inactive"] = (df["availability_365"] == 0).astype(int)
    out["multi_listing_host"] = (df["calculated_host_listings_count"] > 1).astype(int)

    # Location
    out["dist_times_square_km"] = _haversine_km(df["latitude"], df["longitude"],
                                                *TIMES_SQUARE)

    # Listing title (proxy for amenities / positioning)
    name = df["name"].fillna("").astype(str).str.lower()
    out["name_length"] = name.str.len()
    out["name_word_count"] = name.str.split().str.len().fillna(0)
    for col, pattern in NAME_KEYWORDS.items():
        out[col] = name.str.contains(pattern, regex=True).astype(int)

    # Floats everywhere numeric: keeps the MLflow model schema robust to NaNs
    numeric = LOG_FEATURES + NUMERIC_FEATURES + BINARY_FEATURES
    out[numeric] = out[numeric].astype(float)
    return out[FEATURES]


def split_xy(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return engineer_features(df_clean), df_clean[TARGET].astype(float)


def build_preprocessor() -> ColumnTransformer:
    log_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # Rare neighbourhoods (< 20 listings) are grouped into one bucket
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("log_num", log_pipe, LOG_FEATURES),
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
    ], verbose_feature_names_out=False)
