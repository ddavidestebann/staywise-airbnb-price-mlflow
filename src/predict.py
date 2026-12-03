"""Load the @champion model from the MLflow Model Registry and price new listings.

Usage:
    python src/predict.py
"""
import mlflow
import pandas as pd

import config
from preprocessing import engineer_features

NEW_LISTINGS = pd.DataFrame([
    {"name": "Spacious 2BR with skyline view near Central Park",
     "neighbourhood_group": "Manhattan", "neighbourhood": "Upper West Side",
     "latitude": 40.7870, "longitude": -73.9754, "room_type": "Entire home/apt",
     "minimum_nights": 3, "number_of_reviews": 0, "last_review": None,
     "reviews_per_month": 0, "calculated_host_listings_count": 1,
     "availability_365": 200},
    {"name": "Cozy private room in Bushwick",
     "neighbourhood_group": "Brooklyn", "neighbourhood": "Bushwick",
     "latitude": 40.6958, "longitude": -73.9171, "room_type": "Private room",
     "minimum_nights": 2, "number_of_reviews": 35, "last_review": "2019-06-20",
     "reviews_per_month": 1.8, "calculated_host_listings_count": 2,
     "availability_365": 90},
    {"name": "Shared room near JFK airport",
     "neighbourhood_group": "Queens", "neighbourhood": "Jamaica",
     "latitude": 40.6915, "longitude": -73.8060, "room_type": "Shared room",
     "minimum_nights": 1, "number_of_reviews": 12, "last_review": "2019-05-02",
     "reviews_per_month": 0.9, "calculated_host_listings_count": 5,
     "availability_365": 330},
])


def main() -> None:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    uri = f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}"
    print(f"Loading {uri}")
    model = mlflow.sklearn.load_model(uri)

    preds = model.predict(engineer_features(NEW_LISTINGS))
    out = NEW_LISTINGS[["name", "neighbourhood_group", "room_type"]].copy()
    out["predicted_price_usd"] = preds.round(0)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
