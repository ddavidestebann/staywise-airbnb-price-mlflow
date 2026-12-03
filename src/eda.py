"""Exploratory data analysis: saves figures to reports/figures/.

Usage:
    python src/eda.py --source s3      # or --source local
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config
from data_loader import load_raw_data
from preprocessing import clean_data, engineer_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["s3", "local"], default="s3")
    args = parser.parse_args()

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw, _ = load_raw_data(args.source)
    sns.set_theme(style="whitegrid")

    # 1. Missing values
    missing = raw.isna().mean().mul(100).sort_values(ascending=False)
    missing = missing[missing > 0]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    missing.plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("% missing")
    ax.set_title("Missing values in the raw data")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "01_missing_values.png", dpi=120)
    plt.close(fig)

    # 2. Raw price distribution (shows the outliers) vs log scale
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(raw["price"], bins=100, ax=axes[0])
    axes[0].set_title("Raw price (long right tail, max $10,000)")
    sns.histplot(np.log1p(raw["price"]), bins=60, ax=axes[1])
    axes[1].set_title("log(1 + price)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "02_price_distribution.png", dpi=120)
    plt.close(fig)

    clean, report = clean_data(raw)

    # 3. Price by borough and room type
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.boxplot(data=clean, x="neighbourhood_group", y="price", hue="room_type",
                showfliers=False, ax=ax)
    ax.set_title("Nightly price by borough and room type (clean data)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "03_price_by_borough_room.png", dpi=120)
    plt.close(fig)

    # 4. Map of listings coloured by log price
    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(clean["longitude"], clean["latitude"], c=np.log1p(clean["price"]),
                    s=2, cmap="viridis", alpha=0.6)
    fig.colorbar(sc, ax=ax, label="log(1 + price)")
    ax.set_title("Listing locations coloured by price")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "04_price_map.png", dpi=120)
    plt.close(fig)

    # 5. Correlation of engineered numeric features with log price
    feats = engineer_features(clean).select_dtypes("number")
    corr = feats.assign(log_price=np.log1p(clean["price"])).corr()["log_price"]
    corr = corr.drop("log_price").sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    corr.plot.barh(ax=ax, color=np.where(corr > 0, "#55A868", "#C44E52"))
    ax.set_title("Correlation with log(price)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "05_feature_correlation.png", dpi=120)
    plt.close(fig)

    summary = {
        "cleaning_report": report,
        "median_price_by_room_type": clean.groupby("room_type")["price"].median().to_dict(),
        "median_price_by_borough": clean.groupby("neighbourhood_group")["price"].median().to_dict(),
        "top_correlations_with_log_price": corr.round(3).to_dict(),
    }
    (config.REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Figures saved to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
