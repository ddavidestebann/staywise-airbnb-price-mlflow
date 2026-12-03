"""Train and compare regression models with MLflow tracking, then register the best.

Usage:
    python src/train.py                 # reads the data from S3
    python src/train.py --source local  # offline fallback (local CSV)
    python src/train.py --models ridge random_forest

Every model is a single sklearn Pipeline:
    ColumnTransformer (impute / log / scale / one-hot)
      -> TransformedTargetRegressor (fits on log1p(price), predicts dollars)
so the logged MLflow model takes engineered features and returns a price in $.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

import config
from data_loader import load_raw_data
from preprocessing import (MIN_NIGHTS_CAP, PRICE_MAX, PRICE_MIN, build_preprocessor,
                           clean_data, split_xy)

RS = config.RANDOM_STATE

MODELS = {
    "linear_regression": LinearRegression(),
    "ridge": Ridge(alpha=10.0),
    "random_forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, max_features=0.5,
        n_jobs=-1, random_state=RS),
    "gradient_boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.08, max_depth=4, subsample=0.8,
        random_state=RS),
    "hist_gradient_boosting": HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=800, max_leaf_nodes=48, min_samples_leaf=30,
        l2_regularization=1.0, random_state=RS),
}


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", TransformedTargetRegressor(
            regressor=estimator, func=np.log1p, inverse_func=np.expm1)),
    ])


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_metrics(y_true, y_pred, prefix: str) -> dict:
    return {
        f"{prefix}_rmse": rmse(y_true, y_pred),
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
        f"{prefix}_rmse_log": rmse(np.log1p(y_true), np.log1p(np.clip(y_pred, 0, None))),
        f"{prefix}_median_ae": float(np.median(np.abs(y_true - y_pred))),
    }


def simple_params(estimator) -> dict:
    """Hyperparameters that are plain values (MLflow params must be strings)."""
    return {k: v for k, v in estimator.get_params().items()
            if isinstance(v, (int, float, str, bool, type(None)))}


def plot_predictions(y_true, y_pred, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_true, y_pred, s=4, alpha=0.3)
    lim = [0, PRICE_MAX]
    axes[0].plot(lim, lim, "r--", lw=1)
    axes[0].set(xlim=lim, ylim=lim, xlabel="Actual price ($)",
                ylabel="Predicted price ($)", title=f"{title}: predicted vs actual")
    residuals = y_true - y_pred
    axes[1].hist(residuals, bins=80, color="#4C72B0")
    axes[1].axvline(0, color="r", ls="--", lw=1)
    axes[1].set(xlabel="Residual (actual - predicted, $)", ylabel="Count",
                title="Residual distribution (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def feature_importance(pipe: Pipeline, X_test, y_test) -> pd.DataFrame:
    """Permutation importance on the input features (model-agnostic).

    importance = increase in test RMSE ($) when that feature is shuffled.
    """
    sample = X_test.sample(n=min(4000, len(X_test)), random_state=RS)
    result = permutation_importance(
        pipe, sample, y_test.loc[sample.index], n_repeats=5, random_state=RS,
        scoring="neg_root_mean_squared_error", n_jobs=1)
    return (pd.DataFrame({"feature": sample.columns,
                          "rmse_increase": result.importances_mean,
                          "rmse_increase_std": result.importances_std})
            .sort_values("rmse_increase", ascending=False).reset_index(drop=True))


def plot_importance(imp: pd.DataFrame, title: str, path: Path) -> None:
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["rmse_increase"], xerr=top["rmse_increase_std"],
            color="#55A868")
    ax.set_xlabel("Increase in test RMSE ($) when feature is shuffled")
    ax.set_title(f"{title}: permutation importance")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def setup_mlflow() -> str:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is None:
        exp_id = mlflow.create_experiment(config.EXPERIMENT_NAME,
                                          artifact_location=config.ARTIFACT_LOCATION)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    return exp_id


def train_one(name, estimator, data, source_uri, cleaning_report, dataset):
    X_train, X_test, y_train, y_test = data
    pipe = build_pipeline(estimator)
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=RS)

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model_name": name,
                         "model_class": type(estimator).__name__,
                         "data_source": source_uri,
                         "target_transform": "log1p"})
        mlflow.log_input(dataset, context="training")

        mlflow.log_params({
            "model": name,
            "test_size": config.TEST_SIZE,
            "cv_folds": config.CV_FOLDS,
            "random_state": RS,
            "price_min": PRICE_MIN,
            "price_max": PRICE_MAX,
            "min_nights_cap": MIN_NIGHTS_CAP,
            "n_train_rows": len(X_train),
            "n_test_rows": len(X_test),
            "n_input_features": X_train.shape[1],
        })
        mlflow.log_params({f"hp_{k}": v for k, v in simple_params(estimator).items()})

        # Cross-validation on the training split (model selection criterion)
        t0 = time.time()
        cv_scores = -cross_val_score(pipe, X_train, y_train, cv=cv,
                                     scoring="neg_root_mean_squared_error", n_jobs=1)
        cv_time = time.time() - t0

        # Final fit on the full training split, evaluation on the held-out test set
        t0 = time.time()
        pipe.fit(X_train, y_train)
        fit_time = time.time() - t0
        pred_train = pipe.predict(X_train)
        pred_test = pipe.predict(X_test)

        metrics = {
            "cv_rmse_mean": float(cv_scores.mean()),
            "cv_rmse_std": float(cv_scores.std()),
            **regression_metrics(y_train, pred_train, "train"),
            **regression_metrics(y_test, pred_test, "test"),
            "fit_time_sec": fit_time,
            "cv_time_sec": cv_time,
            "n_model_features": len(pipe.named_steps["preprocessor"].get_feature_names_out()),
        }
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            plot_predictions(y_test.values, pred_test, name, tmp / "predictions_test.png")
            mlflow.log_artifact(tmp / "predictions_test.png", "plots")

            imp = feature_importance(pipe, X_test, y_test)
            imp.to_csv(tmp / "feature_importance.csv", index=False)
            plot_importance(imp, name, tmp / "feature_importance.png")
            mlflow.log_artifact(tmp / "feature_importance.csv", "feature_importance")
            mlflow.log_artifact(tmp / "feature_importance.png", "plots")

            (tmp / "cleaning_report.json").write_text(json.dumps(cleaning_report, indent=2))
            mlflow.log_artifact(tmp / "cleaning_report.json", "data")

        signature = infer_signature(X_train.head(200), pipe.predict(X_train.head(200)))
        model_info = mlflow.sklearn.log_model(
            pipe, name="model", signature=signature,
            input_example=X_train.head(3),
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        print(f"  {name:<24} CV RMSE ${metrics['cv_rmse_mean']:7.2f} "
              f"(+/- {metrics['cv_rmse_std']:.2f}) | test RMSE ${metrics['test_rmse']:7.2f} "
              f"| test MAE ${metrics['test_mae']:6.2f} | test R2 {metrics['test_r2']:.3f}")
        return {"model": name, "run_id": run.info.run_id,
                "model_uri": model_info.model_uri, **metrics}


def register_best(results: pd.DataFrame) -> None:
    best = results.sort_values("cv_rmse_mean").iloc[0]
    print(f"\nBest model by CV RMSE: {best['model']} (run {best['run_id']})")

    mv = mlflow.register_model(best["model_uri"], config.REGISTERED_MODEL_NAME)
    client = MlflowClient()
    client.update_registered_model(
        config.REGISTERED_MODEL_NAME,
        description="Predicts the nightly price (USD) of a StayWise/Airbnb NYC listing "
                    "from location, room type, host, review and title features.")
    client.update_model_version(
        config.REGISTERED_MODEL_NAME, mv.version,
        description=(f"{best['model']}: CV RMSE ${best['cv_rmse_mean']:.2f}, "
                     f"test RMSE ${best['test_rmse']:.2f}, test MAE ${best['test_mae']:.2f}, "
                     f"test R2 {best['test_r2']:.3f}"))
    client.set_model_version_tag(config.REGISTERED_MODEL_NAME, mv.version,
                                 "model_name", best["model"])
    client.set_model_version_tag(config.REGISTERED_MODEL_NAME, mv.version,
                                 "selection_metric", "cv_rmse_mean")
    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME,
                                      config.CHAMPION_ALIAS, mv.version)
    print(f"Registered '{config.REGISTERED_MODEL_NAME}' version {mv.version} "
          f"with alias @{config.CHAMPION_ALIAS}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["s3", "local"], default="s3")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()

    raw, source_uri = load_raw_data(args.source)
    clean, cleaning_report = clean_data(raw)
    print(f"Clean data: {cleaning_report['rows_clean']:,} rows "
          f"({cleaning_report['rows_removed_pct']}% removed)")
    X, y = split_xy(clean)
    data = train_test_split(X, y, test_size=config.TEST_SIZE, random_state=RS)

    setup_mlflow()
    dataset = mlflow.data.from_pandas(clean, source=source_uri, targets="price",
                                      name="airbnb_nyc_2019_clean")

    print(f"\nTraining {len(args.models)} models ({config.CV_FOLDS}-fold CV each)...")
    results = [train_one(n, MODELS[n], data, source_uri, cleaning_report, dataset)
               for n in args.models]

    results = pd.DataFrame(results).sort_values("cv_rmse_mean")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    cols = ["model", "cv_rmse_mean", "cv_rmse_std", "test_rmse", "test_mae",
            "test_median_ae", "test_r2", "train_rmse", "fit_time_sec", "run_id"]
    results[cols].round(3).to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    print("\n" + results[cols[:-1]].round(3).to_string(index=False))

    if not args.no_register:
        register_best(results)
    print("\nOpen the MLflow UI with:\n  mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
