import argparse
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np
from joblib import dump

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    PrecisionRecallDisplay,
)
from sklearn.calibration import CalibrationDisplay


EXPECTED_COLUMNS = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "contract_months",
    "churned",
]

FEATURES = EXPECTED_COLUMNS[:-1]
TARGET = "churned"


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run model comparison pipeline for telecom churn prediction."
    )

    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to the input CSV dataset."
    )

    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Directory where results and plots will be saved."
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds."
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and show configuration without training models."
    )

    return parser.parse_args()


def load_data(data_path):
    if not os.path.exists(data_path):
        logging.error("Data file not found: %s", data_path)
        sys.exit(1)

    df = pd.read_csv(data_path)
    logging.info("Loaded data from %s with shape %s", data_path, df.shape)
    return df


def validate_data(df):
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]

    if missing_cols:
        logging.error("Missing required columns: %s", missing_cols)
        sys.exit(1)

    if df[TARGET].nunique() != 2:
        logging.error("Target column must contain exactly two classes.")
        sys.exit(1)

    logging.info("Data validation passed.")
    logging.info("Dataset shape: %s", df.shape)
    logging.info("Class distribution:\n%s", df[TARGET].value_counts(normalize=True))


def define_models(random_seed):
    return {
        "Dummy": Pipeline([
            ("scaler", "passthrough"),
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),
        "LR_default": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=random_seed))
        ]),
        "LR_balanced": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_seed
            ))
        ]),
        "DT_depth5": Pipeline([
            ("scaler", "passthrough"),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=random_seed))
        ]),
        "RF_default": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=random_seed
            ))
        ]),
        "RF_balanced": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight="balanced",
                random_state=random_seed
            ))
        ]),
    }


def print_dry_run_config(args, df, models):
    logging.info("Dry run mode enabled. No models will be trained.")
    logging.info("Pipeline configuration:")
    logging.info("Data path: %s", args.data_path)
    logging.info("Output directory: %s", args.output_dir)
    logging.info("CV folds: %s", args.n_folds)
    logging.info("Random seed: %s", args.random_seed)
    logging.info("Models to compare: %s", list(models.keys()))
    logging.info("Output files:")
    logging.info("- comparison_table.csv")
    logging.info("- pr_curves.png")
    logging.info("- calibration.png")
    logging.info("- best_model.joblib")


def run_cv_comparison(models, X, y, n_folds, random_seed):
    cv = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_seed
    )

    rows = []

    for name, model in models.items():
        logging.info("Running cross-validation for %s", name)

        scores = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "pr_auc": [],
        }

        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model.fit(X_train, y_train)

            y_pred = model.predict(X_val)
            y_prob = model.predict_proba(X_val)[:, 1]

            scores["accuracy"].append(accuracy_score(y_val, y_pred))
            scores["precision"].append(precision_score(y_val, y_pred, zero_division=0))
            scores["recall"].append(recall_score(y_val, y_pred, zero_division=0))
            scores["f1"].append(f1_score(y_val, y_pred, zero_division=0))
            scores["pr_auc"].append(average_precision_score(y_val, y_prob))

        rows.append({
            "model": name,
            "accuracy_mean": np.mean(scores["accuracy"]),
            "precision_mean": np.mean(scores["precision"]),
            "recall_mean": np.mean(scores["recall"]),
            "f1_mean": np.mean(scores["f1"]),
            "pr_auc_mean": np.mean(scores["pr_auc"]),
        })

    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False)


def plot_pr_curves(models, X_test, y_test, output_path):
    top_3 = get_top_3_models(models, X_test, y_test)

    fig, ax = plt.subplots(figsize=(8, 6))

    for name in top_3:
        PrecisionRecallDisplay.from_estimator(
            models[name],
            X_test,
            y_test,
            name=name,
            ax=ax
        )

    ax.set_title("Precision-Recall Curves - Top 3 Models")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_calibration(models, X_test, y_test, output_path):
    top_3 = get_top_3_models(models, X_test, y_test)

    fig, ax = plt.subplots(figsize=(8, 6))

    for name in top_3:
        CalibrationDisplay.from_estimator(
            models[name],
            X_test,
            y_test,
            n_bins=10,
            name=name,
            ax=ax
        )

    ax.set_title("Calibration Curves - Top 3 Models")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def get_top_3_models(models, X_test, y_test):
    scores = {}

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        scores[name] = average_precision_score(y_test, y_prob)

    return sorted(scores, key=scores.get, reverse=True)[:3]


def save_results(results_df, models, X_test, y_test, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    comparison_path = os.path.join(output_dir, "comparison_table.csv")
    pr_path = os.path.join(output_dir, "pr_curves.png")
    calibration_path = os.path.join(output_dir, "calibration.png")
    model_path = os.path.join(output_dir, "best_model.joblib")
    summary_path = os.path.join(output_dir, "comparison_summary.md")

    results_df.to_csv(comparison_path, index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_model = models[best_model_name]

    plot_pr_curves(models, X_test, y_test, pr_path)
    plot_calibration(models, X_test, y_test, calibration_path)
    dump(best_model, model_path)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("# Model Comparison Summary\n\n")
        f.write(f"Best model by PR-AUC: **{best_model_name}**\n\n")
        f.write(results_df.to_markdown(index=False))

    logging.info("Saved comparison table to %s", comparison_path)
    logging.info("Saved PR curves to %s", pr_path)
    logging.info("Saved calibration plot to %s", calibration_path)
    logging.info("Saved best model to %s", model_path)
    logging.info("Saved summary to %s", summary_path)


def train_and_evaluate(df, args):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=args.random_seed
    )

    models = define_models(args.random_seed)

    results_df = run_cv_comparison(
        models=models,
        X=X_train,
        y=y_train,
        n_folds=args.n_folds,
        random_seed=args.random_seed
    )

    logging.info("Fitting final models on full training set.")

    for name, model in models.items():
        model.fit(X_train, y_train)

    save_results(results_df, models, X_test, y_test, args.output_dir)


def main():
    setup_logging()
    args = parse_args()

    df = load_data(args.data_path)
    validate_data(df)

    models = define_models(args.random_seed)

    if args.dry_run:
        print_dry_run_config(args, df, models)
        return

    train_and_evaluate(df, args)
    logging.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()