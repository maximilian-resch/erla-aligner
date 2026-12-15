"""Train and evaluate the median baseline and residual Random Forest."""

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_DIR))

import pickle

import numpy as np

from phoneme_aligner_ensemble.helper_functions.model_paths import (
    ENSEMBLE_ROOT,
    MODEL_CHECKPOINT_DIR,
    TRAINING_MODEL_METADATA_PATH,
    TRAINING_RF_MODEL_PATH,
    TRAIN_RESULTS_PATH,
)
from phoneme_aligner_ensemble.models.random_forest import RandomForestModel
from phoneme_aligner_ensemble.training.review import (
    DEFAULT_ONSET_RANGE_THRESHOLD,
    build_review_records,
    calibrate_rf_uncertainty_threshold,
    save_review_list,
)
from phoneme_aligner_ensemble.training.scores import compute_score


DATASET_CACHE_DIR = ENSEMBLE_ROOT / "data" / "cache" / "raw" / "dataset"
RESULTS_DIR = ENSEMBLE_ROOT / "results" / "raw"


def load_dataset(path: Path) -> dict:
    """Load a train or test dataset cache."""
    with path.open("rb") as file:
        return pickle.load(file)


def load_datasets() -> tuple[dict, dict]:
    """Load the cached train and test splits."""
    return (
        load_dataset(DATASET_CACHE_DIR / "train.pkl"),
        load_dataset(DATASET_CACHE_DIR / "test.pkl"),
    )


def format_score_row(name: str, score) -> str:
    return (
        f"{name:<24} "
        f"{score.mae_start * 1000:>10.3f} ms "
        f"{score.median_abs_error * 1000:>10.3f} ms "
        f"{score.rmse_start * 1000:>10.3f} ms "
        f"{score.within_10ms:>11.1%}"
    )


def main() -> None:
    train_data, test_data = load_datasets()
    X_train = train_data["X"]
    X_test = test_data["X"]
    y_train = np.asarray(train_data["y"], dtype=float)
    y_test = np.asarray(test_data["y"], dtype=float)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Train and test features must have identical columns in the same order."
        )
    if "onset_median" not in X_train or "onset_median" not in X_test:
        raise KeyError("Train and test features must contain 'onset_median'.")

    median_onsets = np.asarray(X_test["onset_median"], dtype=float)
    ground_truth = median_onsets + y_test
    median_score = compute_score("median_baseline", median_onsets - ground_truth)

    rf = RandomForestModel(
        n_estimators=200,
        max_features=0.5,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train.to_numpy(), y_train)
    corrections, uncertainty = rf.predict_with_uncertainty(X_test.to_numpy())
    corrected_onsets = median_onsets + corrections
    rf_score = compute_score("residual_random_forest", corrected_onsets - ground_truth)

    _, train_uncertainty = rf.predict_with_uncertainty(X_train.to_numpy())
    uncertainty_threshold = calibrate_rf_uncertainty_threshold(train_uncertainty)

    print("=" * 72)
    print("MODEL PERFORMANCE")
    print("=" * 72)
    print(f"{'Model':<24} {'MAE (ms)':>13} {'Median (ms)':>13} {'RMSE (ms)':>13} {'Within 10ms':>13}")
    print("-" * 72)
    print(format_score_row("median_baseline", median_score))
    print(format_score_row("residual_random_forest", rf_score))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    review_records = build_review_records(
        metadata=test_data["metadata"],
        features=X_test,
        rf_uncertainty=uncertainty,
        rf_corrections=corrections,
        onset_range_threshold=DEFAULT_ONSET_RANGE_THRESHOLD,
        rf_uncertainty_threshold=uncertainty_threshold,
    )
    save_review_list(
        review_records,
        RESULTS_DIR / "phoneme_review.csv",
        RESULTS_DIR / "phoneme_review.json",
    )

    results = {
        "median_baseline_score": median_score,
        "rf_score": rf_score,
        "rf_corrections": corrections,
        "corrected_onsets": corrected_onsets,
        "rf_uncertainty": uncertainty,
        "rf_uncertainty_threshold": uncertainty_threshold,
        "onset_range_threshold": DEFAULT_ONSET_RANGE_THRESHOLD,
        "feature_names": list(X_test.columns),
        "test_metadata": test_data["metadata"],
        "X_test_shape": X_test.shape,
        "y_test": y_test,
        "median_onsets": median_onsets,
    }

    with TRAIN_RESULTS_PATH.open("wb") as file:
        pickle.dump(results, file)
    with TRAINING_RF_MODEL_PATH.open("wb") as file:
        pickle.dump(rf.model, file)
    with TRAINING_MODEL_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "feature_names": list(X_train.columns),
                "onset_range_threshold": DEFAULT_ONSET_RANGE_THRESHOLD,
                "rf_uncertainty_threshold": uncertainty_threshold,
            },
            file,
            indent=2,
        )
        file.write("\n")

    print(f"\nSaved training results: {TRAIN_RESULTS_PATH}")
    print(f"Saved trained RF model: {TRAINING_RF_MODEL_PATH}")
    print(f"Saved training model metadata: {TRAINING_MODEL_METADATA_PATH}")
    print(f"Saved review list: {RESULTS_DIR / 'phoneme_review.csv'}")


if __name__ == "__main__":
    main()
