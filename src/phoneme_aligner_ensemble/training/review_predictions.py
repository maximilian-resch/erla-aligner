"""Apply a trained model to feature rows without using ground truth."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from phoneme_aligner_ensemble.core.phoneme_classes import PhonemeClassifier
from phoneme_aligner_ensemble.dataset_builder.phoneme_features import PhonemeFeatureBuilder
from phoneme_aligner_ensemble.helper_functions.model_paths import (
    TRAINING_RF_MODEL_PATH,
    TRAIN_RESULTS_PATH,
)
from phoneme_aligner_ensemble.models.random_forest import RandomForestModel
from phoneme_aligner_ensemble.models.aligner_correction import AlignerCorrection, WhisperxCorrection
from phoneme_aligner_ensemble.training.build_dataset_BAS import build_alignment_only_dataset
from phoneme_aligner_ensemble.training.review import build_review_records, save_review_list


def generate_review_from_dataset(
    dataset_path: Path,
    results_path: Path,
    rf_model_path: Path,
    output_csv: Path,
    output_json: Path | None = None,
) -> None:
    """Generate a review list from an aligner-only feature dataset.

    The dataset must contain ``X`` and ``metadata``. No target or ground-truth
    values are loaded or required.
    """
    with dataset_path.open("rb") as file:
        dataset = pickle.load(file)
    with results_path.open("rb") as file:
        results = pickle.load(file)
    with rf_model_path.open("rb") as file:
        rf_model = pickle.load(file)

    if "X" not in dataset or "metadata" not in dataset:
        raise KeyError("Dataset must contain X and metadata.")

    X = dataset["X"]
    feature_names = results.get("feature_names")
    if feature_names is not None:
        X = X.loc[:, feature_names]

    model = RandomForestModel()
    model.model = rf_model
    corrections, uncertainty = model.predict_with_uncertainty(np.asarray(X))

    records = build_review_records(
        metadata=dataset["metadata"],
        features=X,
        rf_uncertainty=uncertainty,
        rf_corrections=corrections,
        onset_range_threshold=float(results["onset_range_threshold"]),
        rf_uncertainty_threshold=float(results["rf_uncertainty_threshold"]),
    )
    save_review_list(records, output_csv, output_json)


def generate_review_from_alignment_cache(
    audio_ids: list[str],
    results_path: Path,
    rf_model_path: Path,
    output_csv: Path,
    output_json: Path | None = None,
) -> None:
    """Generate reviews directly from cached aligner outputs, without ground truth."""
    with results_path.open("rb") as file:
        results = pickle.load(file)
    with rf_model_path.open("rb") as file:
        rf_model = pickle.load(file)

    model = RandomForestModel()
    model.model = rf_model
    if "aligner_corrections" in results and results["aligner_corrections"]:
        correction_model = AlignerCorrection.from_dict(results["aligner_corrections"])
    elif "whisperx_correction_median" in results and results["whisperx_correction_median"] is not None:
        from phoneme_aligner_ensemble.core.enums import AlignerType
        correction_model = AlignerCorrection({
            AlignerType.WHISPERX: float(results["whisperx_correction_median"])
        })
    else:
        correction_model = AlignerCorrection()
    feature_builder = PhonemeFeatureBuilder(classifier=PhonemeClassifier())

    feature_parts = []
    metadata_parts = []
    for audio_id in audio_ids:
        features, metadata = build_alignment_only_dataset(
            audio_id,
            feature_builder,
            correction_model,
        )
        feature_parts.append(features)
        metadata_parts.append(metadata)

    features = pd.concat(feature_parts, ignore_index=True)
    metadata = pd.concat(metadata_parts, ignore_index=True)
    feature_names = results.get("feature_names")
    if feature_names is not None:
        features = features.loc[:, feature_names]

    corrections, uncertainty = model.predict_with_uncertainty(np.asarray(features))
    records = build_review_records(
        metadata=metadata,
        features=features,
        rf_uncertainty=uncertainty,
        rf_corrections=corrections,
        onset_range_threshold=float(results["onset_range_threshold"]),
        rf_uncertainty_threshold=float(results["rf_uncertainty_threshold"]),
    )
    save_review_list(records, output_csv, output_json)


if __name__ == "__main__":
    dataset_root = Path("data/cache/raw")
    results_root = Path("results/raw")
    generate_review_from_dataset(
        dataset_path=dataset_root / "dataset/test.pkl",
        results_path=TRAIN_RESULTS_PATH,
        rf_model_path=TRAINING_RF_MODEL_PATH,
        output_csv=results_root / "phoneme_review.csv",
        output_json=results_root / "phoneme_review.json",
    )
