"""Ground-truth-independent review prioritization for alignment predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_ONSET_RANGE_THRESHOLD = 0.020
DEFAULT_RF_UNCERTAINTY_PERCENTILE = 95.0


def calibrate_rf_uncertainty_threshold(
    uncertainty: np.ndarray,
    percentile: float = DEFAULT_RF_UNCERTAINTY_PERCENTILE,
) -> float:
    """Choose a stable model-only threshold from the training uncertainty distribution."""
    values = np.asarray(uncertainty, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Cannot calibrate an uncertainty threshold from empty/non-finite values.")
    return float(np.percentile(values, percentile))


def build_review_records(
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    rf_uncertainty: np.ndarray,
    rf_corrections: np.ndarray,
    *,
    onset_range_threshold: float = DEFAULT_ONSET_RANGE_THRESHOLD,
    rf_uncertainty_threshold: float,
    include_disagreement: bool = True,
    include_one_to_many: bool = True,
    minimum_aligners_available: int = 3,
    include_onset_range: bool = True,
    include_missing_aligner: bool = True,
) -> pd.DataFrame:
    """Create a sorted review list using only aligner/model outputs.

    Ground truth is deliberately not an input to this function.
    """
    if len(metadata) != len(features):
        raise ValueError("Metadata and feature rows must have identical lengths.")

    uncertainty = np.asarray(rf_uncertainty, dtype=float)
    corrections = np.asarray(rf_corrections, dtype=float)
    if len(uncertainty) != len(features) or len(corrections) != len(features):
        raise ValueError("Prediction arrays and feature rows must have identical lengths.")

    records: list[dict[str, Any]] = []
    for index, feature_row in features.reset_index(drop=True).iterrows():
        meta = metadata.reset_index(drop=True).iloc[index].to_dict()
        reasons: list[str] = []

        if include_onset_range and float(
            feature_row.get("onset_range", 0.0)
        ) > onset_range_threshold:
            reasons.append("onset_range_above_threshold")
        if include_disagreement and not bool(
            feature_row.get("aligners_agree_on_label", True)
        ):
            reasons.append("aligner_label_disagreement")
        if include_disagreement and not bool(
            feature_row.get("aligners_agree_on_type", True)
        ):
            reasons.append("aligner_type_disagreement")
        if include_missing_aligner and int(
            feature_row.get("n_aligners_available", 0)
        ) < minimum_aligners_available:
            reasons.append("missing_aligner")
        if include_one_to_many and bool(meta.get("one_to_many_match", False)):
            reasons.append("one_to_many_match")
        if uncertainty[index] > rf_uncertainty_threshold:
            reasons.append("rf_uncertainty_above_threshold")

        if not reasons:
            continue

        record = {
            **meta,
            "onset_median": float(feature_row["onset_median"]),
            "onset_range": float(feature_row["onset_range"]),
            "rf_correction": float(corrections[index]),
            "rf_uncertainty": float(uncertainty[index]),
            "review_reasons": reasons,
            "review_score": len(reasons),
        }
        records.append(record)

    result = pd.DataFrame(records)
    if not result.empty:
        result = result.sort_values(
            ["review_score", "rf_uncertainty", "onset_range"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
    return result


def save_review_list(records: pd.DataFrame, csv_path: Path, json_path: Path | None = None) -> None:
    """Save a human-friendly CSV and optionally a structured JSON review list."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_records = records.copy()
    if "review_reasons" in csv_records:
        csv_records["review_reasons"] = csv_records["review_reasons"].map(
            lambda reasons: "; ".join(reasons)
        )
    csv_records.to_csv(csv_path, index=False)

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(records.to_dict(orient="records"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
