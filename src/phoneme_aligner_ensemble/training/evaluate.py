"""
Evaluation of the median baseline and Random Forest residual corrections.

Pipeline:

    cached train results
            ↓
    load RF model and predictions
            ↓
    load test ground truth
            ↓
    compute metrics
            ↓
    display results
"""

import sys
from pathlib import Path

# Add src to Python path
SRC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_DIR))

import pickle
from typing import List, Tuple
import numpy as np
import pandas as pd

from phoneme_aligner_ensemble.core import (
    AlignmentCollection,
    AlignmentResult,
    AlignerType,
    PhonemeSegment,
)

from phoneme_aligner_ensemble.matcher.fusion import fuse
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster
from phoneme_aligner_ensemble.matcher.matcher import match_against_backbone

from phoneme_aligner_ensemble.models.baseline import MedianBaselineModel
from phoneme_aligner_ensemble.models.aligner_correction import AlignerCorrection, WhisperxCorrection
from phoneme_aligner_ensemble.helper_functions.textgrid_export import (
    alignment_phone_entries,
    alignment_word_entries,
    get_audio_duration,
    onset_phone_entries,
    save_alignment_textgrid,
)
from phoneme_aligner_ensemble.helper_functions.model_paths import TRAIN_RESULTS_PATH

from phoneme_aligner_ensemble.training.scores import (
    OnsetAlignmentScore,
    compute_score,
)


DATA_ROOT = Path("data")

CACHE_DIR = DATA_ROOT / "cache"
DATASET_NAME = "raw"
CACHE_ALIGNER_NAMES = {
    AlignerType.MAUS: "maus",
    AlignerType.MFA: "mfa",
    AlignerType.WHISPERX: "whisperX",
    AlignerType.HUMAN: "human",
}
HUMAN_CACHE_DIR = (
    CACHE_DIR / DATASET_NAME / CACHE_ALIGNER_NAMES[AlignerType.HUMAN] / "internal_rep"
)
RESULTS_CACHE_DIR = Path("results") / DATASET_NAME
ORACLE_GAP_RESULTS_PATH = RESULTS_CACHE_DIR / "oracle_gap_analysis.csv"
ORACLE_FEATURE_RESULTS_PATH = RESULTS_CACHE_DIR / "oracle_gap_feature_associations.csv"
DATASET_CACHE_DIR = CACHE_DIR / DATASET_NAME / "dataset"
TEXTGRID_RESULTS_DIR = RESULTS_CACHE_DIR / "textgrids"


# ---------------------------------------------------------
# Loading
# ---------------------------------------------------------

def load_alignment_result(path: Path) -> AlignmentResult:
    """Load an AlignmentResult from a pickle file."""

    with open(path, "rb") as f:
        return pickle.load(f)


def load_collection(
    audio_id: str,
    aligners: List[AlignerType],
) -> AlignmentCollection:
    """
    Load cached alignment results for one audio file.
    """

    results = []

    for aligner in aligners:
        cache_path = (
            CACHE_DIR
            / DATASET_NAME
            / CACHE_ALIGNER_NAMES[aligner]
            / "internal_rep"
            / f"{audio_id}.pkl"
        )

        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing cache for {aligner.value}: "
                f"{cache_path}"
            )

        results.append(
            load_alignment_result(cache_path)
        )

    return AlignmentCollection(
        audio_id=audio_id,
        results=results,
    )


def load_ground_truth(
    audio_id: str,
) -> AlignmentResult:
    """Load cached human ground truth."""

    path = (
        HUMAN_CACHE_DIR
        / f"{audio_id}.pkl"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing ground truth cache: {path}"
        )

    return load_alignment_result(path)


def load_train_results() -> dict:
    """Load cached training metrics and predictions."""
    path = TRAIN_RESULTS_PATH
    
    if not path.exists():
        raise FileNotFoundError(
            f"Training results not found at {path}. "
            "Please run train.py first."
        )
    
    with open(path, "rb") as f:
        return pickle.load(f)


def load_aligner_corrections(results: dict) -> AlignerCorrection:
    """Load the corrections fitted on the training split."""
    if "aligner_corrections" in results and results["aligner_corrections"]:
        return AlignerCorrection.from_dict(results["aligner_corrections"])
    if "whisperx_correction_median" in results and results["whisperx_correction_median"] is not None:
        return AlignerCorrection({
            AlignerType.WHISPERX: float(results["whisperx_correction_median"])
        })
    raise KeyError(
        "Training results must contain aligner_corrections or whisperx_correction_median."
    )


def load_whisperx_correction(results: dict) -> WhisperxCorrection:
    """Backwards compatibility helper."""
    aligner_corr = load_aligner_corrections(results)
    correction = WhisperxCorrection()
    correction.correction = aligner_corr.get_correction(AlignerType.WHISPERX)
    return correction


def export_test_textgrids(
    test_metadata,
    rf_corrections: np.ndarray,
) -> None:
    """Export original, median, and corrected test alignments."""
    correction_offset = 0
    audio_dir = DATA_ROOT / DATASET_NAME / "audio"
    correction_model = load_aligner_corrections(load_train_results())

    for audio_id in test_metadata["audio_id"].drop_duplicates():
        collection = load_collection(
            audio_id,
            [AlignerType.MAUS, AlignerType.MFA, AlignerType.WHISPERX],
        )
        from phoneme_aligner_ensemble.training.build_dataset_BAS import correct_alignment_collection
        collection = correct_alignment_collection(collection, correction_model)
        human = load_ground_truth(audio_id)
        clusters = fuse(collection)
        prediction = MedianBaselineModel().predict(clusters, audio_id)
        matched_groups = match_against_backbone(
            backbone_segments=human.phonemes,
            candidate_segments=prediction.phonemes,
        )

        selected_predictions = []
        for group in matched_groups:
            selected_predictions.extend(group.matched_segments)

        audio_metadata = test_metadata[
            test_metadata["audio_id"] == audio_id
        ]
        sample_count = len(audio_metadata)
        if len(selected_predictions) != sample_count:
            raise ValueError(
                f"Test metadata and matched predictions differ for {audio_id}: "
                f"{sample_count} vs {len(selected_predictions)}"
            )

        corrections = rf_corrections[
            correction_offset:correction_offset + sample_count
        ]
        correction_offset += sample_count

        corrected_segments: list[PhonemeSegment] = []
        for segment, correction in zip(selected_predictions, corrections):
            corrected_segments.append(
                PhonemeSegment(
                    label=segment.label,
                    aligner=AlignerType.MEDIAN_BASELINE,
                    start=float(segment.start + correction),
                    end=segment.end,
                    word_label=segment.word_label,
                    word_position=segment.word_position,
                    word_length=segment.word_length,
                    index_in_word=segment.index_in_word,
                )
            )

        audio_path = audio_dir / f"{audio_id}.wav"
        audio_duration = get_audio_duration(audio_path)
        output_path = TEXTGRID_RESULTS_DIR / f"{audio_id}.TextGrid"
        save_alignment_textgrid(
            output_path=output_path,
            audio_duration=audio_duration,
            tiers=[
                ("Human-Words", alignment_word_entries(human)),
                ("Human-Phones", alignment_phone_entries(human)),
                (
                    "MAUSCorrected-Phones",
                    alignment_phone_entries(
                        next(r for r in collection.results if r.aligner == AlignerType.MAUS)
                    ),
                ),
                (
                    "MFACorrected-Phones",
                    alignment_phone_entries(
                        next(r for r in collection.results if r.aligner == AlignerType.MFA)
                    ),
                ),
                (
                    "WhisperXCorrected-Phones",
                    alignment_phone_entries(
                        next(r for r in collection.results if r.aligner == AlignerType.WHISPERX)
                    ),
                ),
                (
                    "MedianBaseline-Phones",
                    onset_phone_entries(selected_predictions, audio_duration),
                ),
                (
                    "RandomForest-Phones",
                    onset_phone_entries(corrected_segments, audio_duration),
                ),
            ],
        )

    if correction_offset != len(rf_corrections):
        raise ValueError(
            "Not all Random Forest corrections were exported."
        )


def load_test_dataset() -> dict:
    """Load cached test dataset."""
    path = DATASET_CACHE_DIR / "test.pkl"
    
    if not path.exists():
        raise FileNotFoundError(
            f"Test dataset not found at {path}"
        )
    
    with open(path, "rb") as f:
        return pickle.load(f)


def load_dataset(path: Path) -> dict:
    """Load a dataset cache from an explicit path."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def build_oracle_gap_analysis(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Create one oracle-gap row per cluster without using feature targets."""
    error_columns = [
        "maus_absolute_error",
        "mfa_absolute_error",
        "whisperx_absolute_error",
    ]
    missing = sorted(set(error_columns) - set(metadata.columns))
    if missing:
        raise KeyError(f"Metadata is missing oracle error columns: {missing}")
    if len(features) != len(metadata):
        raise ValueError("Features and metadata must have equal length.")

    errors = metadata[error_columns].astype(float)
    sorted_errors = np.sort(errors.to_numpy(), axis=1)
    valid = np.isfinite(sorted_errors).any(axis=1)
    if not valid.any():
        raise ValueError("No cluster contains a valid aligner error.")

    error_array = errors.to_numpy()
    safe_errors = np.where(np.isfinite(error_array), error_array, np.inf)
    best_index = np.argmin(safe_errors, axis=1)
    aligner_names = np.array(["maus", "mfa", "whisperx"])
    best_error = np.nanmin(errors.to_numpy(), axis=1)
    second_best = np.where(
        np.isfinite(sorted_errors[:, 1]),
        sorted_errors[:, 1],
        np.nan,
    )
    maximum = np.nanmax(errors.to_numpy(), axis=1)
    minimum = np.nanmin(errors.to_numpy(), axis=1)

    analysis = pd.DataFrame(
        {
            "best_aligner": aligner_names[best_index],
            "best_error": best_error,
            "second_best_error": second_best,
            "oracle_gap": second_best - best_error,
            "aligner_error_spread": maximum - minimum,
            "n_aligners_with_error": np.isfinite(errors).sum(axis=1),
        },
        index=features.index,
    )
    return analysis.loc[valid]


def _feature_associations(
    features: pd.DataFrame,
    analysis: pd.DataFrame,
) -> pd.DataFrame:
    """Rank numeric and boolean features by association with oracle spread."""
    numeric_features = features.select_dtypes(include=["number", "bool"]).copy()
    numeric_features = numeric_features.reset_index(drop=True).apply(
        pd.to_numeric,
        errors="coerce",
    )
    targets = analysis[
        ["oracle_gap", "aligner_error_spread", "best_error"]
    ].reset_index(drop=True)
    rows = []
    for feature_name in numeric_features.columns:
        values = numeric_features[feature_name]
        if values.nunique(dropna=True) < 2:
            continue
        row = {"feature": feature_name}
        for target_name in targets.columns:
            pair = pd.concat([values, targets[target_name]], axis=1).dropna()
            row[f"{target_name}_spearman"] = (
                pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
                if len(pair) >= 3
                else np.nan
            )
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows)
    result["max_abs_association"] = result[
        ["oracle_gap_spearman", "aligner_error_spread_spearman", "best_error_spearman"]
    ].abs().max(axis=1)
    return result.sort_values("max_abs_association", ascending=False)


def _print_oracle_group(
    analysis: pd.DataFrame,
    features: pd.DataFrame,
    feature_name: str,
) -> None:
    """Print oracle-gap summaries for a categorical or boolean feature."""
    if feature_name not in features:
        return
    values = features[feature_name].reset_index(drop=True)
    grouped = analysis.assign(_group=values).dropna(subset=["_group"])
    if grouped.empty or grouped["_group"].nunique() < 2:
        return
    summary = grouped.groupby("_group", observed=True).agg(
        samples=("oracle_gap", "size"),
        mean_gap_ms=("oracle_gap", lambda values: values.mean() * 1000),
        median_gap_ms=("oracle_gap", lambda values: values.median() * 1000),
        mean_spread_ms=("aligner_error_spread", lambda values: values.mean() * 1000),
        oracle_mae_ms=("best_error", lambda values: values.mean() * 1000),
    )
    print(f"\n{feature_name}:")
    print(summary.to_string(float_format=lambda value: f"{value:.3f}"))


def _print_oracle_numeric_bins(
    analysis: pd.DataFrame,
    features: pd.DataFrame,
    feature_name: str,
) -> None:
    """Print oracle-gap summaries over quartiles of a numeric feature."""
    if feature_name not in features:
        return
    values = pd.to_numeric(features[feature_name], errors="coerce")
    if values.nunique(dropna=True) < 4:
        return
    try:
        groups = pd.qcut(values.reset_index(drop=True), q=4, duplicates="drop")
    except ValueError:
        return
    grouped = analysis.assign(_group=groups).dropna(subset=["_group"])
    summary = grouped.groupby("_group", observed=True).agg(
        samples=("oracle_gap", "size"),
        mean_gap_ms=("oracle_gap", lambda values: values.mean() * 1000),
        median_gap_ms=("oracle_gap", lambda values: values.median() * 1000),
        mean_spread_ms=("aligner_error_spread", lambda values: values.mean() * 1000),
        oracle_mae_ms=("best_error", lambda values: values.mean() * 1000),
    )
    print(f"\n{feature_name} quartiles:")
    print(summary.to_string(float_format=lambda value: f"{value:.3f}"))


def evaluate_oracle_gap_analysis() -> bool:
    """Report who wins, the oracle gap, error spread, and feature associations."""
    try:
        dataset = load_test_dataset()
    except FileNotFoundError:
        print("\nOracle Gap Analysis skipped: test dataset not found.")
        return False
    features = dataset.get("X")
    metadata = dataset.get("metadata")
    if features is None or metadata is None:
        print("\nOracle Gap Analysis skipped: X or metadata is missing.")
        return False

    try:
        analysis = build_oracle_gap_analysis(features, metadata)
    except (KeyError, ValueError) as error:
        print(f"\nOracle Gap Analysis skipped: {error}")
        return False

    print("\n" + "=" * 60)
    print("ORACLE GAP ANALYSIS")
    print("=" * 60)
    print(f"Clusters analysed: {len(analysis)}")
    print("\nA. Best aligner:")
    winner_counts = analysis["best_aligner"].value_counts()
    for aligner, count in winner_counts.items():
        print(f"  {aligner:<10} {count:6d} ({count / len(analysis):6.1%})")
    print("\nB/C. Oracle gap and aligner spread:")
    for column, label in (
        ("oracle_gap", "Second-best minus best"),
        ("aligner_error_spread", "Maximum minus minimum"),
    ):
        values_ms = analysis[column] * 1000
        print(
            f"  {label:<28} mean={values_ms.mean():8.3f} ms  "
            f"median={values_ms.median():8.3f} ms  "
            f"p90={values_ms.quantile(0.90):8.3f} ms"
        )

    valid_features = features.loc[analysis.index].reset_index(drop=True)
    analysis = analysis.reset_index(drop=True)
    associations = _feature_associations(valid_features, analysis)
    if not associations.empty:
        print("\nD. Strongest feature associations (Spearman):")
        columns = [
            "feature",
            "oracle_gap_spearman",
            "aligner_error_spread_spearman",
            "best_error_spearman",
        ]
        print(associations[columns].head(15).to_string(index=False))

    for feature_name in (
        "aligners_agree_on_label",
        "aligners_agree_on_type",
        "aligners_agree_on_word_position",
        "all_aligners_present",
        "maus_one_to_many",
        "mfa_one_to_many",
        "whisperx_one_to_many",
        "word_position_initial",
        "word_position_medial",
        "word_position_final",
    ):
        _print_oracle_group(analysis, valid_features, feature_name)
    for feature_name in (
        "onset_range",
        "onset_std",
        "duration_std",
        "duration_range",
        "n_aligners_available",
    ):
        _print_oracle_numeric_bins(analysis, valid_features, feature_name)

    RESULTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    analysis.to_csv(ORACLE_GAP_RESULTS_PATH, index=False)
    if not associations.empty:
        associations.to_csv(ORACLE_FEATURE_RESULTS_PATH, index=False)
    print(f"\nSaved cluster analysis: {ORACLE_GAP_RESULTS_PATH}")
    if not associations.empty:
        print(f"Saved feature associations: {ORACLE_FEATURE_RESULTS_PATH}")
    return True


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def evaluate_predictions(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    model_name: str,
) -> OnsetAlignmentScore:
    """
    Evaluate array of predictions against ground truth.
    
    Args:
        predictions: Model predictions (array of onsets)
        ground_truth: Ground truth onsets (array)
        model_name: Name of the model for reporting
        
    Returns:
        OnsetAlignmentScore with all metrics
    """
    errors = predictions - ground_truth
    return compute_score(model_name, errors)


def evaluate_random_forest():
    """
    Load cached RF model results and ground truth, then evaluate.
    """
    
    print("\n" + "=" * 60)
    print("LOADING CACHED RESULTS")
    print("=" * 60)
    
    # Load training results
    results = load_train_results()
    stored_median_score = results["median_baseline_score"]
    stored_rf_score = results["rf_score"]
    rf_corrections = np.asarray(results["rf_corrections"], dtype=float)
    stored_corrected_onsets = np.asarray(results["corrected_onsets"], dtype=float)
    rf_uncertainty = results["rf_uncertainty"]
    
    print(f"\n✓ Loaded RF training results from cache")
    print(f"  - Test corrections shape: {rf_corrections.shape}")
    print(f"  - Uncertainty estimates shape: {rf_uncertainty.shape}")
    
    # Load test dataset for ground truth
    test_data = load_test_dataset()
    y_test = test_data["y"]
    test_speakers = test_data.get("speakers", [])
    
    if hasattr(y_test, 'values'):
        y_test = y_test.values
    y_test = np.asarray(y_test, dtype=float)
    X_test = test_data["X"]
    if "onset_median" not in X_test:
        raise KeyError("Test features must contain the median onset baseline.")
    median_onsets = np.asarray(X_test["onset_median"], dtype=float)

    expected_length = len(y_test)
    if not all(len(values) == expected_length for values in (
        rf_corrections, stored_corrected_onsets, rf_uncertainty, median_onsets,
    )):
        raise ValueError("Cached predictions and test data have inconsistent lengths.")

    corrected_onsets = median_onsets + rf_corrections
    if not np.allclose(corrected_onsets, stored_corrected_onsets):
        raise ValueError("Cached corrected onsets do not match cached corrections.")

    test_metadata = test_data.get("metadata")
    if test_metadata is None:
        raise KeyError("Test dataset must contain metadata for TextGrid export.")
    if len(test_metadata) != len(X_test):
        raise ValueError("Test metadata and feature rows have inconsistent lengths.")
    # export_test_textgrids(test_metadata, rf_corrections)

    median_score = evaluate_predictions(
        median_onsets,
        median_onsets + y_test,
        "median_baseline",
    )
    rf_score = evaluate_predictions(
        corrected_onsets,
        median_onsets + y_test,
        "random_forest_corrected_onset",
    )
    improvements = {
        "mae": (median_score.mae_start - rf_score.mae_start)
        / median_score.mae_start * 100,
        "rmse": (median_score.rmse_start - rf_score.rmse_start)
        / median_score.rmse_start * 100,
        "within_10ms": (rf_score.within_10ms - median_score.within_10ms) * 100,
    }
    if stored_median_score != median_score or stored_rf_score != rf_score:
        print("  Cached scores differ; displaying scores recomputed from cached predictions.")
    
    print(f"✓ Loaded test ground truth")
    print(f"  - Test samples: {len(y_test)}")
    print(f"  - Test speakers ({len(set(test_speakers))}): {sorted(set(test_speakers))}")
    
    # ----- Display Results -----
    print("\n" + "=" * 60)
    print("RANDOM FOREST EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\n--- BASELINE MODEL ---")
    print(f"Model:  {median_score.source}")
    print(f"  MAE:              {median_score.mae_start * 1000:.3f} ms")
    print(f"  Median Abs Error: {median_score.median_abs_error * 1000:.3f} ms")
    print(f"  RMSE:             {median_score.rmse_start * 1000:.3f} ms")
    print(f"  Bias:             {median_score.bias_start * 1000:.3f} ms")
    print(f"  Within 5ms:       {median_score.within_5ms:.1%}")
    print(f"  Within 10ms:      {median_score.within_10ms:.1%}")
    print(f"  Within 20ms:      {median_score.within_20ms:.1%}")
    
    print(f"\n--- RANDOM FOREST MODEL ---")
    print(f"Model:  {rf_score.source}")
    print(f"Configuration: n_estimators=200, random_state=42, n_jobs=-1")
    print(f"  MAE:              {rf_score.mae_start * 1000:.3f} ms")
    print(f"  Median Abs Error: {rf_score.median_abs_error * 1000:.3f} ms")
    print(f"  RMSE:             {rf_score.rmse_start * 1000:.3f} ms")
    print(f"  Bias:             {rf_score.bias_start * 1000:.3f} ms")
    print(f"  Within 5ms:       {rf_score.within_5ms:.1%}")
    print(f"  Within 10ms:      {rf_score.within_10ms:.1%}")
    print(f"  Within 20ms:      {rf_score.within_20ms:.1%}")
    
    print(f"\n--- UNCERTAINTY ESTIMATES (std of tree predictions) ---")
    print(f"  Mean:     {rf_uncertainty.mean():.6f}")
    print(f"  Median:   {np.median(rf_uncertainty):.6f}")
    print(f"  Min:      {rf_uncertainty.min():.6f}")
    print(f"  Max:      {rf_uncertainty.max():.6f}")
    print(f"  Std Dev:  {np.std(rf_uncertainty):.6f}")
    
    # ----- Comparison Table -----
    print("\n" + "=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)
    
    print(f"\n{'Metric':<25} {'Baseline':<20} {'Random Forest':<20} {'Improvement':<15}")
    print("-" * 80)
    
    print(f"{'MAE (ms)':<25} {median_score.mae_start*1000:>15.3f} ms {rf_score.mae_start*1000:>15.3f} ms {improvements['mae']:>10.1f}%")
    
    mae_diff = median_score.median_abs_error - rf_score.median_abs_error
    mae_pct = (mae_diff / median_score.median_abs_error) * 100 if median_score.median_abs_error > 0 else 0
    print(f"{'Median Abs Error (ms)':<25} {median_score.median_abs_error*1000:>15.3f} ms {rf_score.median_abs_error*1000:>15.3f} ms {mae_pct:>10.1f}%")
    
    print(f"{'RMSE (ms)':<25} {median_score.rmse_start*1000:>15.3f} ms {rf_score.rmse_start*1000:>15.3f} ms {improvements['rmse']:>10.1f}%")
    
    print(f"{'Abs Bias (ms)':<25} {abs(median_score.bias_start)*1000:>15.3f} ms {abs(rf_score.bias_start)*1000:>15.3f} ms")
    
    print(f"{'Within 5ms':<25} {median_score.within_5ms:>19.1%} {rf_score.within_5ms:>19.1%}")
    
    print(f"{'Within 10ms':<25} {median_score.within_10ms:>19.1%} {rf_score.within_10ms:>19.1%} {improvements['within_10ms']:>14.1f}pp")
    
    within_20ms_improvement = (rf_score.within_20ms - median_score.within_20ms) * 100
    print(f"{'Within 20ms':<25} {median_score.within_20ms:>19.1%} {rf_score.within_20ms:>19.1%} {within_20ms_improvement:>14.1f}pp")
    
    # ----- Summary Statistics -----
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    print(f"\nDataset:")
    print(f"  Test samples: {len(y_test)}")
    print(f"  Test speakers (disjoint from training): {sorted(set(test_speakers))}")
    
    print(f"\nKey Findings:")
    print(f"  ✓ RF achieves {improvements['mae']:.1f}% improvement in MAE")
    print(f"  ✓ RF reduces RMSE by {improvements['rmse']:.1f}%")
    print(f"  ✓ Model uncertainty estimates available (mean std: {rf_uncertainty.mean():.6f})")
    
    print(f"\nModel Details:")
    print(f"  Random Forest with 200 trees")
    train_data = load_dataset(DATASET_CACHE_DIR / "train.pkl")
    print(f"  Trained on {len(train_data['y'])} training samples")
    print(f"  Evaluated on {len(y_test)} test samples")
    print(f"  Feature dimensionality: {X_test.shape[1]} features")
    
    print("\n" + "=" * 60)


def evaluate_median_baseline(
    collection: AlignmentCollection,
    ground_truth: AlignmentResult,
) -> Tuple[OnsetAlignmentScore, int, int]:
    """
    Run the complete median baseline pipeline for one audio file.

    1. Fuse the individual aligners.
    2. Calculate median onset for every phoneme cluster.
    3. Match the resulting prediction against ground truth.
    4. Calculate onset metrics.
    """

    # Fuse aligners
    clusters: List[PhonemeCluster] = fuse(collection)

    # Median baseline
    model = MedianBaselineModel()

    prediction = model.predict(
        clusters,
        collection.audio_id
    )

    # Evaluate against GT
    return evaluate_prediction(
        prediction=prediction,
        ground_truth=ground_truth,
    )


def evaluate_prediction(
    prediction: AlignmentResult,
    ground_truth: AlignmentResult,
) -> Tuple[OnsetAlignmentScore, int, int]:
    """
    Match a prediction against ground truth and calculate
    onset alignment metrics.

    Ground truth is used only for evaluation. It is not
    involved in creating the prediction.
    """

    matched_groups = match_against_backbone(
        backbone_segments=ground_truth.phonemes,
        candidate_segments=prediction.phonemes,
    )

    errors = []
    unmatched = 0
    for group in matched_groups:

        # No prediction for this GT phoneme.
        if not group.matched_segments:
            unmatched += 1
            continue

        # For the baseline there should normally be exactly
        # one predicted segment per GT segment.
        #
        # If the matcher returns multiple segments, use the
        # earliest onset for now.
        prediction_start = min(
            segment.start
            for segment in group.matched_segments
        )

        ground_truth_start = (
            group.backbone_segment.start
        )

        errors.append(
            prediction_start - ground_truth_start
        )

    if not errors:
        raise RuntimeError(
            "No matched phonemes available for evaluation."
        )

    score = compute_score(
        source=prediction.aligner.value,
        errors=np.asarray(errors),
    )

    total_gt = len(ground_truth.phonemes)

    return score, unmatched, total_gt


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    """
    Main evaluation function.
    """
    print("\n" + "=" * 60)
    print("PHONEME ONSET PREDICTION EVALUATION")
    print("=" * 60)
    
    try:
        # Evaluate Random Forest results
        evaluate_random_forest()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nTo generate results, please run: python src/training/train.py")
        return

    evaluate_oracle_gap_analysis()
    
    print("\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()