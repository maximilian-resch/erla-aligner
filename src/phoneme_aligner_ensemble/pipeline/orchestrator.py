"""
Orchestriert die komplette Pipeline:
Aligner ausführen -> Parsen -> Ensemble-Matching -> Dataset bauen -> Trainieren -> Evaluieren.
"""
from pathlib import Path
import json
import pickle
from typing import List
import numpy as np
import pandas as pd

# --- Aligner ---
from phoneme_aligner_ensemble.aligners.maus.aligner import MAUSAligner
from phoneme_aligner_ensemble.aligners.mfa.aligner import MFAAligner
from phoneme_aligner_ensemble.aligners.whisperX.aligner import WhisperXAligner
from phoneme_aligner_ensemble.aligners.human.parser import HumanParser

# --- Core Datenstrukturen ---
from phoneme_aligner_ensemble.core.alignments import AlignmentResult, AlignmentCollection

# --- Ensemble ---
from phoneme_aligner_ensemble.matcher.fusion import fuse#, attach_ground_truth
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster
from phoneme_aligner_ensemble.matcher.config import BACKBONE_ALIGNER
from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.helper_functions.model_paths import (
    MODEL_METADATA_PATH,
    RESIDUAL_RF_MODEL_PATH,
)

# --- Modelle ---
from phoneme_aligner_ensemble.models.baseline import MedianBaselineModel
from phoneme_aligner_ensemble.models.random_forest import RandomForestModel
from phoneme_aligner_ensemble.dataset_builder.phoneme_features import PhonemeFeatureBuilder
from phoneme_aligner_ensemble.core.phoneme_classes import PhonemeClassifier
from phoneme_aligner_ensemble.helper_functions.textgrid_export import (
    get_audio_duration,
    onset_phone_entries,
    onset_word_entries,
    save_alignment_textgrid,
)
from phoneme_aligner_ensemble.training.review import (
    build_review_records,
    save_review_list,
)

# --- Evaluation ---
from phoneme_aligner_ensemble.training.scores import compute_score, OnsetAlignmentScore

# --- Normalizers: bewusst noch NICHT eingebunden, erst relevant sobald Label-Normalisierung
#     drankommt (aktuell reines Intervall-Matching) ---
# from normalizers.ipaToSampa import IpaToSampaNormalizer


class PipelineOrchestrator:
    """Einstiegspunkt: koordiniert Aligner, Ensemble-Fusion, Dataset-Aufbau, Training, Evaluation."""

    def __init__(
        self,
        audio_dir: Path | None = None,
        transcript_dir: Path | None = None,
        ground_truth_dir: Path | None = None,
    ):
        self.audio_dir = audio_dir
        self.transcript_dir = transcript_dir
        self.ground_truth_dir = ground_truth_dir

        self.maus = MAUSAligner()
        self.mfa = MFAAligner()
        self.whisperx = WhisperXAligner()

    @staticmethod
    def _predicted_segments(clusters, onsets, audio_duration, aligner):
        """Create monotonic output segments from one onset per cluster."""
        segments = []
        previous_start = 0.0
        for cluster, onset in zip(clusters, onsets):
            if not np.isfinite(onset):
                raise ValueError(
                    "Onset correction produced a non-finite value for "
                    f"cluster label {cluster.backbone_segment.label!r}."
                )
            start = max(float(onset), previous_start)
            segment = cluster.backbone_segment
            segments.append(
                type(segment)(
                    label=segment.label,
                    aligner=aligner,
                    start=start,
                    end=start,
                    word_label=segment.word_label,
                    word_position=segment.word_position,
                    word_length=segment.word_length,
                    index_in_word=segment.index_in_word,
                )
            )
            previous_start = start
        for index, segment in enumerate(segments):
            segment.end = (
                segments[index + 1].start
                if index + 1 < len(segments)
                else audio_duration
            )
            if segment.end < segment.start:
                segment.end = segment.start
        return segments

    def run_inference(
        self,
        audio_path: Path,
        transcript_path: Path,
        output_textgrid: Path,
        review_csv: Path,
        review_json: Path | None = None,
        *,
        model_metadata_path: Path = MODEL_METADATA_PATH,
        rf_model_path: Path = RESIDUAL_RF_MODEL_PATH,
    ) -> pd.DataFrame:
        """Run production inference for one audio/transcript pair.

        Ground truth is not loaded. The saved residual RF consumes only
        features generated from the three automatic alignments.
        """
        audio_path = Path(audio_path)
        transcript_path = Path(transcript_path)
        with Path(model_metadata_path).open("r", encoding="utf-8") as file:
            model_metadata = json.load(file)
        with Path(rf_model_path).open("rb") as file:
            rf_model = pickle.load(file)

        collection = AlignmentCollection(
            audio_id=audio_path.stem,
            results=[
                self.maus.align(audio_path, transcript_path),
                self.mfa.align(audio_path, transcript_path),
                self.whisperx.align(audio_path, transcript_path),
            ],
        )
        clusters = fuse(collection)
        feature_builder = PhonemeFeatureBuilder(PhonemeClassifier())
        features = pd.DataFrame(feature_builder.build(clusters))
        feature_names = model_metadata["feature_names"]
        missing = sorted(set(feature_names) - set(features.columns))
        if missing:
            raise ValueError(f"Production features are missing trained columns: {missing}")
        features = features.loc[:, feature_names]

        median_onsets = np.asarray(features["onset_median"], dtype=float)
        rf = RandomForestModel()
        rf.model = rf_model
        corrections, uncertainty = rf.predict_with_uncertainty(features.to_numpy())
        corrected_onsets = median_onsets + corrections
        duration = get_audio_duration(audio_path)
        review_onsets = np.maximum.accumulate(np.asarray(corrected_onsets, dtype=float))
        review_onsets = np.clip(review_onsets, 0.0, duration)

        metadata = pd.DataFrame([
            {
                "audio_id": audio_path.stem,
                "cluster_index": index,
                "phoneme": str(cluster.backbone_segment.label),
                "one_to_many_match": any(
                    len(cluster.members.get(aligner, [])) > 1
                    for aligner in cluster.members
                ),
                "word": cluster.backbone_segment.word_label or "",
                "backbone_start": float(cluster.backbone_segment.start),
                "backbone_end": float(cluster.backbone_segment.end),
                "median_onset": float(median_onsets[index]),
                "corrected_onset": float(review_onsets[index]),
                "review_audio_start": float(review_onsets[index]),
                "review_audio_end": float(
                    review_onsets[index + 1]
                    if index + 1 < len(review_onsets)
                    else duration
                ),
            }
            for index, cluster in enumerate(clusters)
        ])
        review = build_review_records(
            metadata=metadata,
            features=features,
            rf_uncertainty=uncertainty,
            rf_corrections=corrections,
            onset_range_threshold=float(model_metadata["onset_range_threshold"]),
            rf_uncertainty_threshold=float(
                model_metadata["rf_uncertainty_threshold"]
            ),
            include_disagreement=False,
            include_one_to_many=False,
            include_onset_range=False,
            minimum_aligners_available=0,
            include_missing_aligner=False,
        )
        save_review_list(review, Path(review_csv), review_json)

        fused_segments = self._predicted_segments(
            clusters, review_onsets, duration, AlignerType.MEDIAN_BASELINE
        )
        tiers = [
            ("MedianResidualRF-Words", onset_word_entries(fused_segments, duration)),
            ("MedianResidualRF-Phones", onset_phone_entries(fused_segments, duration)),
        ]
        save_alignment_textgrid(Path(output_textgrid), duration, tiers)
        review.attrs["total_candidates"] = len(metadata)
        return review

    def run_aligners(self, audio_id: str) -> AlignmentCollection:
        """Führt alle konfigurierten Aligner für eine Audiodatei aus."""
        audio_path = self.audio_dir / f"{audio_id}.wav"
        transcript_path = self.transcript_dir / f"{audio_id}.txt"

        results: List[AlignmentResult] = [
            self.maus.align(audio_path, transcript_path),
            self.mfa.align(audio_path, transcript_path),
            self.whisperx.align(audio_path, transcript_path),
        ]
        return AlignmentCollection(audio_id=audio_id, results=results)

    def load_ground_truth(self, audio_id: str) -> AlignmentResult:
        """Lädt die manuell annotierte Referenz (TextGrid)."""
        if self.ground_truth_dir is None:
            raise ValueError("ground_truth_dir is required for ground-truth loading.")
        path = self.ground_truth_dir / f"{audio_id}.TextGrid"
        return HumanParser().parse(
            text_grid=path,
            audio_path=self.audio_dir / f"{audio_id}.wav",
        )

    def build_clusters(
        self, collection: AlignmentCollection, ground_truth: AlignmentResult
    ) -> List[PhonemeCluster]:
        """DP-Matching gegen Backbone, danach GT anhängen."""
        backbone_result = next(r for r in collection.results if r.aligner == BACKBONE_ALIGNER)
        clusters = fuse(collection)
        # attach_ground_truth(clusters, backbone_result.phonemes, ground_truth.phonemes)
        return clusters

    def run_for_corpus(self, audio_ids: List[str]) -> List[PhonemeCluster]:
        """Führt Aligner + Matching für den ganzen Korpus aus, sammelt alle Cluster."""
        all_clusters: List[PhonemeCluster] = []
        for audio_id in audio_ids:
            collection = self.run_aligners(audio_id)
            ground_truth = self.load_ground_truth(audio_id)
            all_clusters.extend(self.build_clusters(collection, ground_truth))
        return all_clusters

    def train_and_evaluate(
        self,
        clusters_train: List[PhonemeCluster],
        clusters_test: List[PhonemeCluster],
    ) -> List[OnsetAlignmentScore]:
        """Baseline + RandomForest trainieren, gegen Test-Set evaluieren."""
        from phoneme_aligner_ensemble.training.prepare_dataset import build_baseline_matrix, build_rf_features

        scores: List[OnsetAlignmentScore] = []

        X_base_train, y_train = build_baseline_matrix(clusters_train)
        X_base_test, y_test = build_baseline_matrix(clusters_test)
        baseline = MedianBaselineModel()
        baseline.fit(X_base_train, y_train)
        scores.append(compute_score("baseline_median", baseline.predict(X_base_test), y_test))

        X_rf_train, y_res_train, feature_names = build_rf_features(clusters_train)
        X_rf_test, y_res_test, _ = build_rf_features(clusters_test)
        consensus_test = X_rf_test[:, feature_names.index("consensus_start")]

        rf = RandomForestModel(n_estimators=200, random_state=42)
        rf.fit(X_rf_train, y_res_train)
        residual_pred, uncertainty = rf.predict_with_uncertainty(X_rf_test)
        scores.append(compute_score("random_forest", consensus_test + residual_pred, y_test))

        return scores