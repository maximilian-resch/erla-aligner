"""
Build the Random Forest training dataset.

Pipeline:

    cached aligner results
            ↓
          fuse()
            ↓
    human GT as backbone
            ↓
          matching
            ↓
      OnsetDatasetBuilder
            ↓
    complete labeled dataset
            ↓
      story split with disjoint speakers
            ↓
      train / test cache
"""
import numpy as np
import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from phoneme_aligner_ensemble.core import (
    AlignmentCollection,
    AlignmentResult,
    AlignerType,
    PhonemeSegment,
)

from phoneme_aligner_ensemble.matcher.fusion import fuse
from phoneme_aligner_ensemble.matcher.matcher import match_against_backbone

from phoneme_aligner_ensemble.dataset_builder.phoneme_features import PhonemeFeatureBuilder
from phoneme_aligner_ensemble.dataset_builder.dataset_builder import OnsetDatasetBuilder

from phoneme_aligner_ensemble.core.phoneme_classes import PhonemeClassifier
from phoneme_aligner_ensemble.models.baseline import MedianBaselineModel
from phoneme_aligner_ensemble.models.aligner_correction import AlignerCorrection, WhisperxCorrection
from phoneme_aligner_ensemble.training.scores import compute_score
from phoneme_aligner_ensemble.training.aligner_targets import build_aligner_error_targets


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

DATA_ROOT = Path("data")

CACHE_DIR = DATA_ROOT / "cache"
DATASET_NAME = "raw"
CACHE_ALIGNER_NAMES = {
    AlignerType.MAUS: "maus",
    AlignerType.MFA: "mfa",
    AlignerType.WHISPERX: "whisperX",
    AlignerType.HUMAN: "human",
}
DATASET_CACHE_DIR = CACHE_DIR / DATASET_NAME / "dataset"
HUMAN_CACHE_DIR = (
    CACHE_DIR / DATASET_NAME / CACHE_ALIGNER_NAMES[AlignerType.HUMAN] / "internal_rep"
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

ALIGNERS = [
    AlignerType.MAUS,
    AlignerType.MFA,
    AlignerType.WHISPERX,
]

TEST_SIZE = 0.2
RANDOM_STATE = 42


# ---------------------------------------------------------
# Loading
# ---------------------------------------------------------

def load_alignment_result(path: Path) -> AlignmentResult:
    """Load an AlignmentResult from cache."""

    with open(path, "rb") as f:
        return pickle.load(f)


def load_collection(
    audio_id: str,
) -> AlignmentCollection:
    """Load all automatic aligner results for one audio file."""

    results = []

    for aligner in ALIGNERS:

        path = (
            CACHE_DIR
            / DATASET_NAME
            / CACHE_ALIGNER_NAMES[aligner]
            / "internal_rep"
            / f"{audio_id}.pkl"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing cache for {aligner.value}: {path}"
            )

        results.append(
            load_alignment_result(path)
        )

    return AlignmentCollection(
        audio_id=audio_id,
        results=results,
    )


def correct_alignment_collection(
    collection: AlignmentCollection,
    correction_model: AlignerCorrection,
) -> AlignmentCollection:
    """Return a collection with aligner onsets corrected."""
    corrected_results = []
    for result in collection.results:
        shift = correction_model.get_correction(result.aligner)
        if shift == 0.0:
            corrected_results.append(result)
            continue

        corrected_phonemes = [
            PhonemeSegment(
                label=segment.label,
                aligner=segment.aligner,
                start=float(segment.start + shift),
                end=segment.end,
                label_normalized=segment.label_normalized,
                is_oov=segment.is_oov,
                word_position=segment.word_position,
                word_label=segment.word_label,
                index_in_word=segment.index_in_word,
                word_length=segment.word_length,
                confidence=segment.confidence,
            )
            for segment in result.phonemes
        ]
        corrected_results.append(
            AlignmentResult(
                aligner=result.aligner,
                words=result.words,
                phonemes=corrected_phonemes,
                audio_id=result.audio_id,
            )
        )

    return AlignmentCollection(
        audio_id=collection.audio_id,
        results=corrected_results,
    )


def correct_whisperx_collection(
    collection: AlignmentCollection,
    correction_model: WhisperxCorrection | AlignerCorrection,
) -> AlignmentCollection:
    """Backwards compatibility helper."""
    if isinstance(correction_model, AlignerCorrection):
        return correct_alignment_collection(collection, correction_model)
    aligner_corr = AlignerCorrection({AlignerType.WHISPERX: correction_model.correction or 0.0})
    return correct_alignment_collection(collection, aligner_corr)


def fit_aligner_corrections(
    audio_ids: list[str],
    aligners: list[AlignerType] | None = None,
) -> AlignerCorrection:
    """Fit global onset corrections using training recordings only."""
    if aligners is None:
        aligners = ALIGNERS

    correction_model = AlignerCorrection()
    for aligner in aligners:
        aligner_onsets = []
        human_onsets = []

        for audio_id in audio_ids:
            collection = load_collection(audio_id)
            ground_truth = load_alignment_result(HUMAN_CACHE_DIR / f"{audio_id}.pkl")
            aligner_result = next(
                (result for result in collection.results if result.aligner == aligner),
                None,
            )
            if aligner_result is None:
                continue

            matched_groups = match_against_backbone(
                backbone_segments=ground_truth.phonemes,
                candidate_segments=aligner_result.phonemes,
            )
            for group in matched_groups:
                if not group.matched_segments:
                    continue
                human_onset = group.backbone_segment.start
                cand_onset = min(
                    segment.start for segment in group.matched_segments
                )
                if np.isfinite(human_onset) and np.isfinite(cand_onset):
                    human_onsets.append(human_onset)
                    aligner_onsets.append(cand_onset)

        if aligner_onsets and human_onsets:
            correction_model.fit_single(aligner, aligner_onsets, human_onsets)

    return correction_model


def fit_whisperx_correction(audio_ids: list[str]) -> WhisperxCorrection:
    """Backwards compatibility helper."""
    corrections = fit_aligner_corrections(audio_ids, [AlignerType.WHISPERX])
    model = WhisperxCorrection()
    model.correction = corrections.get_correction(AlignerType.WHISPERX)
    return model


# ---------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------

def build_audio_dataset(
    audio_id: str,
    dataset_builder: OnsetDatasetBuilder,
    correction_model: AlignerCorrection,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:

    collection = correct_alignment_collection(
        load_collection(audio_id),
        correction_model,
    )

    ground_truth = load_alignment_result(
        HUMAN_CACHE_DIR / f"{audio_id}.pkl"
    )

    # -----------------------------------------------------
    # 1. Fuse automatic aligners
    # -----------------------------------------------------

    clusters = fuse(collection)

    # -----------------------------------------------------
    # 2. Create exactly the same median prediction
    #    that is used by the existing baseline
    # -----------------------------------------------------

    model = MedianBaselineModel()

    prediction = model.predict(
        clusters,
        audio_id,
    )

    # -----------------------------------------------------
    # 3. Match the median prediction against human GT
    # -----------------------------------------------------

    matched_groups = match_against_backbone(
        backbone_segments=ground_truth.phonemes,
        candidate_segments=prediction.phonemes,
    )

    # -----------------------------------------------------
    # 4. Associate prediction segments with their clusters
    #
    # prediction.phonemes are generated from clusters.
    # Therefore we can recover the originating cluster
    # using object identity.
    # -----------------------------------------------------

    if len(prediction.phonemes) != len(clusters):
        raise RuntimeError(
            f"Mismatch for {audio_id}: "
            f"{len(prediction.phonemes)} predictions vs "
            f"{len(clusters)} clusters"
        )

    prediction_to_cluster = {
        id(predicted_segment): cluster
        for cluster, predicted_segment
        in zip(clusters, prediction.phonemes)
    }

    # -----------------------------------------------------
    # 5. Build training examples
    #
    # Target:
    #
    #     human_onset - median_prediction_onset
    #
    # This is the correction the Random Forest should learn.
    # -----------------------------------------------------

    matched_clusters = []
    onset_offsets = []
    ground_truth_onsets = []
    cluster_metadata = []

    for group in matched_groups:

        if not group.matched_segments:
            continue

        # There should normally be exactly one prediction
        # for one GT phoneme.
        for predicted_segment in group.matched_segments:

            cluster = prediction_to_cluster.get(
                id(predicted_segment)
            )

            if cluster is None:
                raise RuntimeError(
                    f"Matcher returned a prediction segment "
                    f"that cannot be associated with a cluster "
                    f"for {audio_id}"
                )

            human_onset = group.backbone_segment.start
            predicted_onset = predicted_segment.start

            offset = human_onset - predicted_onset

            matched_clusters.append(cluster)
            onset_offsets.append(offset)
            ground_truth_onsets.append(human_onset)
            cluster_metadata.append(serialize_cluster(cluster))

    # -----------------------------------------------------
    # 6. Validate
    # -----------------------------------------------------

    if not matched_clusters:
        raise RuntimeError(
            f"No matched phonemes for audio {audio_id}"
        )

    if len(matched_clusters) != len(onset_offsets):
        raise RuntimeError(
            f"Mismatch for {audio_id}: "
            f"{len(matched_clusters)} clusters vs "
            f"{len(onset_offsets)} offsets"
        )

    # -----------------------------------------------------
    # DEBUG
    # -----------------------------------------------------

    offsets = np.asarray(onset_offsets)

    print(
        f"  Median baseline abs error: "
        f"{np.median(np.abs(offsets)) * 1000:.3f} ms"
    )

    print(
        f"  Mean baseline abs error:   "
        f"{np.mean(np.abs(offsets)) * 1000:.3f} ms"
    )

    print(
        f"  Baseline RMSE:             "
        f"{np.sqrt(np.mean(offsets ** 2)) * 1000:.3f} ms"
    )

    print(
        f"  Baseline bias:              "
        f"{np.mean(offsets) * 1000:.3f} ms"
    )

    # -----------------------------------------------------
    # 7. Build X and y
    # -----------------------------------------------------

    X, y = dataset_builder.build(
        clusters=matched_clusters,
        human_onsets=onset_offsets,
    )
    if len(X) != len(cluster_metadata):
        raise RuntimeError("Cluster metadata and feature rows have inconsistent lengths.")
    reliability_targets = build_aligner_error_targets(
        clusters=matched_clusters,
        ground_truth_onsets=ground_truth_onsets,
    )
    cluster_metadata = pd.DataFrame(cluster_metadata)
    cluster_metadata = pd.concat(
        [cluster_metadata.reset_index(drop=True), reliability_targets.reset_index(drop=True)],
        axis=1,
    )
    return X, y, cluster_metadata


def serialize_cluster(cluster) -> dict:
    """Keep raw cluster members available for later human review."""
    result = {
        "backbone_label": cluster.backbone_segment.label,
        "backbone_start": cluster.backbone_segment.start,
        "backbone_end": cluster.backbone_segment.end,
        "word": cluster.backbone_segment.word_label or "",
        "one_to_many_match": False,
    }
    for aligner, segments in cluster.members.items():
        prefix = aligner.value
        result[f"{prefix}_labels"] = [segment.label for segment in segments]
        result[f"{prefix}_starts"] = [segment.start for segment in segments]
        result[f"{prefix}_ends"] = [segment.end for segment in segments]
        if len(segments) > 1:
            result["one_to_many_match"] = True
    return result


def build_alignment_only_dataset(
    audio_id: str,
    feature_builder: PhonemeFeatureBuilder,
    correction_model: AlignerCorrection | WhisperxCorrection,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build inference features from aligners without loading human labels."""
    if isinstance(correction_model, WhisperxCorrection):
        aligner_corr = AlignerCorrection({AlignerType.WHISPERX: correction_model.correction or 0.0})
    else:
        aligner_corr = correction_model
    collection = correct_alignment_collection(
        load_collection(audio_id),
        aligner_corr,
    )
    clusters = fuse(collection)
    feature_rows = feature_builder.build(clusters)
    metadata = pd.DataFrame(
        [
            {
                **serialize_cluster(cluster),
                "audio_id": audio_id,
            }
            for cluster in clusters
        ]
    )
    features = pd.DataFrame(feature_rows)
    if len(features) != len(metadata):
        raise RuntimeError("Inference metadata and feature rows have inconsistent lengths.")
    return features, metadata

# ---------------------------------------------------------
# Speaker extraction
# ---------------------------------------------------------

def get_speaker_id(audio_id: str) -> str:
    """
    Extract speaker ID from an audio ID.

    Example:
        erld4580 -> erl
        heid4590 -> hei

    The final four digits identify the story.
    """

    if len(audio_id) <= 4 or not audio_id[-4:].isdigit():
        raise ValueError(f"Cannot extract speaker ID from audio ID: {audio_id}")
    return audio_id[:-4]


def get_story_id(audio_id: str) -> str:
    """Extract the story ID from an audio ID."""
    if len(audio_id) < 4 or not audio_id[-4:].isdigit():
        raise ValueError(f"Cannot extract story ID from audio ID: {audio_id}")
    return audio_id[-4:]


def split_audio_ids_by_story(
    audio_ids: list[str],
    test_size: float,
    random_state: int,
) -> tuple[list[str], list[str]]:
    """Assign complete stories to splits and keep each speaker in one split.

    If a speaker recorded stories assigned to both splits, only the recording
    from one deterministically selected story is retained.
    """
    stories = sorted({get_story_id(audio_id) for audio_id in audio_ids})
    if len(stories) < 2:
        raise ValueError("At least two stories are required for a split.")

    train_stories, test_stories = train_test_split(
        stories,
        test_size=test_size,
        random_state=random_state,
    )
    train_stories = set(train_stories)
    test_stories = set(test_stories)

    speaker_stories: dict[str, set[str]] = {}
    for audio_id in audio_ids:
        speaker_stories.setdefault(get_speaker_id(audio_id), set()).add(
            get_story_id(audio_id)
        )

    rng = np.random.default_rng(random_state)
    retained_story: dict[str, str] = {}
    for speaker, speaker_story_ids in speaker_stories.items():
        if speaker_story_ids & train_stories and speaker_story_ids & test_stories:
            retained_story[speaker] = str(
                rng.choice(sorted(speaker_story_ids))
            )

    def retain(audio_id: str) -> bool:
        speaker = get_speaker_id(audio_id)
        story = get_story_id(audio_id)
        return (
            speaker not in retained_story
            or retained_story[speaker] == story
        )

    train_audio_ids = sorted(
        audio_id
        for audio_id in audio_ids
        if get_story_id(audio_id) in train_stories and retain(audio_id)
    )
    test_audio_ids = sorted(
        audio_id
        for audio_id in audio_ids
        if get_story_id(audio_id) in test_stories and retain(audio_id)
    )
    if not train_audio_ids or not test_audio_ids:
        raise RuntimeError("Story split removed all recordings from one split.")
    return train_audio_ids, test_audio_ids


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    # -----------------------------------------------------
    # Dataset builder
    # -----------------------------------------------------

    feature_builder = PhonemeFeatureBuilder(
        classifier=PhonemeClassifier()
    )

    dataset_builder = OnsetDatasetBuilder(
        feature_builder=feature_builder
    )

    # -----------------------------------------------------
    # Find all available human recordings
    # -----------------------------------------------------

    audio_files = sorted(
        HUMAN_CACHE_DIR.glob("*.pkl")
    )

    if not audio_files:
        raise RuntimeError(
            "No human ground-truth caches found."
        )

    audio_ids = [
        path.stem
        for path in audio_files
    ]

    print(
        f"Found {len(audio_ids)} audio files."
    )

    train_audio_ids, test_audio_ids = split_audio_ids_by_story(
        audio_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_audio_ids_set = set(train_audio_ids)
    test_audio_ids_set = set(test_audio_ids)
    correction_model = fit_aligner_corrections(train_audio_ids)
    for aligner, corr in correction_model.corrections.items():
        print(
            f"{aligner.value} training correction median: "
            f"{corr * 1000:.3f} ms"
        )

    print()
    print("================================")
    print("Story Split")
    print("================================")
    print(
        f"Train stories: "
        f"{sorted({get_story_id(audio_id) for audio_id in train_audio_ids})}"
    )
    print(
        f"Test stories:  "
        f"{sorted({get_story_id(audio_id) for audio_id in test_audio_ids})}"
    )

    # -----------------------------------------------------
    # Build datasets
    # -----------------------------------------------------

    train_X_parts = []
    train_y_parts = []
    train_metadata_parts = []

    test_X_parts = []
    test_y_parts = []
    test_metadata_parts = []

    for audio_id in audio_ids:

        speaker = get_speaker_id(audio_id)
        if (
            audio_id not in train_audio_ids_set
            and audio_id not in test_audio_ids_set
        ):
            print(
                f"Skipping {audio_id}: "
                "speaker already retained in the other story split."
            )
            continue

        print()
        print(
            f"Building dataset: "
            f"{audio_id} "
            f"(speaker={speaker})"
        )

        X, y, cluster_metadata = build_audio_dataset(
            audio_id=audio_id,
            dataset_builder=dataset_builder,
            correction_model=correction_model,
        )

        print(
            f"  samples: {len(X)}"
        )

        # Keep metadata for later inspection.
        X = X.copy()

        X["audio_id"] = audio_id
        X["speaker"] = speaker
        cluster_metadata["audio_id"] = audio_id
        cluster_metadata["speaker"] = speaker
        cluster_metadata["story"] = get_story_id(audio_id)

        if audio_id in train_audio_ids_set:

            train_X_parts.append(X)
            train_y_parts.append(y)
            train_metadata_parts.append(cluster_metadata)

        elif audio_id in test_audio_ids_set:

            test_X_parts.append(X)
            test_y_parts.append(y)
            test_metadata_parts.append(cluster_metadata)

        else:
            raise RuntimeError(
                f"Audio ID {audio_id} is not assigned to a split."
            )

    # -----------------------------------------------------
    # Combine
    # -----------------------------------------------------

    train_X = pd.concat(
        train_X_parts,
        ignore_index=True,
    )

    train_y = pd.concat(
        train_y_parts,
        ignore_index=True,
    )
    train_metadata = pd.concat(
        train_metadata_parts,
        ignore_index=True,
    )

    test_X = pd.concat(
        test_X_parts,
        ignore_index=True,
    )

    test_y = pd.concat(
        test_y_parts,
        ignore_index=True,
    )
    test_metadata = pd.concat(
        test_metadata_parts,
        ignore_index=True,
    )

    # -----------------------------------------------------
    # Remove metadata from model features
    #
    # Keep metadata separately for evaluation/debugging.
    # -----------------------------------------------------

    train_X = train_X.drop(
        columns=["audio_id", "speaker"]
    )

    test_X = test_X.drop(
        columns=["audio_id", "speaker"]
    )

    # -----------------------------------------------------
    # Validation
    # -----------------------------------------------------

    assert len(train_X) == len(train_y)
    assert len(test_X) == len(test_y)
    assert len(train_X) == len(train_metadata)
    assert len(test_X) == len(test_metadata)

    assert not (
        set(train_metadata["speaker"])
        & set(test_metadata["speaker"])
    )
    assert set(train_metadata["story"]).isdisjoint(test_metadata["story"])
    train_speakers = sorted(train_metadata["speaker"].unique())
    test_speakers = sorted(test_metadata["speaker"].unique())

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    DATASET_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_cache = {
        "X": train_X,
        "y": train_y,
        "metadata": train_metadata,
        "speakers": train_speakers,
        "aligner_corrections": correction_model.to_dict(),
        "whisperx_correction_median": correction_model.get_correction(AlignerType.WHISPERX),
    }

    test_cache = {
        "X": test_X,
        "y": test_y,
        "metadata": test_metadata,
        "speakers": test_speakers,
        "aligner_corrections": correction_model.to_dict(),
        "whisperx_correction_median": correction_model.get_correction(AlignerType.WHISPERX),
    }

    with open(
        DATASET_CACHE_DIR / "train.pkl",
        "wb",
    ) as f:
        pickle.dump(train_cache, f)

    with open(
        DATASET_CACHE_DIR / "test.pkl",
        "wb",
    ) as f:
        pickle.dump(test_cache, f)

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print()
    print("================================")
    print("Dataset Summary")
    print("================================")

    print(
        f"Train samples:   {len(train_X)}"
    )

    print(
        f"Test samples:    {len(test_X)}"
    )

    print(
        f"Features:        {train_X.shape[1]}"
    )

    print(
        f"Train speakers:  {train_speakers}"
    )

    print(
        f"Test speakers:   {test_speakers}"
    )

    print()
    print(
        f"Saved: "
        f"{DATASET_CACHE_DIR / 'train.pkl'}"
    )

    print(
        f"Saved: "
        f"{DATASET_CACHE_DIR / 'test.pkl'}"
    )


if __name__ == "__main__":
    main()
