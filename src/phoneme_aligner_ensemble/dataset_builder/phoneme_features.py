from collections import Counter

import numpy as np

from phoneme_aligner_ensemble.core.enums import AlignerType, WordPosition
from phoneme_aligner_ensemble.core.phoneme_classes import (
    PhonemeClassifier,
    PhonemeType,
    VowelLength,
    MannerOfArticulation,
)
from phoneme_aligner_ensemble.core.segments import PhonemeSegment
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster


class PhonemeFeatureBuilder:
    """
    Builds one feature row for each PhonemeCluster.

    The feature builder considers the complete cluster, i.e. the
    contributions of all aligners, rather than only the backbone.

    One row corresponds to one fused phoneme cluster.
    """

    def __init__(self, classifier: PhonemeClassifier):
        self.classifier = classifier

    def build(
        self,
        clusters: list[PhonemeCluster],
    ) -> list[dict]:

        rows = []

        for i, cluster in enumerate(clusters):

            previous_cluster = (
                clusters[i - 1]
                if i > 0
                else None
            )

            next_cluster = (
                clusters[i + 1]
                if i < len(clusters) - 1
                else None
            )

            row = {}

            # -------------------------------------------------
            # Current cluster / aligner information
            # -------------------------------------------------

            row.update(
                self._get_cluster_features(cluster)
            )

            # -------------------------------------------------
            # Phonological context
            # -------------------------------------------------

            row.update(
                self._get_context_features(
                    previous_cluster,
                    next_cluster,
                )
            )

            rows.append(row)

        return rows

    # =========================================================
    # Cluster dataset_builder
    # =========================================================

    def _get_cluster_features(
        self,
        cluster: PhonemeCluster,
    ) -> dict:

        features = {}

        merged_segments = {}

        # -----------------------------------------------------
        # First normalize every aligner's contribution
        # to exactly zero or one segment.
        # -----------------------------------------------------

        for aligner, segments in cluster.members.items():

            merged = self._merge_segments(segments)

            merged_segments[aligner] = merged

        # -----------------------------------------------------
        # Per-aligner phonological dataset_builder
        # -----------------------------------------------------

        for aligner, segment in merged_segments.items():

            prefix = aligner.value

            features[f"{prefix}_present"] = (
                segment is not None
            )
            features[f"{prefix}_segment_count"] = len(
                cluster.members.get(aligner, [])
            )
            features[f"{prefix}_one_to_many"] = (
                features[f"{prefix}_segment_count"] > 1
            )

            if segment is None:
                self._add_empty_phoneme_features(
                    features,
                    prefix,
                )
                continue

            self._add_phoneme_features(
                features,
                segment,
                prefix,
            )

        # -----------------------------------------------------
        # Agreement / availability
        # -----------------------------------------------------

        available_segments = [
            segment
            for segment in merged_segments.values()
            if segment is not None
        ]

        features["n_aligners_available"] = (
            len(available_segments)
        )

        features["all_aligners_present"] = (
            len(available_segments) == len(merged_segments)
        )

        features["aligners_agree_on_label"] = (
            self._labels_agree(available_segments)
        )

        features["aligners_agree_on_type"] = (
            self._types_agree(available_segments)
        )

        features["aligners_agree_on_vowel_length"] = (
            self._vowel_lengths_agree(available_segments)
        )

        features["aligners_agree_on_manner"] = (
            self._manners_agree(available_segments)
        )

        # -----------------------------------------------------
        # Temporal agreement
        # -----------------------------------------------------

        starts = [
            segment.start
            for segment in available_segments
        ]

        ends = [
            segment.end
            for segment in available_segments
        ]

        durations = [
            segment.duration
            for segment in available_segments
        ]

        features["onset_median"] = (
            float(np.median(starts))
            if starts
            else np.nan
        )

        features["onset_mean"] = (
            float(np.mean(starts))
            if starts
            else np.nan
        )

        features["onset_std"] = (
            float(np.std(starts))
            if len(starts) > 1
            else 0.0
        )

        features["onset_range"] = (
            float(max(starts) - min(starts))
            if starts
            else np.nan
        )

        features["offset_std"] = (
            float(np.std(ends))
            if len(ends) > 1
            else 0.0
        )

        features["offset_range"] = (
            float(max(ends) - min(ends))
            if ends
            else np.nan
        )

        features["duration_median"] = (
            float(np.median(durations))
            if durations
            else np.nan
        )

        features["duration_std"] = (
            float(np.std(durations))
            if len(durations) > 1
            else 0.0
        )

        # -----------------------------------------------------
        # Individual aligner deviation from consensus
        # -----------------------------------------------------

        median_duration = float(np.median(durations)) if durations else np.nan
        for aligner, segment in merged_segments.items():
            prefix = aligner.value
            features[f"{prefix}_duration"] = (
                segment.duration if segment is not None else np.nan
            )
            features[f"{prefix}_duration_deviation"] = (
                segment.duration - median_duration
                if segment is not None and np.isfinite(median_duration)
                else np.nan
            )

        self._add_pairwise_temporal_features(
            features,
            merged_segments,
            value_name="duration",
            value_getter=lambda segment: segment.duration,
        )

        if starts:

            median_start = float(np.median(starts))

            for aligner, segment in merged_segments.items():

                prefix = aligner.value

                if segment is None:
                    features[
                        f"{prefix}_onset_deviation"
                    ] = np.nan
                else:
                    features[
                        f"{prefix}_onset_deviation"
                    ] = (
                        segment.start - median_start
                    )

            self._add_pairwise_temporal_features(
                features,
                merged_segments,
                value_name="onset",
                value_getter=lambda segment: segment.start,
            )

        # -----------------------------------------------------
        # Word position
        # -----------------------------------------------------

        word_positions = [
            segment.word_position
            for segment in available_segments
            if segment.word_position is not None
        ]

        if word_positions:
            # In the normal case all aligners agree.
            # Use the majority position as the cluster feature.
            position_counts = Counter(word_positions)
            word_position = position_counts.most_common(1)[0][0]

            features["word_position_initial"] = (
                    word_position == WordPosition.INITIAL
            )
            features["word_position_medial"] = (
                    word_position == WordPosition.MEDIAL
            )
            features["word_position_final"] = (
                    word_position == WordPosition.FINAL
            )

            features["aligners_agree_on_word_position"] = (
                    len(set(word_positions)) == 1
            )
        else:
            features["word_position_initial"] = False
            features["word_position_medial"] = False
            features["word_position_final"] = False
            features["aligners_agree_on_word_position"]

        return features

    @staticmethod
    def _add_pairwise_temporal_features(
        features: dict,
        merged_segments: dict[AlignerType, PhonemeSegment | None],
        value_name: str,
        value_getter,
    ) -> None:
        """Add signed and absolute differences for every available pair."""
        aligners = sorted(merged_segments, key=lambda aligner: aligner.value)
        for index, left_aligner in enumerate(aligners):
            left = merged_segments[left_aligner]
            for right_aligner in aligners[index + 1:]:
                right = merged_segments[right_aligner]
                pair = f"{left_aligner.value}_{right_aligner.value}"
                signed_name = f"{pair}_{value_name}_diff"
                absolute_name = f"{pair}_{value_name}_abs_diff"
                if left is None or right is None:
                    features[signed_name] = np.nan
                    features[absolute_name] = np.nan
                    continue
                difference = value_getter(left) - value_getter(right)
                features[signed_name] = difference
                features[absolute_name] = abs(difference)

    # =========================================================
    # Phoneme dataset_builder
    # =========================================================

    def _add_phoneme_features(
        self,
        features: dict,
        segment: PhonemeSegment,
        prefix: str,
    ) -> None:

        phoneme = segment.label

        phoneme_type = self.classifier.get_type(
            phoneme
        )

        # -----------------------------------------------------
        # Type
        # -----------------------------------------------------

        features[f"{prefix}_is_vowel"] = (
            phoneme_type == PhonemeType.VOWEL
        )

        features[f"{prefix}_is_consonant"] = (
            phoneme_type == PhonemeType.CONSONANT
        )

        # -----------------------------------------------------
        # Vowel dataset_builder
        # -----------------------------------------------------

        features[f"{prefix}_vowel_short"] = False
        features[f"{prefix}_vowel_long"] = False
        features[f"{prefix}_vowel_free_diphthong"] = False
        features[f"{prefix}_vowel_centered_diphthong"] = False
        features[f"{prefix}_vowel_unstressed"] = False

        if phoneme_type == PhonemeType.VOWEL:

            vowel_length = (
                self.classifier.get_vowel_length(
                    phoneme
                )
            )

            features[f"{prefix}_vowel_short"] = (
                vowel_length == VowelLength.SHORT
            )

            features[f"{prefix}_vowel_long"] = (
                vowel_length == VowelLength.LONG
            )

            features[f"{prefix}_vowel_free_diphthong"] = (
                vowel_length
                == VowelLength.FREE_DIPHTHONG
            )

            features[f"{prefix}_vowel_centered_diphthong"] = (
                vowel_length
                == VowelLength.CENTERED_DIPHTHONG
            )

            features[f"{prefix}_vowel_unstressed"] = (
                vowel_length
                == VowelLength.UNSTRESSED_VOWEL
            )

        # -----------------------------------------------------
        # Consonant dataset_builder
        # -----------------------------------------------------

        features[f"{prefix}_manner_plosive"] = False
        features[f"{prefix}_manner_fricative"] = False
        features[f"{prefix}_manner_nasal"] = False
        features[f"{prefix}_manner_trill"] = False
        features[f"{prefix}_manner_approximant"] = False
        features[f"{prefix}_manner_lateral_approximant"] = False
        features[f"{prefix}_manner_affricate"] = False
        features[f"{prefix}_manner_glottal_stop"] = False
        features[f"{prefix}_manner_glottalization"] = False

        if phoneme_type == PhonemeType.CONSONANT:

            manner = self.classifier.get_manner(
                phoneme
            )

            features[f"{prefix}_manner_plosive"] = (
                manner == MannerOfArticulation.PLOSIVE
            )

            features[f"{prefix}_manner_fricative"] = (
                manner == MannerOfArticulation.FRICATIVE
            )

            features[f"{prefix}_manner_nasal"] = (
                manner == MannerOfArticulation.NASAL
            )

            features[f"{prefix}_manner_trill"] = (
                manner == MannerOfArticulation.TRILL
            )

            features[f"{prefix}_manner_approximant"] = (
                manner == MannerOfArticulation.APPROXIMANT
            )

            features[f"{prefix}_manner_lateral_approximant"] = (
                manner
                == MannerOfArticulation.LATERAL_APPROXIMANT
            )

            features[f"{prefix}_manner_affricate"] = (
                manner == MannerOfArticulation.AFFRICATE
            )

            features[f"{prefix}_manner_glottal_stop"] = (
                manner == MannerOfArticulation.GLOTTAL_STOP
            )

            features[f"{prefix}_manner_glottalization"] = (
                manner
                == MannerOfArticulation.GLOTTALIZATION
            )

    def _add_empty_phoneme_features(
        self,
        features: dict,
        prefix: str,
    ) -> None:

        features[f"{prefix}_is_vowel"] = False
        features[f"{prefix}_is_consonant"] = False

        features[f"{prefix}_vowel_short"] = False
        features[f"{prefix}_vowel_long"] = False
        features[f"{prefix}_vowel_free_diphthong"] = False
        features[f"{prefix}_vowel_centered_diphthong"] = False
        features[f"{prefix}_vowel_unstressed"] = False

        features[f"{prefix}_manner_plosive"] = False
        features[f"{prefix}_manner_fricative"] = False
        features[f"{prefix}_manner_nasal"] = False
        features[f"{prefix}_manner_trill"] = False
        features[f"{prefix}_manner_approximant"] = False
        features[f"{prefix}_manner_lateral_approximant"] = False
        features[f"{prefix}_manner_affricate"] = False
        features[f"{prefix}_manner_glottal_stop"] = False
        features[f"{prefix}_manner_glottalization"] = False

    # =========================================================
    # Context dataset_builder
    # =========================================================

    def _get_context_features(
        self,
        previous_cluster: PhonemeCluster | None,
        next_cluster: PhonemeCluster | None,
    ) -> dict:

        features = {}

        self._add_context_cluster_features(
            features,
            previous_cluster,
            "previous",
        )

        self._add_context_cluster_features(
            features,
            next_cluster,
            "next",
        )

        return features

    def _add_context_cluster_features(
        self,
        features: dict,
        cluster: PhonemeCluster | None,
        prefix: str,
    ) -> None:

        features[f"{prefix}_exists"] = (
            cluster is not None
        )

        if cluster is None:
            self._add_empty_context_features(
                features,
                prefix,
            )
            return

        # -----------------------------------------------------
        # Aggregate the phonological information across
        # all aligners for the neighbouring cluster.
        # -----------------------------------------------------

        segments = []

        for aligner_segments in cluster.members.values():

            segment = self._merge_segments(
                aligner_segments
            )

            if segment is not None:
                segments.append(segment)

        features[f"{prefix}_n_aligners_available"] = (
            len(segments)
        )

        features[f"{prefix}_is_vowel"] = (
            self._majority_is_vowel(segments)
        )

        features[f"{prefix}_is_consonant"] = (
            self._majority_is_consonant(segments)
        )

        features[f"{prefix}_vowel_short"] = (
            self._majority_vowel_length(
                segments,
                VowelLength.SHORT,
            )
        )

        features[f"{prefix}_vowel_long"] = (
            self._majority_vowel_length(
                segments,
                VowelLength.LONG,
            )
        )

        features[f"{prefix}_vowel_free_diphthong"] = (
            self._majority_vowel_length(
                segments,
                VowelLength.FREE_DIPHTHONG,
            )
        )

        features[f"{prefix}_vowel_centered_diphthong"] = (
            self._majority_vowel_length(
                segments,
                VowelLength.CENTERED_DIPHTHONG,
            )
        )

        features[f"{prefix}_vowel_unstressed"] = (
            self._majority_vowel_length(
                segments,
                VowelLength.UNSTRESSED_VOWEL,
            )
        )

        features[f"{prefix}_manner_plosive"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.PLOSIVE,
            )
        )

        features[f"{prefix}_manner_fricative"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.FRICATIVE,
            )
        )

        features[f"{prefix}_manner_nasal"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.NASAL,
            )
        )

        features[f"{prefix}_manner_trill"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.TRILL,
            )
        )

        features[f"{prefix}_manner_approximant"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.APPROXIMANT,
            )
        )

        features[f"{prefix}_manner_lateral_approximant"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.LATERAL_APPROXIMANT,
            )
        )

        features[f"{prefix}_manner_affricate"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.AFFRICATE,
            )
        )

        features[f"{prefix}_manner_glottal_stop"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.GLOTTAL_STOP,
            )
        )

        features[f"{prefix}_manner_glottalization"] = (
            self._majority_manner(
                segments,
                MannerOfArticulation.GLOTTALIZATION,
            )
        )

    def _add_empty_context_features(
        self,
        features: dict,
        prefix: str,
    ) -> None:

        features[f"{prefix}_n_aligners_available"] = 0

        features[f"{prefix}_is_vowel"] = False
        features[f"{prefix}_is_consonant"] = False

        features[f"{prefix}_vowel_short"] = False
        features[f"{prefix}_vowel_long"] = False
        features[f"{prefix}_vowel_free_diphthong"] = False
        features[f"{prefix}_vowel_centered_diphthong"] = False
        features[f"{prefix}_vowel_unstressed"] = False

        features[f"{prefix}_manner_plosive"] = False
        features[f"{prefix}_manner_fricative"] = False
        features[f"{prefix}_manner_nasal"] = False
        features[f"{prefix}_manner_trill"] = False
        features[f"{prefix}_manner_approximant"] = False
        features[f"{prefix}_manner_lateral_approximant"] = False
        features[f"{prefix}_manner_affricate"] = False
        features[f"{prefix}_manner_glottal_stop"] = False
        features[f"{prefix}_manner_glottalization"] = False

    # =========================================================
    # Segment aggregation
    # =========================================================

    @staticmethod
    def _merge_segments(
        segments: list[PhonemeSegment],
    ) -> PhonemeSegment | None:

        if not segments:
            return None

        if len(segments) == 1:
            return segments[0]

        label = PhonemeFeatureBuilder._aggregate_label(
            segments
        )

        return PhonemeSegment(
            label=label,
            aligner=segments[0].aligner,
            start=min(
                segment.start
                for segment in segments
            ),
            end=max(
                segment.end
                for segment in segments
            ),
            label_normalized=None,
            is_oov=None,
            word_position=segments[0].word_position,
            word_label=segments[0].word_label,
            index_in_word=segments[0].index_in_word,
            word_length=segments[0].word_length,
            confidence=None,
        )

    @staticmethod
    def _aggregate_label(
        segments: list[PhonemeSegment],
    ) -> str:

        labels = [
            segment.label
            for segment in segments
        ]

        # Most frequent label.
        # In the normal case all labels should already
        # represent the same fused phoneme.
        return Counter(labels).most_common(1)[0][0]

    # =========================================================
    # Agreement helpers
    # =========================================================

    def _labels_agree(
            self,
            segments: list[PhonemeSegment],
    ) -> bool:

        if len(segments) <= 1:
            return True

        labels = {
            segment.label
            for segment in segments
        }

        return len(labels) == 1

    def _types_agree(
        self,
        segments: list[PhonemeSegment],
    ) -> bool:

        if len(segments) <= 1:
            return True

        types = {
            self.classifier.get_type(
                segment.label
            )
            for segment in segments
        }

        return len(types) == 1

    def _vowel_lengths_agree(
        self,
        segments: list[PhonemeSegment],
    ) -> bool:

        vowels = [
            segment
            for segment in segments
            if self.classifier.get_type(segment.label)
            == PhonemeType.VOWEL
        ]

        if len(vowels) <= 1:
            return True

        lengths = {
            self.classifier.get_vowel_length(
                segment.label
            )
            for segment in vowels
        }

        return len(lengths) == 1

    def _manners_agree(
        self,
        segments: list[PhonemeSegment],
    ) -> bool:

        consonants = [
            segment
            for segment in segments
            if self.classifier.get_type(segment.label)
            == PhonemeType.CONSONANT
        ]

        if len(consonants) <= 1:
            return True

        manners = {
            self.classifier.get_manner(
                segment.label
            )
            for segment in consonants
        }

        return len(manners) == 1

    # =========================================================
    # Majority helpers for context
    # =========================================================

    def _majority_is_vowel(
        self,
        segments: list[PhonemeSegment],
    ) -> bool:

        return self._majority(
            [
                self.classifier.get_type(segment.label)
                == PhonemeType.VOWEL
                for segment in segments
            ]
        )

    def _majority_is_consonant(
        self,
        segments: list[PhonemeSegment],
    ) -> bool:

        return self._majority(
            [
                self.classifier.get_type(segment.label)
                == PhonemeType.CONSONANT
                for segment in segments
            ]
        )

    def _majority_vowel_length(
        self,
        segments: list[PhonemeSegment],
        target: VowelLength,
    ) -> bool:

        values = [
            self.classifier.get_vowel_length(
                segment.label
            ) == target
            for segment in segments
            if self.classifier.get_type(segment.label)
            == PhonemeType.VOWEL
        ]

        return self._majority(values)

    def _majority_manner(
        self,
        segments: list[PhonemeSegment],
        target: MannerOfArticulation,
    ) -> bool:

        values = [
            self.classifier.get_manner(
                segment.label
            ) == target
            for segment in segments
            if self.classifier.get_type(segment.label)
            == PhonemeType.CONSONANT
        ]

        return self._majority(values)

    @staticmethod
    def _majority(
        values: list[bool],
    ) -> bool:

        if not values:
            return False

        return sum(values) >= len(values) / 2