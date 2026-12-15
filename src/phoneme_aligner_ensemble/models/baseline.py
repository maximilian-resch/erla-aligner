import numpy as np

from .base import BaseModel
from phoneme_aligner_ensemble.core import (
    AlignmentResult,
    PhonemeSegment,
    AlignerType,
)
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster


class MedianBaselineModel():
    """
    Simple unsupervised baseline.

    For each fused phoneme cluster, the predicted onset is the
    median of all available aligner onsets.
    """

    def fit(self, X, y=None):
        """
        No training required.

        The model is completely unsupervised and simply computes
        the median over the available aligner predictions.
        """
        return self

    def predict(
        self,
        clusters: list[PhonemeCluster],
        audio_id
    ) -> AlignmentResult:
        """
        Generate a median-based AlignmentResult.

        For every phoneme cluster:
            predicted_start = median(all available aligner starts)

        The backbone segment is used for:
            - label
            - end time
            - word information

        Missing aligner predictions are ignored.
        """

        if not clusters:
            raise ValueError(
                "Cannot predict from an empty cluster list."
            )

        backbone = clusters[0].backbone_segment

        predicted_phonemes = []

        for cluster in clusters:

            onsets = []
            for segments in cluster.members.values():
                if not segments:
                    continue

                onset = min(segment.start for segment in segments)
                onsets.append(onset)

            if not onsets:
                continue

            median_start = float(
                np.median(onsets)
            )

            backbone_segment = cluster.backbone_segment

            predicted_phonemes.append(
                PhonemeSegment(
                    label=backbone_segment.label,
                    aligner=AlignerType.MEDIAN_BASELINE,
                    start=median_start,
                    end=backbone_segment.end,
                    word_label=backbone_segment.word_label,
                    word_position=backbone_segment.word_position,
                    word_length=backbone_segment.word_length,
                    index_in_word=backbone_segment.index_in_word,
                )
            )

        return AlignmentResult(
            aligner=AlignerType.MEDIAN_BASELINE,
            words=[],
            phonemes=predicted_phonemes,
            audio_id=audio_id,
        )