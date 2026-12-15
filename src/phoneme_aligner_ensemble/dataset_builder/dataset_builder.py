from collections.abc import Sequence

import pandas as pd

from phoneme_aligner_ensemble.dataset_builder.phoneme_features import PhonemeFeatureBuilder
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster


class OnsetDatasetBuilder:
    """
    Builds a supervised learning dataset for phoneme onset prediction.

    X contains the features generated from PhonemeClusters.
    y contains the corresponding human-labeled phoneme onsets.
    """

    def __init__(
        self,
        feature_builder: PhonemeFeatureBuilder,
    ):
        self.feature_builder = feature_builder

    def build(
        self,
        clusters: Sequence[PhonemeCluster],
        human_onsets: Sequence[float],
    ) -> tuple[pd.DataFrame, pd.Series]:

        if len(clusters) != len(human_onsets):
            raise ValueError(
                "Number of clusters must match "
                "number of human onset labels."
            )

        feature_rows = self.feature_builder.build(
            list(clusters)
        )

        X = pd.DataFrame(feature_rows)

        y = pd.Series(
            human_onsets,
            name="human_onset",
            dtype=float,
        )

        return X, y