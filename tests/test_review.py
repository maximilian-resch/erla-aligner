import numpy as np
import pandas as pd

from phoneme_aligner_ensemble.training.review import build_review_records


def test_review_records_are_ground_truth_independent():
    features = pd.DataFrame(
        [
            {
                "onset_median": 1.0,
                "onset_range": 0.03,
                "aligners_agree_on_label": False,
                "aligners_agree_on_type": True,
                "n_aligners_available": 2,
            }
        ]
    )
    metadata = pd.DataFrame(
        [
            {
                "audio_id": "sample",
                "word": "Wort",
                "backbone_label": "a:",
                "backbone_start": 1.0,
                "backbone_end": 1.2,
                "maus_labels": ["a:"],
                "mfa_labels": [],
                "whisperx_labels": ["a:"],
                "one_to_many_match": False,
            }
        ]
    )

    result = build_review_records(
        metadata,
        features,
        rf_uncertainty=np.array([0.1]),
        rf_corrections=np.array([0.002]),
        onset_range_threshold=0.02,
        rf_uncertainty_threshold=0.2,
    )

    assert len(result) == 1
    assert result.iloc[0]["backbone_label"] == "a:"
    assert "aligner_label_disagreement" in result.iloc[0]["review_reasons"]
    assert "missing_aligner" in result.iloc[0]["review_reasons"]
    assert "onset_range_above_threshold" in result.iloc[0]["review_reasons"]
