"""Build ground-truth onset and per-aligner error metadata."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster


ALIGNER_TYPES = (
    AlignerType.MAUS,
    AlignerType.MFA,
    AlignerType.WHISPERX,
)

PAIRWISE_ALIGNERS = (
    ("maus", "mfa"),
    ("maus", "whisperx"),
    ("mfa", "whisperx"),
)


def _cluster_onset(cluster: PhonemeCluster, aligner: AlignerType) -> float:
    """Return the onset used by the existing median baseline."""
    segments = cluster.members.get(aligner, [])
    if not segments:
        return np.nan
    return float(min(segment.start for segment in segments))


def build_aligner_error_targets(
    clusters: Sequence[PhonemeCluster],
    ground_truth_onsets: Sequence[float],
) -> pd.DataFrame:
    """Build per-aligner signed/absolute errors and oracle targets.

    Ground-truth values are intentionally kept in this target table and are
    never part of the model feature matrix.
    """
    if len(clusters) != len(ground_truth_onsets):
        raise ValueError("Clusters and ground-truth onsets must have equal length.")

    rows = []
    for cluster, ground_truth in zip(clusters, ground_truth_onsets):
        ground_truth = float(ground_truth)
        row = {"ground_truth_onset": ground_truth}
        absolute_errors = {}

        for aligner in ALIGNER_TYPES:
            prefix = aligner.value
            onset = _cluster_onset(cluster, aligner)
            row[f"{prefix}_onset"] = onset
            signed_error = onset - ground_truth if np.isfinite(onset) else np.nan
            absolute_error = abs(signed_error) if np.isfinite(signed_error) else np.nan
            row[f"{prefix}_signed_error"] = signed_error
            row[f"{prefix}_absolute_error"] = absolute_error
            if np.isfinite(absolute_error):
                absolute_errors[prefix] = absolute_error

        for left, right in PAIRWISE_ALIGNERS:
            left_error = row[f"{left}_absolute_error"]
            right_error = row[f"{right}_absolute_error"]
            row[f"{left}_minus_{right}_error"] = (
                left_error - right_error
                if np.isfinite(left_error) and np.isfinite(right_error)
                else np.nan
            )
        for aligner in ALIGNER_TYPES:
            prefix = aligner.value
            signed_error = row[f"{prefix}_signed_error"]
            row[f"{prefix}_signed_residual"] = (
                -signed_error if np.isfinite(signed_error) else np.nan
            )

        if absolute_errors:
            best_error = min(absolute_errors.values())
            winners = sorted(
                name for name, error in absolute_errors.items()
                if np.isclose(error, best_error)
            )
            row["oracle_absolute_error"] = best_error
            row["best_aligner"] = winners[0]
            row["best_aligner_tie"] = len(winners) > 1
        else:
            row["oracle_absolute_error"] = np.nan
            row["best_aligner"] = None
            row["best_aligner_tie"] = False

        rows.append(row)

    return pd.DataFrame(rows)
