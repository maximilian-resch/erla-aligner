"""
Dynamic programming matcher for aligning phoneme intervals of several aligner systems.
"""

import csv
from pathlib import Path
from typing import List, Optional, Tuple

from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.core.segments import PhonemeSegment
from phoneme_aligner_ensemble.matcher.config import (
    ALIGNER_CAPABILITIES,
    GLOTTAL_LABELS,
    MATCHING_RESULTS_DIR,
    MAX_MERGE,
    SILENCE_LABELS,
    SKIP_COST,
)
from phoneme_aligner_ensemble.matcher.cost import group_cost
from phoneme_aligner_ensemble.matcher.matcher_types import MatchedGroup


Choice = Tuple[int, int, Optional[List[PhonemeSegment]]]


def match_against_backbone(
    backbone_segments: List[PhonemeSegment],
    candidate_segments: List[PhonemeSegment],
) -> List[MatchedGroup]:
    """
    Match candidate segments against a configured backbone.

    The DP supports 1:0, 0:1, 1:1 and 1:N matches up to MAX_MERGE candidate segments.
    """
    if not backbone_segments:
        return []

    candidate_aligner = candidate_segments[0].aligner if candidate_segments else None
    if candidate_aligner is None:
        return [
            MatchedGroup(backbone_segment=segment, matched_segments=[], cost=get_skip_cost(segment, None))
            for segment in backbone_segments
        ]

    n = len(backbone_segments)
    m = len(candidate_segments)

    dp = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    back: List[List[Optional[Choice]]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            current = dp[i][j]
            if current == float("inf"):
                continue

            if i < n:
                cost = current + get_skip_cost(backbone_segments[i], candidate_aligner)
                if cost < dp[i + 1][j]:
                    dp[i + 1][j] = cost
                    back[i + 1][j] = (i, j, None)

            if j < m:
                cost = current + SKIP_COST
                if cost < dp[i][j + 1]:
                    dp[i][j + 1] = cost
                    back[i][j + 1] = (i, j, None)

            if i < n:
                max_group_size = min(MAX_MERGE, m - j)
                for group_size in range(1, max_group_size + 1):
                    candidates = candidate_segments[j : j + group_size]
                    cost = current + group_cost(backbone_segments[i], candidates)
                    if cost < dp[i + 1][j + group_size]:
                        dp[i + 1][j + group_size] = cost
                        back[i + 1][j + group_size] = (i, j, candidates)

    return _backtrack(dp, back, backbone_segments, n, m)


def export_match_summary(
    backbone_segments: List[PhonemeSegment],
    matched_groups: List[MatchedGroup],
    aligner: AlignerType,
    output_dir: Path | str | None = None,
    output_file: Path | str | None = None,
    append: bool = False,
) -> Path:
    """Write a compact CSV summary for human inspection of the matching decisions.

    When `output_file` is provided, all aligners can write into the same CSV file by
    passing `append=True` for subsequent aligners.
    """
    if output_dir is None:
        output_dir = MATCHING_RESULTS_DIR
    if output_file is None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        file_name = f"matching_summary_{aligner.name.lower()}.csv"
        csv_path = output_path / file_name
    else:
        csv_path = Path(output_file)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for backbone_segment, group in zip(backbone_segments, matched_groups):
        matched_labels = [
            str(segment.label) if segment.label is not None else "None"
            for segment in group.matched_segments
        ]
        matched_starts = [segment.start for segment in group.matched_segments]
        matched_ends = [segment.end for segment in group.matched_segments]

        if not matched_labels:
            match_type = "1:0"
        elif len(matched_labels) == 1:
            match_type = "1:1"
        else:
            match_type = "1:N"

        rows.append(
            {
                "word": backbone_segment.word_label or "",
                "backbone_label": str(backbone_segment.label) if backbone_segment.label is not None else "None",
                "backbone_start": backbone_segment.start,
                "backbone_end": backbone_segment.end,
                "aligned_label": "; ".join(matched_labels),
                "aligned_start": "; ".join(str(value) for value in matched_starts),
                "aligned_end": "; ".join(str(value) for value in matched_ends),
                "match_type": match_type,
                "score": group.cost,
                "aligner": aligner.value,
            }
        )

    mode = "a" if append and csv_path.exists() else "w"
    with csv_path.open(mode, newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "word",
                "backbone_label",
                "backbone_start",
                "backbone_end",
                "aligned_label",
                "aligned_start",
                "aligned_end",
                "match_type",
                "score",
                "aligner",
            ],
        )
        if mode == "w" or not csv_path.exists() or csv_path.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(rows)

    return csv_path


def _backtrack(
    dp,
    back,
    backbone_segments,
    i,
    j,
):
    """
    Reconstruct the optimal path.
    """
    result = []

    while i > 0 or j > 0:
        previous = back[i][j]

        if previous is None:
            raise RuntimeError("No valid DP path found")

        prev_i, prev_j, candidates = previous

        if prev_i < i:
            result.append(
                MatchedGroup(
                    backbone_segment=backbone_segments[i - 1],
                    matched_segments=candidates or [],
                    cost=dp[i][j] - dp[prev_i][prev_j],
                )
            )

        i = prev_i
        j = prev_j

    result.reverse()
    assert len(result) == len(backbone_segments)
    return result


def get_skip_cost(segment: PhonemeSegment, aligner: AlignerType | None) -> float:
    if aligner is None:
        return SKIP_COST

    capabilities = ALIGNER_CAPABILITIES[aligner]
    label = str(segment.label_normalized or segment.label or "").strip()

    if label in GLOTTAL_LABELS and not capabilities.has_glottal:
        return 0.1

    if label in SILENCE_LABELS and not capabilities.models_silence:
        return 0.1

    return SKIP_COST
