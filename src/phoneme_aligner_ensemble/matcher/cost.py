from __future__ import annotations

from typing import Iterable, List

from phoneme_aligner_ensemble.core.segments import PhonemeSegment
from phoneme_aligner_ensemble.matcher.config import (
    ALIGNER_CAPABILITIES,
    COMPOSITE_LABELS,
    GLOTTAL_LABELS,
    LABEL_ALIASES,
    SILENCE_LABELS,
)


def _label_variants(label: str | None) -> set[str]:
    if label is None:
        return set()

    raw_label = str(label).strip()
    if not raw_label:
        return {""}

    if raw_label in LABEL_ALIASES:
        return set(LABEL_ALIASES[raw_label])

    if raw_label in COMPOSITE_LABELS:
        return set(COMPOSITE_LABELS[raw_label])

    if raw_label in GLOTTAL_LABELS:
        return {"glottal"}

    if raw_label in SILENCE_LABELS:
        return {"silence"}

    return {raw_label}


def label_compatible(backbone_label: str | None, candidate_labels: Iterable[str | None]) -> bool:
    """Check whether the backbone label and the candidate label(s) are compatible."""
    candidate_list = [seg for seg in candidate_labels if seg is not None]
    if not candidate_list:
        return False

    backbone = str(backbone_label or "").strip()
    if not backbone:
        return False

    backbone_variants = _label_variants(backbone)
    candidate_variants: set[str] = set()
    for candidate_label in candidate_list:
        candidate_variants |= _label_variants(str(candidate_label).strip())

    if backbone_variants & candidate_variants:
        return True

    if "-" in backbone and len(candidate_list) == 1:
        backbone_parts = {part.strip() for part in backbone.split("-") if part.strip()}
        if backbone_parts & candidate_variants:
            return True

    if backbone in COMPOSITE_LABELS and len(candidate_list) > 1:
        composite_parts = set(COMPOSITE_LABELS[backbone])
        if composite_parts & candidate_variants:
            return True

    return False


def group_cost(
    backbone_segment: PhonemeSegment,
    candidate_segments: List[PhonemeSegment],
) -> float:

    if not candidate_segments:
        return float("inf")

    group_start = min(segment.start for segment in candidate_segments)
    group_end = max(segment.end for segment in candidate_segments)
    backbone_start = backbone_segment.start
    backbone_end = backbone_segment.end

    backbone_duration = max(backbone_end - backbone_start, 1e-9)
    group_duration = max(group_end - group_start, 1e-9)

    intersection = max(
        0.0,
        min(backbone_end, group_end) - max(backbone_start, group_start),
    )

    overlap = asymmetric_overlap(backbone_start, backbone_end, group_start, group_end)
    coverage_backbone = intersection / backbone_duration
    coverage_candidate = intersection / group_duration

    cost = 100.0 * (1.0 - overlap)
    cost += 60.0 * (1.0 - coverage_backbone)
    cost += 35.0 * (1.0 - coverage_candidate)
    cost += abs(backbone_start - group_start) / backbone_duration * 40.0
    cost += abs(backbone_end - group_end) / backbone_duration * 25.0

    ordered = sorted(candidate_segments, key=lambda segment: segment.start)
    for previous, current in zip(ordered, ordered[1:]):
        if current.start > previous.end:
            cost += (current.start - previous.end) * 5.0

    if len(candidate_segments) > 1 and not _is_group_contiguous(candidate_segments):
        cost += 15.0

    if (
        "-" in str(backbone_segment.label or "")
        and len(candidate_segments) > 1
        and str(backbone_segment.label) not in COMPOSITE_LABELS
    ):
        cost += 1000.0

    label_match = label_compatible(
        backbone_segment.label,
        [segment.label for segment in candidate_segments],
    )
    if label_match:
        cost -= 18.0
    else:
        cost += 25.0

    if backbone_segment.word_label is not None:
        group_words = {
            segment.word_label
            for segment in candidate_segments
            if segment.word_label is not None
        }
        if group_words and backbone_segment.word_label not in group_words:
            cost += 25.0
        elif backbone_segment.word_label in group_words:
            cost -= 10.0

    candidate_positions = [
        segment.index_in_word
        for segment in candidate_segments
        if segment.index_in_word is not None
    ]
    if (
        backbone_segment.index_in_word is not None
        and candidate_positions
        and backbone_segment.index_in_word in candidate_positions
    ):
        cost -= 8.0
    elif (
        backbone_segment.index_in_word is not None
        and candidate_positions
        and backbone_segment.index_in_word not in candidate_positions
    ):
        cost += 8.0

    return cost


def _is_group_contiguous(candidate_segments: List[PhonemeSegment]) -> bool:
    ordered = sorted(candidate_segments, key=lambda segment: segment.start)
    for previous, current in zip(ordered, ordered[1:]):
        if current.start > previous.end:
            return False
    return True


def asymmetric_overlap(
    backbone_start: float,
    backbone_end: float,
    candidate_start: float,
    candidate_end: float,
) -> float:
    """
    Overlap relative to the backbone duration.
    """

    intersection = max(
        0.0,
        min(backbone_end, candidate_end) - max(backbone_start, candidate_start),
    )

    backbone_duration = backbone_end - backbone_start
    candidate_duration = candidate_end - candidate_start
    lower_duration = min(candidate_duration, backbone_duration)

    if lower_duration <= 0:
        return 0.0

    return intersection / lower_duration