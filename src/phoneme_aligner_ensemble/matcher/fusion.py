import csv
from pathlib import Path
from typing import List

from phoneme_aligner_ensemble.core.alignments import AlignmentCollection
from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.matcher.config import BACKBONE_ALIGNER, MATCHING_RESULTS_DIR
from phoneme_aligner_ensemble.matcher.matcher import match_against_backbone
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster


def fuse(
    collection: AlignmentCollection,
    backbone_aligner: AlignerType | None = None,
) -> List[PhonemeCluster]:
    target_backbone = backbone_aligner or BACKBONE_ALIGNER
    backbone_result = next(
        (r for r in collection.results if r.aligner == target_backbone),
        None,
    )
    if backbone_result is None:
        raise ValueError(
            f"No alignment result found for backbone aligner '{target_backbone.name}'."
        )

    clusters = [
        PhonemeCluster(backbone_segment=seg, members={target_backbone: [seg]})
        for seg in backbone_result.phonemes
    ]

    aligner_order = [
        result.aligner for result in collection.results if result.aligner != target_backbone
    ]

    for result in collection.results:
        if result.aligner == target_backbone:
            continue

        matched_groups = match_against_backbone(
            backbone_result.phonemes, result.phonemes
        )

        if len(matched_groups) != len(clusters): raise RuntimeError(
            "Matcher returned an unexpected number " "of matched groups")

        for cluster, group in zip(clusters, matched_groups):
            cluster.members[result.aligner] = group.matched_segments

    _write_cluster_summary_csv(clusters, aligner_order, target_backbone)

    return clusters


def _write_cluster_summary_csv(
    clusters: List[PhonemeCluster],
    aligner_order: List,
    backbone_aligner: AlignerType,
) -> Path:
    output_dir = MATCHING_RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"matching_summary_{backbone_aligner.name.lower()}_backbone.csv"

    fieldnames = [
        "word",
        "backbone_label",
        "backbone_start",
        "backbone_end",
    ]

    for aligner in aligner_order:
        fieldnames.extend(
            [
                f"{aligner.name.lower()}_label",
                f"{aligner.name.lower()}_start",
                f"{aligner.name.lower()}_end",
                f"{aligner.name.lower()}_match_type",
            ]
        )

    rows = []
    for cluster in clusters:
        row = {
            "word": cluster.backbone_segment.word_label or "",
            "backbone_label": str(cluster.backbone_segment.label) if cluster.backbone_segment.label is not None else "None",
            "backbone_start": cluster.backbone_segment.start,
            "backbone_end": cluster.backbone_segment.end,
        }

        for aligner in aligner_order:
            segments = cluster.members.get(aligner, [])
            labels = [
                str(segment.label) if segment.label is not None else "None"
                for segment in segments
            ]
            starts = [segment.start for segment in segments]
            ends = [segment.end for segment in segments]

            if not labels:
                match_type = "1:0"
            elif len(labels) == 1:
                match_type = "1:1"
            else:
                match_type = "1:N"

            row[f"{aligner.name.lower()}_label"] = "; ".join(labels)
            row[f"{aligner.name.lower()}_start"] = "; ".join(str(value) for value in starts)
            row[f"{aligner.name.lower()}_end"] = "; ".join(str(value) for value in ends)
            row[f"{aligner.name.lower()}_match_type"] = match_type

        rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path
