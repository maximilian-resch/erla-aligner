from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.core.segments import PhonemeSegment
from phoneme_aligner_ensemble.matcher.matcher import match_against_backbone
from phoneme_aligner_ensemble.matcher.config import SKIP_COST


def test_matcher_one_to_two():

    B0 = PhonemeSegment(
        "x",
        AlignerType.MAUS,
        start=0.0,
        end=0.5,
    )

    B1 = PhonemeSegment(
        "aI",
        AlignerType.MAUS,
        start=0.5,
        end=1.5,
    )

    B2 = PhonemeSegment(
        "<p:>",
        AlignerType.MAUS,
        start=1.5,
        end=2.0,
    )

    C0 = PhonemeSegment(
        "x",
        AlignerType.WHISPERX,
        start=0.0,
        end=0.5,
    )

    C1 = PhonemeSegment(
        "a",
        AlignerType.WHISPERX,
        start=0.5,
        end=1.0,
    )

    C2 = PhonemeSegment(
        "I",
        AlignerType.WHISPERX,
        start=1.0,
        end=1.5,
    )

    C3 = PhonemeSegment(
        "<p:>",
        AlignerType.WHISPERX,
        start=1.5,
        end=2.0,
    )


    backbone = [B0, B1, B2]
    candidates = [C0, C1, C2, C3]


    result = match_against_backbone(
        backbone,
        candidates,
    )

    # Architektur-Invariante
    assert len(result) == len(backbone)

    for i, group in enumerate(result):
        assert group.backbone_segment is backbone[i]


    # Inhaltlicher DP-Test
    assert result[0].matched_segments == [C0]

    assert result[1].matched_segments == [
        C1,
        C2,
    ]

    assert result[2].matched_segments == [
        C3,
    ]

    print("\n=== DP Matching Result ===")

    for group in result:
        backbone = group.backbone_segment.label

        candidates = [
            segment.label
            for segment in group.matched_segments
        ]

        print(
            f"{backbone:>5} -> {candidates} | cost={group.cost:.2f}"
        )


def test_matcher_pause_handling():
    B0 = PhonemeSegment(
        "x",
        AlignerType.MAUS,
        start=0.0,
        end=0.5,
    )

    B1 = PhonemeSegment(
        "aI",
        AlignerType.MAUS,
        start=0.5,
        end=2.0,
    )

    B2 = PhonemeSegment(
        "<p:>",
        AlignerType.MAUS,
        start=2.0,
        end=2.5,
    )

    C0 = PhonemeSegment(
        "x",
        AlignerType.WHISPERX,
        start=0.2,
        end=0.6,
    )

    C1 = PhonemeSegment(
        "a",
        AlignerType.WHISPERX,
        start=0.6,
        end=1.5,
    )

    C2 = PhonemeSegment(
        "I",
        AlignerType.WHISPERX,
        start=1.5,
        end=2.5,    # phoneme end includes pause
    )

    backbone = [B0, B1, B2]
    candidates = [C0, C1, C2]


    result = match_against_backbone(
        backbone,
        candidates,
    )

    # # Inhaltlicher DP-Test
    # assert result[0].matched_segments == [C0]
    #
    # assert result[1].matched_segments == [
    #     C1,
    #     C2,
    # ]
    #
    # assert result[2].matched_segments == []
    #
    # # test costs
    # # assert result[0].cost == 0.0    # perfect match
    # # assert result[1].cost == 0.0    # complete overlap on backbone label
    # assert result[2].cost == SKIP_COST  # no good match candidate

    print("\n=== DP Matching Result ===")

    for group in result:
        backbone = group.backbone_segment.label

        candidates = [
            segment.label
            for segment in group.matched_segments
        ]

        print(
            f"{backbone:>5} -> {candidates} | cost={group.cost}"
        )

