import pytest

from phoneme_aligner_ensemble.core.enums import AlignerType, WordPosition
from phoneme_aligner_ensemble.core.segments import PhonemeSegment
from phoneme_aligner_ensemble.core.phoneme_classes import PhonemeClassifier
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster
from phoneme_aligner_ensemble.dataset_builder.phoneme_features import PhonemeFeatureBuilder


def make_segment(
    label: str,
    start: float,
    end: float,
    aligner: AlignerType,
    word_position: WordPosition,
) -> PhonemeSegment:
    return PhonemeSegment(
        label=label,
        aligner=aligner,
        start=start,
        end=end,
        word_position=word_position,
    )


@pytest.fixture
def builder():
    return PhonemeFeatureBuilder(
        classifier=PhonemeClassifier()
    )


def test_build_cluster_features(builder):
    """
    One cluster containing three agreeing aligners.

    Expected:
    - one feature row
    - all aligners identify a vowel
    - all aligners identify a long vowel
    - all aligners agree on phoneme type
    - all aligners agree on vowel length
    - all aligners are present
    - temporal consensus dataset_builder are calculated
    """

    backbone = make_segment(
        label="a:",
        start=1.00,
        end=1.20,
        aligner=AlignerType.MAUS,
        word_position=WordPosition.INITIAL,
    )

    mfa = make_segment(
        label="a:",
        start=1.02,
        end=1.22,
        aligner=AlignerType.MFA,
        word_position=WordPosition.INITIAL,
    )

    whisper = make_segment(
        label="a:",
        start=0.98,
        end=1.18,
        aligner=AlignerType.WHISPERX,
        word_position=WordPosition.INITIAL,
    )

    cluster = PhonemeCluster(
        backbone_segment=backbone,
        members={
            AlignerType.MAUS: [backbone],
            AlignerType.MFA: [mfa],
            AlignerType.WHISPERX: [whisper],
        },
    )

    rows = builder.build([cluster])

    assert len(rows) == 1

    row = rows[0]

    # -----------------------------------------------------
    # Per-aligner phoneme dataset_builder
    # -----------------------------------------------------

    assert row["maus_is_vowel"] is True
    assert row["maus_is_consonant"] is False
    assert row["maus_vowel_long"] is True

    assert row["mfa_is_vowel"] is True
    assert row["mfa_is_consonant"] is False
    assert row["mfa_vowel_long"] is True

    assert row["whisperx_is_vowel"] is True
    assert row["whisperx_is_consonant"] is False
    assert row["whisperx_vowel_long"] is True

    # -----------------------------------------------------
    # Aligner availability / agreement
    # -----------------------------------------------------

    assert row["n_aligners_available"] == 3
    assert row["all_aligners_present"] is True

    assert row["aligners_agree_on_label"] is True
    assert row["aligners_agree_on_type"] is True
    assert row["aligners_agree_on_vowel_length"] is True
    assert row["aligners_agree_on_manner"] is True
    assert row["aligners_agree_on_word_position"] is True

    # -----------------------------------------------------
    # Temporal consensus
    # -----------------------------------------------------

    assert row["onset_median"] == pytest.approx(1.00)
    assert row["onset_mean"] == pytest.approx((1.00 + 1.02 + 0.98) / 3)

    assert row["onset_range"] == pytest.approx(0.04)

    assert row["duration_median"] == pytest.approx(0.20)

    # -----------------------------------------------------
    # Individual deviations from median onset
    # -----------------------------------------------------

    assert row["maus_onset_deviation"] == pytest.approx(0.00)
    assert row["mfa_onset_deviation"] == pytest.approx(0.02)
    assert row["whisperx_onset_deviation"] == pytest.approx(-0.02)
    assert row["maus_segment_count"] == 1
    assert row["maus_one_to_many"] is False
    assert row["maus_mfa_onset_abs_diff"] == pytest.approx(0.02)
    assert row["maus_whisperx_onset_abs_diff"] == pytest.approx(0.02)
    assert row["mfa_whisperx_onset_abs_diff"] == pytest.approx(0.04)
    assert row["maus_duration_deviation"] == pytest.approx(0.0)
    assert row["mfa_whisperx_duration_abs_diff"] == pytest.approx(0.0)


def test_build_cluster_with_disagreement(builder):
    """
    Two aligners identify a vowel, one identifies a consonant.

    The builder must preserve the per-aligner information and
    expose the disagreement on cluster level.
    """

    maus = make_segment(
        label="a:",
        start=1.00,
        end=1.20,
        aligner=AlignerType.MAUS,
        word_position=WordPosition.INITIAL,
    )

    mfa = make_segment(
        label="a:",
        start=1.02,
        end=1.22,
        aligner=AlignerType.MFA,
        word_position=WordPosition.INITIAL,
    )

    whisper = make_segment(
        label="t",
        start=0.99,
        end=1.10,
        aligner=AlignerType.WHISPERX,
        word_position=WordPosition.MEDIAL,
    )

    cluster = PhonemeCluster(
        backbone_segment=maus,
        members={
            AlignerType.MAUS: [maus],
            AlignerType.MFA: [mfa],
            AlignerType.WHISPERX: [whisper],
        },
    )

    rows = builder.build([cluster])

    assert len(rows) == 1

    row = rows[0]

    # -----------------------------------------------------
    # Per-aligner phoneme information
    # -----------------------------------------------------

    assert row["maus_is_vowel"] is True
    assert row["maus_is_consonant"] is False
    assert row["maus_vowel_long"] is True

    assert row["mfa_is_vowel"] is True
    assert row["mfa_is_consonant"] is False
    assert row["mfa_vowel_long"] is True

    assert row["whisperx_is_vowel"] is False
    assert row["whisperx_is_consonant"] is True
    assert row["whisperx_manner_plosive"] is True

    # -----------------------------------------------------
    # Availability
    # -----------------------------------------------------

    assert row["n_aligners_available"] == 3
    assert row["all_aligners_present"] is True

    # -----------------------------------------------------
    # Agreement
    # -----------------------------------------------------

    assert row["aligners_agree_on_label"] is False

    # Vowel vs consonant -> disagreement.
    assert row["aligners_agree_on_type"] is False

    # Only the two vowels have a meaningful vowel-length
    # classification. Both agree on long.
    assert row["aligners_agree_on_vowel_length"] is True

    # The only consonant is a plosive, so there is no
    # disagreement among consonants regarding manner.
    assert row["aligners_agree_on_manner"] is True

    assert row["aligners_agree_on_word_position"] is False

    # -----------------------------------------------------
    # Temporal consensus
    # -----------------------------------------------------

    assert row["onset_median"] == pytest.approx(1.00)

    assert row["onset_range"] == pytest.approx(0.03)

    assert row["offset_range"] == pytest.approx(0.12)