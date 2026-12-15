import pytest

from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.core.segments import PhonemeSegment
from phoneme_aligner_ensemble.matcher.matcher_types import PhonemeCluster
from phoneme_aligner_ensemble.training.aligner_targets import build_aligner_error_targets


def test_build_aligner_error_targets_selects_oracle():
    maus = PhonemeSegment(
        label="a", aligner=AlignerType.MAUS, start=1.10, end=1.2
    )
    mfa = PhonemeSegment(
        label="a", aligner=AlignerType.MFA, start=1.02, end=1.12
    )
    whisperx = PhonemeSegment(
        label="a", aligner=AlignerType.WHISPERX, start=0.95, end=1.05
    )
    cluster = PhonemeCluster(
        backbone_segment=maus,
        members={
            AlignerType.MAUS: [maus],
            AlignerType.MFA: [mfa],
            AlignerType.WHISPERX: [whisperx],
        },
    )

    targets = build_aligner_error_targets([cluster], [1.0])

    assert targets.loc[0, "maus_absolute_error"] == pytest.approx(0.10)
    assert targets.loc[0, "mfa_absolute_error"] == pytest.approx(0.02)
    assert targets.loc[0, "whisperx_absolute_error"] == pytest.approx(0.05)
    assert targets.loc[0, "oracle_absolute_error"] == pytest.approx(0.02)
    assert targets.loc[0, "best_aligner"] == "mfa"
    assert targets.loc[0, "maus_minus_mfa_error"] == pytest.approx(0.08)
    assert targets.loc[0, "mfa_signed_residual"] == pytest.approx(-0.02)
