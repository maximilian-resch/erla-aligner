from dataclasses import dataclass, field
from typing import List, Dict

from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.core.segments import PhonemeSegment


@dataclass
class AlignerCapabilities:
    """
    describes known structural properties of an aligner
    """
    models_silence: bool
    has_glottal: bool
    supports_multi_char: bool


@dataclass
class MatchedGroup:
    """
    Result of matching one backbone segment against zero or more segments from another aligner
    """
    backbone_segment: PhonemeSegment
    matched_segments: List[PhonemeSegment]
    cost: float


@dataclass
class PhonemeCluster:
    """
    Fused phoneme representation for one backbone segment
    """
    backbone_segment: PhonemeSegment

    members: Dict[AlignerType, List[PhonemeSegment]] = field(default_factory=dict)

    flags: Dict[AlignerType, Dict[str, bool]] = field(default_factory=dict)