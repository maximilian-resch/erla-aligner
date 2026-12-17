"""Core data structures for alignment results and segments."""

from .alignments import AlignmentResult, AlignmentCollection
from .segments import WordSegment, PhonemeSegment, GroundTruthPhonemeSegment, GroundTruthWordSegment
from .enums import AlignerType, WordPosition

__all__ = [
    "AlignmentResult",
    "AlignmentCollection",
    "WordSegment",
    "PhonemeSegment",
    "GroundTruthPhonemeSegment",
    "GroundTruthWordSegment",
    "AlignerType",
    "WordPosition",
]
