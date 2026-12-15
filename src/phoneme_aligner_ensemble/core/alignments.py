from dataclasses import dataclass
from .enums import AlignerType
from .segments import WordSegment, PhonemeSegment
from typing import List


@dataclass
class AlignmentResult:
    """Complete alignment output for one audio file"""
    aligner: AlignerType
    words: List[WordSegment]
    phonemes: List[PhonemeSegment]
    audio_id: str


@dataclass
class AlignmentCollection:
    """collects alignment results from multiple aligner systems"""
    audio_id: str

    results: list[AlignmentResult]
