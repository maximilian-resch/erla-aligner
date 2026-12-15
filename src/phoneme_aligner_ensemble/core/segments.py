"""
Data models for representing phoneme segments.
"""
from .enums import WordPosition, AlignerType
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class WordSegment:
    """Represents a single word annotation."""
    label: str
    aligner: AlignerType
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class PhonemeSegment:
    """Represents a single phoneme annotation."""
    label: str
    aligner: AlignerType
    start: float
    end: float
    label_normalized: Optional[str] = None
    is_oov: Optional[bool] = None
    word_position: WordPosition = WordPosition.UNKNOWN
    word_label: Optional[str] = None
    index_in_word: Optional[int] = None
    word_length: Optional[int] = None
    confidence: Optional[float] = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class GroundTruthPhonemeSegment:
    """"""
    label: str
    start: float
    end: float


@dataclass
class GroundTruthWordSegment:
    """"""
    label: str
    start: float
    end: float