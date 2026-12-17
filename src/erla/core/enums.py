from enum import Enum


class WordPosition(Enum):
    """Position of a phoneme within a word."""
    INITIAL = "word_initial"
    FINAL = "word_final"
    MEDIAL = "word_medial"
    UNKNOWN = "unknown"

class AlignerType(Enum):
    """Aligner system that was used to produce phoneme alignments"""
    MAUS = "maus"
    MFA = "mfa"
    WHISPERX = "whisperx"
    HUMAN = "human"
    MEDIAN_BASELINE = "medianbaseline"