from abc import ABC, abstractmethod
from typing import Tuple, List
from phoneme_aligner_ensemble.core.segments import PhonemeSegment

class BaseNormalizer(ABC):
    @abstractmethod
    def normalize(self, phoneme: str) -> Tuple[str, bool]:
        pass

    @abstractmethod
    def normalize_segments(self, phoneme_segments: List[PhonemeSegment]) -> List[PhonemeSegment]:
        pass