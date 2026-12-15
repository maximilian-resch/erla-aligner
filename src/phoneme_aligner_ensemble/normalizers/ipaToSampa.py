from .base import BaseNormalizer
from gruut_ipa import ipa_to_sampa, string_to_symbol
from typing import List, Dict, Tuple
import logging
from phoneme_aligner_ensemble.core.segments import PhonemeSegment


logger = logging.getLogger(__name__)


class IpaToSampaNormalizer(BaseNormalizer):
    def __init__(self):
        """
        Initialize the normalizers.
        """
        self.oov_phonemes: Dict[str, int] = {}  # Track OOV phonemes and their counts
        self.conversion_cache: Dict[str, str] = {}  # Cache successful conversions

    def normalize(self, phoneme: str) -> Tuple[str, bool]:
        """
        Normalizes a single phoneme to SAMPA

        Args:
            phoneme: the phoneme to normalize

        Returns:
            Tuple of (normalized phoneme, is_oov)
            - normalized phoneme: the SAMPA representation (if conversion was possible)
            - is_oov: whether the phoneme was out-of-vocabulary
        """
        token = phoneme.strip()

        # handle silence markers
        if not token or token in ["sil", "sp", "", "<p:>", "pau", " "]:
            return "sil", False

        # Check cache first
        if token in self.conversion_cache:
            return self.conversion_cache[token], False

        # Validate IPA using string_to_symbol() - this throws ValueError for OOV
        try:
            _ = string_to_symbol(token)
        except ValueError as e:
            # OOV detected!
            self.oov_phonemes[token] = self.oov_phonemes.get(token, 0) + 1
            logger.warning(f"OOV phoneme: '{token}' (Error: {str(e)[:60]})")
            self.conversion_cache[token] = token
            return token, True

        try:
            sampa_phone = ipa_to_sampa(token)
            result = "".join(sampa_phone)
            self.conversion_cache[token] = result  # Cache the successful conversion
            return result, False

        except Exception as e:
            self.oov_phonemes[token] = self.oov_phonemes.get(token, 0) + 1
            logger.warning(f"OOV phoneme: '{token}' (Error: {str(e)[:50]})")

            return token, True

    def normalize_segments(self, phoneme_segments: List[PhonemeSegment]) -> List[PhonemeSegment]:
        """
        Normalize a list of phoneme segments.

        Args:
            phoneme_segments: List of PhonemeSegment objects

        Returns:
            List of PhonemeSegment objects with normalized labels
        """
        for segment in phoneme_segments:
            normalized_phoneme, is_oov = self.normalize(segment.label)
            segment.label_normalized = normalized_phoneme
            segment.is_oov = is_oov

        return phoneme_segments