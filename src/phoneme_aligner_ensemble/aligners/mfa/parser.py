"""MFA parser: Converts MFA TextGrid output to AlignmentResult."""
import logging
import yaml
from pathlib import Path
from typing import List, Optional
from praatio.data_classes.textgrid import Textgrid

from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR
from phoneme_aligner_ensemble.core import (
    AlignmentResult,
    PhonemeSegment,
    WordSegment,
    AlignerType,
    WordPosition,
)

from phoneme_aligner_ensemble.normalizers import IpaToSampaNormalizer

logger = logging.getLogger(__name__)


class MFAParser:
    """
    Parses MFA TextGrid output to AlignmentResult.

    MFA typically generates TextGrids with:
    - words tier: Phoneme-level alignment (e.g., "p", "a", "u")
    - phones tier: Orthographic/word tier

    Responsibilities:
    - Extract phoneme and word segments from TextGrid
    - Convert to PhonemeSegment and WordSegment objects
    - Annotate phonemes with word position information
    """

    def __init__(
        self,
        phoneme_tier_name: str = "phones",
        word_tier_name: str = "words",
        skip_pause_labels: Optional[List[str]] = None,
    ):
        """
        Initialize MFA parser.

        Args:
            phoneme_tier_name: Name of the tier containing phoneme annotations (default: "phones")
            word_tier_name: Optional name of word tier (default: "words")
            skip_pause_labels: List of labels to treat as pauses/silence
        """
        self.phoneme_tier_name = phoneme_tier_name
        self.word_tier_name = word_tier_name
        self.skip_pause_labels = skip_pause_labels or ["sil", ""]
        with open(CONFIG_DIR / "german_mfa_to_sampa.yaml", "r", encoding="utf-8") as f:
            self.mfa_to_sampa = yaml.safe_load(f)

    def parse(self, textgrid_obj: Textgrid, audio_path: Path) -> AlignmentResult:
        """
        Convert MAUS TextGrid to AlignmentResult.

        Args:
            textgrid_obj: Textgrid object from praatio (returned by MAUSRunner)
            audio_path: Path to a audio file (for audio_id)

        Returns:
            AlignmentResult with phoneme and word segments
        """
        audio_id = audio_path.stem

        # Extract phoneme segments
        phoneme_segments = self._extract_phoneme_segments(textgrid_obj)

        # mfa specific annotation to SAMPA
        for segment in phoneme_segments:
            if segment.label not in self.mfa_to_sampa:
                logger.warning(
                    "phoneme not found in SAMPA mapping: %r",
                    segment.label,
                )
            segment.label = self.mfa_to_sampa.get(segment.label, segment.label)

        # Extract word segments if tier exists
        word_segments = []
        if self.word_tier_name:
            word_segments = self._extract_word_segments(textgrid_obj)

            # Annotate phonemes with word position information
            phoneme_segments = self._annotate_word_positions(
                phoneme_segments, word_segments
            )

        # Create and return AlignmentResult
        return AlignmentResult(
            aligner=AlignerType.MFA,
            words=word_segments,
            phonemes=phoneme_segments,
            audio_id=audio_id,
        )

    def _extract_phoneme_segments(self, textgrid_obj: Textgrid) -> List[PhonemeSegment]:
        """
        Extract phoneme segments from TextGrid.

        Args:
            textgrid_obj: Textgrid object from praatio

        Returns:
            List of PhonemeSegment objects
        """
        segments = []

        try:
            tier = textgrid_obj.getTier(self.phoneme_tier_name)
        except Exception as e:
            logger.error(
                f"Phoneme tier '{self.phoneme_tier_name}' not found: {e}"
            )
            logger.info(f"Available tiers: {textgrid_obj.tierNames}")
            raise ValueError(
                f"Tier '{self.phoneme_tier_name}' not found. Available: {textgrid_obj.tierNames}"
            )

        # Get entries - praatio uses .entryList or .entries depending on version
        entries = getattr(tier, "entryList", getattr(tier, "entries", []))

        for interval in entries:
            label = interval.label.strip()

            # Skip empty or pause labels
            if label in self.skip_pause_labels:
                continue

            segment = PhonemeSegment(
                label=label,
                aligner=AlignerType.MFA,
                start=interval.start,
                end=interval.end,
            )
            segments.append(segment)

        return segments

    def _extract_word_segments(self, textgrid_obj: Textgrid) -> List[WordSegment]:
        """
        Extract word segments from TextGrid.

        Args:
            textgrid_obj: Textgrid object from praatio

        Returns:
            List of WordSegment objects
        """
        segments = []

        try:
            tier = textgrid_obj.getTier(self.word_tier_name)
        except Exception as e:
            logger.warning(
                f"Word tier '{self.word_tier_name}' not found: {e}, skipping word annotation"
            )
            logger.info(f"Available tiers: {textgrid_obj.tierNames}")
            return segments

        # Get entries - praatio uses .entryList or .entries depending on version
        entries = getattr(tier, "entryList", getattr(tier, "entries", []))

        for interval in entries:
            label = interval.label.strip()

            # Skip empty labels
            if not label:
                continue

            segment = WordSegment(
                label=label,
                aligner=AlignerType.MFA,
                start=interval.start,
                end=interval.end,
            )
            segments.append(segment)

        return segments

    def _annotate_word_positions(
        self,
        phoneme_segments: List[PhonemeSegment],
        word_segments: List[WordSegment],
    ) -> List[PhonemeSegment]:
        """
        Annotate phoneme segments with word position information.

        A phoneme is considered part of a word if its midpoint falls within
        the word boundaries.

        Args:
            phoneme_segments: List of PhonemeSegment objects
            word_segments: List of WordSegment objects

        Returns:
            Annotated list of PhonemeSegment objects
        """
        for phoneme in phoneme_segments:
            phoneme_mid = (phoneme.start + phoneme.end) / 2.0

            # Find the word containing this phoneme
            containing_word = None
            for word in word_segments:
                if word.start <= phoneme_mid <= word.end:
                    containing_word = word
                    break

            if containing_word is None:
                phoneme.word_position = WordPosition.UNKNOWN
                continue

            # Find all phonemes in this word
            word_phonemes = [
                p
                for p in phoneme_segments
                if containing_word.start <= (p.start + p.end) / 2.0 <= containing_word.end
            ]
            word_phonemes.sort(key=lambda p: p.start)

            # Annotate phoneme with word information
            phoneme.word_label = containing_word.label
            phoneme.word_length = len(word_phonemes)
            phoneme.index_in_word = word_phonemes.index(phoneme)

            # Determine word position
            if len(word_phonemes) == 1:
                phoneme.word_position = WordPosition.INITIAL
            elif phoneme == word_phonemes[0]:
                phoneme.word_position = WordPosition.INITIAL
            elif phoneme == word_phonemes[-1]:
                phoneme.word_position = WordPosition.FINAL
            else:
                phoneme.word_position = WordPosition.MEDIAL

        return phoneme_segments
