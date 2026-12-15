"""WhisperX parser: Converts WhisperX output to AlignmentResult."""
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
from praatio.data_classes.textgrid import Textgrid
from praatio.data_classes.interval_tier import IntervalTier
from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR
from phoneme_aligner_ensemble.core import (
    AlignmentResult,
    PhonemeSegment,
    WordSegment,
    AlignerType,
    WordPosition,
)
from phoneme_aligner_ensemble.helper_functions.get_outputpath import get_outputpath

logger = logging.getLogger(__name__)


class WhisperXParser:
    """
    Parses WhisperX model-specific output format to AlignmentResult.

    WhisperX returns alignment with:
    - segments: list of segment dicts containing:
      - words: list of word dicts with start, end, word
      - chars: list of char/phoneme dicts with start, end, char

    Responsibilities:
    - Extract phoneme and word segments from WhisperX output
    - Convert to PhonemeSegment and WordSegment objects
    - Handle confidence scores from WhisperX
    - Annotate phonemes with word position information
    """

    def __init__(
        self,
        phoneme_tier_name: str = "chars",
        word_tier_name: str = "words",
        skip_pause_labels: Optional[List[str]] = None,
    ):
        """
        Initialize WhisperX parser.

        Args:
            phoneme_tier_name: Key for phoneme data in WhisperX output (default: "chars")
            word_tier_name: Key for word data in WhisperX output (default: "words")
            skip_pause_labels: List of labels to treat as pauses/silence
        """
        self.phoneme_tier_name = phoneme_tier_name
        self.word_tier_name = word_tier_name
        self.skip_pause_labels = skip_pause_labels or ["<p:>", "", " ", "|"]
        with open(CONFIG_DIR / "german_whisper_to_sampa.yaml", "r", encoding="utf-8") as f:
            self.whisper_to_sampa = yaml.safe_load(f)
        with open(CONFIG_DIR / "general.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        self.processed_directory = Path(config.get("processed_directory"))

    def parse(self, whisperx_output: Dict[str, Any], audio_path: Path) -> AlignmentResult:
        """
        Convert WhisperX output to AlignmentResult.

        Args:
            whisperx_output: Raw output from WhisperX (model-specific format)
            audio_path: Path to audio file (for audio_id)

        Returns:
            AlignmentResult with phoneme and word segments
        """
        audio_id = audio_path.stem

        # Extract phoneme segments
        phoneme_segments = self._extract_phoneme_segments(whisperx_output)

        # Extract word segments
        word_segments = self._extract_word_segments(whisperx_output)

        outputpath = get_outputpath(audio_path, self.processed_directory, from_and_what="whisperX/textgrids") / f"{audio_path.stem}.TextGrid"

        self._save_as_textgrid(word_segments, phoneme_segments, outputpath)

        # whisper specific annotation to SAMPA
        for segment in phoneme_segments:
            if segment.label not in self.whisper_to_sampa:
                logger.warning(
                    "phoneme not found in SAMPA mapping: %r",
                    segment.label,
                )
            segment.label = self.whisper_to_sampa.get(
                segment.label,
                segment.label,
            )

        # Annotate phonemes with word position information
        if word_segments:
            phoneme_segments = self._annotate_word_positions(
                phoneme_segments, word_segments
            )

        # Create and return AlignmentResult
        return AlignmentResult(
            aligner=AlignerType.WHISPERX,
            words=word_segments,
            phonemes=phoneme_segments,
            audio_id=audio_id,
        )

    def _extract_phoneme_segments(self, whisperx_output: Dict[str, Any]) -> List[PhonemeSegment]:
        """
        Extract phoneme segments from WhisperX output.

        Args:
            whisperx_output: Raw WhisperX alignment output

        Returns:
            List of PhonemeSegment objects
        """
        segments = []

        # WhisperX alignment output has segments with "chars" for phonemes
        whisperx_segments = whisperx_output.get("segments", [])

        for seg in whisperx_segments:
            # Get phoneme-level alignments from "chars" key
            chars = seg.get(self.phoneme_tier_name, [])

            for char_data in chars:
                if "start" not in char_data or "end" not in char_data:
                    continue

                label = char_data.get("char", "").strip()

                # Skip empty or pause labels
                if label in self.skip_pause_labels:
                    continue

                # Get confidence if available
                confidence = char_data.get("score", None)
                if confidence is not None:
                    confidence = float(confidence)

                segment = PhonemeSegment(
                    label=label,
                    aligner=AlignerType.WHISPERX,
                    start=float(char_data["start"]),
                    end=float(char_data["end"]),
                    confidence=confidence,
                )
                segments.append(segment)

        return segments

    def _extract_word_segments(self, whisperx_output: Dict[str, Any]) -> List[WordSegment]:
        """
        Extract word segments from WhisperX output.

        Args:
            whisperx_output: Raw WhisperX alignment output

        Returns:
            List of WordSegment objects
        """
        segments = []

        whisperx_segments = whisperx_output.get("segments", [])

        for seg in whisperx_segments:
            # Get word-level alignments from "words" key
            words = seg.get(self.word_tier_name, [])

            for word_data in words:
                if "start" not in word_data or "end" not in word_data:
                    continue

                label = word_data.get("word", "").strip()

                # Skip empty labels
                if not label:
                    continue

                segment = WordSegment(
                    label=label,
                    aligner=AlignerType.WHISPERX,
                    start=float(word_data["start"]),
                    end=float(word_data["end"]),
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

    def _save_as_textgrid(self, word_segments, phoneme_segments, output_path):
        word_entries = [
        (
            segment.start,
            segment.end,
            segment.label,
        )
        for segment in word_segments
        ]

        phone_entries = [
            (
                segment.start,
                segment.end,
                segment.label,
            )
            for segment in phoneme_segments
        ]

        # Determine TextGrid duration from the extracted segments
        audio_duration = 0.0

        if word_segments:
            audio_duration = max(
                audio_duration,
                max(segment.end for segment in word_segments),
            )

        if phoneme_segments:
            audio_duration = max(
                audio_duration,
                max(segment.end for segment in phoneme_segments),
            )

        tg = Textgrid(
            minTimestamp=0.0,
            maxTimestamp=audio_duration,
        )

        word_tier = IntervalTier(
            name="words",
            entries=word_entries,
            minT=0.0,
            maxT=audio_duration,
        )

        phone_tier = IntervalTier(
            name="phones",
            entries=phone_entries,
            minT=0.0,
            maxT=audio_duration,
        )

        tg.addTier(word_tier)
        tg.addTier(phone_tier)

        tg.save(
            str(output_path),
            format="long_textgrid",
            includeBlankSpaces=True,
        )

        logger.info(
            "Saved WhisperX TextGrid to %s",
            output_path,
        )
