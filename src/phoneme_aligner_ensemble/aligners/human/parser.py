from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR
from phoneme_aligner_ensemble.core.alignments import AlignmentResult
from pathlib import Path
from praatio.data_classes.textgrid import Textgrid
from praatio import textgrid
from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.core.segments import PhonemeSegment, WordSegment, WordPosition
import logging
from typing import List
import yaml
from phoneme_aligner_ensemble.helper_functions.get_outputpath import get_outputpath
import pickle

logger = logging.getLogger(__name__)


class HumanParser:
    def __init__(self, phoneme_tier_name: str = "PHO", word_tier_name: str = "ORT-PHO"):
        self.phoneme_tier_name = phoneme_tier_name
        self.word_tier_name = word_tier_name
        with open(CONFIG_DIR / "general.yaml", "r", encoding="utf-8") as f:
            general_config = yaml.safe_load(f)
        self.cache_directory = Path(general_config.get("cache_directory"))

    def parse(
        self,
        text_grid: Path,
        audio_path: Path,
    ) -> AlignmentResult:
        outputpath = get_outputpath(audio_path, self.cache_directory, "human/internal_rep") / f"{audio_path.stem}.pkl"
        
        if outputpath.exists():
            logger.info(f"{outputpath.stem} loaded from cache")
            with open(outputpath, "rb") as f:
                return pickle.load(f)

        audio_id = audio_path.stem

        try:
            textgrid_obj = textgrid.openTextgrid(str(text_grid), includeEmptyIntervals=True)
            logger.debug(f"Successfully loaded TextGrid: {text_grid}")
        except Exception as e:
            logger.error(f"Failed to load TextGrid: {e}")
            raise ValueError(f"Could not load TextGrid from {text_grid}: {e}")

        phoneme_segments = self._extract_phoneme_segments(
            textgrid_obj
        )

        word_segments = self._extract_word_segments(
            textgrid_obj
        )

        phoneme_segments = self._annotate_word_positions(
            phoneme_segments,
            word_segments,
        )

        alignment_result = AlignmentResult(
            aligner=AlignerType.HUMAN,
            words=word_segments,
            phonemes=phoneme_segments,
            audio_id=audio_id,
        )

        with open(outputpath, "wb") as f:
            pickle.dump(alignment_result, f)

        return alignment_result

    def _extract_phoneme_segments(
        self,
        textgrid_obj: Textgrid,
    ) -> List[PhonemeSegment]:

        try:
            tier = textgrid_obj.getTier(
                self.phoneme_tier_name
            )
        except Exception as e:
            logger.error(
                f"Phoneme tier '{self.phoneme_tier_name}' "
                f"not found: {e}"
            )
            logger.info(
                f"Available tiers: {textgrid_obj.tierNames}"
            )
            raise ValueError(
                f"Tier '{self.phoneme_tier_name}' not found. "
                f"Available: {textgrid_obj.tierNames}"
            )

        entries = getattr(
            tier,
            "entryList",
            getattr(tier, "entries", []),
        )

        segments = []

        for interval in entries:
            label = interval.label.strip()

            # Empty annotation intervals are ignored.
            if not label:
                continue

            segments.append(
                PhonemeSegment(
                    label=label,
                    aligner=AlignerType.HUMAN,
                    start=interval.start,
                    end=interval.end,
                )
            )

        return segments

    def _extract_word_segments(
        self,
        textgrid_obj: Textgrid,
    ) -> List[WordSegment]:

        try:
            tier = textgrid_obj.getTier(
                self.word_tier_name
            )
        except Exception as e:
            logger.warning(
                f"Word tier '{self.word_tier_name}' not found: "
                f"{e}. Continuing without word annotations."
            )
            return []

        entries = getattr(
            tier,
            "entryList",
            getattr(tier, "entries", []),
        )

        segments = []

        for interval in entries:
            label = interval.label.strip()

            if not label:
                continue

            segments.append(
                WordSegment(
                    label=label,
                    aligner=AlignerType.HUMAN,
                    start=interval.start,
                    end=interval.end,
                )
            )

        return segments

    def _annotate_word_positions(
        self,
        phoneme_segments: List[PhonemeSegment],
        word_segments: List[WordSegment],
    ) -> List[PhonemeSegment]:

        for phoneme in phoneme_segments:

            phoneme_mid = (
                phoneme.start + phoneme.end
            ) / 2.0

            containing_word = None

            for word in word_segments:
                if (
                    word.start
                    <= phoneme_mid
                    <= word.end
                ):
                    containing_word = word
                    break

            if containing_word is None:
                phoneme.word_position = WordPosition.UNKNOWN
                continue

            word_phonemes = [
                p
                for p in phoneme_segments
                if (
                    containing_word.start
                    <= (p.start + p.end) / 2.0
                    <= containing_word.end
                )
            ]

            word_phonemes.sort(
                key=lambda p: p.start
            )

            phoneme.word_label = containing_word.label
            phoneme.word_length = len(word_phonemes)
            phoneme.index_in_word = word_phonemes.index(
                phoneme
            )

            if len(word_phonemes) == 1:
                phoneme.word_position = WordPosition.INITIAL

            elif phoneme == word_phonemes[0]:
                phoneme.word_position = WordPosition.INITIAL

            elif phoneme == word_phonemes[-1]:
                phoneme.word_position = WordPosition.FINAL

            else:
                phoneme.word_position = WordPosition.MEDIAL

        return phoneme_segments