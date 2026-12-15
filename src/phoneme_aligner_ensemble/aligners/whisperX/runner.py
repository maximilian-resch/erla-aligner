"""WhisperX runner: Handles execution of WhisperX alignment."""
import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any
import yaml

from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR

logger = logging.getLogger(__name__)


PHONEME_FALLBACK_MAP = {
    "ʏ": "y",
}


class WhisperXRunner:
    """
    Executes alignment requests using WhisperX.

    Responsibilities:
    - Load WhisperX alignment model
    - Execute forced alignment with given transcript
    - Handle model inference and output
    """

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize WhisperX runner.

        Args:
            config_path: Path to whisperX.yaml config file. If None, uses default
                        config/whisperX.yaml relative to project root.
        """
        if config_path is None:
            # Path: src/aligners/whisperX/runner.py -> go up 4 levels to project root
            config_path = CONFIG_DIR / "whisperX.yaml"

        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"WhisperX config file not found: {config_path}")

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        whisperx_config = config.get("whisperX", {})

        espeak_library = whisperx_config.get("espeak_library")
        espeak_path = whisperx_config.get("espeak_path")

        if espeak_library:
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeak_library
        if espeak_path:
            os.environ["PHONEMIZER_ESPEAK_PATH"] = espeak_path

        self.model_size = whisperx_config.get("model_size", "small")
        self.device = whisperx_config.get("device", "cpu")
        self.batch_size = whisperx_config.get("batch_size", 16)
        self.compute_type = whisperx_config.get("compute_type", "int8")
        self.language = whisperx_config.get("language", "de")
        self.align_model_name = whisperx_config.get(
            "model_name", "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
        )

        logger.info(f"Loaded WhisperX config from {config_path}")
        logger.debug(f"  Model size: {self.model_size}")
        logger.debug(f"  Device: {self.device}")
        logger.debug(f"  Batch size: {self.batch_size}")
        logger.debug(f"  Compute type: {self.compute_type}")
        logger.debug(f"  Language: {self.language}")
        logger.debug(f"  Align model: {self.align_model_name}")

        # Lazy-loaded models
        self._whisper_model = None
        self._phoneme_align_model = None
        self._phoneme_align_metadata = None
        self._phoneme_align_tokenizer = None

    def _load_phoneme_align_model(self):
        """Lazy load the WhisperX alignment model."""
        if self._phoneme_align_model is None:
            import whisperx
            from transformers import Wav2Vec2PhonemeCTCTokenizer

            logger.info(f"Loading WhisperX alignment model: {self.align_model_name}")

            self._phoneme_align_model, self._phoneme_align_metadata = whisperx.load_align_model(
                model_name=self.align_model_name,
                language_code=self.language,
                device=self.device
            )

            self._phoneme_align_tokenizer = (
                Wav2Vec2PhonemeCTCTokenizer.from_pretrained(
                    self.align_model_name,
                    phonemizer_lang=self.language,
                )
            )

        return self._phoneme_align_model, self._phoneme_align_metadata

    def _load_whisper_model(self):
        if self._whisper_model is None:
            import whisperx
            self._whisper_model = whisperx.load_model(
                self.model_size,
                self.device,
                compute_type=self.compute_type,
                language=self.language,
                vad_method="silero",
            )
        return self._whisper_model

    def run(self, audio_path: Path, transcript: Path) -> Dict[str, Any]:
        """
        Execute WhisperX alignment on audio file.

        Args:
            audio_path: Path to audio file
            transcript: Path to transcript file (ground truth text for alignment)

        Returns:
            Dictionary containing WhisperX alignment output with segments, words, and chars
        """
        import whisperx

        audio_path = Path(audio_path)
        transcript = Path(transcript)

        # Validate input files exist
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if not transcript.exists():
            raise FileNotFoundError(f"Transcript file not found: {transcript}")

        logger.info(f"Starting WhisperX alignment for {audio_path}")

        # Load audio
        logger.debug(f"Loading audio: {audio_path}")
        audio = whisperx.load_audio(str(audio_path))

        # Read ground truth transcript for phonemization
        with open(transcript, "r", encoding="utf-8") as f:
            transcript_text = f.read().strip()

        whisper_model = self._load_whisper_model()
        whisper_result = whisper_model.transcribe(
            audio,
            batch_size=self.batch_size,
            language=self.language,
        )

        segments = whisper_result["segments"]

        # Phonemize the transcript using espeak
        from phonemizer import phonemize

        logger.debug(f"Phonemizing transcript: {transcript_text}")
        phonemes = phonemize(
            transcript_text,
            language=self.language,
            backend="espeak",
            strip=True,
            with_stress=False,
            preserve_punctuation=False,
            language_switch="remove-flags"
        ).strip()

        logger.debug(f"Phonemized: {phonemes}")

        phonemes = self._apply_fallback_mapping(phonemes)
        logger.debug(f"Phonemized (after fallback mapping): {phonemes}")

        # Create a single segment with the full phonemized transcript
        # WhisperX align expects segments with start/end times
        # We use the full audio duration as the segment time
        phone_segments = [{
            "text": phonemes,
            "start": 0.0,
            "end": len(audio) / 16000.0  # Assuming 16kHz sample rate
        }]

        logger.debug(f"Phone segments: {len(phone_segments)}")

        # Load alignment model and align
        align_model, align_metadata = self._load_phoneme_align_model()

        # check oovs
        whisper_text = " ".join(
            segment.get("text", "").strip()
            for segment in segments
        )
        self._check_oov_phonemes(whisper_text, align_metadata)

        logger.info("Running WhisperX forced alignment...")
        alignments = whisperx.align(
            segments,
            align_model,
            align_metadata,
            audio,
            self.device,
            return_char_alignments=True
        )

        logger.info("WhisperX alignment completed successfully")

        # Return raw WhisperX output format for parser
        return alignments

    def _check_oov_phonemes(
            self,
            transcript_text: str,
            align_metadata: dict,
    ):
        """
        Tokenize the original transcript with the model tokenizer.

        The tokenizer performs phonemization and handles multi-character
        phoneme tokens internally.
        """

        # Same operation as in the old alignment script:
        #
        # inputs_text = tokenizer(text, return_tensors="pt")
        # token_ids = inputs_text.input_ids[0].numpy()
        # token_list = tokenizer.convert_ids_to_tokens(token_ids)

        inputs_text = self._phoneme_align_tokenizer(
            transcript_text,
            return_tensors="pt",
        )

        token_ids = (
            inputs_text
            .input_ids[0]
            .cpu()
            .numpy()
        )

        token_list = (
            self._phoneme_align_tokenizer
            .convert_ids_to_tokens(token_ids)
        )

        logger.debug(
            "Model phoneme tokens: %s",
            token_list,
        )

        known_tokens = set(
            align_metadata
            .get("dictionary", {})
            .keys()
        )

        logger.info(
            "WhisperX known phonemes (%d): %s",
            len(known_tokens),
            ", ".join(sorted(known_tokens)),
        )

        # Ignore tokenizer control tokens.
        #
        # Do not ignore <unk>, because <unk> means that tokenization
        # failed for at least one input part.
        ignored_tokens = {
            self._phoneme_align_tokenizer.pad_token,
            self._phoneme_align_tokenizer.bos_token,
            self._phoneme_align_tokenizer.eos_token,
            self._phoneme_align_tokenizer.cls_token,
            self._phoneme_align_tokenizer.sep_token,
            self._phoneme_align_tokenizer.mask_token,
        }

        ignored_tokens.discard(
            self._phoneme_align_tokenizer.unk_token
        )

        oovs = {
            token
            for token in token_list
            if token not in known_tokens
               and token not in ignored_tokens
        }

        if oovs:
            logger.warning(
                "WhisperX dictionary does not recognize "
                "%d model token(s): %s",
                len(oovs),
                ", ".join(
                    repr(token)
                    for token in sorted(oovs)
                ),
            )
        else:
            logger.info(
                "No OOV model tokens found"
            )

    def _apply_fallback_mapping(self, phonemes: str) -> str:
        for orig, fallback in PHONEME_FALLBACK_MAP.items():
            if orig in phonemes:
                logger.debug(f"Mapping unsupported phoneme '{orig}' -> '{fallback}'")
                phonemes = phonemes.replace(orig, fallback)
        return phonemes
