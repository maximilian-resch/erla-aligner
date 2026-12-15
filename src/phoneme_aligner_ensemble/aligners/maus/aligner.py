"""MAUS aligner implementation.

Integrates MAUS (Munich Automatic Segmentation System) for phoneme-level alignment.
"""
from pathlib import Path
import logging
from tempfile import NamedTemporaryFile

from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR
from phoneme_aligner_ensemble.core import AlignmentResult
from ..base import BaseAligner
from .runner import MAUSRunner
from .parser import MAUSParser
import yaml
from phoneme_aligner_ensemble.helper_functions.get_outputpath import get_outputpath
import pickle

logger = logging.getLogger(__name__)


class MAUSAligner(BaseAligner):
    """
    Aligner using the MAUS online service.

    This class composes MAUSRunner and MAUSParser. It accepts either a
    transcript file path or a transcript string: if a string is provided and
    does not point to an existing file, a temporary transcript file will be
    created and cleaned up after the alignment.
    """

    def __init__(self):
        """Initialize MAUS aligner with runner and parser."""
        self.runner = MAUSRunner()
        self.parser = MAUSParser()
        with open(CONFIG_DIR / "general.yaml", "r", encoding="utf-8") as f:
            general_config = yaml.safe_load(f)
        self.cache_directory = Path(general_config.get("cache_directory"))

    def align(self, audio_path: Path, transcript: Path) -> AlignmentResult:
        """
        Align an audio file using MAUS.

        Args:
            audio_path: Path to audio file
            transcript: Path to transcript file or transcript text

        Returns:
            AlignmentResult with phoneme and word segments from MAUS
        """
        outputpath = get_outputpath(audio_path, self.cache_directory, "maus/internal_rep") / f"{audio_path.stem}.pkl"

        if outputpath.exists():
            logger.info(f"{outputpath.stem} loaded from cache")
            with open(outputpath, "rb") as f:
                return pickle.load(f)

        maus_output = self.runner.run(audio_path, transcript)

        alignment_result = self.parser.parse(maus_output, audio_path)

        with open(outputpath, "wb") as f:
            pickle.dump(alignment_result, f)

        return alignment_result
