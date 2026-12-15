"""MFA aligner implementation.

Integrates MFA (Montreal Forced Aligner) for phoneme-level alignment.
"""
from pathlib import Path

from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR
from phoneme_aligner_ensemble.core import AlignmentResult
from ..base import BaseAligner
from .runner import MFARunner
from .parser import MFAParser
import yaml
from phoneme_aligner_ensemble.helper_functions.get_outputpath import get_outputpath
import pickle
import logging

logger = logging.getLogger(__name__)

class MFAAligner(BaseAligner):
    """
    Aligner using Montreal Forced Aligner (MFA).
    
    Handles audio file and transcript preparation, MFA execution,
    and result parsing into AlignmentResult format.
    """

    def __init__(self):
        """Initialize MFA aligner with runner and parser."""
        self.runner = MFARunner()
        self.parser = MFAParser()
        with open(CONFIG_DIR / "general.yaml", "r", encoding="utf-8") as f:
            general_config = yaml.safe_load(f)
        self.cache_directory = Path(general_config.get("cache_directory"))

    def align(self, audio_path: Path, transcript: Path) -> AlignmentResult:
        """
        Align an audio file using MFA.
        
        Args:
            audio_path: Path to audio file
            transcript: Text transcript to align
            
        Returns:
            AlignmentResult with phoneme and word segments from MFA
        """
        outputpath = get_outputpath(audio_path, self.cache_directory, "mfa/internal_rep") / f"{audio_path.stem}.pkl"

        if outputpath.exists():
            logger.info(f"{outputpath.stem} loaded from cache")
            with open(outputpath, "rb") as f:
                return pickle.load(f)

        # Run MFA alignment (returns model-specific output)
        mfa_output = self.runner.run(audio_path, transcript)

        # Parse MFA output to AlignmentResult
        alignment_result = self.parser.parse(mfa_output, audio_path)

        with open(outputpath, "wb") as f:
            pickle.dump(alignment_result, f)

        return alignment_result
