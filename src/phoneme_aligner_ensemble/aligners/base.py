"""
Abstract base class for all aligner implementations.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union
from phoneme_aligner_ensemble.core import AlignmentResult


class BaseAligner(ABC):
    """
    Abstract base class that defines the interface for all alignment systems.

    Each aligner implementation must:
    1. Accept audio file and transcript (path or text)
    2. Run the alignment process (calling external API or tool)
    3. Parse the model-specific output to AlignmentResult format
    """

    @abstractmethod
    def align(self, audio_path: Path, transcript: Path) -> AlignmentResult:
        """
        Perform phoneme-level alignment on an audio file with transcript.

        Args:
            audio_path: Path to audio file
            transcript: Path to transcript file or transcript text

        Returns:
            AlignmentResult with phoneme and word segments
        """
        raise NotImplementedError
