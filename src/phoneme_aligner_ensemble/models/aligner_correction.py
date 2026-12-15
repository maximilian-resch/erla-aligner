from __future__ import annotations

import numpy as np

from phoneme_aligner_ensemble.core.enums import AlignerType


class AlignerCorrection:
    """Calculates and applies constant onset shift corrections per aligner."""

    def __init__(self, corrections: dict[AlignerType, float] | None = None):
        self.corrections: dict[AlignerType, float] = corrections or {}

    def fit_single(
        self,
        aligner: AlignerType,
        aligner_onsets: list[float] | np.ndarray,
        human_onsets: list[float] | np.ndarray,
    ) -> AlignerCorrection:
        """Fit median onset correction for a single aligner: median(human - aligner)."""
        aligner_onsets = np.asarray(aligner_onsets, dtype=float)
        human_onsets = np.asarray(human_onsets, dtype=float)
        if aligner_onsets.shape != human_onsets.shape:
            raise ValueError("Aligner and human onset arrays must have equal shape.")
        valid = np.isfinite(aligner_onsets) & np.isfinite(human_onsets)
        if not np.any(valid):
            raise ValueError(f"At least one finite onset pair is required for fitting {aligner.value}.")
        self.corrections[aligner] = float(
            np.median(human_onsets[valid] - aligner_onsets[valid])
        )
        return self

    def get_correction(self, aligner: AlignerType) -> float:
        return self.corrections.get(aligner, 0.0)

    def transform(
        self,
        aligner: AlignerType,
        onsets: float | list[float] | np.ndarray,
    ) -> np.ndarray | float:
        shift = self.get_correction(aligner)
        if isinstance(onsets, (int, float)):
            return float(onsets + shift)
        return np.asarray(onsets, dtype=float) + shift

    def to_dict(self) -> dict[str, float]:
        """Convert to dict with string keys for easy serialization."""
        return {
            aligner.value if hasattr(aligner, "value") else str(aligner): val
            for aligner, val in self.corrections.items()
        }

    @classmethod
    def from_dict(cls, data: dict[str | AlignerType, float]) -> AlignerCorrection:
        corrections: dict[AlignerType, float] = {}
        for k, v in data.items():
            if isinstance(k, AlignerType):
                corrections[k] = float(v)
            else:
                try:
                    corrections[AlignerType(k)] = float(v)
                except ValueError:
                    pass
        return cls(corrections=corrections)


# Backwards compatibility alias
class WhisperxCorrection:
    def __init__(self):
        self.correction = None

    def fit(self, whisperX_onsets, human_onsets):
        aligner_corr = AlignerCorrection()
        aligner_corr.fit_single(AlignerType.WHISPERX, whisperX_onsets, human_onsets)
        self.correction = aligner_corr.get_correction(AlignerType.WHISPERX)
        return self

    def transform(self, whisperX_onset):
        if self.correction is None:
            raise RuntimeError("Model not fitted")
        return np.asarray(whisperX_onset, dtype=float) + self.correction

    def predict(self, X):
        return self.transform(X)
