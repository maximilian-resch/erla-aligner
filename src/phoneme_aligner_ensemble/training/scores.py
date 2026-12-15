import numpy as np
from dataclasses import dataclass
from phoneme_aligner_ensemble.core.enums import AlignerType

@dataclass(slots=True)
class OnsetError:
    """
    Fehler eines einzelnen Onsets.
    Vorzeichen bewusst erhalten: start_error = prediction - reference.
    Positiv = Prediction liegt zu spät, negativ = zu früh.
    """
    start_error: float


@dataclass(slots=True)
class OnsetAlignmentScore:
    """Aggregierte Onset-Fehlermetriken für einen Aligner oder ein Modell."""
    source: AlignerType | str
    mae_start: float
    median_abs_error: float
    rmse_start: float
    bias_start: float   # mean(error) -- zeigt systematische Richtung
    within_5ms: float
    within_10ms: float
    within_20ms: float


def compute_score(source, errors: np.ndarray,) -> OnsetAlignmentScore:
    return OnsetAlignmentScore(
        source=source,
        mae_start=np.mean(np.abs(errors)),
        median_abs_error=np.median(np.abs(errors)),
        rmse_start=np.sqrt(np.mean(errors ** 2)),
        bias_start=np.mean(errors),
        within_5ms=np.mean(np.abs(errors) < 0.005),
        within_10ms=np.mean(np.abs(errors) < 0.010),
        within_20ms=np.mean(np.abs(errors) < 0.020),
    )