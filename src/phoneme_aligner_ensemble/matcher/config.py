from pathlib import Path

import yaml

from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.matcher.matcher_types import AlignerCapabilities
from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR, ENSEMBLE_ROOT


PROJECT_ROOT = ENSEMBLE_ROOT
DEFAULT_CONFIG_PATH = CONFIG_DIR / "matcher.yaml"


def load_ensemble_config(config_path: Path | None = None,) -> dict:
    """
    Load the matcher configuration from YAML.
    """

    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Ensemble config file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config:
        raise ValueError(
            f"Ensemble config is empty: {config_path}"
        )

    return config


def _as_label_set(raw_value) -> set[str]:
    if raw_value is None:
        return set()

    if isinstance(raw_value, str):
        values = [raw_value]
    else:
        values = raw_value

    labels: set[str] = set()
    for value in values:
        if value is None:
            continue
        cleaned = str(value).strip()
        if cleaned:
            labels.add(cleaned)
    return labels


def _as_label_mapping(raw_value) -> dict[str, list[str]]:
    if not raw_value:
        return {}

    result: dict[str, list[str]] = {}
    for key, value in dict(raw_value).items():
        label_key = str(key).strip()
        if not label_key:
            continue

        if isinstance(value, str):
            values = [value]
        elif isinstance(value, (list, tuple, set)):
            values = value
        else:
            values = [value]

        normalized_values = [
            str(item).strip()
            for item in values
            if str(item).strip()
        ]

        if normalized_values:
            result[label_key] = normalized_values

    return result


_raw_config = load_ensemble_config()

BACKBONE_ALIGNER = AlignerType[_raw_config["backbone_aligner"]]

SILENCE_LABELS = _as_label_set(_raw_config.get("silence_labels", []))
GLOTTAL_LABELS = _as_label_set(
    _raw_config.get("glottal_labels", _raw_config.get("glottal_label", []))
)
COMPOSITE_LABELS = _as_label_mapping(_raw_config.get("composite_phonemes", {}))
LABEL_ALIASES = _as_label_mapping(_raw_config.get("label_aliases", {}))

# Backward-compatible alias used by older imports in the project.
GLOTTAL_LABEL = GLOTTAL_LABELS

SKIP_COST = float(_raw_config.get("skip_cost", 0.1))
MAX_MERGE = int(_raw_config.get("max_merge", 2))

_MATCHING_RESULTS_DIR = _raw_config.get("matching_results_dir", "results/matching_results")
MATCHING_RESULTS_DIR = Path(_MATCHING_RESULTS_DIR)
if not MATCHING_RESULTS_DIR.is_absolute():
    MATCHING_RESULTS_DIR = PROJECT_ROOT / MATCHING_RESULTS_DIR

ALIGNER_CAPABILITIES = {
    AlignerType.MAUS: AlignerCapabilities(
        models_silence=True,
        has_glottal=True,
        supports_multi_char=True,
    ),
    AlignerType.MFA: AlignerCapabilities(
        models_silence=True,
        has_glottal=False,
        supports_multi_char=True,
    ),
    AlignerType.WHISPERX: AlignerCapabilities(
        models_silence=False,
        has_glottal=False,
        supports_multi_char=True,
    ),
    AlignerType.HUMAN: AlignerCapabilities(
        models_silence=True,
        has_glottal=True,
        supports_multi_char=True,
    ),
    AlignerType.MEDIAN_BASELINE: AlignerCapabilities(
        models_silence=False,
        has_glottal=False,
        supports_multi_char=True,
    ),
}

FEATURE_ALIGNERS = [a for a in AlignerType if a != AlignerType.HUMAN]
