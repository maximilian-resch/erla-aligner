import os
from pathlib import Path


ENSEMBLE_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RESOURCES_DIR = PACKAGE_ROOT / "resources"
CONFIG_DIR = Path(
    os.environ.get(
        "PHONEME_ALIGNER_CONFIG_DIR",
        str(RESOURCES_DIR / "config"),
    )
).expanduser()
MODEL_RESOURCE_DIR = RESOURCES_DIR / "models"
MODEL_CHECKPOINT_DIR = ENSEMBLE_ROOT / "model_checkpoints"
TRAIN_RESULTS_PATH = MODEL_CHECKPOINT_DIR / "train_results.pkl"
TRAINING_RF_MODEL_PATH = MODEL_CHECKPOINT_DIR / "residual_rf_model.pkl"
TRAINING_MODEL_METADATA_PATH = MODEL_CHECKPOINT_DIR / "model_metadata.json"
RESIDUAL_RF_MODEL_PATH = MODEL_RESOURCE_DIR / "residual_rf_model.pkl"
MODEL_METADATA_PATH = MODEL_RESOURCE_DIR / "model_metadata.json"
