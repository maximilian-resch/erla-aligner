"""MFA runner: Handles execution of Montreal Forced Aligner."""
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
import yaml
from praatio import textgrid
from phoneme_aligner_ensemble.helper_functions.get_outputpath import get_outputpath
from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR

logger = logging.getLogger(__name__)


class MFARunner:
    """
    Executes alignment requests using Montreal Forced Aligner (MFA).

    Configuration is loaded from a YAML config file. This runner:
    - Loads MFA configuration from mfa.yaml
    - Creates a temporary corpus directory with audio and transcript
    - Runs MFA align command
    - Returns the generated TextGrid
    """

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize MFA runner from config file.

        Args:
            config_path: Path to mfa.yaml config file. If None, uses default
                        config/mfa.yaml relative to project root.

        Raises:
            FileNotFoundError: If config file not found
            KeyError: If required config keys are missing
        """
        if config_path is None:
            config_path = Path(
                os.environ.get(
                    "PHONEME_ALIGNER_MFA_CONFIG",
                    str(CONFIG_DIR / "mfa.yaml"),
                )
            ).expanduser()

        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"MFA config file not found: {config_path}")

        # Load config
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # Extract MFA configuration
        mfa_config = config.get("mfa", {})

        self.conda_env = mfa_config.get("conda_env")
        required_paths = ("dictionary", "acoustic_model", "g2p_model")
        missing_paths = [key for key in required_paths if not mfa_config.get(key)]
        if missing_paths:
            missing = ", ".join(missing_paths)
            raise ValueError(
                f"Set the MFA {missing} path(s) in {config_path} before using MFA."
            )

        self.dictionary = Path(mfa_config["dictionary"]).expanduser()
        self.acoustic_model = Path(mfa_config["acoustic_model"]).expanduser()
        self.g2p_model = Path(mfa_config["g2p_model"]).expanduser()

        with open(CONFIG_DIR / "general.yaml", "r", encoding="utf-8") as f:
                    general_config = yaml.safe_load(f)
        
        self.processed_directory = Path(general_config.get("processed_directory"))

        logger.info(f"Loaded MFA config from {config_path}")
        logger.debug(f"  Conda env: {self.conda_env}")
        logger.debug(f"  Dictionary: {self.dictionary}")
        logger.debug(f"  Acoustic model: {self.acoustic_model}")
        logger.debug(f"  G2P model: {self.g2p_model}")

    def run(
        self,
        audio_path: Path,
        transcript_path: Path,
    ):
        """
        Execute MFA alignment on audio file.

        Args:
            audio_path: Path to audio file
            transcript_path: Path to transcript file

        Returns:
            Textgrid object from praatio

        Raises:
            FileNotFoundError: If audio, transcript, dictionary, or model files don't exist
            RuntimeError: If MFA alignment fails
        """
        audio_path = Path(audio_path)
        transcript_path = Path(transcript_path)

        # Validate input files exist
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if not transcript_path.exists():
            raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

        if not self.dictionary.exists():
            raise FileNotFoundError(f"MFA dictionary not found: {self.dictionary}")

        if not self.acoustic_model.exists():
            raise FileNotFoundError(f"MFA acoustic model not found: {self.acoustic_model}")

        logger.info(f"Starting MFA alignment for {audio_path}")

        with (
            tempfile.TemporaryDirectory(prefix="mfa-run-") as run_tmp,
            tempfile.TemporaryDirectory(prefix="mfa-temp-") as mfa_tmp,
        ):
            run_tmp = Path(run_tmp)
            mfa_tmp = Path(mfa_tmp)

            corpus_dir = run_tmp / "corpus"
            corpus_dir.mkdir()

            output_dir = get_outputpath(audio_path, self.processed_directory, from_and_what="mfa/textgrids")
            
            shutil.copy(audio_path, corpus_dir / audio_path.name)
            shutil.copy(transcript_path, corpus_dir / transcript_path.name)

            command = [
                "conda",
                "run",
                "-n",
                self.conda_env,
                "mfa",
                "align",
                "--clean",
                "--temporary_directory",
                str(mfa_tmp),
                "--g2p_model_path",
                str(self.g2p_model),
                str(corpus_dir),
                str(self.dictionary),
                str(self.acoustic_model),
                str(output_dir),
            ]

            logger.debug(f"Running command: {' '.join(command)}")

            # Execute MFA
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
            )

            logger.debug("MFA stdout:\n%s", result.stdout)
            logger.debug("MFA stderr:\n%s", result.stderr)

            logger.info("MFA output directory contents:")

            for path in output_dir.rglob("*"):
                logger.info("  %s", path.relative_to(output_dir))

            self._check_oovs(mfa_tmp)

            logger.debug(f"MFA return code: {result.returncode}")

            # Check if TextGrid was created (MFA might report errors but still produce output)
            textgrid_path = output_dir / f"{audio_path.stem}.TextGrid"

            if textgrid_path.exists():
                logger.info(f"TextGrid created successfully at {textgrid_path}")
            elif result.returncode != 0:
                logger.error(f"MFA failed with return code {result.returncode}")
                logger.error(f"stderr: {result.stderr}")
                raise RuntimeError(f"MFA alignment failed:\n{result.stderr}")
            else:
                raise FileNotFoundError(
                    f"MFA did not create TextGrid output at {textgrid_path}"
                )

            for csv_file in output_dir.glob("*.csv"):
                csv_file.unlink()
                logger.debug("Removed MFA CSV output: %s", csv_file)

            return textgrid.openTextgrid(
                str(textgrid_path),
                includeEmptyIntervals=True,
            )

    def _check_oovs(self, search_dir: Path):
        """
        Log OOV information generated by MFA during alignment.
        """
        oov_files = [
            path
            for path in search_dir.rglob("*")
            if path.is_file() and "oov" in path.name.lower()
        ]

        if not oov_files:
            logger.debug("No OOV-related files found in %s", search_dir)
            return

        for oov_file in oov_files:
            logger.info("Found MFA OOV-related file: %s", oov_file)

            content = oov_file.read_text(
                encoding="utf-8",
                errors="replace",
            )

            if content.strip():
                logger.warning(
                    "MFA OOV information from %s:\n%s",
                    oov_file,
                    content,
                )