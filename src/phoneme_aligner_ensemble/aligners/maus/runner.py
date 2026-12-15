"""MAUS runner: Handles communication with the MAUS online service."""
from pathlib import Path
import xml.etree.ElementTree as ET
import requests
from praatio import textgrid
from praatio.data_classes.textgrid import Textgrid
from tempfile import NamedTemporaryFile
from typing import Optional
import yaml
from phoneme_aligner_ensemble.helper_functions.get_outputpath import get_outputpath
from phoneme_aligner_ensemble.helper_functions.model_paths import CONFIG_DIR


class MAUSRunner:
    """
    Executes alignment requests against the MAUS online service.
    
    Responsibilities:
    - Validate and prepare audio files
    - Send requests to MAUS API
    - Handle API responses and errors
    """

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize MAUS runner.
        
        Args:
            config_path: path to maus configuration file
        """
        if config_path is None:
            # Try to find config relative to this file
            # Path: src/aligners/maus/runner.py -> go up 4 levels to project root
            config_path = CONFIG_DIR / "maus.yaml"

        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"MAUS config file not found: {config_path}")

        # Load config
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # Extract MAUS configuration
        maus_config = config.get("maus", {})

        self.maus_url = maus_config.get("maus_url")
        self.language = maus_config.get("language")

        with open(CONFIG_DIR / "general.yaml", "r", encoding="utf-8") as f:
            general_config = yaml.safe_load(f)

        self.processed_directory = Path(general_config.get("processed_directory"))

    def run(self, audio_path: Path, transcript: Path) -> Textgrid:
        """
        Send audio and transcript to MAUS for alignment.
        
        Args:
            audio_path: Path to audio file
            transcript: Text to align
            
        Returns:
            Dictionary containing MAUS API response (model-specific format)
        """

        response_xml = self._send_request(
            audio_path,
            transcript,
        )

        download_url = self._extract_download_url(
            response_xml
        )

        maus_textgrid = self._download_textgrid(
            download_url
        )

        outpath = get_outputpath(audio_path, self.processed_directory, from_and_what="maus/textgrids") / f"{audio_path.stem}.TextGrid"

        maus_textgrid.save(str(outpath), format="long_textgrid", includeBlankSpaces=True)

        return maus_textgrid

    def _send_request(self, audio_path: Path, transcript: Path):
        """Send a request to MAUS webservice"""

        with open(audio_path, "rb") as audio_file, \
                open(transcript, "rb") as transcript_file:
            files = {
                "SIGNAL": (
                    audio_path.name,
                    audio_file,
                ),
                "TEXT": (
                    transcript.name,
                    transcript_file,
                ),
            }

            data = {
                "LANGUAGE": self.language,
            }

            response = requests.post(
                self.maus_url,
                files=files,
                data=data,
                timeout=300,
            )

            print("MAUS status:", response.status_code)
            print("MAUS response:", response.text)

        response.raise_for_status()

        return response.text

    def _extract_download_url(
            self,
            xml_response: str,
    ) -> str:
        """
        Extract TextGrid download URL from MAUS XML response.
        """

        root = ET.fromstring(xml_response)

        success = root.findtext(
            "success"
        )

        if success != "true":
            warnings = root.findtext(
                "warnings"
            )

            raise RuntimeError(
                f"MAUS alignment failed: {warnings}"
            )

        download_url = root.findtext(
            "downloadLink"
        )

        if download_url is None:
            raise RuntimeError(
                "No download URL returned by MAUS"
            )

        return download_url

    def _download_textgrid(
            self,
            url: str,
    ) -> Textgrid:
        """
        Download a generated TextGrid.
        """

        response = requests.get(
            url,
            timeout=300,
        )

        response.raise_for_status()

        with NamedTemporaryFile(
                suffix=".TextGrid",
                mode="w",
                encoding="utf-8",
                delete=False,
        ) as tmp:
            tmp.write(response.text)
            tmp_path = tmp.name

        return textgrid.openTextgrid(
            tmp_path,
            includeEmptyIntervals=True,
        )
