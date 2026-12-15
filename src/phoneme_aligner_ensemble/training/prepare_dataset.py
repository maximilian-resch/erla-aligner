import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

import pickle
from pathlib import Path
import multiprocessing as mp

from phoneme_aligner_ensemble.aligners.maus.aligner import MAUSAligner
from phoneme_aligner_ensemble.aligners.mfa.aligner import MFAAligner
from phoneme_aligner_ensemble.aligners.whisperX.aligner import WhisperXAligner

from phoneme_aligner_ensemble.aligners.human.parser import HumanParser


DATA_ROOT = Path("data")

AUDIO_DIR = DATA_ROOT / "raw" / "audio"
TRANSCRIPT_DIR = DATA_ROOT / "raw" / "transcript"
GROUNDTRUTH_DIR = DATA_ROOT / "raw" / "groundtruth"

ALIGNER_CLASSES = {
    "maus": MAUSAligner,
    "mfa": MFAAligner,
    "whisper": WhisperXAligner,
}

HUMAN_PARSER = HumanParser()

def run_aligner(
    aligner_name: str,
    audio_path: Path,
    transcript_path: Path,
):
    aligner_cls = ALIGNER_CLASSES[aligner_name]

    print(f"[RUN]  {aligner_name}")

    aligner = aligner_cls()

    aligner.align(
        audio_path=audio_path,
        transcript=transcript_path,
    )

    print(f"[DONE] {aligner_name}")
    

def run_aligner_process(
    aligner_name: str,
    audio_path: Path,
    transcript_path: Path,
):
    process = mp.Process(
        target=run_aligner,
        args=(
            aligner_name,
            audio_path,
            transcript_path,
        ),
    )

    process.start()
    process.join()

    if process.exitcode != 0:
        raise RuntimeError(
            f"Aligner '{aligner_name}' failed "
            f"with exit code {process.exitcode}"
        )


def prepare_dataset():

    audio_files = sorted(
        AUDIO_DIR.glob("*.wav")
    )

    print(f"Found {len(audio_files)} audio files.")

    for audio_path in audio_files:

        audio_id = audio_path.stem

        transcript_path = (
            TRANSCRIPT_DIR / f"{audio_id}.txt"
        )

        groundtruth_path = (
            GROUNDTRUTH_DIR / f"{audio_id}.TextGrid"
        )

        print()
        print(f"=== {audio_id} ===")

        # --------------------------------------------------
        # Human
        # --------------------------------------------------

        result = HumanParser().parse(
            text_grid=groundtruth_path,
            audio_path=audio_path,
        )

        del result

        # --------------------------------------------------
        # Automatic aligners
        # --------------------------------------------------

        for name in ALIGNER_CLASSES:
            run_aligner_process(
                aligner_name=name,
                audio_path=audio_path,
                transcript_path=transcript_path,
            )

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    prepare_dataset()
