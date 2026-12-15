from pathlib import Path


def get_outputpath(audio_path: Path, metafolder: Path, from_and_what: str) -> Path:
    """
    Determine the output directory from the dataset name.

    Expected input structure:
        data/<dataset_name>/audio/<filename>.wav

    Result:
        metafolder/<dataset_name>/safed_type/
    """
    audio_path = audio_path.resolve()

    parts = audio_path.parts

    try:
        audio_index = parts.index("audio")
    except ValueError as exc:
        raise ValueError(
            f"Audio path must contain an 'audio' directory: {audio_path}"
        ) from exc

    if audio_index == 0:
        raise ValueError(
            f"Could not determine dataset name from audio path: {audio_path}"
        )

    dataset_name = parts[audio_index - 1]

    output_directory = (
        metafolder
        / dataset_name
        / from_and_what
    )

    output_directory.mkdir(parents=True, exist_ok=True)

    return output_directory