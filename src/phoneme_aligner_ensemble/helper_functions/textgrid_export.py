from pathlib import Path
from typing import Iterable
import wave
import numpy as np

from praatio.data_classes.interval_tier import IntervalTier
from praatio.data_classes.textgrid import Textgrid

from phoneme_aligner_ensemble.core.alignments import AlignmentResult
from phoneme_aligner_ensemble.core.segments import PhonemeSegment, WordSegment


def get_audio_duration(audio_path: Path) -> float:
    """Return the duration of a WAV file in seconds."""
    with wave.open(str(audio_path), "rb") as audio:
        frame_rate = audio.getframerate()
        if frame_rate <= 0:
            raise ValueError(f"Invalid audio frame rate in {audio_path}")
        return audio.getnframes() / frame_rate


def save_alignment_textgrid(
    output_path: Path,
    audio_duration: float,
    tiers: Iterable[tuple[str, list[tuple[float, float, str]]]],
) -> None:
    """Save ordered interval tiers as a Praat long-format TextGrid."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    textgrid = Textgrid(minTimestamp=0.0, maxTimestamp=audio_duration)

    for tier_name, entries in tiers:
        invalid = [
            entry
            for entry in entries
            if len(entry) != 3
            or not np.isfinite(float(entry[0]))
            or not np.isfinite(float(entry[1]))
        ]
        if invalid:
            raise ValueError(
                f"Tier '{tier_name}' contains invalid interval(s), "
                f"including {invalid[:3]}"
            )
        textgrid.addTier(
            IntervalTier(
                name=tier_name,
                entries=entries,
                minT=0.0,
                maxT=audio_duration,
            )
        )

    textgrid.save(
        str(output_path),
        format="long_textgrid",
        includeBlankSpaces=True,
    )


def alignment_phone_entries(
    alignment: AlignmentResult,
) -> list[tuple[float, float, str]]:
    """Return original phoneme intervals without changing their boundaries."""
    return [
        (segment.start, segment.end, str(segment.label))
        for segment in alignment.phonemes
    ]


def alignment_word_entries(
    alignment: AlignmentResult,
) -> list[tuple[float, float, str]]:
    """Return original word intervals without changing their boundaries."""
    return [
        (segment.start, segment.end, str(segment.label))
        for segment in alignment.words
    ]


def onset_phone_entries(
    segments: list[PhonemeSegment],
    audio_duration: float,
) -> list[tuple[float, float, str]]:
    """Build valid, non-overlapping intervals from consecutive onsets.

    Predicted onsets can tie after clamping or refinement. Praat intervals
    must have positive duration, so tied boundaries receive a tiny stable
    separation.
    """
    ordered_segments, starts = _ordered_segments_with_starts(
        segments, audio_duration
    )
    return [
        (
            start,
            starts[index + 1] if index + 1 < len(starts) else audio_duration,
            str(segment.label),
        )
        for index, (segment, start) in enumerate(zip(ordered_segments, starts))
    ]


def onset_word_entries(
    segments: list[PhonemeSegment],
    audio_duration: float,
) -> list[tuple[float, float, str]]:
    """Build word intervals from the corrected onset of each first phoneme."""
    ordered_segments, starts = _ordered_segments_with_starts(
        segments, audio_duration
    )
    word_starts = [
        (start, str(segment.word_label))
        for segment, start in zip(ordered_segments, starts)
        if segment.word_label and segment.index_in_word == 0
    ]
    return [
        (
            start,
            word_starts[index + 1][0]
            if index + 1 < len(word_starts)
            else audio_duration,
            label,
        )
        for index, (start, label) in enumerate(word_starts)
    ]


def _ordered_segments_with_starts(
    segments: list[PhonemeSegment],
    audio_duration: float,
) -> tuple[list[PhonemeSegment], list[float]]:
    """Clamp and separate predicted onsets consistently across output tiers."""
    if audio_duration <= 0:
        raise ValueError("audio_duration must be positive.")
    ordered_segments = sorted(segments, key=lambda segment: segment.start)
    if not ordered_segments:
        return ordered_segments, []

    epsilon = max(
        np.finfo(float).eps * audio_duration,
        min(1e-7, audio_duration / (len(ordered_segments) * 1000)),
    )
    starts: list[float] = []
    for segment in ordered_segments:
        start = min(max(float(segment.start), 0.0), audio_duration)
        if starts and start <= starts[-1]:
            start = starts[-1] + epsilon
        starts.append(start)

    if starts[-1] >= audio_duration:
        raise ValueError(
            "Predicted phoneme onsets exceed the audio duration after "
            "resolving duplicate onsets."
        )

    return ordered_segments, starts
