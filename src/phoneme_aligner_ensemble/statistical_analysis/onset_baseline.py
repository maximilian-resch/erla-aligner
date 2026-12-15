from __future__ import annotations

import argparse
import math
import pickle
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from phoneme_aligner_ensemble.core.alignments import AlignmentResult
from phoneme_aligner_ensemble.core.enums import AlignerType
from phoneme_aligner_ensemble.core.segments import PhonemeSegment
from phoneme_aligner_ensemble.helper_functions.model_paths import MODEL_CHECKPOINT_DIR
from phoneme_aligner_ensemble.matcher.matcher import match_against_backbone


ANALYZED_ALIGNERS = (AlignerType.MAUS, AlignerType.MFA, AlignerType.WHISPERX)
CACHE_ALIGNER_NAMES = {
    AlignerType.HUMAN: "human",
    AlignerType.MAUS: "maus",
    AlignerType.MFA: "mfa",
    AlignerType.WHISPERX: "whisperX",
}
THRESHOLDS_MS = (1, 2, 5, 10, 20, 30, 50, 100)
OUTLIER_THRESHOLDS_MS = (50, 100, 200)
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
ABS_QUANTILES = (0.50, 0.75, 0.90, 0.95, 0.99)


@dataclass(frozen=True)
class AnalysisPaths:
    cache_dir: Path
    output_dir: Path
    figure_dir: Path
    report_path: Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Statistical baseline analysis of phoneme onset alignment."
    )
    parser.add_argument(
        "--cache-dir",
        default="data/cache",
        type=Path,
        help="Root cache directory containing dataset-specific cache folders.",
    )
    parser.add_argument(
        "--dataset-name",
        default="raw",
        help="Dataset subdirectory below --cache-dir.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/statistical_baseline",
        type=Path,
        help="Directory where the report and figures are written.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        default=1000,
        type=int,
        help="Recording-level bootstrap iterations for confidence intervals.",
    )
    parser.add_argument(
        "--seed",
        default=13,
        type=int,
        help="Random seed for bootstrap resampling.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Generate only the onset-error boxplots without the statistical report.",
    )
    args = parser.parse_args(argv)

    paths = AnalysisPaths(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        figure_dir=args.output_dir / "figures",
        report_path=args.output_dir / "statistical_baseline_report.txt",
    )
    paths.figure_dir.mkdir(parents=True, exist_ok=True)

    if args.plots_only:
        create_figures(
            None,
            None,
            paths.figure_dir,
            paths.cache_dir,
            args.dataset_name,
        )
    else:
        cached = load_cached_alignments(paths.cache_dir, args.dataset_name)
        corrections = load_aligner_corrections(paths.cache_dir, args.dataset_name)
        cached = apply_aligner_corrections(cached, corrections)
        rows, coverage_rows = build_onset_error_table(cached)
        df = pd.DataFrame(rows)
        coverage = pd.DataFrame(coverage_rows)

        if df.empty:
            raise RuntimeError("No matched phonemes were found. Check cache contents.")

        report = build_report(
            cached=cached,
            df=df,
            coverage=coverage,
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed,
        )
        paths.report_path.write_text(report, encoding="utf-8")

        create_figures(
            df,
            coverage,
            paths.figure_dir,
            paths.cache_dir,
            args.dataset_name,
        )
    if not args.plots_only:
        print(f"Wrote report: {paths.report_path}")
    print(f"Wrote figures: {paths.figure_dir}")


def load_cached_alignments(
    cache_dir: Path,
    dataset_name: str = "raw",
) -> dict[AlignerType, dict[str, AlignmentResult]]:
    loaded: dict[AlignerType, dict[str, AlignmentResult]] = {}
    for aligner in (AlignerType.HUMAN, *ANALYZED_ALIGNERS):
        aligner_dir = (
            cache_dir
            / dataset_name
            / CACHE_ALIGNER_NAMES[aligner]
            / "internal_rep"
        )
        if not aligner_dir.exists():
            raise FileNotFoundError(f"Missing cache directory: {aligner_dir}")

        results = {}
        for path in sorted(aligner_dir.glob("*.pkl")):
            with path.open("rb") as handle:
                result = pickle.load(handle)
            if not isinstance(result, AlignmentResult):
                raise TypeError(f"{path} is not an AlignmentResult: {type(result)!r}")
            results[result.audio_id] = result
        loaded[aligner] = results
    return loaded


def load_aligner_corrections(cache_dir: Path, dataset_name: str) -> dict[AlignerType, float]:
    """Load the corrections fitted on the training split."""
    path = cache_dir / dataset_name / "dataset" / "test.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset cache with aligner corrections: {path}"
        )
    with path.open("rb") as handle:
        dataset = pickle.load(handle)
    if "aligner_corrections" in dataset and dataset["aligner_corrections"]:
        corrections: dict[AlignerType, float] = {}
        for k, v in dataset["aligner_corrections"].items():
            try:
                corrections[AlignerType(k)] = float(v)
            except ValueError:
                pass
        return corrections
    if "whisperx_correction_median" in dataset:
        return {AlignerType.WHISPERX: float(dataset["whisperx_correction_median"])}
    raise KeyError(
        "Dataset cache does not contain aligner_corrections or whisperx_correction_median."
    )


def load_whisperx_correction(cache_dir: Path, dataset_name: str) -> float:
    """Backwards compatibility helper."""
    corrections = load_aligner_corrections(cache_dir, dataset_name)
    return corrections.get(AlignerType.WHISPERX, 0.0)


def apply_aligner_corrections(
    cached: dict[AlignerType, dict[str, AlignmentResult]],
    corrections: dict[AlignerType, float],
) -> dict[AlignerType, dict[str, AlignmentResult]]:
    """Replace cached aligner results with their corrected copies."""
    corrected = dict(cached)
    for aligner, shift in corrections.items():
        if aligner not in cached or shift == 0.0:
            continue
        corrected[aligner] = {}
        for audio_id, result in cached[aligner].items():
            corrected[aligner][audio_id] = AlignmentResult(
                aligner=result.aligner,
                words=result.words,
                phonemes=[
                    PhonemeSegment(
                        label=segment.label,
                        aligner=segment.aligner,
                        start=segment.start + shift,
                        end=segment.end,
                        label_normalized=segment.label_normalized,
                        is_oov=segment.is_oov,
                        word_position=segment.word_position,
                        word_label=segment.word_label,
                        index_in_word=segment.index_in_word,
                        word_length=segment.word_length,
                        confidence=segment.confidence,
                    )
                    for segment in result.phonemes
                ],
                audio_id=result.audio_id,
            )
    return corrected


def apply_whisperx_correction(
    cached: dict[AlignerType, dict[str, AlignmentResult]],
    correction: float,
) -> dict[AlignerType, dict[str, AlignmentResult]]:
    """Backwards compatibility helper."""
    return apply_aligner_corrections(cached, {AlignerType.WHISPERX: correction})


def build_onset_error_table(
    cached: dict[AlignerType, dict[str, AlignmentResult]],
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    coverage_rows: list[dict] = []
    human_results = cached[AlignerType.HUMAN]

    for audio_id, human in sorted(human_results.items()):
        speaker = infer_speaker(audio_id)
        story = infer_story(audio_id)

        for aligner in ANALYZED_ALIGNERS:
            candidate = cached[aligner].get(audio_id)
            if candidate is None or not candidate.phonemes:
                coverage_rows.append(
                    {
                        "audio_id": audio_id,
                        "speaker": speaker,
                        "story": story,
                        "aligner": aligner.value,
                        "human_phonemes": len(human.phonemes),
                        "candidate_phonemes": 0,
                        "matched_phonemes": 0,
                        "unmatched_human_phonemes": len(human.phonemes),
                        "coverage": 0.0,
                        "missing_onsets": len(human.phonemes),
                    }
                )
                continue

            groups = match_against_backbone(human.phonemes, candidate.phonemes)
            matched = 0
            missing_onsets = 0
            for index, group in enumerate(groups):
                human_segment = group.backbone_segment
                matched_segment = merge_segments(group.matched_segments)
                if matched_segment is None:
                    missing_onsets += 1
                    continue
                if human_segment.start is None or matched_segment.start is None:
                    missing_onsets += 1
                    continue

                error_ms = (matched_segment.start - human_segment.start) * 1000.0
                matched += 1
                rows.append(
                    {
                        "audio_id": audio_id,
                        "speaker": speaker,
                        "story": story,
                        "phoneme_index": index,
                        "human_label": human_segment.label,
                        "aligner_label": matched_segment.label,
                        "aligner": aligner.value,
                        "human_onset_s": human_segment.start,
                        "aligner_onset_s": matched_segment.start,
                        "mean_onset_s": (human_segment.start + matched_segment.start) / 2.0,
                        "signed_error_ms": error_ms,
                        "absolute_error_ms": abs(error_ms),
                    }
                )

            coverage_rows.append(
                {
                    "audio_id": audio_id,
                    "speaker": speaker,
                    "story": story,
                    "aligner": aligner.value,
                    "human_phonemes": len(human.phonemes),
                    "candidate_phonemes": len(candidate.phonemes),
                    "matched_phonemes": matched,
                    "unmatched_human_phonemes": len(human.phonemes) - matched,
                    "coverage": matched / len(human.phonemes) if human.phonemes else np.nan,
                    "missing_onsets": missing_onsets,
                }
            )
    return rows, coverage_rows


def merge_segments(segments: list[PhonemeSegment]) -> PhonemeSegment | None:
    if not segments:
        return None
    if len(segments) == 1:
        return segments[0]
    start = min(segment.start for segment in segments)
    end = max(segment.end for segment in segments)
    first = segments[0]
    return PhonemeSegment(
        label="+".join(segment.label for segment in segments),
        aligner=first.aligner,
        start=start,
        end=end,
        label_normalized=first.label_normalized,
        is_oov=first.is_oov,
        word_position=first.word_position,
        word_label=first.word_label,
        index_in_word=first.index_in_word,
        word_length=first.word_length,
        confidence=first.confidence,
    )


def infer_speaker(audio_id: str) -> str:
    return audio_id[:-4] if len(audio_id) > 4 and audio_id[-4:].isdigit() else audio_id


def infer_story(audio_id: str) -> str:
    return audio_id[-4:] if len(audio_id) >= 4 and audio_id[-4:].isdigit() else "unknown"


def build_report(
    cached: dict[AlignerType, dict[str, AlignmentResult]],
    df: pd.DataFrame,
    coverage: pd.DataFrame,
    bootstrap_iterations: int,
    seed: int,
) -> str:
    lines: list[str] = []
    add = lines.append

    add("Statistical Baseline Analysis of Phoneme Onset Alignment")
    add("=" * 62)
    add("")
    add("Scope: signed onset errors only, defined as aligner onset - human onset.")
    add("Negative values mean early aligner onsets; positive values mean late aligner onsets.")
    add("Absolute errors are reported only as accuracy summaries.")
    add("")

    add("1. Dataset Overview")
    add("-" * 19)
    add(format_dataset_overview(cached, df, coverage))
    add("")

    add("2. Matching Coverage")
    add("-" * 20)
    add(format_table(coverage_summary(coverage)))
    add("")

    desc = descriptive_statistics(df)
    for aligner in [aligner.value for aligner in ANALYZED_ALIGNERS]:
        add(f"3. {aligner.upper()}")
        add("-" * (len(aligner) + 3))
        add("Descriptive statistics")
        add(format_table(desc[desc["aligner"] == aligner].drop(columns=["aligner"])))
        add("")
        add("Error thresholds")
        add(format_table(threshold_table(df[df["aligner"] == aligner])))
        add("")
        add("Outliers")
        add(format_table(outlier_table(df[df["aligner"] == aligner])))
        add("")

    add("4. Cross-Aligner Comparison")
    add("-" * 25)
    add("Accuracy and signed bias summary")
    add(format_table(accuracy_bias_summary(df)))
    add("")
    add("Pairwise signed-error agreement")
    add(format_table(pairwise_agreement(df)))
    add("")
    add("Pairwise signed-error differences")
    add(format_table(pairwise_differences(df)))
    add("")
    add("Joint error direction, tolerance +/- 1 ms")
    add(format_table(joint_error_direction(df).head(30)))
    add("")

    add("5. Speaker Analysis")
    add("-" * 19)
    add(format_table(group_stats(df, ["speaker", "aligner"])))
    add("")

    add("6. Story Analysis")
    add("-" * 17)
    add(format_table(group_stats(df, ["story", "aligner"])))
    add("")

    add("7. Speaker x Story Analysis")
    add("-" * 27)
    add(format_table(group_stats(df, ["speaker", "story", "aligner"])))
    add("")

    add("8. Statistical Tests")
    add("-" * 20)
    add("Wilcoxon tests use paired signed errors where applicable. Holm correction is applied within each test family.")
    add("")
    add("Signed error vs zero")
    add(format_table(wilcoxon_vs_zero(df)))
    add("")
    add("Paired aligner comparisons on absolute error")
    add(format_table(wilcoxon_pairwise_absolute(df)))
    add("")

    add("9. Recording-Level Bootstrap Confidence Intervals")
    add("-" * 47)
    add(
        f"Bootstrap iterations: {bootstrap_iterations}. Resampling unit: recording/audio_id."
    )
    add(format_table(bootstrap_confidence_intervals(df, bootstrap_iterations, seed)))
    add("")

    add("10. Main Findings")
    add("-" * 17)
    add(format_main_findings(df))
    add("")

    add("Generated figures are in the figures/ subdirectory.")
    return "\n".join(lines)


def format_dataset_overview(
    cached: dict[AlignerType, dict[str, AlignmentResult]],
    df: pd.DataFrame,
    coverage: pd.DataFrame,
) -> str:
    human_results = cached[AlignerType.HUMAN]
    human_onsets = [
        phoneme.start * 1000.0
        for result in human_results.values()
        for phoneme in result.phonemes
        if phoneme.start is not None
    ]
    matched_phonemes = int(coverage["matched_phonemes"].sum())
    human_phonemes = sum(len(result.phonemes) for result in human_results.values())
    overview = pd.DataFrame(
        [
            {"metric": "recordings", "value": len(human_results)},
            {"metric": "speakers", "value": df["speaker"].nunique()},
            {"metric": "stories", "value": df["story"].nunique()},
            {"metric": "human phonemes", "value": human_phonemes},
            {"metric": "matched phoneme observations", "value": matched_phonemes},
            {
                "metric": "unmatched human phonemes across aligners",
                "value": int(coverage["unmatched_human_phonemes"].sum()),
            },
            {
                "metric": "overall matching coverage",
                "value": f"{coverage['coverage'].mean() * 100.0:.2f}%",
            },
            {"metric": "human onset min ms", "value": f"{np.min(human_onsets):.3f}"},
            {"metric": "human onset max ms", "value": f"{np.max(human_onsets):.3f}"},
            {"metric": "human onset median ms", "value": f"{np.median(human_onsets):.3f}"},
            {"metric": "human onset mean ms", "value": f"{np.mean(human_onsets):.3f}"},
        ]
    )
    obs = df.groupby("aligner").size().rename("observations").reset_index()
    missing = coverage.groupby("aligner")["missing_onsets"].sum().reset_index()
    return (
        format_table(overview)
        + "\n\nObservations per aligner\n"
        + format_table(obs)
        + "\n\nMissing onset values per aligner\n"
        + format_table(missing)
    )


def coverage_summary(coverage: pd.DataFrame) -> pd.DataFrame:
    grouped = coverage.groupby("aligner", as_index=False).agg(
        recordings=("audio_id", "nunique"),
        human_phonemes=("human_phonemes", "sum"),
        candidate_phonemes=("candidate_phonemes", "sum"),
        matched_phonemes=("matched_phonemes", "sum"),
        unmatched_human_phonemes=("unmatched_human_phonemes", "sum"),
        missing_onsets=("missing_onsets", "sum"),
        mean_recording_coverage=("coverage", "mean"),
    )
    grouped["mean_recording_coverage"] *= 100.0
    return round_numeric(grouped)


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for aligner, group in df.groupby("aligner"):
        signed = group["signed_error_ms"].to_numpy()
        absolute = group["absolute_error_ms"].to_numpy()
        q = np.quantile(signed, QUANTILES)
        rows.append(
            {
                "aligner": aligner,
                "count": len(group),
                "mean_signed_ms": np.mean(signed),
                "median_signed_ms": np.median(signed),
                "std_signed_ms": np.std(signed, ddof=1),
                "var_signed_ms": np.var(signed, ddof=1),
                "min_signed_ms": np.min(signed),
                "max_signed_ms": np.max(signed),
                "range_signed_ms": np.max(signed) - np.min(signed),
                "p05_signed_ms": q[0],
                "p10_signed_ms": q[1],
                "p25_signed_ms": q[2],
                "p50_signed_ms": q[3],
                "p75_signed_ms": q[4],
                "p90_signed_ms": q[5],
                "p95_signed_ms": q[6],
                "iqr_signed_ms": q[4] - q[2],
                "mae_ms": np.mean(absolute),
                "median_abs_error_ms": np.median(absolute),
                "rmse_ms": math.sqrt(np.mean(signed**2)),
                "std_abs_error_ms": np.std(absolute, ddof=1),
                "max_abs_error_ms": np.max(absolute),
                "skewness_signed": stats.skew(signed, bias=False),
                "kurtosis_signed": stats.kurtosis(signed, bias=False),
                "mad_signed_ms": robust_mad(signed),
            }
        )
    return round_numeric(pd.DataFrame(rows))


def threshold_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS_MS:
        rows.append(
            {
                "threshold_ms": threshold,
                "within_percent": (df["absolute_error_ms"] < threshold).mean() * 100.0,
            }
        )
    return round_numeric(pd.DataFrame(rows))


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in OUTLIER_THRESHOLDS_MS:
        subset = df[df["absolute_error_ms"] > threshold]
        rows.append(
            {
                "abs_error_gt_ms": threshold,
                "count": len(subset),
                "percent": len(subset) / len(df) * 100.0 if len(df) else np.nan,
                "min_signed_ms": subset["signed_error_ms"].min() if len(subset) else np.nan,
                "max_signed_ms": subset["signed_error_ms"].max() if len(subset) else np.nan,
            }
        )
    return round_numeric(pd.DataFrame(rows))


def accuracy_bias_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for aligner, group in df.groupby("aligner"):
        rows.append(
            {
                "aligner": aligner,
                "mae_ms": group["absolute_error_ms"].mean(),
                "median_abs_error_ms": group["absolute_error_ms"].median(),
                "rmse_ms": math.sqrt(np.mean(group["signed_error_ms"].to_numpy() ** 2)),
                "mean_signed_ms": group["signed_error_ms"].mean(),
                "median_signed_ms": group["signed_error_ms"].median(),
                "within_5_ms_percent": (group["absolute_error_ms"] < 5).mean() * 100.0,
                "within_10_ms_percent": (group["absolute_error_ms"] < 10).mean() * 100.0,
                "within_20_ms_percent": (group["absolute_error_ms"] < 20).mean() * 100.0,
            }
        )
    return round_numeric(pd.DataFrame(rows))


def make_wide(df: pd.DataFrame, value: str) -> pd.DataFrame:
    return df.pivot_table(
        index=["audio_id", "speaker", "story", "phoneme_index"],
        columns="aligner",
        values=value,
        aggfunc="first",
    ).dropna()


def pairwise_agreement(df: pd.DataFrame) -> pd.DataFrame:
    wide_signed = make_wide(df, "signed_error_ms")
    wide_abs = make_wide(df, "absolute_error_ms")
    rows = []
    for a, b in aligner_pairs():
        diff = wide_signed[a] - wide_signed[b]
        rows.append(
            {
                "comparison": f"{a} - {b}",
                "pearson_signed": wide_signed[a].corr(wide_signed[b], method="pearson"),
                "spearman_signed": wide_signed[a].corr(wide_signed[b], method="spearman"),
                "pearson_absolute": wide_abs[a].corr(wide_abs[b], method="pearson"),
                "mean_difference_ms": diff.mean(),
                "median_difference_ms": diff.median(),
                "std_difference_ms": diff.std(ddof=1),
            }
        )
    return round_numeric(pd.DataFrame(rows))


def pairwise_differences(df: pd.DataFrame) -> pd.DataFrame:
    wide = make_wide(df, "signed_error_ms")
    rows = []
    for a, b in aligner_pairs():
        diff = wide[a] - wide[b]
        rows.append(
            {
                "comparison": f"{a} - {b}",
                "count": len(diff),
                "mean_ms": diff.mean(),
                "median_ms": diff.median(),
                "std_ms": diff.std(ddof=1),
                "p05_ms": diff.quantile(0.05),
                "p95_ms": diff.quantile(0.95),
            }
        )
    return round_numeric(pd.DataFrame(rows))


def joint_error_direction(df: pd.DataFrame) -> pd.DataFrame:
    wide = make_wide(df, "signed_error_ms")
    states = wide.map(direction_label)
    combinations = Counter(tuple(row) for row in states.to_numpy())
    rows = []
    total = len(states)
    for combo, count in combinations.most_common():
        rows.append(
            {
                "maus": combo[states.columns.get_loc("maus")],
                "mfa": combo[states.columns.get_loc("mfa")],
                "whisperx": combo[states.columns.get_loc("whisperx")],
                "count": count,
                "percent": count / total * 100.0 if total else np.nan,
            }
        )
    return round_numeric(pd.DataFrame(rows))


def direction_label(value: float) -> str:
    if value < -1.0:
        return "EARLY"
    if value > 1.0:
        return "LATE"
    return "NEAR_ZERO"


def group_stats(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        signed = group["signed_error_ms"].to_numpy()
        row.update(
            {
                "n": len(group),
                "mean_signed_ms": np.mean(signed),
                "median_signed_ms": np.median(signed),
                "mae_ms": group["absolute_error_ms"].mean(),
                "median_abs_error_ms": group["absolute_error_ms"].median(),
                "rmse_ms": math.sqrt(np.mean(signed**2)),
                "std_signed_ms": np.std(signed, ddof=1) if len(group) > 1 else 0.0,
                "within_5_ms_percent": (group["absolute_error_ms"] < 5).mean() * 100.0,
                "within_10_ms_percent": (group["absolute_error_ms"] < 10).mean() * 100.0,
                "within_20_ms_percent": (group["absolute_error_ms"] < 20).mean() * 100.0,
            }
        )
        rows.append(row)
    return round_numeric(pd.DataFrame(rows))


def wilcoxon_vs_zero(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    p_values = []
    for aligner, group in df.groupby("aligner"):
        values = group["signed_error_ms"].to_numpy()
        nonzero = values[values != 0]
        if len(nonzero) == 0:
            statistic, p_value = np.nan, np.nan
        else:
            statistic, p_value = stats.wilcoxon(nonzero)
        p_values.append(p_value)
        rows.append(
            {
                "aligner": aligner,
                "n": len(values),
                "wilcoxon_statistic": statistic,
                "p_value": p_value,
                "effect_median_signed_ms": np.median(values),
            }
        )
    return add_holm(round_numeric(pd.DataFrame(rows)), p_values)


def wilcoxon_pairwise_absolute(df: pd.DataFrame) -> pd.DataFrame:
    wide = make_wide(df, "absolute_error_ms")
    rows = []
    p_values = []
    for a, b in aligner_pairs():
        diff = wide[a] - wide[b]
        nonzero = diff[diff != 0]
        if len(nonzero) == 0:
            statistic, p_value = np.nan, np.nan
        else:
            statistic, p_value = stats.wilcoxon(nonzero)
        p_values.append(p_value)
        rows.append(
            {
                "comparison": f"{a} abs error - {b} abs error",
                "n": len(diff),
                "wilcoxon_statistic": statistic,
                "p_value": p_value,
                "effect_median_difference_ms": diff.median(),
                "effect_mean_difference_ms": diff.mean(),
            }
        )
    return add_holm(round_numeric(pd.DataFrame(rows)), p_values)


def add_holm(table: pd.DataFrame, p_values: list[float]) -> pd.DataFrame:
    valid = [(i, p) for i, p in enumerate(p_values) if not pd.isna(p)]
    adjusted = [np.nan] * len(p_values)
    if valid:
        sorted_valid = sorted(valid, key=lambda item: item[1])
        running = 0.0
        m = len(sorted_valid)
        for rank, (index, p_value) in enumerate(sorted_valid):
            value = min((m - rank) * p_value, 1.0)
            running = max(running, value)
            adjusted[index] = running
    table["p_value_holm"] = adjusted
    return round_numeric(table)


def bootstrap_confidence_intervals(
    df: pd.DataFrame,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recordings = np.array(sorted(df["audio_id"].unique()))
    rows = []

    metrics: dict[str, Callable[[pd.DataFrame], float]] = {
        "mean_signed_ms": lambda g: g["signed_error_ms"].mean(),
        "median_signed_ms": lambda g: g["signed_error_ms"].median(),
        "mae_ms": lambda g: g["absolute_error_ms"].mean(),
        "median_abs_error_ms": lambda g: g["absolute_error_ms"].median(),
        "rmse_ms": lambda g: math.sqrt(np.mean(g["signed_error_ms"].to_numpy() ** 2)),
        "within_5_ms_percent": lambda g: (g["absolute_error_ms"] < 5).mean() * 100.0,
        "within_10_ms_percent": lambda g: (g["absolute_error_ms"] < 10).mean() * 100.0,
        "within_20_ms_percent": lambda g: (g["absolute_error_ms"] < 20).mean() * 100.0,
    }

    for aligner, group in df.groupby("aligner"):
        by_recording = {audio_id: sub for audio_id, sub in group.groupby("audio_id")}
        for metric_name, metric in metrics.items():
            values = []
            for _ in range(iterations):
                sampled = rng.choice(recordings, size=len(recordings), replace=True)
                sampled_frames = [by_recording[audio_id] for audio_id in sampled if audio_id in by_recording]
                if not sampled_frames:
                    continue
                values.append(metric(pd.concat(sampled_frames, ignore_index=True)))
            observed = metric(group)
            rows.append(
                {
                    "aligner": aligner,
                    "metric": metric_name,
                    "estimate": observed,
                    "ci_lower": np.percentile(values, 2.5),
                    "ci_upper": np.percentile(values, 97.5),
                }
            )
    return round_numeric(pd.DataFrame(rows))


def format_main_findings(df: pd.DataFrame) -> str:
    summary = accuracy_bias_summary(df)
    best_mae = summary.loc[summary["mae_ms"].idxmin()]
    least_bias = summary.loc[summary["mean_signed_ms"].abs().idxmin()]
    lines = [
        f"Lowest MAE: {best_mae['aligner']} ({best_mae['mae_ms']:.3f} ms).",
        (
            "Smallest absolute mean signed bias: "
            f"{least_bias['aligner']} ({least_bias['mean_signed_ms']:.3f} ms)."
        ),
        "Accuracy and directional bias are separate: inspect MAE/RMSE together with mean and median signed error.",
        "Correlations in the report describe shared error behavior, not alignment accuracy.",
        "Outliers are reported but not removed.",
    ]
    return "\n".join(lines)


def create_figures(
    df: pd.DataFrame | None,
    coverage: pd.DataFrame | None,
    figure_dir: Path,
    cache_dir: Path = Path("data/cache"),
    dataset_name: str = "raw",
) -> None:
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160})
    boxplot_data = load_boxplot_data(cache_dir, dataset_name)
    boxplot_data["corrected_model_comparison"] = pd.concat(
        [
            boxplot_data["single_aligners_corrected"],
            boxplot_data["corrected_models"].loc[
                boxplot_data["corrected_models"]["aligner"].isin(
                    ["MEDIAN", "RF RESIDUAL"]
                )
            ],
        ],
        ignore_index=True,
    )
    plot_groups = (
        (
            "single_aligners_uncorrected",
            ["MAUS", "MFA", "WHISPERX"],
            "Uncorrected Aligners",
            "single_aligners_uncorrected",
        ),
        (
            "single_aligners_corrected",
            ["MAUS", "MFA", "WHISPERX"],
            "Corrected Aligners",
            "single_aligners_corrected",
        ),
        (
            "corrected_model_comparison",
            ["MAUS", "MFA", "WHISPERX", "MEDIAN", "RF RESIDUAL"],
            "Performance of Model Fusion Approaches",
            "corrected_model_approaches",
        ),
    )
    for group_key, labels, title_prefix, filename_prefix in plot_groups:
        data = boxplot_data[group_key]
        create_boxplot(
            data,
            labels,
            title_prefix,
            "Signed onset error (ms)",
            "signed_error_ms",
            figure_dir / f"{filename_prefix}_signed_error_boxplot.png",
        )
        create_boxplot(
            data,
            labels,
            title_prefix,
            "Absolute onset error (ms)",
            "absolute_error_ms",
            figure_dir / f"{filename_prefix}_absolute_error_boxplot.png",
        )


def create_signed_histogram(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(df["signed_error_ms"], bins=80, color="#4c78a8", alpha=0.85)
    ax.axvline(0, color="black", linewidth=1.4)
    ax.set_title(f"{df['aligner'].iloc[0].upper()} signed onset errors")
    ax.set_xlabel("Signed onset error (ms)")
    ax.set_ylabel("Number of phonemes")
    save(fig, path)


def create_absolute_histogram(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(df["absolute_error_ms"], bins=80, color="#59a14f", alpha=0.85)
    ax.set_title(f"{df['aligner'].iloc[0].upper()} absolute onset errors")
    ax.set_xlabel("Absolute onset error (ms)")
    ax.set_ylabel("Number of phonemes")
    save(fig, path)


def create_ecdf(df: pd.DataFrame, path: Path) -> None:
    values = np.sort(df["absolute_error_ms"].to_numpy())
    y = np.arange(1, len(values) + 1) / len(values)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(values, y, color="#4c78a8")
    for threshold in (5, 10, 20, 50, 100):
        ax.axvline(threshold, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title(f"{df['aligner'].iloc[0].upper()} absolute-error ECDF")
    ax.set_xlabel("Absolute onset error (ms)")
    ax.set_ylabel("Proportion of phonemes")
    ax.set_ylim(0, 1.02)
    save(fig, path)


def create_human_vs_aligner(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    x = df["human_onset_s"] * 1000.0
    y = df["aligner_onset_s"] * 1000.0
    ax.scatter(x, y, s=7, alpha=0.3)
    low = min(x.min(), y.min())
    high = max(x.max(), y.max())
    ax.plot([low, high], [low, high], color="black", linewidth=1.2)
    pearson = x.corr(y, method="pearson")
    spearman = x.corr(y, method="spearman")
    ax.set_title(f"{df['aligner'].iloc[0].upper()} onset agreement\nPearson={pearson:.4f}, Spearman={spearman:.4f}")
    ax.set_xlabel("Human onset (ms)")
    ax.set_ylabel("Aligner onset (ms)")
    save(fig, path)


def create_error_vs_time(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.scatter(df["human_onset_s"], df["signed_error_ms"], s=7, alpha=0.3)
    ax.axhline(0, color="black", linewidth=1.2)
    ax.set_title(f"{df['aligner'].iloc[0].upper()} signed error vs human onset")
    ax.set_xlabel("Human onset time (s)")
    ax.set_ylabel("Signed onset error (ms)")
    save(fig, path)


def create_bland_altman(df: pd.DataFrame, path: Path) -> None:
    diff = df["signed_error_ms"]
    mean_diff = diff.mean()
    sd = diff.std(ddof=1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.scatter(df["mean_onset_s"], diff, s=7, alpha=0.3)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.axhline(mean_diff, color="#e15759", linewidth=1.2, label=f"mean={mean_diff:.2f} ms")
    ax.axhline(mean_diff + 1.96 * sd, color="#e15759", linestyle="--", linewidth=1.0)
    ax.axhline(mean_diff - 1.96 * sd, color="#e15759", linestyle="--", linewidth=1.0)
    ax.set_title(f"{df['aligner'].iloc[0].upper()} Bland-Altman plot")
    ax.set_xlabel("Mean onset time (s)")
    ax.set_ylabel("Signed onset difference (ms)")
    ax.legend()
    save(fig, path)


def create_quantile_curve(df: pd.DataFrame, path: Path) -> None:
    percentiles = np.arange(1, 100)
    values = np.percentile(df["absolute_error_ms"], percentiles)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(percentiles, values, color="#4c78a8")
    ax.scatter([q * 100 for q in ABS_QUANTILES], np.percentile(df["absolute_error_ms"], [q * 100 for q in ABS_QUANTILES]), color="#e15759")
    ax.set_title(f"{df['aligner'].iloc[0].upper()} absolute-error quantiles")
    ax.set_xlabel("Percentile")
    ax.set_ylabel("Absolute onset error (ms)")
    save(fig, path)


def create_binned_time_plot(df: pd.DataFrame, path: Path) -> None:
    data = df.copy()
    data["time_bin_s"] = (data["human_onset_s"] // 10 * 10).astype(int)
    binned = data.groupby("time_bin_s").agg(
        mean_signed=("signed_error_ms", "mean"),
        median_signed=("signed_error_ms", "median"),
        mae=("absolute_error_ms", "mean"),
        std_signed=("signed_error_ms", "std"),
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(binned.index, binned["mean_signed"], label="mean signed error")
    ax.plot(binned.index, binned["median_signed"], label="median signed error")
    ax.plot(binned.index, binned["mae"], label="MAE")
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_title(f"{df['aligner'].iloc[0].upper()} binned error over recording time")
    ax.set_xlabel("Human onset time bin start (s)")
    ax.set_ylabel("Error statistic (ms)")
    ax.legend()
    save(fig, path)


def load_boxplot_data(
    cache_dir: Path = Path("data/cache"),
    dataset_name: str = "raw",
    model_checkpoint_dir: Path = MODEL_CHECKPOINT_DIR,
) -> dict[str, pd.DataFrame]:
    """Load uncorrected, median-corrected, and corrected-input model errors."""
    dataset_path = cache_dir / dataset_name / "dataset" / "test.pkl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing current test dataset cache: {dataset_path}")

    with dataset_path.open("rb") as handle:
        test_data = pickle.load(handle)

    metadata = test_data["metadata"].reset_index(drop=True)
    ground_truth = metadata["ground_truth_onset"].to_numpy(dtype=float)
    corrections = load_aligner_corrections(cache_dir, dataset_name)

    onset_columns = {
        "MAUS": "maus_onset",
        "MFA": "mfa_onset",
        "WHISPERX": "whisperx_onset",
    }
    uncorrected_rows = []
    corrected_rows = []
    for label, column in onset_columns.items():
        corrected_onsets = metadata[column].to_numpy(dtype=float)
        aligner_type = next(
            aligner for aligner in ANALYZED_ALIGNERS if aligner.name == label
        )
        correction = corrections.get(aligner_type, 0.0)
        uncorrected_onsets = corrected_onsets - correction
        uncorrected_rows.extend(
            _boxplot_error_rows(label, uncorrected_onsets, ground_truth)
        )
        corrected_rows.extend(
            _boxplot_error_rows(label, corrected_onsets, ground_truth)
        )

    with (model_checkpoint_dir / "train_results.pkl").open("rb") as handle:
        model_results = pickle.load(handle)
    model_median_onsets = np.asarray(model_results["median_onsets"], dtype=float)
    if len(model_median_onsets) != len(ground_truth):
        raise ValueError("Median-baseline results do not match the current test split.")

    corrected_aligner_onsets = np.column_stack(
        [metadata[column].to_numpy(dtype=float) for column in onset_columns.values()]
    )
    expected_median_onsets = np.full(len(ground_truth), np.nan)
    for row_index, onsets in enumerate(corrected_aligner_onsets):
        available = onsets[np.isfinite(onsets)]
        if available.size:
            expected_median_onsets[row_index] = np.median(available)
    if not np.allclose(
        model_median_onsets,
        expected_median_onsets,
        equal_nan=True,
    ):
        raise ValueError(
            "Stored median-baseline inputs do not match the corrected test alignments."
        )

    model_rows = []
    for label, result_key in (
        ("MEDIAN", "median_onsets"),
        ("RF RESIDUAL", "corrected_onsets"),
    ):
        onsets = np.asarray(model_results[result_key], dtype=float)
        if len(onsets) != len(ground_truth):
            raise ValueError(f"{label} results do not match the current test split.")
        model_rows.extend(_boxplot_error_rows(label, onsets, ground_truth))

    return {
        "single_aligners_uncorrected": pd.DataFrame(uncorrected_rows),
        "single_aligners_corrected": pd.DataFrame(corrected_rows),
        "corrected_models": pd.DataFrame(model_rows),
    }


def _boxplot_error_rows(
    label: str,
    onsets: np.ndarray,
    ground_truth: np.ndarray,
) -> list[dict[str, float | str]]:
    valid = np.isfinite(onsets) & np.isfinite(ground_truth)
    signed_error_ms = (onsets[valid] - ground_truth[valid]) * 1000.0
    return [
        {
            "aligner": label,
            "signed_error_ms": float(error),
            "absolute_error_ms": float(abs(error)),
        }
        for error in signed_error_ms
    ]


def create_boxplot(
    df: pd.DataFrame,
    labels: list[str],
    title: str,
    ylabel: str,
    column: str,
    path: Path,
) -> None:
    values = [df[df["aligner"] == label][column].to_numpy() for label in labels]
    if any(len(group) == 0 for group in values):
        missing = [label for label, group in zip(labels, values) if len(group) == 0]
        raise ValueError(f"Cannot create boxplot; missing observations for: {missing}")
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.boxplot(
        values,
        tick_labels=labels,
        showfliers=True,
        whis=(2, 98),
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "black",
            "markeredgecolor": "black",
            "markersize": 6,
        },
    )
    if column == "signed_error_ms":
        ax.axhline(0, color="black", linewidth=1.2)
        limit = np.nanpercentile(np.abs(df[column]), 98.5)
        ax.set_ylim(-max(limit, 1.0), max(limit, 1.0))
    else:
        limit = np.nanpercentile(df[column], 98.5)
        ax.set_ylim(0, max(limit, 1.0))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=20)
    save(fig, path)


def create_threshold_plot(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for aligner, group in df.groupby("aligner"):
        y = [(group["absolute_error_ms"] < threshold).mean() * 100.0 for threshold in THRESHOLDS_MS]
        ax.plot(THRESHOLDS_MS, y, marker="o", label=aligner.upper())
    ax.set_xlabel("Absolute onset error threshold (ms)")
    ax.set_ylabel("Phonemes within threshold (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Threshold accuracy comparison")
    ax.legend()
    save(fig, path)


def create_distribution_comparison(df: pd.DataFrame, column: str, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for aligner, group in df.groupby("aligner"):
        values = group[column].to_numpy()
        ax.hist(values, bins=80, density=True, histtype="step", linewidth=1.5, label=aligner.upper())
    if column == "signed_error_ms":
        ax.axvline(0, color="black", linewidth=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(f"{xlabel} distribution comparison")
    ax.legend()
    save(fig, path)


def create_pairwise_error_scatters(df: pd.DataFrame, figure_dir: Path) -> None:
    wide = make_wide(df, "signed_error_ms")
    for a, b in aligner_pairs():
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        ax.scatter(wide[a], wide[b], s=7, alpha=0.3)
        ax.axhline(0, color="black", linewidth=1.0)
        ax.axvline(0, color="black", linewidth=1.0)
        pearson = wide[a].corr(wide[b], method="pearson")
        spearman = wide[a].corr(wide[b], method="spearman")
        ax.set_title(f"{a.upper()} vs {b.upper()} signed errors\nPearson={pearson:.3f}, Spearman={spearman:.3f}")
        ax.set_xlabel(f"{a.upper()} signed error (ms)")
        ax.set_ylabel(f"{b.upper()} signed error (ms)")
        save(fig, figure_dir / f"{a}_vs_{b}_signed_error_scatter.png")


def create_heatmap(df: pd.DataFrame, metric: str, path: Path) -> None:
    if metric == "mae":
        table = df.groupby(["speaker", "aligner"])["absolute_error_ms"].mean().unstack()
        title = "Speaker-level MAE (ms)"
    else:
        table = df.groupby(["speaker", "aligner"])["signed_error_ms"].mean().unstack()
        title = "Speaker-level mean signed error (ms)"
    fig, ax = plt.subplots(figsize=(7.5, max(4.8, len(table) * 0.28)))
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap="coolwarm")
    ax.set_xticks(np.arange(len(table.columns)), [col.upper() for col in table.columns])
    ax.set_yticks(np.arange(len(table.index)), table.index)
    ax.set_title(title)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="ms")
    save(fig, path)


def create_story_comparison(df: pd.DataFrame, path: Path) -> None:
    story = group_stats(df, ["story", "aligner"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True)
    for ax, metric, title in [
        (axes[0], "mae_ms", "Story-level MAE"),
        (axes[1], "mean_signed_ms", "Story-level signed bias"),
    ]:
        pivot = story.pivot(index="story", columns="aligner", values=metric)
        x = np.arange(len(pivot.index))
        width = 0.25
        for offset, column in enumerate(pivot.columns):
            ax.bar(x + (offset - 1) * width, pivot[column], width=width, label=column.upper())
        if metric == "mean_signed_ms":
            ax.axhline(0, color="black", linewidth=1.0)
        ax.set_xticks(x, pivot.index)
        ax.set_ylabel("ms")
        ax.set_title(title)
    axes[1].legend()
    save(fig, path)


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def aligner_pairs() -> Iterable[tuple[str, str]]:
    labels = [aligner.value for aligner in ANALYZED_ALIGNERS]
    return ((labels[0], labels[1]), (labels[0], labels[2]), (labels[1], labels[2]))


def robust_mad(values: np.ndarray) -> float:
    median = np.median(values)
    return float(np.median(np.abs(values - median)) * 1.4826)


def round_numeric(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    numeric_columns = result.select_dtypes(include=[np.number]).columns
    result[numeric_columns] = result[numeric_columns].round(3)
    return result


def format_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows)"
    return df.to_string(index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
