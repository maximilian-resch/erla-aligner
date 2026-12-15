"""Run the production alignment/refinement flow for one audio file."""

import argparse
from pathlib import Path

from phoneme_aligner_ensemble.helper_functions.model_paths import (
    MODEL_METADATA_PATH,
    RESIDUAL_RF_MODEL_PATH,
)
from phoneme_aligner_ensemble.pipeline.orchestrator import PipelineOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align, refine, export a TextGrid, and create a review list."
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--textgrid", type=Path)
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--review-json", type=Path)
    parser.add_argument(
        "--model-metadata",
        type=Path,
        default=MODEL_METADATA_PATH,
    )
    parser.add_argument(
        "--rf-model",
        type=Path,
        default=RESIDUAL_RF_MODEL_PATH,
    )
    args = parser.parse_args()

    output_stem = args.audio.stem
    textgrid_path = args.textgrid or Path("results") / f"{output_stem}.TextGrid"
    review_csv_path = args.review_csv or Path("results") / f"{output_stem}_review.csv"
    review_json_path = args.review_json or Path("results") / f"{output_stem}_review.json"

    orchestrator = PipelineOrchestrator()
    review = orchestrator.run_inference(
        audio_path=args.audio,
        transcript_path=args.transcript,
        output_textgrid=textgrid_path,
        review_csv=review_csv_path,
        review_json=review_json_path,
        model_metadata_path=args.model_metadata,
        rf_model_path=args.rf_model,
    )
    print(f"Saved TextGrid: {textgrid_path}")
    print(f"Saved review CSV: {review_csv_path}")
    print(f"Review candidates: {len(review)}")
    total_candidates = review.attrs.get("total_candidates")
    if total_candidates:
        percentage = len(review) / total_candidates * 100.0
        print(
            f"Marked for review: {percentage:.1f}% "
            f"({len(review)}/{total_candidates})"
        )


if __name__ == "__main__":
    main()
