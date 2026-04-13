from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

REQUIRED_COLUMNS = {"review_text", "language", "sentiment_label", "category"}


def load_reviews(csv_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read reviews CSV: {exc}") from exc
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def q1_patterns() -> Dict[str, Dict[str, str]]:
    return {
        "negation": {
            "example": "not bad at all",
            "feature_engineering": "Negation scope tagging: convert bad->NOT_bad when preceded by negation cues.",
            "baseline_failure": "BOW treats bad as negative and misses negation flip.",
        },
        "sarcasm": {
            "example": "Wow great! Broke on day 1",
            "feature_engineering": "Contrast signal features between positive phrase and failure phrase.",
            "baseline_failure": "Lexicon baseline overweights great and misses sarcasm.",
        },
        "code_mixing": {
            "example": "Product bahut accha hai lekin delivery late thi",
            "feature_engineering": "Normalize Hinglish tokens and map cross-lingual sentiment lexicon.",
            "baseline_failure": "English-only tokenization drops Hindi sentiment words.",
        },
        "implicit": {
            "example": "Returned it within 2 hours",
            "feature_engineering": "Return/refund action cues as implicit negative intent features.",
            "baseline_failure": "No explicit sentiment terms so baseline predicts neutral.",
        },
        "comparative": {
            "example": "Way better than my previous Samsung",
            "feature_engineering": "Comparative relation extraction with directionality (better-than).",
            "baseline_failure": "Baseline misses target-relative polarity.",
        },
    }


def q2_block() -> Dict[str, object]:
    return {
        "why_harder": [
            "Aspect-level tasks require detecting multiple targets in one review.",
            "Different aspects can carry opposite sentiment in the same sentence.",
            "Aspect boundary annotation is noisy and harder than review-level labels.",
        ],
        "improvement_plan_to_80_plus": [
            "Use aspect extraction (BIO tagging) before sentiment classification.",
            "Fine-tune transformer with multi-task setup: aspect term + polarity.",
            "Augment hard cases: negation, sarcasm, code-mixing, implicit sentiment.",
            "Add dependency parsing features and targeted error-analysis relabeling.",
        ],
        "aspect_sentiment_pairs": [
            ["camera quality", "positive", "Amazing camera quality"],
            ["battery", "negative", "battery is atrocious"],
            ["customer support", "negative", "customer support was unhelpful"],
        ],
    }


def save_outputs(output_dir: Path, payload: Dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "wednesday_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines: List[str] = ["# Wednesday Assignment Results", "", "## Q1: 5 hardest NLP patterns"]
    for name, info in payload["q1_patterns"].items():
        lines.extend([
            f"### {name}",
            f"- Example: `{info['example']}`",
            f"- Feature engineering: {info['feature_engineering']}",
            f"- Baseline failure mode: {info['baseline_failure']}",
            "",
        ])
    lines.extend(["## Q2(a) Why aspect-level is harder"])
    lines.extend([f"- {x}" for x in payload["q2"]["why_harder"]])
    lines.extend(["", "## Q2(b) Improvement plan (71% to 80%+)"])
    lines.extend([f"- {x}" for x in payload["q2"]["improvement_plan_to_80_plus"]])
    lines.extend(["", "## Q2(c) Aspect-sentiment pairs"])
    for a, s, t in payload["q2"]["aspect_sentiment_pairs"]:
        lines.append(f"- {a}: **{s}** (`{t}`)")
    (output_dir / "wednesday_results.md").write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(reviews_path: Path, customers_path: Path, output_dir: Path) -> None:
    reviews_df = load_reviews(reviews_path)
    try:
        _ = pd.read_csv(customers_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read customers CSV: {exc}") from exc

    payload = {
        "dataset_rows": int(len(reviews_df)),
        "language_distribution": reviews_df["language"].fillna("unknown").value_counts().to_dict(),
        "category_distribution": reviews_df["category"].fillna("unknown").value_counts().to_dict(),
        "q1_patterns": q1_patterns(),
        "q2": q2_block(),
    }
    save_outputs(output_dir, payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week07 Wednesday assignment solution")
    parser.add_argument("--reviews_path", type=Path, required=True)
    parser.add_argument("--customers_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.reviews_path, args.customers_path, args.output_dir)
