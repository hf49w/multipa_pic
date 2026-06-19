from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from visual_word_score import CLIPVisualWordScorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute CLIP visual scores for Flickr8k target and competitor words."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--clip-model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="./feature_base/visual_word_score")
    parser.add_argument("--competitor-dir", default="./feature_base/competitors")
    parser.add_argument(
        "--semantic-output-dir",
        default="",
        help="Optional V2 semantic feature directory. Prefer prepare_multimodal_semantic_features.py for full V2 features.",
    )
    parser.add_argument("--prompt-template", default="a photo of {word}")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.manifest, "r", encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    output_dir = Path(args.output_dir).expanduser().resolve()
    competitor_dir = Path(args.competitor_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    semantic_output_dir = Path(args.semantic_output_dir).expanduser().resolve() if args.semantic_output_dir else None
    if semantic_output_dir:
        semantic_output_dir.mkdir(parents=True, exist_ok=True)
    scorer = CLIPVisualWordScorer(
        args.clip_model,
        device=args.device,
        prompt_template=args.prompt_template,
    )

    for index, row in enumerate(rows, start=1):
        key = str(row["key"])
        image_path = str(row["image_path"])
        target_words = [str(word["text"]).lower() for word in row.get("words", [])]
        target_scores, image_embedding, text_embeddings = scorer.score_words_with_embeddings(
            image_path,
            target_words,
        )
        target_scores = target_scores.detach().cpu()
        torch.save(target_scores, output_dir / f"{key}.pt")

        competitor_path = competitor_dir / f"{key}.pt"
        if competitor_path.is_file():
            competitor_features = torch.load(competitor_path, map_location="cpu")
            competitor_features["visual_word_score"] = scorer.score_words(
                image_path,
                competitor_features.get("words", []),
            ).detach().cpu()
            torch.save(competitor_features, competitor_path)
        if semantic_output_dir:
            payload = {
                "version": 2,
                "image_id": str(row.get("image_id") or Path(image_path).stem),
                "image_embedding": image_embedding.detach().cpu(),
                "target_words": target_words,
                "target_clip_text_embeddings": text_embeddings.detach().cpu(),
                "visual_word_scores": target_scores,
                "asr_words": [],
                "asr_word_probabilities": torch.zeros(len(target_words), dtype=torch.float32),
                "asr_confidence_mask": torch.zeros(len(target_words), dtype=torch.bool),
                "alignment_confidence_targets": torch.zeros(len(target_words), dtype=torch.float32),
                "alignment_confidence_mask": torch.zeros(len(target_words), dtype=torch.bool),
                "competitor_words": [],
                "competitor_clip_text_embeddings": torch.empty(
                    (0, scorer.projection_dim),
                    dtype=torch.float32,
                ),
                "visual_available": True,
            }
            torch.save(payload, semantic_output_dir / f"{key}.pt")
        if index % 100 == 0:
            print(f"[PROGRESS] {index}/{len(rows)}")

    print(f"[DONE] rows={len(rows)} output_dir={output_dir}")


if __name__ == "__main__":
    main()
