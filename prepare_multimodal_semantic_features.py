from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch

from visual_word_score import CLIPVisualWordScorer


WORD_RE = re.compile(r"[^a-z0-9']+")


def normalize_word(word: str) -> str:
    return WORD_RE.sub("", str(word).strip().lower())


def load_manifest(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return rows[:limit] if limit > 0 else rows


def row_key(row: Dict[str, Any]) -> str:
    return str(row.get("key") or Path(str(row.get("wav_path") or row.get("wavfile"))).stem)


def row_target_words(row: Dict[str, Any]) -> List[str]:
    words = row.get("words") or []
    if words:
        return [normalize_word(word.get("text", "")) for word in words if normalize_word(word.get("text", ""))]
    text = str(row.get("text") or row.get("transcript") or "")
    return [normalize_word(piece) for piece in text.split() if normalize_word(piece)]


def cached_text_embeddings(
    scorer: CLIPVisualWordScorer,
    words: Iterable[str],
    cache: Dict[str, torch.Tensor],
) -> torch.Tensor:
    output = []
    missing = []
    for word in words:
        normalized = normalize_word(word)
        if normalized not in cache:
            missing.append(normalized)
    if missing:
        embeddings = scorer.encode_words(missing)
        for word, embedding in zip(missing, embeddings):
            cache[word] = embedding.detach().cpu()
    for word in words:
        output.append(cache[normalize_word(word)])
    if not output:
        return torch.empty((0, scorer.projection_dim), dtype=torch.float32)
    return torch.stack(output, dim=0).float()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precompute V2 CLIP semantic features for visual-semantic pronunciation diagnosis."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--clip-model", required=True)
    parser.add_argument("--output-dir", default="./feature_base/multimodal_semantic")
    parser.add_argument("--competitor-dir", default="./feature_base/competitors")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prompt-template", default="a photo of {word}")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = load_manifest(args.manifest, args.limit)
    output_dir = Path(args.output_dir).expanduser().resolve()
    competitor_dir = Path(args.competitor_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    scorer = CLIPVisualWordScorer(
        args.clip_model,
        device=args.device,
        prompt_template=args.prompt_template,
    )
    image_cache: Dict[str, torch.Tensor] = {}
    text_cache: Dict[str, torch.Tensor] = {}

    for index, row in enumerate(rows, start=1):
        key = row_key(row)
        image_path = str(row.get("image_path", ""))
        image_id = str(row.get("image_id") or Path(image_path).stem or key)
        target_words = row_target_words(row)
        visual_available = bool(image_path and Path(image_path).is_file())

        if visual_available:
            if image_id not in image_cache:
                image_cache[image_id] = scorer.encode_image(image_path).detach().cpu()
            image_embedding = image_cache[image_id]
        else:
            image_embedding = torch.zeros(scorer.projection_dim, dtype=torch.float32)
        text_embeddings = cached_text_embeddings(scorer, target_words, text_cache)
        if visual_available and text_embeddings.numel() > 0:
            visual_scores = image_embedding.unsqueeze(0) @ text_embeddings.transpose(0, 1)
            visual_scores = visual_scores.squeeze(0).float()
        else:
            visual_scores = torch.zeros(len(target_words), dtype=torch.float32)

        asr_prob = row.get("asr_word_probabilities")
        asr_mask = row.get("asr_confidence_mask")
        if asr_prob is None:
            asr_prob = [0.0] * len(target_words)
            asr_mask = [False] * len(target_words)
        alignment_targets = row.get("alignment_confidence_targets")
        alignment_mask = row.get("alignment_confidence_mask")
        if alignment_targets is None:
            alignment_targets = [0.0] * len(target_words)
            alignment_mask = [False] * len(target_words)

        competitor_words: List[str] = []
        competitor_embeddings = torch.empty((0, scorer.projection_dim), dtype=torch.float32)
        competitor_path = competitor_dir / f"{key}.pt"
        if competitor_path.is_file():
            competitor_features = torch.load(competitor_path, map_location="cpu")
            competitor_words = [normalize_word(word) for word in competitor_features.get("words", [])]
            competitor_embeddings = cached_text_embeddings(
                scorer,
                competitor_words,
                text_cache,
            )
            competitor_features["clip_text_embedding"] = competitor_embeddings
            torch.save(competitor_features, competitor_path)

        payload = {
            "version": 2,
            "image_id": image_id,
            "image_embedding": image_embedding.float(),
            "target_words": target_words,
            "target_clip_text_embeddings": text_embeddings.float(),
            "visual_word_scores": visual_scores.float(),
            "asr_words": row.get("asr_words", []),
            "asr_word_probabilities": torch.tensor(asr_prob, dtype=torch.float32),
            "asr_confidence_mask": torch.tensor(asr_mask, dtype=torch.bool),
            "alignment_confidence_targets": torch.tensor(alignment_targets, dtype=torch.float32),
            "alignment_confidence_mask": torch.tensor(alignment_mask, dtype=torch.bool),
            "competitor_words": competitor_words,
            "competitor_clip_text_embeddings": competitor_embeddings.float(),
            "visual_available": bool(visual_available),
        }
        torch.save(payload, output_dir / f"{key}.pt")
        if index % 100 == 0:
            print(f"[PROGRESS] {index}/{len(rows)}")

    print(
        f"[DONE] rows={len(rows)} output_dir={output_dir} "
        f"image_cache={len(image_cache)} text_cache={len(text_cache)}"
    )


if __name__ == "__main__":
    main()
