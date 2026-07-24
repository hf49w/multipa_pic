from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from manifest_scores import attach_manifest_path, manifest_audio_filename, speechocean_like_from_manifest_row


BASE_FEATURE_DIRS = (
    "pred_words_gt",
    "pred_phones_gt",
    "features_p",
    "features_w",
    "phone_vector",
    "gt_word_embed",
    "asr_word_embed",
    "word_phone_map",
)


def load_jsonl(path: Path, limit: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(attach_manifest_path(json.loads(line), path))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def row_key(row: Dict[str, Any]) -> str:
    return str(row.get("key") or Path(str(row.get("wav_path") or row.get("wavfile") or "")).stem)


def row_audio_path(row: Dict[str, Any]) -> Path:
    return Path(str(row.get("wav_path") or row.get("audio_path") or "")).expanduser()


def row_image_path(row: Dict[str, Any]) -> Path:
    return Path(str(row.get("image_path") or "")).expanduser()


def row_image_id(row: Dict[str, Any]) -> str:
    return str(row.get("image_id") or row_image_path(row).stem or row_key(row))


def score_distribution(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(float(value) for value in values)

    def pct(q: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = q * (len(ordered) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p05": pct(0.05),
        "p25": pct(0.25),
        "mean": statistics.fmean(ordered),
        "p50": pct(0.50),
        "p75": pct(0.75),
        "p95": pct(0.95),
        "max": ordered[-1],
    }


def count_existing(paths: Iterable[Path]) -> Tuple[int, List[str]]:
    count = 0
    missing_examples: List[str] = []
    for path in paths:
        if path.exists():
            count += 1
        elif len(missing_examples) < 10:
            missing_examples.append(str(path))
    return count, missing_examples


def load_torch_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    import torch

    payload = torch.load(path, map_location="cpu")
    return payload if isinstance(payload, dict) else {"_payload": payload}


def tensor_len(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "shape") and len(value.shape) > 0:
        return int(value.shape[0])
    try:
        return len(value)
    except TypeError:
        return 0


def tensor_true_count(value: Any) -> int:
    if value is None:
        return 0
    try:
        import torch

        return int(torch.as_tensor(value).bool().sum().item())
    except Exception:
        return sum(1 for item in value if bool(item))


def tensor_shape(value: Any) -> List[int]:
    if value is None:
        return []
    if hasattr(value, "shape"):
        return [int(dim) for dim in value.shape]
    return []


def summarize_rows(rows: Sequence[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
    missing_audio = 0
    missing_image = 0
    missing_scores = 0
    missing_words = 0
    missing_phone_scores = 0
    word_counts: List[int] = []
    phone_counts: List[int] = []
    word_accuracy_values: List[float] = []
    word_total_values: List[float] = []
    sentence_scores: Dict[str, List[float]] = defaultdict(list)
    image_counter: Counter[str] = Counter()
    keys: List[str] = []
    examples: Dict[str, List[str]] = defaultdict(list)

    for row in rows:
        key = row_key(row)
        keys.append(key)
        image_counter[row_image_id(row)] += 1
        audio_path = row_audio_path(row)
        image_path = row_image_path(row)
        if not audio_path.is_file():
            missing_audio += 1
            if len(examples["missing_audio"]) < 10:
                examples["missing_audio"].append(f"{key}: {audio_path}")
        if not image_path.is_file():
            missing_image += 1
            if len(examples["missing_image"]) < 10:
                examples["missing_image"].append(f"{key}: {image_path}")

        try:
            score_row = speechocean_like_from_manifest_row(row)
        except Exception as exc:
            missing_scores += 1
            if len(examples["missing_scores"]) < 10:
                examples["missing_scores"].append(f"{key}: {type(exc).__name__}: {exc}")
            continue

        utterance = score_row.get("utterance", {})
        for field in ("accuracy", "completeness", "fluency", "prosodic", "total"):
            if field in utterance:
                sentence_scores[field].append(float(utterance[field]))
        words = list(score_row.get("words", []))
        if not words:
            missing_words += 1
            if len(examples["missing_words"]) < 10:
                examples["missing_words"].append(key)
        word_counts.append(len(words))
        phone_count = 0
        has_any_phone_score = False
        for word in words:
            word_accuracy_values.append(float(word.get("accuracy_internal", word.get("accuracy", 0.0))))
            word_total_values.append(float(word.get("total", 0.0)))
            phones = list(word.get("phones", []))
            phone_count += len(phones)
            if phones:
                has_any_phone_score = True
        if not has_any_phone_score:
            missing_phone_scores += 1
            if len(examples["missing_phone_scores"]) < 10:
                examples["missing_phone_scores"].append(key)
        phone_counts.append(phone_count)

    image_hist = Counter(image_counter.values())
    mdd_positive = sum(1 for value in word_accuracy_values if value < 8.0)
    return {
        "split": split_name,
        "samples": len(rows),
        "unique_keys": len(set(keys)),
        "duplicate_keys": len(keys) - len(set(keys)),
        "unique_images": len(image_counter),
        "missing_audio": missing_audio,
        "missing_image": missing_image,
        "missing_scores": missing_scores,
        "missing_words": missing_words,
        "missing_phone_scores": missing_phone_scores,
        "avg_words_per_sample": statistics.fmean(word_counts) if word_counts else 0.0,
        "avg_phones_per_sample": statistics.fmean(phone_counts) if phone_counts else 0.0,
        "words_per_sample": score_distribution([float(value) for value in word_counts]),
        "phones_per_sample": score_distribution([float(value) for value in phone_counts]),
        "word_accuracy_distribution": score_distribution(word_accuracy_values),
        "word_total_distribution": score_distribution(word_total_values),
        "mdd_threshold": 8.0,
        "mdd_positive_words": mdd_positive,
        "mdd_negative_words": len(word_accuracy_values) - mdd_positive,
        "mdd_positive_ratio": (mdd_positive / len(word_accuracy_values)) if word_accuracy_values else 0.0,
        "sentence_score_distributions": {
            field: score_distribution(values) for field, values in sorted(sentence_scores.items())
        },
        "captions_or_audios_per_image_histogram": dict(sorted(image_hist.items())),
        "examples": dict(examples),
    }


def summarize_feature_dirs(
    rows: Sequence[Dict[str, Any]],
    feature_root: Optional[Path],
    semantic_feature_dir: Optional[Path],
    competitor_feature_dir: Optional[Path],
    limit_torch_loads: int = 0,
) -> Dict[str, Any]:
    keys = [row_key(row) for row in rows]
    wavfiles = [manifest_audio_filename(row) for row in rows]
    report: Dict[str, Any] = {"samples": len(rows)}
    if feature_root:
        feature_root = feature_root.expanduser()
        base_dirs: Dict[str, Any] = {}
        for subdir in BASE_FEATURE_DIRS:
            paths = [feature_root / subdir / f"{Path(wavfile).stem}.pt" for wavfile in wavfiles]
            existing, examples = count_existing(paths)
            base_dirs[subdir] = {
                "existing": existing,
                "missing": len(paths) - existing,
                "coverage": existing / len(paths) if paths else 0.0,
                "missing_examples": examples,
            }
        report["base_feature_dirs"] = base_dirs

        pred_word_paths = [feature_root / "pred_words_gt" / f"{key}.pt" for key in keys]
        pred_existing, _ = count_existing(pred_word_paths)
        report["charsiu_alignment_feature_coverage"] = {
            "existing_pred_words_gt": pred_existing,
            "missing_pred_words_gt": len(pred_word_paths) - pred_existing,
            "coverage": pred_existing / len(pred_word_paths) if pred_word_paths else 0.0,
            "proxy_note": "Coverage of pred_words_gt .pt files; true forced-alignment failure requires feature-generation logs.",
        }

    if competitor_feature_dir:
        competitor_feature_dir = competitor_feature_dir.expanduser()
        existing = 0
        loaded = 0
        total_competitors = 0
        asr_competitors = 0
        samples_with_asr_competitor = 0
        missing_examples: List[str] = []
        load_limit = limit_torch_loads if limit_torch_loads > 0 else len(keys)
        for key in keys:
            path = competitor_feature_dir / f"{key}.pt"
            if not path.is_file():
                if len(missing_examples) < 10:
                    missing_examples.append(str(path))
                continue
            existing += 1
            if loaded >= load_limit:
                continue
            payload = load_torch_file(path)
            loaded += 1
            if not payload:
                continue
            count = tensor_len(payload.get("target_indices"))
            total_competitors += count
            is_asr = payload.get("is_asr")
            asr_count = tensor_true_count(is_asr)
            asr_competitors += asr_count
            if asr_count > 0:
                samples_with_asr_competitor += 1
        report["competitor_features"] = {
            "existing": existing,
            "missing": len(keys) - existing,
            "coverage": existing / len(keys) if keys else 0.0,
            "loaded_for_deep_stats": loaded,
            "total_competitor_rows_loaded": total_competitors,
            "asr_competitor_rows_loaded": asr_competitors,
            "samples_with_asr_competitor_loaded": samples_with_asr_competitor,
            "asr_target_mismatch_proxy_ratio": (
                samples_with_asr_competitor / loaded if loaded else None
            ),
            "proxy_note": "ASR/target mismatch is estimated from ASR competitor rows because aligned ASR words are not always saved.",
            "missing_examples": missing_examples,
        }

    if semantic_feature_dir:
        semantic_feature_dir = semantic_feature_dir.expanduser()
        existing = 0
        version_counter: Counter[int] = Counter()
        visual_available = 0
        has_clip_embeddings = 0
        asr_mask_true = 0
        asr_mask_total = 0
        alignment_mask_true = 0
        alignment_mask_total = 0
        target_embedding_shapes: Counter[str] = Counter()
        image_embedding_shapes: Counter[str] = Counter()
        competitor_embedding_shapes: Counter[str] = Counter()
        length_mismatches = 0
        missing_examples: List[str] = []
        load_limit = limit_torch_loads if limit_torch_loads > 0 else len(keys)
        loaded = 0
        for row in rows:
            key = row_key(row)
            path = semantic_feature_dir / f"{key}.pt"
            if not path.is_file():
                if len(missing_examples) < 10:
                    missing_examples.append(str(path))
                continue
            existing += 1
            if loaded >= load_limit:
                continue
            payload = load_torch_file(path)
            loaded += 1
            if not payload:
                continue
            version_counter[int(payload.get("version", payload.get("feature_version", 1)))] += 1
            if bool(payload.get("visual_available", False)):
                visual_available += 1
            text_embeddings = payload.get("target_clip_text_embeddings")
            image_embedding = payload.get("image_embedding")
            if text_embeddings is not None and image_embedding is not None:
                has_clip_embeddings += 1
            target_words = list(payload.get("target_words", []))
            if text_embeddings is not None and tensor_len(text_embeddings) != len(target_words):
                length_mismatches += 1
            asr_mask = payload.get("asr_confidence_mask")
            alignment_mask = payload.get("alignment_confidence_mask")
            asr_mask_total += tensor_len(asr_mask)
            asr_mask_true += tensor_true_count(asr_mask)
            alignment_mask_total += tensor_len(alignment_mask)
            alignment_mask_true += tensor_true_count(alignment_mask)
            target_embedding_shapes[str(tensor_shape(text_embeddings))] += 1
            image_embedding_shapes[str(tensor_shape(image_embedding))] += 1
            competitor_embedding_shapes[str(tensor_shape(payload.get("competitor_clip_text_embeddings")))] += 1
        report["semantic_features"] = {
            "existing": existing,
            "missing": len(keys) - existing,
            "coverage": existing / len(keys) if keys else 0.0,
            "loaded_for_deep_stats": loaded,
            "version_histogram_loaded": dict(sorted(version_counter.items())),
            "visual_available_loaded": visual_available,
            "visual_available_ratio_loaded": visual_available / loaded if loaded else 0.0,
            "has_clip_embeddings_loaded": has_clip_embeddings,
            "has_clip_embeddings_ratio_loaded": has_clip_embeddings / loaded if loaded else 0.0,
            "target_embedding_shape_histogram_loaded": dict(target_embedding_shapes.most_common(10)),
            "image_embedding_shape_histogram_loaded": dict(image_embedding_shapes.most_common(10)),
            "competitor_embedding_shape_histogram_loaded": dict(competitor_embedding_shapes.most_common(10)),
            "target_embedding_length_mismatches_loaded": length_mismatches,
            "asr_confidence_true": asr_mask_true,
            "asr_confidence_total": asr_mask_total,
            "asr_confidence_supervision_ratio": asr_mask_true / asr_mask_total if asr_mask_total else None,
            "alignment_confidence_true": alignment_mask_true,
            "alignment_confidence_total": alignment_mask_total,
            "alignment_confidence_supervision_ratio": (
                alignment_mask_true / alignment_mask_total if alignment_mask_total else None
            ),
            "missing_examples": missing_examples,
        }

    return report


def split_leakage(split_rows: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    image_sets = {
        split: {row_image_id(row) for row in rows}
        for split, rows in split_rows.items()
    }
    key_sets = {
        split: {row_key(row) for row in rows}
        for split, rows in split_rows.items()
    }
    overlaps = []
    split_names = sorted(split_rows)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            image_overlap = sorted(image_sets[left] & image_sets[right])
            key_overlap = sorted(key_sets[left] & key_sets[right])
            overlaps.append(
                {
                    "left": left,
                    "right": right,
                    "image_overlap_count": len(image_overlap),
                    "image_overlap_examples": image_overlap[:10],
                    "key_overlap_count": len(key_overlap),
                    "key_overlap_examples": key_overlap[:10],
                }
            )
    return {"pairs": overlaps}


def parse_split_arg(raw: str) -> Tuple[str, Path]:
    if "=" in raw:
        name, path = raw.split("=", 1)
        return name.strip(), Path(path.strip()).expanduser()
    path = Path(raw).expanduser()
    return path.stem, path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Flickr8k + iFlytek ISE manifests before V2 pronunciation-diagnosis training."
    )
    parser.add_argument(
        "--manifest",
        action="append",
        required=True,
        help="Split manifest as name=/path/to/manifest.jsonl. Repeat for train/val/test.",
    )
    parser.add_argument("--feature-root", default="", help="Optional feature_base root to check.")
    parser.add_argument("--semantic-feature-dir", default="", help="Optional V2 semantic feature directory.")
    parser.add_argument("--competitor-feature-dir", default="", help="Optional competitor feature directory.")
    parser.add_argument("--limit", type=int, default=0, help="Limit rows per manifest for quick checks.")
    parser.add_argument(
        "--limit-torch-loads",
        type=int,
        default=0,
        help="Limit deep torch.load feature inspection per split. 0 means all existing features.",
    )
    parser.add_argument("--output-json", default="", help="Optional path to write the audit report.")
    args = parser.parse_args()

    split_rows: Dict[str, List[Dict[str, Any]]] = {}
    manifest_paths: Dict[str, str] = {}
    for raw in args.manifest:
        name, path = parse_split_arg(raw)
        rows = load_jsonl(path, args.limit)
        split_rows[name] = rows
        manifest_paths[name] = str(path)

    feature_root = Path(args.feature_root).expanduser() if args.feature_root else None
    semantic_dir = Path(args.semantic_feature_dir).expanduser() if args.semantic_feature_dir else None
    competitor_dir = Path(args.competitor_feature_dir).expanduser() if args.competitor_feature_dir else None

    report: Dict[str, Any] = {
        "manifests": manifest_paths,
        "limit": args.limit,
        "splits": {},
        "split_leakage": split_leakage(split_rows),
    }
    all_rows: List[Dict[str, Any]] = []
    for split_name, rows in split_rows.items():
        split_report = summarize_rows(rows, split_name)
        split_report["features"] = summarize_feature_dirs(
            rows,
            feature_root,
            semantic_dir,
            competitor_dir,
            limit_torch_loads=args.limit_torch_loads,
        )
        report["splits"][split_name] = split_report
        all_rows.extend(rows)

    report["overall"] = summarize_rows(all_rows, "overall")
    report["recommendations"] = build_recommendations(report)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output_json:
        output_path = Path(args.output_json).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")


def build_recommendations(report: Dict[str, Any]) -> List[str]:
    recommendations: List[str] = []
    for item in report.get("split_leakage", {}).get("pairs", []):
        if item["image_overlap_count"] > 0:
            recommendations.append(
                f"Image leakage detected between {item['left']} and {item['right']}: "
                f"{item['image_overlap_count']} overlapping image_id values."
            )
        if item["key_overlap_count"] > 0:
            recommendations.append(
                f"Sample key leakage detected between {item['left']} and {item['right']}: "
                f"{item['key_overlap_count']} overlapping keys."
            )
    for split_name, split in report.get("splits", {}).items():
        if split.get("missing_audio", 0) > 0:
            recommendations.append(f"{split_name}: fix missing audio paths before feature extraction.")
        if split.get("missing_image", 0) > 0:
            recommendations.append(f"{split_name}: missing images will disable visual/tri-modal losses.")
        if split.get("missing_scores", 0) > 0:
            recommendations.append(f"{split_name}: missing score rows block supervised training.")
        semantic = split.get("features", {}).get("semantic_features", {})
        if semantic:
            if semantic.get("coverage", 0.0) < 1.0:
                recommendations.append(f"{split_name}: run prepare_multimodal_semantic_features.py for missing samples.")
            if semantic.get("asr_confidence_supervision_ratio") in (None, 0.0):
                recommendations.append(
                    f"{split_name}: ASR confidence labels are unavailable; keep the branch masked and do not claim it is supervised."
                )
            if semantic.get("alignment_confidence_supervision_ratio") in (None, 0.0):
                recommendations.append(
                    f"{split_name}: alignment confidence labels are unavailable; run get_training_features.py first."
                )
        competitors = split.get("features", {}).get("competitor_features", {})
        if competitors and competitors.get("coverage", 0.0) < 1.0:
            recommendations.append(f"{split_name}: competitor features are incomplete; contrastive loss will be partially masked.")
    if not recommendations:
        recommendations.append("No blocking manifest-level issue detected. Proceed to small-batch V2 dry run.")
    return recommendations


if __name__ == "__main__":
    main()
