#!/usr/bin/env python3
"""Unified evaluation for V2 MultiPA ablations.

This script evaluates checkpoints with shared primary metrics instead of using
the training validation loss directly. It also measures the V2-specific
behaviour needed for the visual-semantic diagnosis claim: MDD, semantic
target/competitor separation, tri-modal consistency, confidence, and gate
statistics under matched, shuffled-image, and no-image inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import fairseq  # noqa: E402
from dataloader import MyDataset, load_training_manifest  # noqa: E402
from evidence_confidence import total_confidence_loss, visual_confidence_loss  # noqa: E402
from model_assessment import (  # noqa: E402
    PronunciationPredictor,
    build_shuffled_visual_semantic_batch,
    load_assessment_checkpoint,
    masked_mdd_loss,
    masked_regression_loss,
)
from multimodal_consistency import (  # noqa: E402
    semantic_candidate_contrastive_loss,
    tri_modal_contrastive_loss,
)


DEFAULT_EXPERIMENTS = (
    "A0_baseline_no_v2",
    "A1_mdd_phone",
    "A2_semantic_contrastive",
    "A3_trimodal_static_gate",
    "A4_full_dynamic_gate",
    "A4_full_dynamic_gate_continue_to_epoch10_from_best",
)
MDD_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
BAIT_PAIRS = {
    ("bear", "beer"),
    ("theme", "the"),
    ("ship", "sheep"),
    ("three", "free"),
    ("light", "right"),
}


def normalize_word(value: Any) -> str:
    return re.sub(r"[^a-z0-9']+", "", str(value).lower())


def tensor_to_device_dict(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def no_image_semantic_batch(semantic_batch: Mapping[str, Any]) -> Dict[str, Any]:
    output = dict(semantic_batch)
    if torch.is_tensor(output.get("clip_image_embedding")):
        output["clip_image_embedding"] = torch.zeros_like(output["clip_image_embedding"])
    if torch.is_tensor(output.get("visual_available")):
        output["visual_available"] = torch.zeros_like(output["visual_available"], dtype=torch.bool)
    if torch.is_tensor(output.get("has_clip_embeddings")):
        output["has_clip_embeddings"] = torch.zeros_like(output["has_clip_embeddings"], dtype=torch.bool)
    return output


def pearson(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    if len(x_values) < 2 or len(y_values) < 2:
        return float("nan")
    x = torch.tensor(x_values, dtype=torch.float64)
    y = torch.tensor(y_values, dtype=torch.float64)
    mask = torch.isfinite(x) & torch.isfinite(y)
    if int(mask.sum().item()) < 2:
        return float("nan")
    x = x[mask]
    y = y[mask]
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x * x).sum() * (y * y).sum())
    if float(denom.item()) == 0.0:
        return float("nan")
    return float(((x * y).sum() / denom).item())


def mse(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    if not x_values:
        return float("nan")
    x = torch.tensor(x_values, dtype=torch.float64)
    y = torch.tensor(y_values, dtype=torch.float64)
    mask = torch.isfinite(x) & torch.isfinite(y)
    if not bool(mask.any()):
        return float("nan")
    return float(F.mse_loss(x[mask], y[mask]).item())


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    pairs = [(float(score), int(label)) for label, score in zip(labels, scores) if math.isfinite(float(score))]
    if not pairs:
        return float("nan")
    positives = sum(label == 1 for _, label in pairs)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    pairs.sort(key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        avg_rank = (index + 1 + end) / 2.0
        rank_sum += avg_rank * sum(label == 1 for _, label in pairs[index:end])
        index = end
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def binary_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float) -> Dict[str, float]:
    tp = fp = tn = fn = 0
    for label, score in zip(labels, scores):
        if not math.isfinite(float(score)):
            continue
        pred = float(score) >= threshold
        truth = int(label) == 1
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and truth:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if math.isfinite(precision) and math.isfinite(recall) and precision + recall else float("nan")
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def masked_values(tensor: torch.Tensor, mask: torch.Tensor) -> List[float]:
    if tensor.numel() == 0 or not bool(mask.any()):
        return []
    return tensor.detach().float().masked_select(mask.bool()).cpu().tolist()


class VariantAccumulator:
    def __init__(self) -> None:
        self.targets: Dict[str, List[float]] = defaultdict(list)
        self.preds: Dict[str, List[float]] = defaultdict(list)
        self.mdd_labels: List[int] = []
        self.mdd_scores: List[float] = []
        self.phone_targets: List[float] = []
        self.phone_preds: List[float] = []
        self.gate_sum: Dict[str, float] = defaultdict(float)
        self.conf_sum: Dict[str, float] = defaultdict(float)
        self.gate_count = 0
        self.visual_word_count = 0
        self.entropy_sum = 0.0
        self.trimodal: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    def add_scalar(self, name: str, pred: torch.Tensor, target: torch.Tensor) -> None:
        self.preds[name].extend(pred.detach().float().reshape(-1).cpu().tolist())
        self.targets[name].extend(target.detach().float().reshape(-1).cpu().tolist())

    def add_word_metric(self, name: str, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        self.preds[name].extend(masked_values(pred, mask))
        self.targets[name].extend(masked_values(target, mask))

    def add_mdd(self, labels: torch.Tensor, scores: torch.Tensor, mask: torch.Tensor) -> None:
        self.mdd_labels.extend(int(x) for x in labels.masked_select(mask).detach().cpu().tolist())
        self.mdd_scores.extend(float(x) for x in scores.masked_select(mask).detach().cpu().tolist())

    def add_phone(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        self.phone_preds.extend(masked_values(pred, mask))
        self.phone_targets.extend(masked_values(target, mask))

    def add_gate_and_conf(
        self,
        outputs: Any,
        word_mask: torch.Tensor,
        visual_word_mask: torch.Tensor,
    ) -> None:
        count = int(word_mask.sum().item())
        if count == 0:
            return
        self.gate_count += count
        self.visual_word_count += int(visual_word_mask.sum().item())
        weights = []
        for name, values in outputs.gate_weights.items():
            selected = values.masked_select(word_mask)
            self.gate_sum[name] += float(selected.sum().item())
            weights.append(values)
        for name, values in outputs.modality_confidences.items():
            self.conf_sum[name] += float(values.masked_select(word_mask).sum().item())
        stacked = torch.stack(weights, dim=-1)
        positive = stacked > 0
        safe_stacked = stacked.clamp_min(1e-12)
        entropy_terms = torch.where(
            positive,
            -(safe_stacked * safe_stacked.log()),
            torch.zeros_like(stacked),
        )
        entropy = entropy_terms.sum(dim=-1)
        valid_count = (stacked > 1e-7).sum(dim=-1).clamp_min(1)
        normalized = torch.zeros_like(entropy)
        multi_modal = valid_count > 1
        normalized[multi_modal] = entropy[multi_modal] / valid_count[multi_modal].float().log().clamp_min(1e-12)
        self.entropy_sum += float(normalized.masked_select(word_mask).sum().item())

    def add_trimodal(
        self,
        outputs: Any,
        word_accuracy: torch.Tensor,
        word_mask: torch.Tensor,
        asr_bait_word_mask: torch.Tensor,
    ) -> None:
        groups = {
            "all": word_mask,
            "high_score": word_mask & (word_accuracy >= 8.0),
            "low_score": word_mask & (word_accuracy <= 6.0),
            "asr_bait": word_mask & asr_bait_word_mask,
        }
        for group, mask in groups.items():
            if not bool(mask.any()):
                continue
            for name, values in outputs.tri_consistency_scores.items():
                self.trimodal[group][name].extend(masked_values(values, mask))

    def metric_row(self) -> Dict[str, float]:
        row: Dict[str, float] = {}
        for name in ("sent_accuracy", "sent_fluency", "sent_prosodic", "sent_total", "word_accuracy", "word_total"):
            row[f"{name}_pcc"] = pearson(self.targets[name], self.preds[name])
            row[f"{name}_mse"] = mse(self.targets[name], self.preds[name])
        row["phone_pcc"] = pearson(self.phone_targets, self.phone_preds)
        row["phone_mse"] = mse(self.phone_targets, self.phone_preds)
        row["mdd_auc"] = roc_auc(self.mdd_labels, self.mdd_scores)
        row.update({f"mdd_{key}_at_0_5": value for key, value in binary_metrics(self.mdd_labels, self.mdd_scores, 0.5).items() if key not in {"threshold"}})
        row["word_count"] = len(self.mdd_labels)
        row["phone_count"] = len(self.phone_targets)
        return row

    def gate_row(self) -> Dict[str, float]:
        denom = max(1, self.gate_count)
        row = {
            "word_count": self.gate_count,
            "visual_word_count": self.visual_word_count,
            "gate_entropy": self.entropy_sum / denom,
        }
        for name in ("acoustic", "visual", "asr", "alignment"):
            row[f"{name}_weight"] = self.gate_sum[name] / denom
            row[f"{name}_confidence"] = self.conf_sum[name] / denom
        return row


class ContrastAccumulator:
    def __init__(self) -> None:
        self.good_total = 0
        self.good_target_wins = 0
        self.good_margin_wins = 0
        self.reverse_total = 0
        self.reverse_competitor_wins = 0
        self.reverse_margin_wins = 0
        self.asr_bait_cases: List[Dict[str, Any]] = []
        self.asr_bait_word_keys = set()

    def add_batch(
        self,
        model_name: str,
        split: str,
        wavnames: Sequence[str],
        outputs: Any,
        w_s_acc: torch.Tensor,
        w_s_total: torch.Tensor,
        word_mask: torch.Tensor,
        competitor_batch: Mapping[str, Any],
        semantic_batch: Mapping[str, Any],
        max_cases: int,
        margin: float = 0.1,
    ) -> torch.Tensor:
        asr_word_mask = torch.zeros_like(word_mask, dtype=torch.bool)
        if competitor_batch["owners"].numel() == 0:
            return asr_word_mask
        if (
            competitor_batch["clip_text_embedding"].numel() == 0
            or competitor_batch["clip_text_embedding"].shape[1] != outputs.audio_semantic.shape[-1]
            or torch.count_nonzero(competitor_batch["clip_text_embedding"]).item() == 0
        ):
            return asr_word_mask
        competitor_scores = torch.sum(
            F.normalize(outputs.audio_semantic[competitor_batch["owners"], competitor_batch["target_indices"]], dim=-1)
            * F.normalize(competitor_batch["clip_text_embedding"].to(outputs.audio_semantic.device, outputs.audio_semantic.dtype), dim=-1),
            dim=-1,
        ).clamp(-1.0, 1.0)
        target_scores = outputs.target_acoustic_match[
            competitor_batch["owners"], competitor_batch["target_indices"]
        ]
        labels = w_s_acc[competitor_batch["owners"], competitor_batch["target_indices"]]
        target_words = semantic_batch.get("target_words", [])
        comp_words = list(competitor_batch.get("words", []))
        sources = list(competitor_batch.get("sources", []))
        owners = competitor_batch["owners"].detach().cpu().tolist()
        indices = competitor_batch["target_indices"].detach().cpu().tolist()
        is_asr = competitor_batch["is_asr"].detach().cpu().tolist()
        for row_index, (owner, word_index) in enumerate(zip(owners, indices)):
            label = float(labels[row_index].detach().cpu())
            target_score = float(target_scores[row_index].detach().cpu())
            competitor_score = float(competitor_scores[row_index].detach().cpu())
            comp_word = comp_words[row_index] if row_index < len(comp_words) else ""
            source = sources[row_index] if row_index < len(sources) else ""
            target_word = ""
            if owner < len(target_words) and word_index < len(target_words[owner]):
                target_word = str(target_words[owner][word_index])
            target_norm = normalize_word(target_word)
            comp_norm = normalize_word(comp_word)
            if label >= 8.0:
                self.good_total += 1
                self.good_target_wins += int(target_score > competitor_score)
                self.good_margin_wins += int(target_score > competitor_score + margin)
            is_asr_diff = bool(is_asr[row_index]) and comp_norm and target_norm and comp_norm != target_norm
            if is_asr_diff:
                asr_word_mask[owner, word_index] = True
            if label <= 6.0 and is_asr_diff:
                self.reverse_total += 1
                self.reverse_competitor_wins += int(competitor_score > target_score)
                self.reverse_margin_wins += int(competitor_score > target_score + margin)
                word_key = (split, wavnames[owner], int(word_index))
                self.asr_bait_word_keys.add(word_key)
                if len(self.asr_bait_cases) < max_cases:
                    mdd_prob = float(torch.sigmoid(outputs.word_mdd_logit[owner, word_index]).detach().cpu())
                    diagnosis = "good"
                    if mdd_prob >= 0.5 and competitor_score > target_score + margin:
                        diagnosis = f"{target_word} may be pronounced like {comp_word}"
                    elif mdd_prob >= 0.5:
                        diagnosis = "pronunciation needs improvement"
                    self.asr_bait_cases.append(
                        {
                            "model": model_name,
                            "split": split,
                            "wav": wavnames[owner],
                            "image_id": semantic_batch.get("image_id", [""])[owner],
                            "target": target_word,
                            "asr_competitor": comp_word,
                            "source": source,
                            "manual_bait_pair": (target_norm, comp_norm) in BAIT_PAIRS,
                            "word_index": int(word_index),
                            "word_accuracy": label,
                            "word_total_target": float(w_s_total[owner, word_index].detach().cpu()),
                            "pred_word_total": float(outputs.word_total[owner, word_index].detach().cpu()),
                            "mdd_prob": mdd_prob,
                            "target_match": target_score,
                            "competitor_match": competitor_score,
                            "target_wins": target_score > competitor_score,
                            "competitor_wins": competitor_score > target_score,
                            "diagnosis": diagnosis,
                        }
                    )
        return asr_word_mask

    def row(self) -> Dict[str, float]:
        return {
            "good_total": self.good_total,
            "target_wins_rate": self.good_target_wins / self.good_total if self.good_total else float("nan"),
            "target_margin_wins_rate": self.good_margin_wins / self.good_total if self.good_total else float("nan"),
            "reverse_total": self.reverse_total,
            "reverse_wins_rate": self.reverse_competitor_wins / self.reverse_total if self.reverse_total else float("nan"),
            "reverse_margin_wins_rate": self.reverse_margin_wins / self.reverse_total if self.reverse_total else float("nan"),
            "asr_bait_acc": self.reverse_competitor_wins / self.reverse_total if self.reverse_total else float("nan"),
        }


class LossAccumulator:
    def __init__(self) -> None:
        self.sums: Dict[str, float] = defaultdict(float)
        self.steps = 0

    def add(self, values: Mapping[str, torch.Tensor], weights: Mapping[str, float]) -> None:
        self.steps += 1
        for name, value in values.items():
            scalar = float(value.detach().cpu())
            self.sums[name] += scalar
            self.sums[f"weighted_{name}"] += scalar * float(weights.get(name, 1.0))

    def row(self) -> Dict[str, float]:
        denom = max(1, self.steps)
        output = {"loss_steps": self.steps}
        for name, value in sorted(self.sums.items()):
            output[name] = value / denom
        return output


def visual_word_mask(semantic_batch: Mapping[str, Any], word_mask: torch.Tensor) -> torch.Tensor:
    return (
        semantic_batch["visual_available"].unsqueeze(1).expand_as(word_mask)
        & semantic_batch["has_clip_embeddings"].unsqueeze(1).expand_as(word_mask)
        & word_mask
    )


def compute_loss_components(
    net: PronunciationPredictor,
    outputs: Any,
    w_s_acc: torch.Tensor,
    w_s_total: torch.Tensor,
    p_s_accuracy: torch.Tensor,
    p_s_mask: torch.Tensor,
    s_A: torch.Tensor,
    s_F: torch.Tensor,
    s_P: torch.Tensor,
    s_T: torch.Tensor,
    word_mask: torch.Tensor,
    num_w: Sequence[int],
    semantic_batch: Mapping[str, Any],
    competitor_batch: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, torch.Tensor]:
    criterion = torch.nn.MSELoss()
    loss_A = criterion(outputs.utterance_accuracy, s_A)
    loss_F = criterion(outputs.utterance_fluency, s_F)
    loss_P = criterion(outputs.utterance_prosodic, s_P)
    loss_T = criterion(outputs.utterance_total, s_T)
    loss_wa = masked_regression_loss(outputs.word_accuracy_aux, w_s_acc, word_mask)
    loss_wt = masked_regression_loss(outputs.word_total, w_s_total, word_mask)
    loss_phone = masked_regression_loss(outputs.phone_accuracy, p_s_accuracy, p_s_mask)
    loss_mdd = masked_mdd_loss(
        outputs.word_mdd_logit,
        w_s_acc,
        num_w,
        threshold=float(config.get("mdd_threshold", 8.0)),
        pos_weight=config.get("mdd_pos_weight"),
    )
    vmask = visual_word_mask(semantic_batch, word_mask)
    loss_tri = tri_modal_contrastive_loss(
        outputs.audio_semantic,
        semantic_batch["clip_text_embedding"],
        semantic_batch["clip_image_embedding"],
        vmask,
        image_ids=semantic_batch.get("image_id"),
        temperature=float(config.get("tri_temperature", 0.07)),
    )
    conf_losses = total_confidence_loss(
        outputs.confidence_raw,
        w_s_acc,
        word_mask,
        torch.ones_like(outputs.word_total),
        vmask,
        semantic_batch["asr_word_probabilities"],
        semantic_batch["asr_confidence_mask"] & word_mask,
        semantic_batch["alignment_confidence_targets"],
        semantic_batch["alignment_confidence_mask"] & word_mask,
    )
    loss_conf = conf_losses["total"]
    if (
        competitor_batch["owners"].numel() > 0
        and competitor_batch["clip_text_embedding"].numel() > 0
        and competitor_batch["clip_text_embedding"].shape[1] == net.clip_projection_dim
        and torch.count_nonzero(competitor_batch["clip_text_embedding"]).item() > 0
    ):
        competitor_scores = net.semantic_cosine_competitor_score(outputs.audio_semantic, competitor_batch)
        loss_contrast = semantic_candidate_contrastive_loss(
            outputs.target_acoustic_match,
            competitor_scores,
            w_s_acc,
            competitor_batch["owners"],
            competitor_batch["target_indices"],
            competitor_batch["is_asr"],
            margin=float(config.get("contrast_margin", 0.1)),
            t_good=float(config.get("contrast_good_threshold", 8.0)),
            t_bad=float(config.get("contrast_bad_threshold", 6.0)),
        )
    else:
        loss_contrast = outputs.word_total.sum() * 0.0
    loss_gate = outputs.word_total.sum() * 0.0
    score = loss_A + loss_F + loss_P + loss_T + loss_wa + loss_wt
    return {
        "score_loss": score,
        "sent_accuracy_loss": loss_A,
        "sent_fluency_loss": loss_F,
        "sent_prosodic_loss": loss_P,
        "sent_total_loss": loss_T,
        "word_accuracy_loss": loss_wa,
        "word_total_loss": loss_wt,
        "phone_loss": loss_phone,
        "mdd_loss": loss_mdd,
        "contrast_loss": loss_contrast,
        "tri_loss": loss_tri,
        "conf_loss": loss_conf,
        "gate_loss": loss_gate,
    }


def collect_variant(
    accum: VariantAccumulator,
    outputs: Any,
    s_A: torch.Tensor,
    s_F: torch.Tensor,
    s_P: torch.Tensor,
    s_T: torch.Tensor,
    w_s_acc: torch.Tensor,
    w_s_total: torch.Tensor,
    p_s_accuracy: torch.Tensor,
    p_s_mask: torch.Tensor,
    word_mask: torch.Tensor,
    asr_bait_word_mask: torch.Tensor,
    semantic_batch: Mapping[str, Any],
) -> None:
    accum.add_scalar("sent_accuracy", outputs.utterance_accuracy, s_A)
    accum.add_scalar("sent_fluency", outputs.utterance_fluency, s_F)
    accum.add_scalar("sent_prosodic", outputs.utterance_prosodic, s_P)
    accum.add_scalar("sent_total", outputs.utterance_total, s_T)
    accum.add_word_metric("word_accuracy", outputs.word_accuracy_aux, w_s_acc, word_mask)
    accum.add_word_metric("word_total", outputs.word_total, w_s_total, word_mask)
    accum.add_mdd((w_s_acc < 8.0).long(), torch.sigmoid(outputs.word_mdd_logit), word_mask)
    accum.add_phone(outputs.phone_accuracy, p_s_accuracy, p_s_mask)
    accum.add_gate_and_conf(outputs, word_mask, visual_word_mask(semantic_batch, word_mask))
    accum.add_trimodal(outputs, w_s_acc, word_mask, asr_bait_word_mask)


def load_config(checkpoint_dir: Path) -> Dict[str, Any]:
    metadata_path = checkpoint_dir / "PRO" / "best.meta.json"
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def discover_experiments(root: Path, requested: Sequence[str]) -> List[str]:
    names = list(requested) if requested else list(DEFAULT_EXPERIMENTS)
    return [name for name in names if (root / name / "PRO" / "best").is_file()]


def is_running(status_dir: Optional[Path], name: str) -> bool:
    if status_dir is None:
        return False
    return (status_dir / f"train_{name}.running").is_file()


def evaluate_checkpoint(
    name: str,
    checkpoint_dir: Path,
    split_name: str,
    manifest_path: Path,
    ssl_model: Any,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    config = load_config(checkpoint_dir)
    device = torch.device(args.device)
    net = PronunciationPredictor(
        ssl_model,
        768,
        768,
        clip_projection_dim=int(config.get("clip_projection_dim", args.clip_projection_dim)),
        gate_temperature=float(config.get("gate_temperature", 1.0)),
        modality_dropout=float(config.get("modality_dropout", 0.0)),
        use_v2_evidence=bool(config.get("use_v2_evidence", True)),
        enable_visual_modality=bool(config.get("enable_visual_modality", True)),
        gate_mode=str(config.get("gate_mode", "dynamic")),
    ).to(device)
    report = load_assessment_checkpoint(net, str(checkpoint_dir / "PRO" / "best"), map_location=device)
    net.eval()

    items = load_training_manifest(str(manifest_path))
    if args.limit_samples:
        items = items[: args.limit_samples]
    dataset = MyDataset(
        args.datadir,
        items,
        visual_word_score_dir=args.visual_word_score_dir or None,
        semantic_feature_dir=args.semantic_feature_dir or None,
        competitor_feature_dir=args.competitor_feature_dir or None,
        feature_root=args.feature_root,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=dataset.collate_fn,
    )
    variants = [variant.strip() for variant in args.variants.split(",") if variant.strip()]
    variant_accums = {variant: VariantAccumulator() for variant in variants}
    contrast_accum = ContrastAccumulator()
    loss_accum = LossAccumulator()
    weights = {
        "phone_loss": float(config.get("phone_loss_weight", 1.0)),
        "mdd_loss": float(config.get("mdd_loss_weight", 0.3)),
        "contrast_loss": float(config.get("contrast_loss_weight", 0.1)),
        "tri_loss": float(config.get("tri_loss_weight", 0.1)),
        "conf_loss": float(config.get("confidence_loss_weight", 0.1)),
        "gate_loss": float(config.get("gate_regularization_weight", 0.01)),
    }

    with torch.no_grad():
        for data in tqdm(loader, desc=f"{name}:{split_name}", leave=False):
            if data is None:
                continue
            (
                wav,
                s_A,
                _s_C,
                s_F,
                s_P,
                s_T,
                w_s_acc,
                w_s_total,
                p_s_accuracy,
                p_s_mask,
                timesplit,
                asr_word_embed,
                gt_word_embed,
                features_w,
                features_p,
                phonevector,
                word_phone_map,
                num_w,
                _num_p,
                wavname,
                visual_word_score,
                competitor_batch,
                semantic_batch,
            ) = data
            wav = wav.to(device)
            s_A = s_A.to(device)
            s_F = s_F.to(device)
            s_P = s_P.to(device)
            s_T = s_T.to(device)
            w_s_acc = w_s_acc.to(device)
            w_s_total = w_s_total.to(device)
            p_s_accuracy = p_s_accuracy.to(device)
            p_s_mask = p_s_mask.to(device)
            asr_word_embed = asr_word_embed.to(device)
            gt_word_embed = gt_word_embed.to(device)
            features_w = features_w.to(device)
            features_p = features_p.to(device)
            phonevector = phonevector.to(device)
            visual_word_score = visual_word_score.to(device)
            competitor_batch = tensor_to_device_dict(competitor_batch, device)
            semantic_batch = tensor_to_device_dict(semantic_batch, device)

            wav_embedding_raw = net.encode_audio(wav.squeeze(1))
            matched = net.forward_from_audio(
                wav_embedding_raw,
                asr_word_embed,
                gt_word_embed,
                features_p,
                features_w,
                phonevector,
                word_phone_map,
                timesplit,
                visual_word_score=visual_word_score,
                semantic_features=semantic_batch,
            )
            if matched.word_accuracy_aux.shape[1] != w_s_acc.shape[1]:
                continue
            counts = torch.as_tensor(num_w, device=device, dtype=torch.long)
            word_mask = torch.arange(matched.word_total.shape[1], device=device).unsqueeze(0) < counts.unsqueeze(1)
            asr_bait_word_mask = contrast_accum.add_batch(
                name,
                split_name,
                wavname,
                matched,
                w_s_acc,
                w_s_total,
                word_mask,
                competitor_batch,
                semantic_batch,
                args.max_asr_bait_cases,
                margin=float(config.get("contrast_margin", 0.1)),
            )
            if "matched" in variant_accums:
                collect_variant(
                    variant_accums["matched"],
                    matched,
                    s_A,
                    s_F,
                    s_P,
                    s_T,
                    w_s_acc,
                    w_s_total,
                    p_s_accuracy,
                    p_s_mask,
                    word_mask,
                    asr_bait_word_mask,
                    semantic_batch,
                )
                components = compute_loss_components(
                    net,
                    matched,
                    w_s_acc,
                    w_s_total,
                    p_s_accuracy,
                    p_s_mask,
                    s_A,
                    s_F,
                    s_P,
                    s_T,
                    word_mask,
                    num_w,
                    semantic_batch,
                    competitor_batch,
                    config,
                )
                loss_accum.add(components, weights)
            if "shuffled" in variant_accums:
                shuffled_semantic, _ = build_shuffled_visual_semantic_batch(semantic_batch, word_mask)
                shuffled = net.forward_from_audio(
                    wav_embedding_raw,
                    asr_word_embed,
                    gt_word_embed,
                    features_p,
                    features_w,
                    phonevector,
                    word_phone_map,
                    timesplit,
                    visual_word_score=visual_word_score,
                    semantic_features=shuffled_semantic,
                )
                collect_variant(
                    variant_accums["shuffled"],
                    shuffled,
                    s_A,
                    s_F,
                    s_P,
                    s_T,
                    w_s_acc,
                    w_s_total,
                    p_s_accuracy,
                    p_s_mask,
                    word_mask,
                    asr_bait_word_mask,
                    shuffled_semantic,
                )
            if "no_image" in variant_accums:
                no_image_semantic = no_image_semantic_batch(semantic_batch)
                no_image = net.forward_from_audio(
                    wav_embedding_raw,
                    asr_word_embed,
                    gt_word_embed,
                    features_p,
                    features_w,
                    phonevector,
                    word_phone_map,
                    timesplit,
                    visual_word_score=visual_word_score,
                    semantic_features=no_image_semantic,
                )
                collect_variant(
                    variant_accums["no_image"],
                    no_image,
                    s_A,
                    s_F,
                    s_P,
                    s_T,
                    w_s_acc,
                    w_s_total,
                    p_s_accuracy,
                    p_s_mask,
                    word_mask,
                    asr_bait_word_mask,
                    no_image_semantic,
                )

    metric_rows = []
    threshold_rows = []
    gate_rows = []
    trimodal_rows = []
    for variant, accum in variant_accums.items():
        row = {
            "experiment": name,
            "split": split_name,
            "variant": variant,
            "use_v2_evidence": config.get("use_v2_evidence"),
            "enable_visual_modality": config.get("enable_visual_modality"),
            "gate_mode": config.get("gate_mode"),
            "checkpoint_running_when_eval_started": False,
            **accum.metric_row(),
        }
        if variant == "matched":
            row.update(contrast_accum.row())
        metric_rows.append(row)
        for threshold in MDD_THRESHOLDS:
            threshold_rows.append(
                {
                    "experiment": name,
                    "split": split_name,
                    "variant": variant,
                    **binary_metrics(accum.mdd_labels, accum.mdd_scores, threshold),
                    "auc": roc_auc(accum.mdd_labels, accum.mdd_scores),
                }
            )
        gate_rows.append({"experiment": name, "split": split_name, "variant": variant, **accum.gate_row()})
        for group, values_by_name in accum.trimodal.items():
            row_tri = {"experiment": name, "split": split_name, "variant": variant, "group": group}
            for metric_name, values in values_by_name.items():
                row_tri[f"{metric_name}_mean"] = sum(values) / len(values) if values else float("nan")
                row_tri[f"{metric_name}_count"] = len(values)
            trimodal_rows.append(row_tri)
    loss_row = {"experiment": name, "split": split_name, **loss_accum.row()}
    loss_row.update({f"weight_{key}": value for key, value in weights.items()})
    loss_row.update({"checkpoint_report": json.dumps(report, ensure_ascii=True)})
    return metric_rows, threshold_rows, gate_rows, trimodal_rows, loss_row, contrast_accum.asr_bait_cases


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--experiments", default=",".join(DEFAULT_EXPERIMENTS))
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--datadir", required=True)
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--semantic-feature-dir", required=True)
    parser.add_argument("--competitor-feature-dir", required=True)
    parser.add_argument("--fairseq-base-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--visual-word-score-dir", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--clip-projection-dim", type=int, default=512)
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--variants", default="matched,shuffled,no_image")
    parser.add_argument("--max-asr-bait-cases", type=int, default=200)
    parser.add_argument("--allow-running", action="store_true")
    parser.add_argument("--splits", default="val,test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir)
    status_dir = experiment_root.parent / "status"
    requested = [name.strip() for name in args.experiments.split(",") if name.strip()]
    experiments = discover_experiments(experiment_root, requested)
    if not experiments:
        raise SystemExit(f"No checkpoints found under {experiment_root}")
    skipped_running = []
    selected = []
    for name in experiments:
        if is_running(status_dir, name) and not args.allow_running:
            skipped_running.append(name)
        else:
            selected.append(name)
    if skipped_running:
        print("SKIPPED RUNNING CHECKPOINTS:", ",".join(skipped_running))
    if not selected:
        raise SystemExit("All requested checkpoints are still running; use --allow-running to evaluate them anyway.")

    device = torch.device(args.device)
    model, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([args.fairseq_base_model])
    ssl_model = model[0].to(device)
    ssl_model.eval()

    splits = []
    requested_splits = {item.strip() for item in args.splits.split(",") if item.strip()}
    if "val" in requested_splits:
        splits.append(("val", Path(args.val_manifest)))
    if "test" in requested_splits:
        splits.append(("test", Path(args.test_manifest)))

    metrics_rows: List[Dict[str, Any]] = []
    threshold_rows: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []
    trimodal_rows: List[Dict[str, Any]] = []
    loss_rows: List[Dict[str, Any]] = []
    asr_bait_cases: List[Dict[str, Any]] = []
    manifest = {
        "experiment_root": str(experiment_root),
        "selected_experiments": selected,
        "skipped_running": skipped_running,
        "splits": [name for name, _ in splits],
        "variants": args.variants,
        "limit_samples": args.limit_samples,
        "note": "ASR-bait cases are automatically mined from low-score words with ASR competitors unless a separate bait manifest is supplied in a future run.",
    }
    for name in selected:
        checkpoint_dir = experiment_root / name
        for split_name, manifest_path in splits:
            rows = evaluate_checkpoint(name, checkpoint_dir, split_name, manifest_path, ssl_model, args)
            metric, threshold, gate, trimodal, loss, bait = rows
            metrics_rows.extend(metric)
            threshold_rows.extend(threshold)
            gate_rows.extend(gate)
            trimodal_rows.extend(trimodal)
            loss_rows.append(loss)
            asr_bait_cases.extend(bait)

    write_csv(output_dir / "metrics_summary.csv", metrics_rows)
    write_csv(output_dir / "mdd_threshold_sweep.csv", threshold_rows)
    write_csv(output_dir / "contrastive_metrics.csv", [
        {
            key: row.get(key)
            for key in (
                "experiment",
                "split",
                "variant",
                "good_total",
                "target_wins_rate",
                "target_margin_wins_rate",
                "reverse_total",
                "reverse_wins_rate",
                "reverse_margin_wins_rate",
                "asr_bait_acc",
            )
        }
        for row in metrics_rows
        if row.get("variant") == "matched"
    ])
    write_csv(output_dir / "gate_statistics.csv", gate_rows)
    write_csv(output_dir / "trimodal_statistics.csv", trimodal_rows)
    write_csv(output_dir / "loss_components.csv", loss_rows)
    write_json(output_dir / "shuffled_image_eval.json", [row for row in metrics_rows if row.get("variant") == "shuffled"])
    write_json(output_dir / "no_image_eval.json", [row for row in metrics_rows if row.get("variant") == "no_image"])
    write_json(output_dir / "run_manifest.json", manifest)
    with (output_dir / "asr_bait_cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in asr_bait_cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"Wrote report files to {output_dir}")


if __name__ == "__main__":
    main()
