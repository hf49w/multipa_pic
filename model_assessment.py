import os
import argparse
import json
import fairseq
import random
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Any, Dict, NamedTuple, Optional, Union
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataloader import MyDataset, load_training_manifest
from dynamic_evidence_gate import UncertaintyAwareEvidenceGate, gate_weight_dict
from evidence_confidence import EvidenceConfidenceEstimator, total_confidence_loss, visual_confidence_loss
from multimodal_consistency import (
    TriModalConsistencyEncoder,
    semantic_candidate_contrastive_loss,
    semantic_competitor_scores,
    tri_modal_contrastive_loss,
)


random.seed(1984)


class AssessmentOutputs(NamedTuple):
    utterance_accuracy: torch.Tensor
    utterance_fluency: torch.Tensor
    utterance_prosodic: torch.Tensor
    utterance_total: torch.Tensor
    word_total: torch.Tensor
    phone_accuracy: torch.Tensor
    word_accuracy_aux: torch.Tensor
    word_mdd_logit: torch.Tensor
    tri_consistency_scores: Dict[str, torch.Tensor]
    modality_confidences: Dict[str, torch.Tensor]
    gate_weights: Dict[str, torch.Tensor]
    target_acoustic_match: torch.Tensor
    audio_semantic: torch.Tensor
    confidence_raw: Dict[str, torch.Tensor]
    semantic_feature_mask: torch.Tensor


def split_train_valid(items, valid_ratio: float = 0.1):
    if not items or not isinstance(items[0], dict):
        split_index = int(len(items) * (1.0 - valid_ratio))
        return items[:split_index], items[split_index:]

    groups: Dict[str, list] = {}
    for item in items:
        group_key = str(item.get("image_id") or item.get("key"))
        groups.setdefault(group_key, []).append(item)
    group_keys = list(groups)
    random.shuffle(group_keys)
    target_valid = max(1, round(len(items) * valid_ratio))
    train_items = []
    valid_items = []
    for group_key in group_keys:
        destination = valid_items if len(valid_items) < target_valid else train_items
        destination.extend(groups[group_key])
    return train_items, valid_items


def build_mdd_targets(word_accuracy: torch.Tensor, threshold: float) -> torch.Tensor:
    return (word_accuracy < threshold).to(dtype=word_accuracy.dtype)


def masked_mdd_loss(
    logits: torch.Tensor,
    word_accuracy: torch.Tensor,
    word_counts,
    threshold: float,
    pos_weight: Optional[float] = None,
) -> torch.Tensor:
    targets = build_mdd_targets(word_accuracy, threshold)
    max_words = logits.shape[1]
    counts = torch.as_tensor(word_counts, device=logits.device, dtype=torch.long)
    mask = torch.arange(max_words, device=logits.device).unsqueeze(0) < counts.unsqueeze(1)
    positive_weight = None
    if pos_weight is not None:
        positive_weight = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    losses = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=positive_weight,
    )
    return losses.masked_select(mask).mean()


def masked_regression_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    selected = mask.bool()
    if not selected.any():
        return predictions.sum() * 0.0
    return F.mse_loss(predictions.masked_select(selected), targets.masked_select(selected))


def build_shuffled_visual_semantic_batch(
    semantic_batch: Dict[str, Any],
    word_mask: torch.Tensor,
) -> tuple:
    batch_size = int(word_mask.shape[0])
    if batch_size < 2 or "clip_image_embedding" not in semantic_batch:
        return semantic_batch, torch.zeros_like(word_mask, dtype=torch.bool)
    shift = 1
    rolled = torch.roll(torch.arange(batch_size, device=word_mask.device), shifts=shift)
    image_ids = [str(item) for item in semantic_batch.get("image_id", [""] * batch_size)]
    different_image = torch.tensor(
        [
            image_ids[index] != image_ids[int(rolled[index].item())]
            for index in range(batch_size)
        ],
        device=word_mask.device,
        dtype=torch.bool,
    )
    visual_available = semantic_batch["visual_available"].bool()
    has_clip = semantic_batch["has_clip_embeddings"].bool()
    negative_sample_mask = (
        visual_available
        & has_clip
        & visual_available[rolled]
        & has_clip[rolled]
        & different_image
    )
    shuffled = dict(semantic_batch)
    shuffled["clip_image_embedding"] = semantic_batch["clip_image_embedding"][rolled]
    shuffled["visual_available"] = negative_sample_mask
    shuffled["has_clip_embeddings"] = negative_sample_mask
    shuffled["image_id"] = [image_ids[int(rolled[index].item())] for index in range(batch_size)]
    negative_word_mask = negative_sample_mask.unsqueeze(1).expand_as(word_mask) & word_mask
    return shuffled, negative_word_mask


def contrastive_margin_loss(
    target_scores: torch.Tensor,
    competitor_scores: torch.Tensor,
    word_accuracy: torch.Tensor,
    owners: torch.Tensor,
    target_indices: torch.Tensor,
    is_asr: torch.Tensor,
    margin: float = 1.0,
    t_good: float = 8.0,
    t_bad: float = 6.0,
) -> torch.Tensor:
    if competitor_scores.numel() == 0:
        return target_scores.sum() * 0.0

    owner_scores = target_scores[owners, target_indices]
    labels = word_accuracy[owners, target_indices]
    good_mask = labels >= t_good
    reverse_mask = (labels <= t_bad) & is_asr.bool()

    losses = []
    if good_mask.any():
        losses.append(
            F.relu(
                margin
                - owner_scores[good_mask]
                + competitor_scores[good_mask]
            )
        )
    if reverse_mask.any():
        losses.append(
            F.relu(
                margin
                - competitor_scores[reverse_mask]
                + owner_scores[reverse_mask]
            )
        )
    if not losses:
        return target_scores.sum() * 0.0
    return torch.cat(losses).mean()


def load_assessment_checkpoint(
    model: nn.Module,
    checkpoint: Union[str, Dict[str, torch.Tensor]],
    map_location: Any = "cpu",
) -> Dict[str, Any]:
    checkpoint_path = checkpoint if isinstance(checkpoint, str) else None
    state_dict = torch.load(checkpoint, map_location=map_location) if isinstance(checkpoint, str) else checkpoint
    training_config = {}
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        training_config = state_dict.get("training_config", {})
        state_dict = state_dict["model_state_dict"]
    elif checkpoint_path:
        metadata_path = checkpoint_path + '.meta.json'
        if os.path.isfile(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as metadata_file:
                training_config = json.load(metadata_file)
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing_keys = list(incompatible.missing_keys)
    architecture_version = int(training_config.get("architecture_version", 1))
    v2_prefixes = (
        "tri_modal_encoder.",
        "acoustic_evidence_encoder.",
        "visual_evidence_encoder.",
        "asr_evidence_encoder.",
        "alignment_evidence_encoder.",
        "confidence_estimator.",
        "evidence_gate.",
        "evidence_delta.",
    )
    v2_missing = any(key.startswith(v2_prefixes) for key in missing_keys)
    v2_trained = architecture_version >= 2 and not v2_missing
    if hasattr(model, "v2_heads_trained"):
        model.v2_heads_trained = bool(v2_trained)
    report = {
        "missing_keys": missing_keys,
        "unexpected_keys": list(incompatible.unexpected_keys),
        "visual_branch_trained": not any(
            key.startswith("visual_word_projection.") for key in missing_keys
        ),
        "semantic_branch_trained": v2_trained,
        "confidence_heads_trained": v2_trained,
        "gate_trained": v2_trained,
        "mdd_head_trained": not any(key.startswith("word_mdd.") for key in missing_keys),
        "phone_head_trained": not any(
            key.startswith("phone_accuracy.") for key in missing_keys
        ),
        "contrastive_trained": bool(training_config.get("use_contrastive", False)),
        "semantic_contrastive_trained": bool(
            training_config.get("contrastive_scoring") == "semantic_cosine"
        ),
        "transformer_batch_first_trained": bool(
            training_config.get("transformer_batch_first", False)
        ),
        "architecture_version": architecture_version,
        "task_name": training_config.get("task_name", ""),
        "training_config": training_config,
    }
    return report


def make_evidence_mlp(input_dim: int, output_dim: int = 120) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, output_dim),
        nn.GELU(),
        nn.Linear(output_dim, output_dim),
    )


class PronunciationPredictor(nn.Module):
    
    def __init__(
        self,
        ssl_model,
        ssl_out_dim,
        text_out_dim,
        clip_projection_dim: int = 512,
        gate_temperature: float = 1.0,
        modality_dropout: float = 0.15,
        use_v2_evidence: bool = True,
        enable_visual_modality: bool = True,
        gate_mode: str = "dynamic",
    ):
        super(PronunciationPredictor, self).__init__()
        self.ssl_model = ssl_model
        self.ssl_features = ssl_out_dim  # size of HuBERT embedding
        self.text_out_dim = text_out_dim # size of roberta embedding
        self.clip_projection_dim = int(clip_projection_dim)
        self.architecture_version = 2
        self.task_name = "visual_semantic_open_pronunciation_diagnosis"
        self.v2_heads_trained = True
        self.use_v2_evidence = bool(use_v2_evidence)
        self.enable_visual_modality = bool(enable_visual_modality)
        if gate_mode not in {"dynamic", "static_uniform", "acoustic_only"}:
            raise ValueError(f"Unsupported gate_mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.w_features_size = 10
        self.p_align_size = 9
        self.p_pred_size = 42
        self.phone_vector = 71*2

        hidden_word = self.ssl_features+self.text_out_dim*2+self.phone_vector+self.w_features_size+self.p_align_size+self.p_pred_size*2+1
        hidden_sen = 768+hidden_word
        self.hidden_word = hidden_word
        self.evidence_dim = 120

        self.output_accuracy = nn.Linear(hidden_sen, 1) 
        self.output_fluency = nn.Linear(hidden_sen, 1) 
        self.output_prosodic = nn.Linear(hidden_sen, 1) 
        self.output_total = nn.Linear(hidden_sen, 1)

        self.fusion_layer = nn.TransformerEncoderLayer(
            d_model=hidden_word,
            nhead=30,
            batch_first=True,
        )
        
        self.fusion_layer_word = nn.TransformerEncoderLayer(
            d_model=hidden_word,
            nhead=30,
            batch_first=True,
        )
        self.w_feature_layer = nn.TransformerEncoderLayer(
            d_model=self.w_features_size,
            nhead=5,
            batch_first=True,
        )
        self.p_feature_layer_align = nn.TransformerEncoderLayer(
            d_model=self.p_align_size,
            nhead=3,
            batch_first=True,
        )
        self.p_feature_layer_pred_gt = nn.TransformerEncoderLayer(
            d_model=self.p_pred_size,
            nhead=7,
            batch_first=True,
        )
        self.p_feature_layer_pred_asr = nn.TransformerEncoderLayer(
            d_model=self.p_pred_size,
            nhead=7,
            batch_first=True,
        )
        self.p_feature_layer_1 = nn.TransformerEncoderLayer(
            d_model=self.p_align_size+self.p_pred_size*2,
            nhead=3,
            batch_first=True,
        )
        self.p_feature_layer_2 = nn.TransformerEncoderLayer(
            d_model=self.p_align_size+self.p_pred_size*2,
            nhead=3,
            batch_first=True,
        )
        self.phonevector_layer = nn.TransformerEncoderLayer(
            d_model=self.phone_vector,
            nhead=2,
            batch_first=True,
        )
        self.visual_word_projection = nn.Linear(1, self.w_features_size, bias=False)
        self.tri_modal_encoder = TriModalConsistencyEncoder(
            audio_dim=self.ssl_features,
            clip_dim=self.clip_projection_dim,
        )
        self.acoustic_evidence_encoder = make_evidence_mlp(
            self.ssl_features + self.p_align_size + self.p_pred_size * 2 + self.phone_vector,
            self.evidence_dim,
        )
        self.visual_evidence_encoder = make_evidence_mlp(
            self.clip_projection_dim * 2 + 4,
            self.evidence_dim,
        )
        self.asr_evidence_encoder = make_evidence_mlp(
            self.text_out_dim * 2 + self.w_features_size + 2,
            self.evidence_dim,
        )
        self.alignment_evidence_encoder = make_evidence_mlp(
            self.p_align_size + self.p_pred_size * 2 + 3,
            self.evidence_dim,
        )
        self.confidence_estimator = EvidenceConfidenceEstimator(self.evidence_dim)
        self.evidence_gate = UncertaintyAwareEvidenceGate(
            evidence_dim=self.evidence_dim,
            gate_temperature=gate_temperature,
            modality_dropout=modality_dropout,
        )
        self.evidence_delta = nn.Linear(self.evidence_dim, hidden_word)

        self.word_acc = nn.Conv1d(hidden_word, 1, kernel_size=1)
        # Kept only so legacy checkpoints load without losing unrelated weights.
        self.word_stress = nn.Conv1d(hidden_word, 1, kernel_size=1)
        self.word_total = nn.Conv1d(hidden_word, 1, kernel_size=1)
        self.word_mdd = nn.Conv1d(hidden_word, 1, kernel_size=1)
        self.phone_accuracy = nn.Conv1d(
            self.p_align_size + self.p_pred_size * 2,
            1,
            kernel_size=1,
        )

        nn.init.zeros_(self.visual_word_projection.weight)
        nn.init.zeros_(self.evidence_delta.weight)
        nn.init.zeros_(self.evidence_delta.bias)
        nn.init.zeros_(self.word_mdd.weight)
        nn.init.zeros_(self.word_mdd.bias)
        nn.init.zeros_(self.phone_accuracy.weight)
        nn.init.constant_(self.phone_accuracy.bias, 1.0)

    def _word_valid_mask(self, batch_size, word_count, timesplit, device):
        mask = torch.zeros((batch_size, word_count), device=device, dtype=torch.bool)
        for batch_index in range(batch_size):
            valid_count = min(word_count, len(timesplit[batch_index]))
            if valid_count:
                mask[batch_index, :valid_count] = True
        return mask

    def _word_durations(self, batch_size, word_count, timesplit, device, dtype):
        durations = torch.zeros((batch_size, word_count), device=device, dtype=dtype)
        for batch_index in range(batch_size):
            for word_index, (start, end) in enumerate(timesplit[batch_index][:word_count]):
                durations[batch_index, word_index] = max(0.0, float(end - start) / 16000.0)
        return durations

    def _semantic_value(self, semantic_features, name, default):
        if semantic_features is None:
            return default
        value = semantic_features.get(name, default)
        return default if value is None else value

    def _build_v2_inputs(
        self,
        semantic_features,
        batch_size,
        word_count,
        device,
        dtype,
        clip_text_embedding=None,
        clip_image_embedding=None,
        visual_mask=None,
        asr_word_probability=None,
        asr_confidence_mask=None,
        alignment_confidence_target=None,
        alignment_confidence_mask=None,
    ):
        clip_text_embedding = self._semantic_value(
            semantic_features,
            "clip_text_embedding",
            clip_text_embedding,
        )
        clip_image_embedding = self._semantic_value(
            semantic_features,
            "clip_image_embedding",
            clip_image_embedding,
        )
        visual_mask = self._semantic_value(semantic_features, "visual_available", visual_mask)
        has_clip_embeddings = self._semantic_value(
            semantic_features,
            "has_clip_embeddings",
            None,
        )
        asr_word_probability = self._semantic_value(
            semantic_features,
            "asr_word_probabilities",
            asr_word_probability,
        )
        asr_confidence_mask = self._semantic_value(
            semantic_features,
            "asr_confidence_mask",
            asr_confidence_mask,
        )
        alignment_confidence_target = self._semantic_value(
            semantic_features,
            "alignment_confidence_targets",
            alignment_confidence_target,
        )
        alignment_confidence_mask = self._semantic_value(
            semantic_features,
            "alignment_confidence_mask",
            alignment_confidence_mask,
        )

        if clip_text_embedding is not None:
            clip_text_embedding = clip_text_embedding.to(device=device, dtype=dtype)
        if clip_image_embedding is not None:
            clip_image_embedding = clip_image_embedding.to(device=device, dtype=dtype)

        if visual_mask is None:
            visual_mask = torch.zeros((batch_size,), device=device, dtype=torch.bool)
        else:
            visual_mask = visual_mask.to(device=device, dtype=torch.bool)
        if visual_mask.dim() == 2:
            visual_mask_words = visual_mask[:, :word_count]
        else:
            visual_mask_words = visual_mask.unsqueeze(1).expand(-1, word_count)

        if has_clip_embeddings is None:
            has_clip_embeddings = torch.ones((batch_size,), device=device, dtype=torch.bool)
            if clip_text_embedding is None or clip_image_embedding is None:
                has_clip_embeddings = torch.zeros((batch_size,), device=device, dtype=torch.bool)
        else:
            has_clip_embeddings = has_clip_embeddings.to(device=device, dtype=torch.bool)
        visual_mask_words = visual_mask_words & has_clip_embeddings.unsqueeze(1)
        if not self.enable_visual_modality:
            visual_mask_words = torch.zeros_like(visual_mask_words, dtype=torch.bool)

        if asr_word_probability is None:
            asr_word_probability = torch.zeros((batch_size, word_count), device=device, dtype=dtype)
        else:
            asr_word_probability = asr_word_probability.to(device=device, dtype=dtype)[:, :word_count]
        if asr_confidence_mask is None:
            asr_confidence_mask = torch.zeros((batch_size, word_count), device=device, dtype=torch.bool)
        else:
            asr_confidence_mask = asr_confidence_mask.to(device=device, dtype=torch.bool)[:, :word_count]
        if alignment_confidence_target is None:
            alignment_confidence_target = torch.zeros((batch_size, word_count), device=device, dtype=dtype)
        else:
            alignment_confidence_target = alignment_confidence_target.to(device=device, dtype=dtype)[:, :word_count]
        if alignment_confidence_mask is None:
            alignment_confidence_mask = torch.zeros((batch_size, word_count), device=device, dtype=torch.bool)
        else:
            alignment_confidence_mask = alignment_confidence_mask.to(device=device, dtype=torch.bool)[:, :word_count]

        return {
            "clip_text_embedding": clip_text_embedding,
            "clip_image_embedding": clip_image_embedding,
            "visual_mask_words": visual_mask_words,
            "has_clip_embeddings": has_clip_embeddings,
            "asr_word_probability": asr_word_probability,
            "asr_confidence_mask": asr_confidence_mask,
            "alignment_confidence_target": alignment_confidence_target,
            "alignment_confidence_mask": alignment_confidence_mask,
        }

    def encode_audio(self, wav):
        return self.ssl_model(wav, mask=False, features_only=True)['x']

    def forward_from_audio(
        self,
        wav_embedding_raw,
        asr_word_embed,
        gt_word_embed,
        features_p,
        features_w,
        phonevector,
        word_phone_map,
        timesplit,
        visual_word_score=None,
        semantic_features=None,
        clip_text_embedding=None,
        clip_image_embedding=None,
        visual_mask=None,
        asr_word_probability=None,
        asr_confidence_mask=None,
        alignment_confidence_target=None,
        alignment_confidence_mask=None,
    ):
        ### align word-level features to the wavform
        batch_size  = gt_word_embed.shape[0]
        wav_aligned = gt_word_embed.new_zeros(
            (gt_word_embed.shape[0], gt_word_embed.shape[1], self.ssl_features)
        )
        for b_idx in range(batch_size):
            for w_idx in range(len(timesplit[b_idx])):
                start_point = timesplit[b_idx][w_idx][0] // 320
                end_point = timesplit[b_idx][w_idx][1] // 320
                if (end_point - start_point)==0:  # avoid predict nan because of no aligned wav segment                 
                    the_word = wav_embedding_raw[b_idx, start_point:start_point+1, :]
                else:
                    the_word = wav_embedding_raw[b_idx, start_point:end_point, :]
                aligned_wav_embed = the_word.mean(dim=0)
                wav_aligned[b_idx, w_idx, :] = aligned_wav_embed


        features_w_raw = features_w
        features_w = self.w_feature_layer(features_w)
        features_p = self.p_feature_layer_1(features_p)
        features_p_align = self.p_feature_layer_align(features_p[:, :, :self.p_align_size])
        features_p_pred_gt = self.p_feature_layer_pred_gt(
            features_p[:, :, self.p_align_size:self.p_align_size + self.p_pred_size]
        )
        features_p_pred_asr = self.p_feature_layer_pred_asr(
            features_p[:, :, self.p_align_size + self.p_pred_size:]
        )
        features_p = torch.cat(
            [features_p_align, features_p_pred_gt, features_p_pred_asr],
            dim=2,
        )
        output_phone_accuracy = self.phone_accuracy(
            features_p.transpose(1, 2)
        ).transpose(1, 2).squeeze(2)

        # align phone-level features to word-level features
        features_p_aligned = gt_word_embed.new_zeros(
            (
                gt_word_embed.shape[0],
                gt_word_embed.shape[1],
                self.p_align_size + self.p_pred_size * 2,
            )
        )
        for b_idx in range(batch_size):
            for w_idx, p_list in enumerate(word_phone_map[b_idx]):
                features_p_aligned[b_idx, w_idx, :] = features_p[b_idx,p_list,:].mean(dim=0)

        features_p_aligned = self.p_feature_layer_2(features_p_aligned)
        phonevector = self.phonevector_layer(phonevector)
        word_count = gt_word_embed.shape[1]
        word_valid_mask = self._word_valid_mask(
            batch_size,
            word_count,
            timesplit,
            gt_word_embed.device,
        )
        word_durations = self._word_durations(
            batch_size,
            word_count,
            timesplit,
            gt_word_embed.device,
            gt_word_embed.dtype,
        )
        v2_inputs = self._build_v2_inputs(
            semantic_features,
            batch_size,
            word_count,
            gt_word_embed.device,
            gt_word_embed.dtype,
            clip_text_embedding=clip_text_embedding,
            clip_image_embedding=clip_image_embedding,
            visual_mask=visual_mask,
            asr_word_probability=asr_word_probability,
            asr_confidence_mask=asr_confidence_mask,
            alignment_confidence_target=alignment_confidence_target,
            alignment_confidence_mask=alignment_confidence_mask,
        )
        consistency = self.tri_modal_encoder(
            wav_aligned,
            v2_inputs["clip_text_embedding"],
            v2_inputs["clip_image_embedding"],
            v2_inputs["visual_mask_words"],
        )
        asr_target_agreement = (features_w_raw[:, :, 0] / 10.0).clamp(0.0, 1.0)
        if asr_target_agreement.shape[1] != word_count:
            asr_target_agreement = gt_word_embed.new_zeros((batch_size, word_count))
        duration_validity = (word_durations / 0.07).clamp(0.0, 1.0)
        invalid_alignment = (~v2_inputs["alignment_confidence_mask"]).to(gt_word_embed.dtype)

        acoustic_evidence = self.acoustic_evidence_encoder(
            torch.cat([wav_aligned, features_p_aligned, phonevector], dim=-1)
        )
        if v2_inputs["clip_image_embedding"] is None:
            clip_image_words = gt_word_embed.new_zeros(
                (batch_size, word_count, self.clip_projection_dim)
            )
        else:
            clip_image_words = v2_inputs["clip_image_embedding"].unsqueeze(1).expand(-1, word_count, -1)
        if v2_inputs["clip_text_embedding"] is None:
            clip_text_words = gt_word_embed.new_zeros(
                (batch_size, word_count, self.clip_projection_dim)
            )
        else:
            clip_text_words = v2_inputs["clip_text_embedding"]
        visual_evidence = self.visual_evidence_encoder(
            torch.cat(
                [
                    clip_image_words,
                    clip_text_words,
                    consistency["s_image_text"].unsqueeze(-1),
                    consistency["s_audio_image"].unsqueeze(-1),
                    consistency["tri_agreement"].unsqueeze(-1),
                    consistency["tri_disagreement"].unsqueeze(-1),
                ],
                dim=-1,
            )
        )
        asr_evidence = self.asr_evidence_encoder(
            torch.cat(
                [
                    asr_word_embed,
                    gt_word_embed,
                    features_w_raw,
                    asr_target_agreement.unsqueeze(-1),
                    v2_inputs["asr_word_probability"].unsqueeze(-1),
                ],
                dim=-1,
            )
        )
        alignment_evidence = self.alignment_evidence_encoder(
            torch.cat(
                [
                    features_p_aligned,
                    word_durations.unsqueeze(-1),
                    v2_inputs["alignment_confidence_target"].unsqueeze(-1),
                    invalid_alignment.unsqueeze(-1),
                ],
                dim=-1,
            )
        )
        evidence = torch.stack(
            [acoustic_evidence, visual_evidence, asr_evidence, alignment_evidence],
            dim=2,
        )
        confidence_raw = self.confidence_estimator(
            evidence,
            trained=self.v2_heads_trained,
        )
        modality_mask = torch.stack(
            [
                word_valid_mask,
                word_valid_mask & v2_inputs["visual_mask_words"],
                word_valid_mask,
                word_valid_mask,
            ],
            dim=-1,
        )
        if not self.enable_visual_modality:
            modality_mask[:, :, 1] = False
        gate_mask = modality_mask.clone()
        gate_mask[:, :, 0] = True
        if self.gate_mode == "acoustic_only" or not self.use_v2_evidence:
            gate_weights_tensor = evidence.new_zeros(evidence.shape[:3])
            gate_weights_tensor[:, :, 0] = 1.0
        elif self.gate_mode == "static_uniform":
            valid = gate_mask.to(dtype=evidence.dtype)
            gate_weights_tensor = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            gate_weights_tensor = self.evidence_gate(
                evidence,
                confidence_raw["stacked_confidences"],
                consistency["s_image_text"],
                consistency["s_audio_text"],
                consistency["s_audio_image"],
                consistency["tri_agreement"],
                consistency["tri_disagreement"],
                asr_target_agreement,
                modality_mask=gate_mask,
            )
        evidence_fused = (gate_weights_tensor.unsqueeze(-1) * evidence).sum(dim=2)
        fusion = torch.cat([wav_aligned, gt_word_embed, asr_word_embed, features_w, features_p_aligned, phonevector], dim=2)  
        fusion = F.pad(fusion, (0, 1), mode='constant') # expand one dimension because original feature size is a prime number
        if self.use_v2_evidence:
            fusion = fusion + self.evidence_delta(evidence_fused)

        fusion_word = self.fusion_layer_word(fusion)
        fusion_word = fusion_word.transpose(1, 2) 
        output_w_acc = self.word_acc(fusion_word)
        output_w_total = self.word_total(fusion_word)
        output_w_mdd = self.word_mdd(fusion_word)
        output_w_acc = output_w_acc.transpose(1,2).squeeze(2) 
        output_w_total = output_w_total.transpose(1,2).squeeze(2)
        output_w_mdd = output_w_mdd.transpose(1,2).squeeze(2)
        

        fusion = self.fusion_layer(fusion) 
        uttr_word = torch.mean(fusion, 1)
        wav_embedding = torch.mean(wav_embedding_raw, 1)
        uttr = torch.cat([wav_embedding, uttr_word], dim=1)
        output_A = self.output_accuracy(uttr)
        output_F = self.output_fluency(uttr)
        output_P = self.output_prosodic(uttr)
        output_T = self.output_total(uttr)
        

        return AssessmentOutputs(
            utterance_accuracy=output_A.squeeze(1),
            utterance_fluency=output_F.squeeze(1),
            utterance_prosodic=output_P.squeeze(1),
            utterance_total=output_T.squeeze(1),
            word_total=output_w_total,
            phone_accuracy=output_phone_accuracy,
            word_accuracy_aux=output_w_acc,
            word_mdd_logit=output_w_mdd,
            tri_consistency_scores={
                "image_target": consistency["s_image_text"],
                "audio_target": consistency["s_audio_text"],
                "audio_visual": consistency["s_audio_image"],
                "agreement": consistency["tri_agreement"],
                "disagreement": consistency["tri_disagreement"],
            },
            modality_confidences={
                "acoustic": confidence_raw["acoustic_confidence"],
                "visual": confidence_raw["visual_confidence"],
                "asr": confidence_raw["asr_confidence"],
                "alignment": confidence_raw["alignment_confidence"],
            },
            gate_weights=gate_weight_dict(gate_weights_tensor),
            target_acoustic_match=consistency["s_audio_text"],
            audio_semantic=consistency["audio_semantic"],
            confidence_raw=confidence_raw,
            semantic_feature_mask=word_valid_mask,
        )

    def forward(
        self,
        wav,
        asr_word_embed,
        gt_word_embed,
        features_p,
        features_w,
        phonevector,
        word_phone_map,
        timesplit,
        visual_word_score=None,
        semantic_features=None,
        clip_text_embedding=None,
        clip_image_embedding=None,
        visual_mask=None,
        asr_word_probability=None,
        asr_confidence_mask=None,
        alignment_confidence_target=None,
        alignment_confidence_mask=None,
    ):
        wav_embedding_raw = self.encode_audio(wav)
        return self.forward_from_audio(
            wav_embedding_raw,
            asr_word_embed,
            gt_word_embed,
            features_p,
            features_w,
            phonevector,
            word_phone_map,
            timesplit,
            visual_word_score=visual_word_score,
            semantic_features=semantic_features,
            clip_text_embedding=clip_text_embedding,
            clip_image_embedding=clip_image_embedding,
            visual_mask=visual_mask,
            asr_word_probability=asr_word_probability,
            asr_confidence_mask=asr_confidence_mask,
            alignment_confidence_target=alignment_confidence_target,
            alignment_confidence_mask=alignment_confidence_mask,
        )

    def legacy_full_forward_competitor_score(
        self,
        wav_embedding_raw,
        asr_word_embed,
        gt_word_embed,
        features_p,
        features_w,
        phonevector,
        word_phone_map,
        timesplit,
        visual_word_score,
        competitor_batch,
        chunk_size=16,
    ):
        owners = competitor_batch['owners']
        target_indices = competitor_batch['target_indices']
        scores = []
        for chunk_start in range(0, owners.shape[0], chunk_size):
            chunk_end = min(chunk_start + chunk_size, owners.shape[0])
            chunk_owners = owners[chunk_start:chunk_end]
            chunk_target_indices = target_indices[chunk_start:chunk_end]
            chunk_rows = torch.arange(
                chunk_end - chunk_start,
                device=owners.device,
            )
            candidate_gt_embed = gt_word_embed.index_select(0, chunk_owners).clone()
            candidate_features_w = features_w.index_select(0, chunk_owners).clone()
            candidate_phonevector = phonevector.index_select(0, chunk_owners).clone()
            candidate_visual_score = visual_word_score.index_select(0, chunk_owners).clone()

            candidate_gt_embed[chunk_rows, chunk_target_indices] = competitor_batch[
                'word_embed'
            ][chunk_start:chunk_end]
            candidate_features_w[chunk_rows, chunk_target_indices] = competitor_batch[
                'features_w'
            ][chunk_start:chunk_end]
            candidate_phonevector[chunk_rows, chunk_target_indices] = competitor_batch[
                'phonevector'
            ][chunk_start:chunk_end]
            candidate_visual_score[chunk_rows, chunk_target_indices] = competitor_batch[
                'visual_word_score'
            ][chunk_start:chunk_end]

            owner_list = chunk_owners.detach().cpu().tolist()
            candidate_outputs = self.forward_from_audio(
                wav_embedding_raw.index_select(0, chunk_owners),
                asr_word_embed.index_select(0, chunk_owners),
                candidate_gt_embed,
                features_p.index_select(0, chunk_owners).clone(),
                candidate_features_w,
                candidate_phonevector,
                [word_phone_map[owner] for owner in owner_list],
                [timesplit[owner] for owner in owner_list],
                visual_word_score=candidate_visual_score,
            )
            scores.append(
                candidate_outputs.word_accuracy_aux[chunk_rows, chunk_target_indices]
            )

        if not scores:
            return gt_word_embed.new_empty((0,))
        return torch.cat(scores)

    def score_competitors(self, *args, **kwargs):
        return self.legacy_full_forward_competitor_score(*args, **kwargs)

    def semantic_cosine_competitor_score(
        self,
        audio_semantic,
        competitor_batch,
    ):
        return semantic_competitor_scores(
            audio_semantic,
            competitor_batch["owners"],
            competitor_batch["target_indices"],
            competitor_batch["clip_text_embedding"],
        )
    


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', default='./speechocean762/wav',  type=str, help='Path to root data directory')
    parser.add_argument('--txtfiledir', default='./speechocean762',  type=str, help='Path to training txt directory')
    parser.add_argument(
        '--train-manifest',
        default='',
        help='Optional JSONL training manifest produced by prepare_flickr8k_xfyun.py.',
    )
    parser.add_argument(
        '--valid-manifest',
        default='',
        help='Optional JSONL validation manifest. If omitted, train-manifest is split by image_id.',
    )
    parser.add_argument('--feature-root', default='./feature_base')
    parser.add_argument('--fairseq_base_model', default='./fairseq_hubert/hubert_base_ls960.pt', type=str, help='Path to pretrained fairseq base model')
    parser.add_argument('--finetune_from_checkpoint', type=str, required=False, help='Path to the checkpoint to finetune from')
    parser.add_argument('--outdir', type=str, required=False, default='model_assessment', help='Output directory for trained checkpoints')
    parser.add_argument(
        '--visual-word-score-dir',
        default='',
        help='Optional directory of per-word CLIP cosine score .pt files.',
    )
    parser.add_argument(
        '--mdd-threshold',
        type=float,
        default=8.0,
        help='Weak-label threshold: word_mdd=1 when word accuracy is below this value.',
    )
    parser.add_argument(
        '--mdd-loss-weight',
        type=float,
        default=0.3,
        help='Weight applied to the weak-label MDD BCE loss.',
    )
    parser.add_argument(
        '--mdd-pos-weight',
        type=float,
        default=None,
        help='Optional BCE positive-class weight.',
    )
    parser.add_argument(
        '--competitor-feature-dir',
        default='./feature_base/competitors',
        help='Directory containing compact ASR/dictionary competitor feature files.',
    )
    parser.add_argument('--disable-contrastive', action='store_true')
    parser.add_argument('--contrast-margin', type=float, default=0.1)
    parser.add_argument('--contrast-loss-weight', type=float, default=0.1)
    parser.add_argument('--contrast-good-threshold', type=float, default=8.0)
    parser.add_argument('--contrast-bad-threshold', type=float, default=6.0)
    parser.add_argument(
        '--contrastive-scoring',
        choices=('semantic_cosine', 'legacy_full_forward'),
        default='semantic_cosine',
    )
    parser.add_argument('--semantic-feature-dir', default='')
    parser.add_argument('--clip-projection-dim', type=int, default=512)
    parser.add_argument('--tri-temperature', type=float, default=0.07)
    parser.add_argument('--tri-loss-weight', type=float, default=0.1)
    parser.add_argument('--confidence-loss-weight', type=float, default=0.1)
    parser.add_argument('--gate-regularization-weight', type=float, default=0.01)
    parser.add_argument('--gate-temperature', type=float, default=1.0)
    parser.add_argument('--modality-dropout', type=float, default=0.15)
    parser.add_argument('--phone-loss-weight', type=float, default=1.0)
    parser.add_argument('--disable-v2-evidence', action='store_true')
    parser.add_argument('--disable-visual-modality', action='store_true')
    parser.add_argument(
        '--gate-mode',
        choices=('dynamic', 'static_uniform', 'acoustic_only'),
        default='dynamic',
    )
    parser.add_argument('--experiment-name', default='')
    parser.add_argument('--epochs', type=int, default=9)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--patience', type=int, default=2)
    parser.add_argument(
        '--amp',
        action='store_true',
        help='Use CUDA automatic mixed precision during training to reduce HuBERT activation memory.',
    )
    parser.add_argument(
        '--dry-run-batches',
        type=int,
        default=0,
        help='Run this many training batches, including backward/optimizer step, then exit without saving.',
    )

    args = parser.parse_args()
    if not args.visual_word_score_dir:
        print(
            "WARNING: --visual-word-score-dir was not provided; "
            "the visual branch will receive zeros and cannot learn image support."
        )
    use_contrastive = not args.disable_contrastive
    if use_contrastive and not os.path.isdir(args.competitor_feature_dir):
        raise FileNotFoundError(
            "Contrastive training is enabled but competitor features are missing: "
            f"{args.competitor_feature_dir}. Run get_training_features.py first."
        )

    cp_path = args.fairseq_base_model
    datadir = args.datadir
    ckptdir = args.outdir
    txtfiledir = args.txtfiledir
    my_checkpoint_dir = args.finetune_from_checkpoint

    os.makedirs(os.path.join(ckptdir, 'PRO'), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE: ' + str(device))

    wavdir = os.path.join(datadir, '')
    training_source = (
        args.train_manifest
        if args.train_manifest
        else os.path.join(txtfiledir, 'speechocean762_train.txt')
    )
    input_list = load_training_manifest(training_source)
    random.shuffle(input_list)

    if args.valid_manifest:
        trainlist = input_list
        validlist = load_training_manifest(args.valid_manifest)
    else:
        trainlist, validlist = split_train_valid(input_list)

    SSL_OUT_DIM = 768
    TEXT_OUT_DIM = 768

    model, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([cp_path])
    ssl_model = model[0]
    trainset = MyDataset(
        wavdir,
        trainlist,
        visual_word_score_dir=args.visual_word_score_dir or None,
        semantic_feature_dir=args.semantic_feature_dir or None,
        competitor_feature_dir=args.competitor_feature_dir if use_contrastive else None,
        feature_root=args.feature_root,
    )
    trainloader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=trainset.collate_fn,
    )
    validset = MyDataset(
        wavdir,
        validlist,
        visual_word_score_dir=args.visual_word_score_dir or None,
        semantic_feature_dir=args.semantic_feature_dir or None,
        competitor_feature_dir=args.competitor_feature_dir if use_contrastive else None,
        feature_root=args.feature_root,
    )
    validloader = DataLoader(
        validset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=validset.collate_fn,
    )

    net = PronunciationPredictor(
        ssl_model,
        SSL_OUT_DIM,
        TEXT_OUT_DIM,
        clip_projection_dim=args.clip_projection_dim,
        gate_temperature=args.gate_temperature,
        modality_dropout=args.modality_dropout,
        use_v2_evidence=not args.disable_v2_evidence,
        enable_visual_modality=not args.disable_visual_modality,
        gate_mode=args.gate_mode,
    )
    net = net.to(device)

    if my_checkpoint_dir != None:  
        load_report = load_assessment_checkpoint(
            net,
            os.path.join(my_checkpoint_dir, 'PRO', 'best'),
            map_location=device,
        )
        print('CHECKPOINT LOAD REPORT:', load_report)

    criterion = nn.MSELoss() 
    optimizer = optim.SGD(net.parameters(), lr=0.00005, momentum=0.7)
    use_amp = bool(args.amp and device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print('AMP:', use_amp)
    if args.mdd_pos_weight is None:
        all_word_scores = [
            score
            for values in trainset.w_acc_lookup.values()
            for score in values
        ]
        num_mdd = sum(score < args.mdd_threshold for score in all_word_scores)
        num_non_mdd = len(all_word_scores) - num_mdd
        mdd_pos_weight = num_non_mdd / max(1, num_mdd)
    else:
        mdd_pos_weight = args.mdd_pos_weight
    print('MDD POS WEIGHT:', mdd_pos_weight)

    PREV_VAL_LOSS=9999999999
    orig_patience=args.patience
    patience=orig_patience
    
    for epoch in range(1, args.epochs + 1):
        STEPS=0
        net.train()
        running_loss = 0.0

        for i, data in enumerate(tqdm(trainloader), 0):
            if data is None:
                continue

            wav, s_A, _, s_F, s_P, s_T, w_s_acc, w_s_total, p_s_accuracy, p_s_mask, timesplit, asr_word_embed, gt_word_embed, features_w, features_p, phonevector, word_phone_map, num_w, _, wavname, visual_word_score, competitor_batch, semantic_batch = data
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
            features_w =  features_w.to(device)
            features_p =  features_p.to(device)
            phonevector = phonevector.to(device)
            visual_word_score = visual_word_score.to(device)
            competitor_batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in competitor_batch.items()
            }
            semantic_batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in semantic_batch.items()
            }

            wav_input = wav.squeeze(1)  
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                wav_embedding_raw = net.encode_audio(wav_input)
                outputs = net.forward_from_audio(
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
            if outputs.word_accuracy_aux.shape[1]!=w_s_acc.shape[1]:
                continue
            word_counts = torch.as_tensor(num_w, device=device, dtype=torch.long)
            word_mask = (
                torch.arange(outputs.word_total.shape[1], device=device).unsqueeze(0)
                < word_counts.unsqueeze(1)
            )
            loss_A = criterion(outputs.utterance_accuracy, s_A)
            loss_F = criterion(outputs.utterance_fluency, s_F)
            loss_P = criterion(outputs.utterance_prosodic, s_P)
            loss_T = criterion(outputs.utterance_total, s_T)
            loss_wa = masked_regression_loss(
                outputs.word_accuracy_aux,
                w_s_acc,
                word_mask,
            )
            loss_wt = masked_regression_loss(outputs.word_total, w_s_total, word_mask)
            loss_phone = masked_regression_loss(
                outputs.phone_accuracy,
                p_s_accuracy,
                p_s_mask,
            )
            loss_mdd = masked_mdd_loss(
                outputs.word_mdd_logit,
                w_s_acc,
                num_w,
                threshold=args.mdd_threshold,
                pos_weight=mdd_pos_weight,
            )
            if use_contrastive:
                if (
                    args.contrastive_scoring == 'semantic_cosine'
                    and competitor_batch['clip_text_embedding'].numel() > 0
                    and competitor_batch['clip_text_embedding'].shape[1] == net.clip_projection_dim
                    and torch.count_nonzero(competitor_batch['clip_text_embedding']).item() > 0
                ):
                    competitor_scores = net.semantic_cosine_competitor_score(
                        outputs.audio_semantic,
                        competitor_batch,
                    )
                    loss_contrast = semantic_candidate_contrastive_loss(
                        outputs.target_acoustic_match,
                        competitor_scores,
                        w_s_acc,
                        competitor_batch['owners'],
                        competitor_batch['target_indices'],
                        competitor_batch['is_asr'],
                        margin=args.contrast_margin,
                        t_good=args.contrast_good_threshold,
                        t_bad=args.contrast_bad_threshold,
                    )
                elif args.contrastive_scoring == 'legacy_full_forward':
                    competitor_scores = net.legacy_full_forward_competitor_score(
                        wav_embedding_raw,
                        asr_word_embed,
                        gt_word_embed,
                        features_p,
                        features_w,
                        phonevector,
                        word_phone_map,
                        timesplit,
                        visual_word_score,
                        competitor_batch,
                    )
                    loss_contrast = contrastive_margin_loss(
                        outputs.word_accuracy_aux,
                        competitor_scores,
                        w_s_acc,
                        competitor_batch['owners'],
                        competitor_batch['target_indices'],
                        competitor_batch['is_asr'],
                        margin=args.contrast_margin,
                        t_good=args.contrast_good_threshold,
                        t_bad=args.contrast_bad_threshold,
                    )
                else:
                    loss_contrast = outputs.word_accuracy_aux.sum() * 0.0
            else:
                loss_contrast = outputs.word_accuracy_aux.sum() * 0.0
            visual_word_mask = (
                semantic_batch['visual_available'].unsqueeze(1).expand_as(outputs.word_total)
                & semantic_batch['has_clip_embeddings'].unsqueeze(1).expand_as(outputs.word_total)
                & word_mask
            )
            if args.disable_visual_modality:
                visual_word_mask = torch.zeros_like(visual_word_mask, dtype=torch.bool)
            loss_tri = tri_modal_contrastive_loss(
                outputs.audio_semantic,
                semantic_batch['clip_text_embedding'],
                semantic_batch['clip_image_embedding'],
                visual_word_mask,
                image_ids=semantic_batch.get('image_id'),
                temperature=args.tri_temperature,
            )
            visual_pair_label = torch.ones_like(outputs.word_total)
            confidence_losses = total_confidence_loss(
                outputs.confidence_raw,
                w_s_acc,
                word_mask,
                visual_pair_label,
                visual_word_mask,
                semantic_batch['asr_word_probabilities'],
                semantic_batch['asr_confidence_mask'] & word_mask,
                semantic_batch['alignment_confidence_targets'],
                semantic_batch['alignment_confidence_mask'] & word_mask,
            )
            loss_conf = confidence_losses['total']
            if args.confidence_loss_weight != 0.0 or args.gate_regularization_weight != 0.0:
                shuffled_semantic_batch, shuffled_visual_mask = build_shuffled_visual_semantic_batch(
                    semantic_batch,
                    word_mask,
                )
                if args.disable_visual_modality:
                    shuffled_visual_mask = torch.zeros_like(shuffled_visual_mask, dtype=torch.bool)
                if shuffled_visual_mask.any():
                    shuffled_outputs = net.forward_from_audio(
                        wav_embedding_raw,
                        asr_word_embed,
                        gt_word_embed,
                        features_p,
                        features_w,
                        phonevector,
                        word_phone_map,
                        timesplit,
                        visual_word_score=visual_word_score,
                        semantic_features=shuffled_semantic_batch,
                    )
                    loss_conf = loss_conf + visual_confidence_loss(
                        shuffled_outputs.confidence_raw['visual_confidence_logit'],
                        torch.zeros_like(shuffled_outputs.word_total),
                        shuffled_visual_mask,
                    )
                    loss_gate_visual = shuffled_outputs.gate_weights['visual'].masked_select(
                        shuffled_visual_mask
                    ).mean()
                else:
                    loss_gate_visual = outputs.word_total.sum() * 0.0
            else:
                loss_gate_visual = outputs.word_total.sum() * 0.0
            loss = (
                loss_A
                + loss_F
                + loss_P
                + loss_T
                + loss_wa
                + loss_wt
                + args.phone_loss_weight * loss_phone
                + args.mdd_loss_weight * loss_mdd
                + args.contrast_loss_weight * loss_contrast
                + args.tri_loss_weight * loss_tri
                + args.confidence_loss_weight * loss_conf
                + args.gate_regularization_weight * loss_gate_visual
            )

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            STEPS += 1
            running_loss += loss.item()
            if args.dry_run_batches > 0 and STEPS >= args.dry_run_batches:
                print(
                    'DRY RUN COMPLETE: '
                    f'batches={STEPS} loss={loss.item():.6f} '
                    f'loss_tri={loss_tri.item():.6f} '
                    f'loss_conf={loss_conf.item():.6f} '
                    f'loss_contrast={loss_contrast.item():.6f}'
                )
                return

        print('EPOCH: ' + str(epoch))
        print('AVG EPOCH TRAIN LOSS: ' + str(running_loss / STEPS))


        ## validation
        VALSTEPS=0
        epoch_val_loss = 0.0
        net.eval()
        ## clear memory to avoid OOM
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.memory_allocated()
            torch.cuda.synchronize() 

        for i, data in enumerate(validloader, 0):
            if data is None:
                continue
            VALSTEPS+=1

            wav, s_A, _, s_F, s_P, s_T, w_s_acc, w_s_total, p_s_accuracy, p_s_mask, timesplit, asr_word_embed, gt_word_embed, features_w, features_p, phonevector, word_phone_map, num_w, _, _, visual_word_score, competitor_batch, semantic_batch = data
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
            features_w =  features_w.to(device)
            features_p =  features_p.to(device)
            phonevector = phonevector.to(device)
            visual_word_score = visual_word_score.to(device)
            competitor_batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in competitor_batch.items()
            }
            semantic_batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in semantic_batch.items()
            }

            wav_input = wav.squeeze(1)  

            with torch.no_grad(): 
                wav_embedding_raw = net.encode_audio(wav_input)
                outputs = net.forward_from_audio(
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
                if outputs.word_accuracy_aux.shape[1]!=w_s_acc.shape[1]:
                    continue                
                word_counts = torch.as_tensor(num_w, device=device, dtype=torch.long)
                word_mask = (
                    torch.arange(outputs.word_total.shape[1], device=device).unsqueeze(0)
                    < word_counts.unsqueeze(1)
                )
                loss_A = criterion(outputs.utterance_accuracy, s_A)
                loss_F = criterion(outputs.utterance_fluency, s_F)
                loss_P = criterion(outputs.utterance_prosodic, s_P)
                loss_T = criterion(outputs.utterance_total, s_T)
                loss_wa = masked_regression_loss(
                    outputs.word_accuracy_aux,
                    w_s_acc,
                    word_mask,
                )
                loss_wt = masked_regression_loss(
                    outputs.word_total,
                    w_s_total,
                    word_mask,
                )
                loss_phone = masked_regression_loss(
                    outputs.phone_accuracy,
                    p_s_accuracy,
                    p_s_mask,
                )
                loss_mdd = masked_mdd_loss(
                    outputs.word_mdd_logit,
                    w_s_acc,
                    num_w,
                    threshold=args.mdd_threshold,
                    pos_weight=mdd_pos_weight,
                )
                if use_contrastive:
                    if (
                        args.contrastive_scoring == 'semantic_cosine'
                        and competitor_batch['clip_text_embedding'].numel() > 0
                        and competitor_batch['clip_text_embedding'].shape[1] == net.clip_projection_dim
                        and torch.count_nonzero(competitor_batch['clip_text_embedding']).item() > 0
                    ):
                        competitor_scores = net.semantic_cosine_competitor_score(
                            outputs.audio_semantic,
                            competitor_batch,
                        )
                        loss_contrast = semantic_candidate_contrastive_loss(
                            outputs.target_acoustic_match,
                            competitor_scores,
                            w_s_acc,
                            competitor_batch['owners'],
                            competitor_batch['target_indices'],
                            competitor_batch['is_asr'],
                            margin=args.contrast_margin,
                            t_good=args.contrast_good_threshold,
                            t_bad=args.contrast_bad_threshold,
                        )
                    elif args.contrastive_scoring == 'legacy_full_forward':
                        competitor_scores = net.legacy_full_forward_competitor_score(
                            wav_embedding_raw,
                            asr_word_embed,
                            gt_word_embed,
                            features_p,
                            features_w,
                            phonevector,
                            word_phone_map,
                            timesplit,
                            visual_word_score,
                            competitor_batch,
                        )
                        loss_contrast = contrastive_margin_loss(
                            outputs.word_accuracy_aux,
                            competitor_scores,
                            w_s_acc,
                            competitor_batch['owners'],
                            competitor_batch['target_indices'],
                            competitor_batch['is_asr'],
                            margin=args.contrast_margin,
                            t_good=args.contrast_good_threshold,
                            t_bad=args.contrast_bad_threshold,
                        )
                    else:
                        loss_contrast = outputs.word_accuracy_aux.sum() * 0.0
                else:
                    loss_contrast = outputs.word_accuracy_aux.sum() * 0.0
                visual_word_mask = (
                    semantic_batch['visual_available'].unsqueeze(1).expand_as(outputs.word_total)
                    & semantic_batch['has_clip_embeddings'].unsqueeze(1).expand_as(outputs.word_total)
                    & word_mask
                )
                if args.disable_visual_modality:
                    visual_word_mask = torch.zeros_like(visual_word_mask, dtype=torch.bool)
                loss_tri = tri_modal_contrastive_loss(
                    outputs.audio_semantic,
                    semantic_batch['clip_text_embedding'],
                    semantic_batch['clip_image_embedding'],
                    visual_word_mask,
                    image_ids=semantic_batch.get('image_id'),
                    temperature=args.tri_temperature,
                )
                visual_pair_label = torch.ones_like(outputs.word_total)
                confidence_losses = total_confidence_loss(
                    outputs.confidence_raw,
                    w_s_acc,
                    word_mask,
                    visual_pair_label,
                    visual_word_mask,
                    semantic_batch['asr_word_probabilities'],
                    semantic_batch['asr_confidence_mask'] & word_mask,
                    semantic_batch['alignment_confidence_targets'],
                    semantic_batch['alignment_confidence_mask'] & word_mask,
                )
                loss_conf = confidence_losses['total']
                if args.confidence_loss_weight != 0.0 or args.gate_regularization_weight != 0.0:
                    shuffled_semantic_batch, shuffled_visual_mask = build_shuffled_visual_semantic_batch(
                        semantic_batch,
                        word_mask,
                    )
                    if args.disable_visual_modality:
                        shuffled_visual_mask = torch.zeros_like(shuffled_visual_mask, dtype=torch.bool)
                    if shuffled_visual_mask.any():
                        shuffled_outputs = net.forward_from_audio(
                            wav_embedding_raw,
                            asr_word_embed,
                            gt_word_embed,
                            features_p,
                            features_w,
                            phonevector,
                            word_phone_map,
                            timesplit,
                            visual_word_score=visual_word_score,
                            semantic_features=shuffled_semantic_batch,
                        )
                        loss_conf = loss_conf + visual_confidence_loss(
                            shuffled_outputs.confidence_raw['visual_confidence_logit'],
                            torch.zeros_like(shuffled_outputs.word_total),
                            shuffled_visual_mask,
                        )
                        loss_gate_visual = shuffled_outputs.gate_weights['visual'].masked_select(
                            shuffled_visual_mask
                        ).mean()
                    else:
                        loss_gate_visual = outputs.word_total.sum() * 0.0
                else:
                    loss_gate_visual = outputs.word_total.sum() * 0.0
                loss = (
                    loss_A
                    + loss_F
                    + loss_P
                    + loss_T
                    + loss_wa
                    + loss_wt
                    + args.phone_loss_weight * loss_phone
                    + args.mdd_loss_weight * loss_mdd
                    + args.contrast_loss_weight * loss_contrast
                    + args.tri_loss_weight * loss_tri
                    + args.confidence_loss_weight * loss_conf
                    + args.gate_regularization_weight * loss_gate_visual
                )

                epoch_val_loss += loss.item()

        avg_val_loss=epoch_val_loss/VALSTEPS    
        print('EPOCH VAL LOSS: ' + str(avg_val_loss))
        if avg_val_loss < PREV_VAL_LOSS:
            print('Loss has decreased')
            PREV_VAL_LOSS=avg_val_loss
            checkpoint_path = os.path.join(ckptdir, 'PRO', 'best')
            training_config = {
                'mdd_threshold': args.mdd_threshold,
                'mdd_loss_weight': args.mdd_loss_weight,
                'mdd_pos_weight': mdd_pos_weight,
                'phone_loss_weight': args.phone_loss_weight,
                'use_contrastive': use_contrastive,
                'contrast_margin': args.contrast_margin,
                'contrast_loss_weight': args.contrast_loss_weight,
                'contrast_good_threshold': args.contrast_good_threshold,
                'contrast_bad_threshold': args.contrast_bad_threshold,
                'contrastive_scoring': args.contrastive_scoring,
                'tri_temperature': args.tri_temperature,
                'tri_loss_weight': args.tri_loss_weight,
                'confidence_loss_weight': args.confidence_loss_weight,
                'gate_regularization_weight': args.gate_regularization_weight,
                'gate_temperature': args.gate_temperature,
                'modality_dropout': args.modality_dropout,
                'use_v2_evidence': not args.disable_v2_evidence,
                'enable_visual_modality': not args.disable_visual_modality,
                'gate_mode': args.gate_mode,
                'experiment_name': args.experiment_name,
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'num_workers': args.num_workers,
                'patience': args.patience,
                'clip_projection_dim': args.clip_projection_dim,
                'architecture_version': 2,
                'task_name': 'visual_semantic_open_pronunciation_diagnosis',
                'use_corrupted_target': False,
                'transformer_batch_first': True,
                'output_schema': 'utterance_acfpt_word_total_phone_accuracy_v2',
                'phone_label_mapping': 'xfyun_gwpp_time_overlap',
                'completeness_method': 'forced_alignment_duration_gt_0.07',
            }
            torch.save(net.state_dict(), checkpoint_path)
            with open(checkpoint_path + '.meta.json', 'w', encoding='utf-8') as metadata_file:
                json.dump(training_config, metadata_file, indent=2)
            patience = orig_patience
        else:
            patience-=1
            if patience == 0:
                print('loss has not decreased for ' + str(orig_patience) + ' epochs; early stopping at epoch ' + str(epoch))
                break
        
    print('Finished Training of Pronunciation Assessment Model')

if __name__ == '__main__':
    main()
