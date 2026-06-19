from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


MODALITY_NAMES = ("acoustic", "visual", "asr", "alignment")


def normalize_confidence(confidence: torch.Tensor) -> torch.Tensor:
    if confidence.numel() == 0:
        return confidence
    return confidence.clamp(0.0, 1.0)


def acoustic_confidence_from_log_variance(log_variance: torch.Tensor) -> torch.Tensor:
    raw = torch.exp(-torch.clamp(log_variance, -5.0, 5.0))
    return (raw / torch.exp(torch.tensor(5.0, device=raw.device, dtype=raw.dtype))).clamp(0.0, 1.0)


class EvidenceConfidenceEstimator(nn.Module):
    def __init__(self, evidence_dim: int = 120) -> None:
        super().__init__()
        self.acoustic_head = nn.Linear(evidence_dim, 2)
        self.visual_head = nn.Linear(evidence_dim, 1)
        self.asr_head = nn.Linear(evidence_dim, 1)
        self.alignment_head = nn.Linear(evidence_dim, 1)

        for module in (
            self.acoustic_head,
            self.visual_head,
            self.asr_head,
            self.alignment_head,
        ):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, evidence: torch.Tensor, trained: bool = True) -> Dict[str, torch.Tensor]:
        acoustic_raw = self.acoustic_head(evidence[:, :, 0, :])
        acoustic_score = acoustic_raw[..., 0]
        acoustic_log_variance = acoustic_raw[..., 1]
        visual_logit = self.visual_head(evidence[:, :, 1, :]).squeeze(-1)
        asr_confidence = torch.sigmoid(self.asr_head(evidence[:, :, 2, :]).squeeze(-1))
        alignment_confidence = torch.sigmoid(
            self.alignment_head(evidence[:, :, 3, :]).squeeze(-1)
        )
        acoustic_confidence = acoustic_confidence_from_log_variance(acoustic_log_variance)
        visual_confidence = torch.sigmoid(visual_logit)

        if not trained:
            zero = acoustic_score.new_zeros(acoustic_score.shape)
            acoustic_confidence = zero
            visual_confidence = zero
            asr_confidence = zero
            alignment_confidence = zero

        stacked = torch.stack(
            [
                normalize_confidence(acoustic_confidence),
                normalize_confidence(visual_confidence),
                normalize_confidence(asr_confidence),
                normalize_confidence(alignment_confidence),
            ],
            dim=-1,
        )
        return {
            "acoustic_score": acoustic_score,
            "acoustic_log_variance": acoustic_log_variance,
            "visual_confidence_logit": visual_logit,
            "asr_confidence": normalize_confidence(asr_confidence),
            "alignment_confidence": normalize_confidence(alignment_confidence),
            "acoustic_confidence": normalize_confidence(acoustic_confidence),
            "visual_confidence": normalize_confidence(visual_confidence),
            "stacked_confidences": stacked,
        }


def _masked_mean(loss: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return loss.mean()
    mask = mask.to(device=loss.device, dtype=torch.bool)
    if not mask.any():
        return loss.sum() * 0.0
    return loss.masked_select(mask).mean()


def heteroscedastic_acoustic_loss(
    prediction: torch.Tensor,
    log_variance: torch.Tensor,
    word_accuracy: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    loss = torch.exp(-log_variance) * (prediction - word_accuracy) ** 2 + log_variance
    return _masked_mean(loss, mask)


def visual_confidence_loss(
    visual_confidence_logit: torch.Tensor,
    visual_pair_label: torch.Tensor,
    visual_mask: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(
        visual_confidence_logit,
        visual_pair_label.to(visual_confidence_logit.device, visual_confidence_logit.dtype),
        reduction="none",
    )
    return _masked_mean(loss, visual_mask)


def asr_confidence_loss(
    predicted_confidence: torch.Tensor,
    whisper_word_probability: torch.Tensor,
    asr_confidence_mask: torch.Tensor,
) -> torch.Tensor:
    loss = F.smooth_l1_loss(
        predicted_confidence,
        whisper_word_probability.to(predicted_confidence.device, predicted_confidence.dtype),
        reduction="none",
    )
    return _masked_mean(loss, asr_confidence_mask)


def alignment_confidence_loss(
    predicted_confidence: torch.Tensor,
    alignment_target: torch.Tensor,
    alignment_confidence_mask: torch.Tensor,
) -> torch.Tensor:
    loss = F.smooth_l1_loss(
        predicted_confidence,
        alignment_target.to(predicted_confidence.device, predicted_confidence.dtype),
        reduction="none",
    )
    return _masked_mean(loss, alignment_confidence_mask)


def total_confidence_loss(
    confidence_outputs: Dict[str, torch.Tensor],
    word_accuracy: torch.Tensor,
    word_mask: torch.Tensor,
    visual_pair_label: torch.Tensor,
    visual_mask: torch.Tensor,
    whisper_word_probability: torch.Tensor,
    asr_confidence_mask: torch.Tensor,
    alignment_target: torch.Tensor,
    alignment_confidence_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    losses = {
        "acoustic": heteroscedastic_acoustic_loss(
            confidence_outputs["acoustic_score"],
            confidence_outputs["acoustic_log_variance"],
            word_accuracy,
            word_mask,
        ),
        "visual": visual_confidence_loss(
            confidence_outputs["visual_confidence_logit"],
            visual_pair_label,
            visual_mask,
        ),
        "asr": asr_confidence_loss(
            confidence_outputs["asr_confidence"],
            whisper_word_probability,
            asr_confidence_mask,
        ),
        "alignment": alignment_confidence_loss(
            confidence_outputs["alignment_confidence"],
            alignment_target,
            alignment_confidence_mask,
        ),
    }
    losses["total"] = sum(losses.values())
    return losses
