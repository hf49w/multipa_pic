from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class UncertaintyAwareEvidenceGate(nn.Module):
    def __init__(
        self,
        evidence_dim: int = 120,
        context_dim: int = 6,
        gate_temperature: float = 1.0,
        modality_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.gate_temperature = float(gate_temperature)
        self.modality_dropout = float(modality_dropout)
        self.logit_net = nn.Sequential(
            nn.Linear(evidence_dim + context_dim + 1, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.logit_net[-1].weight)
        nn.init.zeros_(self.logit_net[-1].bias)

    def forward(
        self,
        evidence: torch.Tensor,
        confidence: torch.Tensor,
        s_image_text: torch.Tensor,
        s_audio_text: torch.Tensor,
        s_audio_image: torch.Tensor,
        tri_agreement: torch.Tensor,
        tri_disagreement: torch.Tensor,
        asr_target_agreement: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if evidence.dim() != 4 or evidence.shape[2] != 4:
            raise ValueError(f"evidence must have shape [B,W,4,D], got {tuple(evidence.shape)}")
        batch_size, word_count, _, _ = evidence.shape
        device = evidence.device
        dtype = evidence.dtype

        confidence = confidence.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        context = torch.stack(
            [
                (s_image_text + 1.0) * 0.5,
                (s_audio_text + 1.0) * 0.5,
                (s_audio_image + 1.0) * 0.5,
                tri_agreement,
                tri_disagreement,
                asr_target_agreement,
            ],
            dim=-1,
        ).to(device=device, dtype=dtype)
        context = context.unsqueeze(2).expand(-1, -1, 4, -1)
        gate_input = torch.cat([evidence, confidence.unsqueeze(-1), context], dim=-1)
        learned_logits = self.logit_net(gate_input).squeeze(-1)
        final_logits = learned_logits + torch.log(confidence + 1e-6)

        if modality_mask is None:
            modality_mask = torch.ones(
                (batch_size, word_count, 4),
                device=device,
                dtype=torch.bool,
            )
        else:
            modality_mask = modality_mask.to(device=device, dtype=torch.bool).clone()

        modality_mask[:, :, 0] = True
        if self.training and self.modality_dropout > 0.0:
            dropout = torch.rand(
                (batch_size, word_count, 3),
                device=device,
            ) < self.modality_dropout
            modality_mask[:, :, 1:] = modality_mask[:, :, 1:] & ~dropout
            modality_mask[:, :, 0] = True

        final_logits = final_logits.masked_fill(
            ~modality_mask,
            torch.finfo(dtype).min,
        )
        weights = torch.softmax(final_logits / self.gate_temperature, dim=-1)
        weights = weights.masked_fill(~modality_mask, 0.0)
        normalizer = weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return weights / normalizer


def gate_weight_dict(weights: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {
        "acoustic": weights[..., 0],
        "visual": weights[..., 1],
        "asr": weights[..., 2],
        "alignment": weights[..., 3],
    }


def gate_entropy(weights: torch.Tensor, modality_mask: torch.Tensor) -> torch.Tensor:
    valid_weights = weights.clamp_min(1e-12)
    entropy = -(valid_weights * valid_weights.log()).sum(dim=-1)
    valid_count = modality_mask.to(weights.device, dtype=weights.dtype).sum(dim=-1).clamp_min(1.0)
    return entropy / valid_count.log().clamp_min(1e-12)
