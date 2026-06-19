from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_cosine_score(score: torch.Tensor) -> torch.Tensor:
    return (score + 1.0) * 0.5


class TriModalConsistencyEncoder(nn.Module):
    """Project word-level HuBERT features into CLIP space and score tri-modal agreement."""

    def __init__(
        self,
        audio_dim: int = 768,
        clip_dim: int = 512,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.audio_dim = int(audio_dim)
        self.clip_dim = int(clip_dim)
        self.audio_projection = nn.Sequential(
            nn.Linear(self.audio_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.clip_dim),
        )

    def forward(
        self,
        wav_aligned: torch.Tensor,
        clip_text_embedding: Optional[torch.Tensor],
        clip_image_embedding: Optional[torch.Tensor],
        visual_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size, word_count, _ = wav_aligned.shape
        device = wav_aligned.device
        dtype = wav_aligned.dtype

        audio_semantic = F.normalize(self.audio_projection(wav_aligned), dim=-1)
        if clip_text_embedding is None or clip_text_embedding.numel() == 0:
            clip_text_embedding = wav_aligned.new_zeros(
                (batch_size, word_count, self.clip_dim)
            )
            text_mask = torch.zeros((batch_size, word_count), device=device, dtype=torch.bool)
        else:
            clip_text_embedding = clip_text_embedding.to(device=device, dtype=dtype)
            text_mask = torch.ones((batch_size, word_count), device=device, dtype=torch.bool)
        if clip_image_embedding is None or clip_image_embedding.numel() == 0:
            clip_image_embedding = wav_aligned.new_zeros((batch_size, self.clip_dim))
            image_mask = torch.zeros((batch_size,), device=device, dtype=torch.bool)
        else:
            clip_image_embedding = clip_image_embedding.to(device=device, dtype=dtype)
            image_mask = torch.ones((batch_size,), device=device, dtype=torch.bool)

        if clip_text_embedding.shape[-1] != self.clip_dim:
            raise ValueError(
                f"clip_text_embedding dim {clip_text_embedding.shape[-1]} does not match "
                f"encoder clip_dim {self.clip_dim}"
            )
        if clip_image_embedding.shape[-1] != self.clip_dim:
            raise ValueError(
                f"clip_image_embedding dim {clip_image_embedding.shape[-1]} does not match "
                f"encoder clip_dim {self.clip_dim}"
            )

        clip_text_embedding = F.normalize(clip_text_embedding, dim=-1)
        clip_image_embedding = F.normalize(clip_image_embedding, dim=-1)
        image_words = clip_image_embedding.unsqueeze(1).expand(-1, word_count, -1)

        s_image_text = (image_words * clip_text_embedding).sum(dim=-1)
        s_audio_text = (audio_semantic * clip_text_embedding).sum(dim=-1)
        s_audio_image = (audio_semantic * image_words).sum(dim=-1)

        if visual_mask is None:
            valid_mask = image_mask.unsqueeze(1).expand(-1, word_count) & text_mask
        else:
            visual_mask = visual_mask.to(device=device, dtype=torch.bool)
            if visual_mask.dim() == 1:
                visual_mask = visual_mask.unsqueeze(1).expand(-1, word_count)
            valid_mask = visual_mask & image_mask.unsqueeze(1).expand(-1, word_count) & text_mask

        normalized_stack = torch.stack(
            [
                normalize_cosine_score(s_image_text),
                normalize_cosine_score(s_audio_text),
                normalize_cosine_score(s_audio_image),
            ],
            dim=-1,
        )
        raw_stack = torch.stack([s_image_text, s_audio_text, s_audio_image], dim=-1)
        tri_agreement = normalized_stack.min(dim=-1).values
        tri_disagreement = raw_stack.std(dim=-1, unbiased=False)

        zero = torch.zeros((), device=device, dtype=dtype)
        s_image_text = torch.where(valid_mask, s_image_text, zero)
        s_audio_text = torch.where(text_mask, s_audio_text, zero)
        s_audio_image = torch.where(valid_mask, s_audio_image, zero)
        tri_agreement = torch.where(valid_mask, tri_agreement, zero)
        tri_disagreement = torch.where(valid_mask, tri_disagreement, zero)

        return {
            "audio_semantic": audio_semantic,
            "s_image_text": s_image_text.clamp(-1.0, 1.0),
            "s_audio_text": s_audio_text.clamp(-1.0, 1.0),
            "s_audio_image": s_audio_image.clamp(-1.0, 1.0),
            "tri_agreement": tri_agreement.clamp(0.0, 1.0),
            "tri_disagreement": tri_disagreement,
            "valid_mask": valid_mask,
        }


def _ids_to_tensor(image_ids: Optional[Sequence[Any]], count: int, device: torch.device) -> torch.Tensor:
    if image_ids is None:
        return torch.arange(count, device=device)
    mapping: Dict[str, int] = {}
    values = []
    for item in image_ids:
        key = str(item)
        if key not in mapping:
            mapping[key] = len(mapping)
        values.append(mapping[key])
    if len(values) != count:
        raise ValueError(f"image_ids length {len(values)} does not match batch size {count}")
    return torch.tensor(values, device=device, dtype=torch.long)


def _masked_cross_entropy(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    targets = torch.arange(logits.shape[0], device=logits.device)
    masked_logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    valid_rows = allowed.sum(dim=1) > 1
    if not valid_rows.any():
        return logits.sum() * 0.0
    return F.cross_entropy(masked_logits[valid_rows], targets[valid_rows])


def symmetric_infonce_loss(
    left: torch.Tensor,
    right: torch.Tensor,
    image_ids: Optional[Sequence[Any]] = None,
    temperature: float = 0.07,
) -> torch.Tensor:
    if left.numel() == 0 or right.numel() == 0:
        return left.sum() * 0.0 + right.sum() * 0.0
    if left.shape != right.shape:
        raise ValueError(f"left and right must have the same shape, got {left.shape} and {right.shape}")
    left = F.normalize(left, dim=-1)
    right = F.normalize(right, dim=-1)
    logits = left @ right.transpose(0, 1) / temperature
    ids = _ids_to_tensor(image_ids, left.shape[0], left.device)
    same_image = ids.unsqueeze(0) == ids.unsqueeze(1)
    diagonal = torch.eye(left.shape[0], device=left.device, dtype=torch.bool)
    allowed = (~same_image) | diagonal
    return 0.5 * (
        _masked_cross_entropy(logits, allowed)
        + _masked_cross_entropy(logits.transpose(0, 1), allowed.transpose(0, 1))
    )


def tri_modal_contrastive_loss(
    audio_semantic: torch.Tensor,
    clip_text_embedding: torch.Tensor,
    clip_image_embedding: torch.Tensor,
    visual_mask: torch.Tensor,
    image_ids: Optional[Sequence[Any]] = None,
    temperature: float = 0.07,
) -> torch.Tensor:
    batch_size, word_count, clip_dim = audio_semantic.shape
    word_mask = visual_mask.to(device=audio_semantic.device, dtype=torch.bool)
    if word_mask.dim() == 1:
        word_mask = word_mask.unsqueeze(1).expand(-1, word_count)
    if not word_mask.any():
        return audio_semantic.sum() * 0.0

    flat_audio = audio_semantic[word_mask]
    flat_text = clip_text_embedding.to(audio_semantic.device, audio_semantic.dtype)[word_mask]
    flat_ids = []
    ids = list(image_ids) if image_ids is not None else list(range(batch_size))
    for batch_index in range(batch_size):
        flat_ids.extend([ids[batch_index]] * int(word_mask[batch_index].sum().item()))
    audio_text = symmetric_infonce_loss(
        flat_audio,
        flat_text,
        image_ids=flat_ids,
        temperature=temperature,
    )

    sample_audio = []
    sample_images = []
    sample_ids = []
    for batch_index in range(batch_size):
        if word_mask[batch_index].any():
            sample_audio.append(audio_semantic[batch_index][word_mask[batch_index]].mean(dim=0))
            sample_images.append(clip_image_embedding[batch_index])
            sample_ids.append(ids[batch_index])
    if len(sample_audio) < 2:
        audio_image = audio_text.sum() * 0.0
    else:
        audio_image = symmetric_infonce_loss(
            torch.stack(sample_audio),
            torch.stack(sample_images).to(audio_semantic.device, audio_semantic.dtype),
            image_ids=sample_ids,
            temperature=temperature,
        )
    return 0.5 * audio_text + 0.5 * audio_image


def semantic_candidate_contrastive_loss(
    target_match: torch.Tensor,
    competitor_match: torch.Tensor,
    word_accuracy: torch.Tensor,
    owners: torch.Tensor,
    target_indices: torch.Tensor,
    is_asr: torch.Tensor,
    margin: float = 0.1,
    t_good: float = 8.0,
    t_bad: float = 6.0,
) -> torch.Tensor:
    if competitor_match.numel() == 0:
        return target_match.sum() * 0.0
    owner_scores = target_match[owners, target_indices]
    labels = word_accuracy[owners, target_indices]
    good_mask = labels >= t_good
    reverse_mask = (labels <= t_bad) & is_asr.bool()
    losses = []
    if good_mask.any():
        losses.append(F.relu(margin - owner_scores[good_mask] + competitor_match[good_mask]))
    if reverse_mask.any():
        losses.append(F.relu(margin - competitor_match[reverse_mask] + owner_scores[reverse_mask]))
    if not losses:
        return target_match.sum() * 0.0 + competitor_match.sum() * 0.0
    return torch.cat(losses).mean()


def semantic_competitor_scores(
    audio_semantic: torch.Tensor,
    owners: torch.Tensor,
    target_indices: torch.Tensor,
    competitor_clip_text_embeddings: torch.Tensor,
) -> torch.Tensor:
    if competitor_clip_text_embeddings.numel() == 0:
        return audio_semantic.new_empty((0,))
    selected_audio = audio_semantic[owners, target_indices]
    selected_audio = F.normalize(selected_audio, dim=-1)
    competitors = F.normalize(
        competitor_clip_text_embeddings.to(selected_audio.device, selected_audio.dtype),
        dim=-1,
    )
    return (selected_audio * competitors).sum(dim=-1).clamp(-1.0, 1.0)
