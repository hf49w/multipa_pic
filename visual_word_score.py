from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image


class CLIPVisualWordScorer:
    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cpu",
        prompt_template: str = "a photo of {word}",
        local_files_only: bool = True,
    ):
        if "{word}" not in prompt_template:
            raise ValueError("prompt_template must contain '{word}'")
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device(device)
        self.prompt_template = prompt_template
        self.processor = CLIPProcessor.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.model = CLIPModel.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        ).to(self.device)
        self.projection_dim = int(self.model.config.projection_dim)
        self.model.eval()

    def build_prompts(self, words: Iterable[str]) -> List[str]:
        return [
            self.prompt_template.format(word=str(word).strip())
            for word in words
        ]

    @torch.inference_mode()
    def encode_image(self, image_path: str) -> torch.Tensor:
        image = Image.open(Path(image_path)).convert("RGB")
        image_inputs = self.processor(images=image, return_tensors="pt")
        image_inputs = {
            key: value.to(self.device)
            for key, value in image_inputs.items()
        }
        return F.normalize(
            self.model.get_image_features(**image_inputs),
            dim=-1,
        ).squeeze(0).float().cpu()

    @torch.inference_mode()
    def encode_words(self, words: Sequence[str]) -> torch.Tensor:
        if not words:
            return torch.empty((0, self.projection_dim), dtype=torch.float32)
        prompts = self.build_prompts(words)
        text_inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        text_inputs = {
            key: value.to(self.device)
            for key, value in text_inputs.items()
        }
        return F.normalize(
            self.model.get_text_features(**text_inputs),
            dim=-1,
        ).float().cpu()

    @torch.inference_mode()
    def score_words(self, image_path: str, words: Sequence[str]) -> torch.Tensor:
        if not words:
            return torch.empty(0, dtype=torch.float32)

        image_features = self.encode_image(image_path).unsqueeze(0)
        text_features = self.encode_words(words)
        scores = image_features @ text_features.transpose(0, 1)
        return scores.squeeze(0).float().cpu()

    @torch.inference_mode()
    def score_words_with_embeddings(
        self,
        image_path: str,
        words: Sequence[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_embedding = self.encode_image(image_path)
        text_embeddings = self.encode_words(words)
        scores = image_embedding.unsqueeze(0) @ text_embeddings.transpose(0, 1)
        return (
            scores.squeeze(0).float().cpu(),
            image_embedding.float().cpu(),
            text_embeddings.float().cpu(),
        )
