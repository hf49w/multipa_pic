from pathlib import Path
from typing import Iterable, List, Sequence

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
        self.model.eval()

    def build_prompts(self, words: Iterable[str]) -> List[str]:
        return [
            self.prompt_template.format(word=str(word).strip())
            for word in words
        ]

    @torch.inference_mode()
    def score_words(self, image_path: str, words: Sequence[str]) -> torch.Tensor:
        if not words:
            return torch.empty(0, dtype=torch.float32)

        image = Image.open(Path(image_path)).convert("RGB")
        prompts = self.build_prompts(words)
        image_inputs = self.processor(images=image, return_tensors="pt")
        text_inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        image_inputs = {
            key: value.to(self.device)
            for key, value in image_inputs.items()
        }
        text_inputs = {
            key: value.to(self.device)
            for key, value in text_inputs.items()
        }

        image_features = F.normalize(
            self.model.get_image_features(**image_inputs),
            dim=-1,
        )
        text_features = F.normalize(
            self.model.get_text_features(**text_inputs),
            dim=-1,
        )
        scores = image_features @ text_features.transpose(0, 1)
        return scores.squeeze(0).float().cpu()
