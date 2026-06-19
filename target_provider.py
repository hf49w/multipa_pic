from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional

import torch


class IntendedTranscriptProvider:
    def generate(self, audio_path: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        raise NotImplementedError


def _load_module(script_path: Path, repo_root: Path) -> ModuleType:
    import sys

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    spec = importlib.util.spec_from_file_location("multipa_target_provider_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import multimodal transcript script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MultimodalWhisperTargetProvider(IntendedTranscriptProvider):
    def __init__(
        self,
        repo_root: str,
        transcribe_script: str,
        checkpoint_path: str,
        whisper_model: str,
        clip_model_name: str,
        device: str = "cpu",
    ) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.transcribe_script = Path(transcribe_script).expanduser().resolve()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.whisper_model = Path(whisper_model).expanduser().resolve()
        self.clip_model_name = Path(clip_model_name).expanduser().resolve()
        self.device = torch.device(device)

        module = _load_module(self.transcribe_script, self.repo_root)
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        config = checkpoint.get("train_config")
        if not isinstance(config, dict):
            raise ValueError(f"Checkpoint has no train_config: {self.checkpoint_path}")
        self.config = config
        self.model = module.rebuild_model(
            checkpoint,
            device=self.device,
            whisper_model=str(self.whisper_model),
            clip_model_name=str(self.clip_model_name),
        )

    @torch.inference_mode()
    def generate(self, audio_path: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        options: Dict[str, Any] = {
            "language": "en",
            "task": "transcribe",
            "fp16": self.device.type == "cuda",
            "verbose": None,
        }
        if image_path:
            options["image"] = str(image_path)
        result = self.model.transcribe(str(audio_path), **options)
        return {
            "text": str(result.get("text", "")).strip(),
            "confidence": result.get("confidence"),
            "metadata": {
                "provider": "multimodal_whisper",
                "visual_fuser": self.config.get("visual_fuser"),
                "checkpoint_path": str(self.checkpoint_path),
            },
        }


class GroundTruthTargetProvider(IntendedTranscriptProvider):
    def __init__(self, manifest_path: str, key_field: str = "key") -> None:
        self.key_field = key_field
        self.rows: Dict[str, Dict[str, Any]] = {}
        with open(manifest_path, "r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = str(row.get(key_field) or Path(str(row.get("wav_path", ""))).stem)
                self.rows[key] = row

    def generate(self, audio_path: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        key = Path(audio_path).stem
        row = self.rows[key]
        words = row.get("words") or []
        if words:
            text = " ".join(str(word.get("text", "")) for word in words).strip()
        else:
            text = str(row.get("text", "")).strip()
        return {
            "text": text,
            "confidence": 1.0,
            "metadata": {"provider": "ground_truth", "key": key},
        }


class TextTargetProvider(IntendedTranscriptProvider):
    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, audio_path: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        return {
            "text": self.text,
            "confidence": 1.0,
            "metadata": {"provider": "text"},
        }
