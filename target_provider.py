from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional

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


def _resolve_under_repo(path_value: str, repo_root: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (repo_root / path).resolve()


def _check_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _check_path_like_model(path_value: str, label: str) -> None:
    path = Path(path_value).expanduser()
    looks_like_path = path.is_absolute() or path_value.startswith(".") or "\\" in path_value
    if looks_like_path and not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


class A1Beam20PostRescoreTargetProvider(IntendedTranscriptProvider):
    """A1 beam20 decode + A1/A5 post-rescore intended transcript provider.

    The provider wraps the external custom-whisper pipeline without making it a
    permanent assessment-model dependency. A1 generates candidates; A1/A5 and
    CLIP only rescore/rerank those candidates.
    """

    def __init__(
        self,
        pipeline_repo: str,
        a1_checkpoint: str,
        a5_checkpoint: str,
        clip_model_name: str,
        output_dir: str,
        base_whisper_model: Optional[str] = None,
        blip2_model_name: Optional[str] = None,
        python_executable: Optional[str] = None,
        device: str = "cuda",
        cuda_visible_devices: Optional[str] = None,
        beam_size: int = 20,
        n_best: int = 20,
        candidate_batch_size: int = 4,
        log_every: int = 20,
        no_download: bool = True,
    ) -> None:
        self.pipeline_repo = Path(pipeline_repo).expanduser().resolve()
        self.a1_checkpoint = _resolve_under_repo(a1_checkpoint, self.pipeline_repo)
        self.a5_checkpoint = _resolve_under_repo(a5_checkpoint, self.pipeline_repo)
        self.clip_model_name = str(Path(clip_model_name).expanduser())
        self.base_whisper_model = str(Path(base_whisper_model).expanduser()) if base_whisper_model else None
        self.blip2_model_name = str(Path(blip2_model_name).expanduser()) if blip2_model_name else None
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.python_executable = python_executable or sys.executable
        self.device = device
        self.cuda_visible_devices = cuda_visible_devices
        self.beam_size = beam_size
        self.n_best = n_best
        self.candidate_batch_size = candidate_batch_size
        self.log_every = log_every
        self.no_download = no_download

        self.dump_script = self.pipeline_repo / "scripts" / "dump_nbest_candidates.py"
        self.rescore_script = self.pipeline_repo / "scripts" / "rescore_nbest_with_models.py"
        self.rerank_script = self.pipeline_repo / "scripts" / "rerank_nbest_candidates.py"

    def validate_assets(self) -> None:
        if not self.pipeline_repo.is_dir():
            raise FileNotFoundError(f"A1 pipeline repo not found: {self.pipeline_repo}")
        _check_file(self.dump_script, "A1 n-best dump script")
        _check_file(self.rescore_script, "A1/A5 rescore script")
        _check_file(self.rerank_script, "A1 rerank script")
        _check_file(self.a1_checkpoint, "A1 checkpoint")
        _check_file(self.a5_checkpoint, "A5 checkpoint")
        _check_path_like_model(self.clip_model_name, "CLIP model")
        if self.base_whisper_model:
            _check_path_like_model(self.base_whisper_model, "Base Whisper model")
        if self.blip2_model_name:
            _check_path_like_model(self.blip2_model_name, "BLIP2 model")
        python_path = Path(self.python_executable).expanduser()
        if (python_path.is_absolute() or os.sep in self.python_executable) and not python_path.exists():
            raise FileNotFoundError(f"Pipeline python executable not found: {python_path}")

    def _run(self, command: List[str], env: Dict[str, str]) -> float:
        started = time.perf_counter()
        subprocess.run(
            command,
            cwd=str(self.pipeline_repo),
            env=env,
            check=True,
        )
        return time.perf_counter() - started

    def _command_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        if self.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        if self.no_download:
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
        return env

    def _write_manifest(self, manifest_path: Path, audio_path: str, image_path: str) -> str:
        sample_id = Path(audio_path).stem
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "sample_id": sample_id,
            "key": sample_id,
            "wav_path": str(Path(audio_path).expanduser().resolve()),
            "audio_path": str(Path(audio_path).expanduser().resolve()),
            "image_path": str(Path(image_path).expanduser().resolve()),
            "reference": "",
        }
        manifest_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        return sample_id

    def generate(self, audio_path: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        if not image_path:
            raise ValueError("A1 beam20 post-rescore provider requires image_path.")
        self.validate_assets()

        run_dir = self.output_dir / Path(audio_path).stem
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "infer_manifest.jsonl"
        sample_id = self._write_manifest(manifest_path, audio_path, image_path)
        nbest_path = run_dir / "a1_beam20_nbest.jsonl"
        rescored_path = run_dir / "a1_beam20_A1_A5_rescored.jsonl"
        final_dir = run_dir / "final_rerank"
        final_path = final_dir / "predictions_best.jsonl"

        command_history: List[Dict[str, Any]] = []
        env = self._command_env()
        py = str(Path(self.python_executable).expanduser())

        dump_command = [
            py,
            str(self.dump_script),
            "--checkpoint-path",
            str(self.a1_checkpoint),
            "--manifest-path",
            str(manifest_path),
            "--output-jsonl",
            str(nbest_path),
            "--beam-size",
            str(self.beam_size),
            "--n-best",
            str(self.n_best),
            "--device",
            self.device,
            "--log-every",
            str(self.log_every),
        ]
        if self.clip_model_name:
            dump_command.extend(["--visual-model-name", self.clip_model_name])
        if self.base_whisper_model:
            dump_command.extend(["--base-whisper-model", self.base_whisper_model])
        if self.blip2_model_name:
            dump_command.extend(["--blip2-model-name", self.blip2_model_name])
        if self.no_download:
            dump_command.append("--no-download")
        command_history.append(
            {"stage": "dump_nbest", "command": dump_command, "elapsed_seconds": self._run(dump_command, env)}
        )

        rescore_command = [
            py,
            str(self.rescore_script),
            "--input-jsonl",
            str(nbest_path),
            "--output-jsonl",
            str(rescored_path),
            "--checkpoint",
            f"A1={self.a1_checkpoint}",
            "--checkpoint",
            f"A5={self.a5_checkpoint}",
            "--visual-model-name",
            self.clip_model_name,
            "--device",
            self.device,
            "--candidate-batch-size",
            str(self.candidate_batch_size),
            "--resume-output",
            "--log-every",
            str(self.log_every),
        ]
        if self.base_whisper_model:
            rescore_command.extend(["--base-whisper-model", self.base_whisper_model])
        if self.blip2_model_name:
            rescore_command.extend(["--blip2-model-name", self.blip2_model_name])
        if self.no_download:
            rescore_command.append("--no-download")
        command_history.append(
            {"stage": "rescore", "command": rescore_command, "elapsed_seconds": self._run(rescore_command, env)}
        )

        rerank_command = [
            py,
            str(self.rerank_script),
            "--input-jsonl",
            str(rescored_path),
            "--output-dir",
            str(final_dir),
            "--clip-model-name",
            self.clip_model_name,
            "--device",
            self.device,
            "--a-values",
            "0.5",
            "--b-values",
            "0.01",
            "--c-values",
            "1.0",
            "--d-values",
            "0",
            "--extra-score-fields",
            "A1_logprob,A5_logprob",
            "--extra-score-weight-specs",
            "A1_logprob=0.5,A5_logprob=0.05",
            "--log-every",
            str(self.log_every),
        ]
        if self.no_download:
            rerank_command.append("--no-download")
        command_history.append(
            {"stage": "rerank", "command": rerank_command, "elapsed_seconds": self._run(rerank_command, env)}
        )

        if not final_path.is_file():
            raise FileNotFoundError(f"A1 rerank output not found: {final_path}")
        selected: Optional[Dict[str, Any]] = None
        with final_path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if selected is None or str(row.get("sample_id", "")) == sample_id:
                    selected = row
                if str(row.get("sample_id", "")) == sample_id:
                    break
        if selected is None:
            raise ValueError(f"A1 rerank output is empty: {final_path}")

        return {
            "text": str(selected.get("prediction", "")).strip(),
            "confidence": selected.get("confidence"),
            "metadata": {
                "provider": "a1_beam20_post_rescore",
                "sample_id": sample_id,
                "pipeline_repo": str(self.pipeline_repo),
                "a1_checkpoint": str(self.a1_checkpoint),
                "a5_checkpoint": str(self.a5_checkpoint),
                "clip_model_name": self.clip_model_name,
                "base_whisper_model": self.base_whisper_model,
                "blip2_model_name": self.blip2_model_name,
                "output_dir": str(run_dir),
                "final_predictions": str(final_path),
                "score_weights": {
                    "asr_mean_logprob": 0.5,
                    "clip_zscore": 0.01,
                    "mbr_score": 1.0,
                    "A1_logprob": 0.5,
                    "A5_logprob": 0.05,
                    "A0_logprob": 0.0,
                    "A2_logprob": 0.0,
                    "length_score": 0.0,
                },
                "commands": command_history,
                "selected_row": selected,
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
