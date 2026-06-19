from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict

# Avoid touching an occupied GPU before argparse runs. CPU is the script default.
raw_device = "cpu"
for index, argument in enumerate(sys.argv):
    if argument == "--device" and index + 1 < len(sys.argv):
        raw_device = sys.argv[index + 1]
    elif argument.startswith("--device="):
        raw_device = argument.split("=", 1)[1]
if raw_device == "cpu":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
if "--offline" in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import fairseq
import torch
import torchaudio
import whisper
from fairseq.models.roberta import RobertaModel

from Charsiu import charsiu_forced_aligner
from model_assessment import PronunciationPredictor, load_assessment_checkpoint
from run_selected_multipa import (
    SAMPLE_RATE,
    SSL_OUT_DIM,
    TEXT_OUT_DIM,
    ensure_local_model_paths,
    inference_one_seg,
)
from visual_word_score import CLIPVisualWordScorer


SCRIPT_DIR = Path(__file__).resolve().parent


def require_file(raw_path: str, label: str) -> Path:
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def load_transcribe_module(script_path: Path, multimodal_repo: Path) -> ModuleType:
    if str(multimodal_repo) not in sys.path:
        sys.path.insert(0, str(multimodal_repo))
    spec = importlib.util.spec_from_file_location(
        "multipa_multimodal_transcribe",
        script_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import multimodal inference script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_target_model(args: argparse.Namespace, device: torch.device):
    multimodal_repo = Path(args.multimodal_repo).expanduser().resolve()
    transcribe_script = require_file(
        args.multimodal_transcribe_script,
        "Multimodal transcribe script",
    )
    module = load_transcribe_module(transcribe_script, multimodal_repo)
    checkpoint_path = require_file(args.multimodal_checkpoint, "Multimodal checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("train_config")
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint has no train_config: {checkpoint_path}")
    model = module.rebuild_model(
        checkpoint,
        device=device,
        whisper_model=str(require_file(args.whisper_model, "Whisper model")),
        clip_model_name=str(Path(args.clip_model).expanduser().resolve()),
    )
    return model, config


def load_assessment_runtime(
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    model_args = argparse.Namespace(
        fairseq_base_model=args.fairseq_base_model,
        fairseq_roberta=args.fairseq_roberta,
        ckptdir=args.assessment_checkpoint_dir,
        local_model_cache=args.local_model_cache,
    )
    local_paths = ensure_local_model_paths(model_args)
    word_model = RobertaModel.from_pretrained(
        local_paths["fairseq_roberta"],
        checkpoint_file="model.pt",
    )
    word_model.eval()
    word_asr = whisper.load_model(args.whisper_word_model, device=str(device))
    alignment_model = charsiu_forced_aligner(
        aligner=args.charsiu_aligner,
        device=str(device),
    )
    ssl_models, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task(
        [local_paths["fairseq_base_model"]]
    )
    assessment_model = PronunciationPredictor(
        ssl_models[0],
        SSL_OUT_DIM,
        TEXT_OUT_DIM,
    ).to(device)
    assessment_model.eval()
    assessment_load_report = load_assessment_checkpoint(
        assessment_model,
        str(Path(local_paths["ckptdir"]) / "PRO" / "best"),
        map_location=device,
    )
    return {
        "word_model": word_model,
        "word_asr": word_asr,
        "alignment_model": alignment_model,
        "assessment_model": assessment_model,
        "assessment_load_report": assessment_load_report,
        "local_paths": local_paths,
    }


def prepare_audio(audio_path: Path) -> torch.Tensor:
    wav, sample_rate = torchaudio.load(str(audio_path))
    if sample_rate != SAMPLE_RATE:
        wav = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)(wav)
    if wav.shape[0] != 1:
        wav = wav.mean(dim=0)
    wav = wav.reshape(-1).cpu()
    if wav.numel() >= SAMPLE_RATE * 15:
        raise ValueError("This target-aware smoke runner currently supports audio shorter than 15 seconds.")
    return wav


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run target-aware MultiPA with multimodal Whisper and CLIP visual word scores."
    )
    parser.add_argument("--audio-path", required=True)
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only local Hugging Face caches; avoids stale download locks.",
    )
    parser.add_argument(
        "--multimodal-repo",
        default="/mnt/d/研究生/智能体/MultiPA_prompt_whisper",
    )
    parser.add_argument(
        "--multimodal-transcribe-script",
        default=(
            "/mnt/d/研究生/智能体/MultiPA_prompt_whisper/"
            "scripts/transcribe_multimodal_checkpoint.py"
        ),
    )
    parser.add_argument(
        "--multimodal-checkpoint",
        default=(
            "/mnt/d/model_cache/custom-whisper/flickr8k_full_medium/"
            "clip__attn_prefix/best_val_loss.pt"
        ),
    )
    parser.add_argument(
        "--whisper-model",
        default="/mnt/d/研究生/模型/whisper/medium.en.pt",
    )
    parser.add_argument(
        "--clip-model",
        default="/mnt/d/model_cache/clip-vit-base-patch32",
    )
    parser.add_argument("--whisper-word-model", default="base.en")
    parser.add_argument("--charsiu-aligner", default="charsiu/en_w2v2_fc_10ms")
    parser.add_argument(
        "--clip-prompt-template",
        default="a photo of {word}",
    )
    parser.add_argument("--max-competitors-per-word", type=int, default=3)
    parser.add_argument("--num-dictionary-neighbors", type=int, default=2)
    parser.add_argument("--max-phoneme-distance", type=int, default=2)
    parser.add_argument("--diagnosis-good-threshold", type=float, default=8.0)
    parser.add_argument("--diagnosis-margin", type=float, default=1.0)
    parser.add_argument(
        "--fairseq-base-model",
        default=str(SCRIPT_DIR / "fairseq_hubert" / "hubert_base_ls960.pt"),
    )
    parser.add_argument(
        "--fairseq-roberta",
        default=str(SCRIPT_DIR / "fairseq_roberta"),
    )
    parser.add_argument(
        "--assessment-checkpoint-dir",
        default=str(SCRIPT_DIR / "model_assessment"),
    )
    parser.add_argument(
        "--local-model-cache",
        default="~/.cache/multipa_selected_models",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    audio_path = require_file(args.audio_path, "Audio")
    image_path = require_file(args.image_path, "Image")
    target_model, target_config = load_target_model(args, device)
    visual_scorer = CLIPVisualWordScorer(
        args.clip_model,
        device=str(device),
        prompt_template=args.clip_prompt_template,
    )
    runtime = load_assessment_runtime(args, device)
    wav = prepare_audio(audio_path)

    with torch.inference_mode():
        target_result = target_model.transcribe(
            str(audio_path),
            image=str(image_path),
            language="en",
            task="transcribe",
            fp16=device.type == "cuda",
            verbose=None,
        )
        intended_transcript = str(target_result.get("text", "")).strip()
        competitor_transcript = str(
            runtime["word_asr"].transcribe(wav, fp16=False)["text"]
        ).strip()
        assessment = inference_one_seg(
            intended_transcript,
            competitor_transcript,
            wav,
            runtime["alignment_model"],
            runtime["word_model"],
            runtime["assessment_model"],
            device,
            visual_word_scorer=visual_scorer,
            image_path=str(image_path),
            return_mdd=True,
            return_contrastive=True,
            max_competitors_per_word=args.max_competitors_per_word,
            num_dictionary_neighbors=args.num_dictionary_neighbors,
            max_phoneme_distance=args.max_phoneme_distance,
            diagnosis_good_threshold=args.diagnosis_good_threshold,
            diagnosis_margin=args.diagnosis_margin,
        )

    load_report = runtime["assessment_load_report"]
    warnings = []
    if not load_report["visual_branch_trained"]:
        warnings.append(
            "The assessment checkpoint predates visual_word_score training; "
            "visual scores are computed but the zero-initialized visual projection does not change ratings."
        )
    if not load_report["mdd_head_trained"]:
        warnings.append(
            "The assessment checkpoint has no trained MDD head; word_mdd_prob is the neutral 0.5 smoke-test output."
        )
    if not load_report["phone_head_trained"]:
        warnings.append(
            "The assessment checkpoint has no trained phone accuracy head; "
            "phone_accuracy is the neutral 1.0 smoke-test output."
        )
    if not load_report["contrastive_trained"]:
        warnings.append(
            "The assessment checkpoint was not trained with the V1 target/competitor contrastive loss; "
            "competitor diagnostics are structural smoke-test outputs only."
        )
    if not load_report["transformer_batch_first_trained"]:
        warnings.append(
            "The legacy assessment checkpoint predates the corrected batch_first Transformer layout; "
            "retrain the assessment model before reporting metrics."
        )

    payload = {
        "audio_path": str(audio_path),
        "image_path": str(image_path),
        "device": str(device),
        "intended_transcript": intended_transcript,
        "competitor_transcript": competitor_transcript,
        "visual_fuser": target_config.get("visual_fuser"),
        **assessment,
        "assessment_load_report": load_report,
        "warnings": warnings,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.output_json:
        output_path = Path(args.output_json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
