import argparse
import gc
import json
import os
import shutil
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import fairseq
import torch
import torchaudio
import whisper
from fairseq.models.roberta import RobertaModel

from Charsiu import charsiu_forced_aligner
from model_assessment import PronunciationPredictor, load_assessment_checkpoint
from utils_assessment import convert_num_to_word, feature_extraction, remove_pun_except_apostrophe
from contrastive_utils import (
    PhoneticNeighborIndex,
    aggregate_competitor_diagnostics,
    build_competitor_feature_rows,
    build_competitor_specs,
)
from xfyun_scores import completeness_from_alignment


gc.collect()

SSL_OUT_DIM = 768
TEXT_OUT_DIM = 768
SAMPLE_RATE = 16000
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def script_path(*parts: str) -> str:
    return os.path.normpath(os.path.join(SCRIPT_DIR, *parts))


def normalize_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def is_mounted_windows_path(path: str) -> bool:
    return normalize_path(path).startswith("/mnt/")


def ensure_local_file(src_path: str, dst_dir: str) -> str:
    src_path = normalize_path(src_path)
    dst_dir = normalize_path(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    dst_path = os.path.join(dst_dir, os.path.basename(src_path))

    if os.path.exists(dst_path) and os.path.getsize(dst_path) == os.path.getsize(src_path):
        return dst_path

    tmp_path = dst_path + ".tmp"
    shutil.copy2(src_path, tmp_path)
    os.replace(tmp_path, dst_path)
    return dst_path


def ensure_local_model_paths(args: argparse.Namespace) -> Dict[str, str]:
    cache_root = normalize_path(args.local_model_cache)
    os.makedirs(cache_root, exist_ok=True)

    hubert_src = normalize_path(args.fairseq_base_model)
    roberta_src = normalize_path(args.fairseq_roberta)
    ckpt_src = normalize_path(args.ckptdir)

    if is_mounted_windows_path(hubert_src):
        hubert_path = ensure_local_file(hubert_src, os.path.join(cache_root, "fairseq_hubert"))
    else:
        hubert_path = hubert_src

    if is_mounted_windows_path(roberta_src):
        roberta_dir = normalize_path(os.path.join(cache_root, "fairseq_roberta"))
        os.makedirs(roberta_dir, exist_ok=True)
        ensure_local_file(os.path.join(roberta_src, "model.pt"), roberta_dir)
        ensure_local_file(os.path.join(roberta_src, "dict.txt"), roberta_dir)
    else:
        roberta_dir = roberta_src

    if is_mounted_windows_path(ckpt_src):
        ckpt_dir = normalize_path(os.path.join(cache_root, "model_assessment"))
        os.makedirs(os.path.join(ckpt_dir, "PRO"), exist_ok=True)
        source_checkpoint = os.path.join(ckpt_src, "PRO", "best")
        ensure_local_file(source_checkpoint, os.path.join(ckpt_dir, "PRO"))
        source_metadata = source_checkpoint + ".meta.json"
        if os.path.isfile(source_metadata):
            ensure_local_file(source_metadata, os.path.join(ckpt_dir, "PRO"))
    else:
        ckpt_dir = ckpt_src

    return {
        "fairseq_base_model": hubert_path,
        "fairseq_roberta": roberta_dir,
        "ckptdir": ckpt_dir,
    }


def list_selected_wavs(selected_root: str, subset: str, max_files: int) -> List[str]:
    selected_root = normalize_path(selected_root)
    subsets = ["correct", "error"] if subset == "all" else [subset]
    wavs: List[str] = []
    for subset_name in subsets:
        subset_dir = os.path.join(selected_root, subset_name)
        if not os.path.isdir(subset_dir):
            continue
        subset_wavs = [
            os.path.join(subset_dir, name)
            for name in sorted(os.listdir(subset_dir))
            if name.lower().endswith(".wav")
        ]
        wavs.extend(subset_wavs)
    if max_files > 0:
        return wavs[:max_files]
    return wavs


def load_scores(scores_path: str) -> Dict[str, Any]:
    with open(scores_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_models(args: argparse.Namespace) -> Dict[str, Any]:
    local_paths = ensure_local_model_paths(args)

    word_model = RobertaModel.from_pretrained(local_paths["fairseq_roberta"], checkpoint_file="model.pt")
    word_model.eval()

    whisper_model_s = whisper.load_model(args.whisper_sentence_model)
    whisper_model_w = whisper.load_model(args.whisper_word_model)
    alignment_model = charsiu_forced_aligner(aligner="charsiu/en_w2v2_fc_10ms")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ssl_model, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([local_paths["fairseq_base_model"]])
    ssl_model = ssl_model[0]

    assessment_model = PronunciationPredictor(ssl_model, SSL_OUT_DIM, TEXT_OUT_DIM).to(device)
    assessment_model.eval()
    assessment_load_report = load_assessment_checkpoint(
        assessment_model,
        os.path.join(local_paths["ckptdir"], "PRO", "best"),
        map_location=device,
    )

    return {
        "word_model": word_model,
        "whisper_model_s": whisper_model_s,
        "whisper_model_w": whisper_model_w,
        "alignment_model": alignment_model,
        "assessment_model": assessment_model,
        "assessment_load_report": assessment_load_report,
        "device": device,
        "local_paths": local_paths,
    }


def inference_one_seg(
    sen_asr_s: str,
    sen_asr_w: str,
    wav: torch.Tensor,
    alignment_model: Any,
    word_model: Any,
    assessment_model: Any,
    device: torch.device,
    visual_word_scorer: Any = None,
    image_path: Optional[str] = None,
    return_mdd: bool = True,
    return_contrastive: bool = False,
    max_competitors_per_word: int = 3,
    num_dictionary_neighbors: int = 2,
    max_phoneme_distance: int = 2,
    diagnosis_good_threshold: float = 8.0,
    diagnosis_margin: float = 1.0,
):
    sen_asr_s = remove_pun_except_apostrophe(sen_asr_s).lower()
    sen_asr_s = convert_num_to_word(sen_asr_s)

    sen_asr_w = remove_pun_except_apostrophe(sen_asr_w).lower()
    sen_asr_w = convert_num_to_word(sen_asr_w)

    feature_outputs = feature_extraction(
        wav.numpy(),
        sen_asr_s,
        sen_asr_w,
        alignment_model=alignment_model,
        word_model=word_model,
        return_details=True,
    )
    pred_words_gt, features_p, features_w, phonevector, gt_word_embed, asr_word_embed, word_phone_map, feature_details = feature_outputs

    timesplit = [[(int(float(word[0]) * SAMPLE_RATE), int(float(word[1]) * SAMPLE_RATE)) for word in pred_words_gt]]
    lexical_phone_indices = sorted(
        {
            int(phone_index)
            for phone_indices in word_phone_map
            for phone_index in phone_indices
        }
    )
    word_phone_map = [word_phone_map]

    wav = torch.reshape(wav, (1, -1)).to(device)
    features_p = torch.from_numpy(features_p).to(device).float().unsqueeze(0)
    features_w = torch.from_numpy(features_w).to(device).float().unsqueeze(0)
    phonevector = torch.from_numpy(phonevector).to(device).float().unsqueeze(0)
    gt_word_embed = torch.from_numpy(gt_word_embed).to(device).float().unsqueeze(0)
    asr_word_embed = torch.from_numpy(asr_word_embed).to(device).float().unsqueeze(0)

    visual_word_score = None
    if visual_word_scorer is not None:
        if not image_path:
            raise ValueError("image_path is required when visual_word_scorer is provided")
        target_words = [word[-1] for word in pred_words_gt]
        visual_word_score = visual_word_scorer.score_words(image_path, target_words)
        visual_word_score = visual_word_score.to(device).float().unsqueeze(0)

    wav_embedding_raw = assessment_model.encode_audio(wav)
    model_outputs = assessment_model.forward_from_audio(
        wav_embedding_raw,
        asr_word_embed,
        gt_word_embed,
        features_p,
        features_w,
        phonevector,
        word_phone_map,
        timesplit,
        visual_word_score=visual_word_score,
    )
    w_mdd_prob = torch.sigmoid(model_outputs.word_mdd_logit)

    contrastive_diagnostics = None
    if return_contrastive:
        neighbor_index = PhoneticNeighborIndex()
        competitor_specs = build_competitor_specs(
            feature_details["target_words"],
            feature_details["aligned_asr_words"],
            neighbor_index,
            max_competitors_per_word=max_competitors_per_word,
            num_dictionary_neighbors=num_dictionary_neighbors,
            max_phoneme_distance=max_phoneme_distance,
        )
        competitor_batch = build_competitor_feature_rows(
            competitor_specs,
            feature_details["aligned_asr_words"],
            features_w.squeeze(0).detach().cpu().numpy(),
            word_model,
        )
        competitor_count = int(competitor_batch["target_indices"].shape[0])
        competitor_batch["owners"] = torch.zeros(
            competitor_count,
            dtype=torch.long,
        )
        if visual_word_scorer is not None and competitor_count:
            competitor_batch["visual_word_score"] = visual_word_scorer.score_words(
                image_path,
                competitor_batch["words"],
            )
        competitor_batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in competitor_batch.items()
        }
        competitor_scores = assessment_model.score_competitors(
            wav_embedding_raw,
            asr_word_embed,
            gt_word_embed,
            features_p,
            features_w,
            phonevector,
            word_phone_map,
            timesplit,
            visual_word_score
            if visual_word_score is not None
            else torch.zeros_like(model_outputs.word_accuracy_aux),
            competitor_batch,
        )
        contrastive_diagnostics = aggregate_competitor_diagnostics(
            feature_details["target_words"],
            model_outputs.word_accuracy_aux.squeeze(0).detach().cpu().tolist(),
            competitor_batch,
            competitor_scores.detach().cpu().tolist(),
            t_good=diagnosis_good_threshold,
            margin=diagnosis_margin,
        )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    visual_scores = (
        visual_word_score.squeeze(0).detach().cpu()
        if visual_word_score is not None
        else torch.zeros(len(pred_words_gt), dtype=torch.float32)
    )
    target_phone_alignment = feature_details["target_phone_alignment"]
    valid_phone_indices = [
        index
        for index in lexical_phone_indices
        if index < len(target_phone_alignment)
        and index < model_outputs.phone_accuracy.shape[1]
    ]
    phone_text = [str(target_phone_alignment[index][2]) for index in valid_phone_indices]
    phone_scores = model_outputs.phone_accuracy[0, valid_phone_indices].clamp(0.0, 2.0)
    return {
        "utterance_scores": {
            "accuracy": float(model_outputs.utterance_accuracy[0].clamp(0.0, 10.0).cpu()),
            "completeness": completeness_from_alignment(pred_words_gt),
            "fluency": float(model_outputs.utterance_fluency[0].clamp(0.0, 10.0).cpu()),
            "prosodic": float(model_outputs.utterance_prosodic[0].clamp(0.0, 10.0).cpu()),
            "total": float(model_outputs.utterance_total[0].clamp(0.0, 10.0).cpu()),
        },
        "word_text": [str(word[-1]) for word in pred_words_gt],
        "word_total": model_outputs.word_total[0].clamp(0.0, 10.0).detach().cpu().tolist(),
        "phone_text": phone_text,
        "phone_accuracy": phone_scores.detach().cpu().tolist(),
        "visual_word_score": visual_scores.tolist(),
        "word_mdd_prob": (
            w_mdd_prob[0].detach().cpu().tolist()
            if return_mdd
            else []
        ),
        "contrastive_diagnostics": contrastive_diagnostics,
    }


def predict_one_file(filepath: str, runtime: Dict[str, Any]) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "wavname": os.path.basename(filepath),
        "wav_path": filepath,
    }

    with torch.no_grad():
        wav, sr = torchaudio.load(filepath)
        if sr != SAMPLE_RATE:
            transform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
            wav = transform(wav)
            sr = SAMPLE_RATE

        if wav.shape[0] != 1:
            wav = torch.mean(wav, 0)

        wav = torch.reshape(wav, (-1,))

        if wav.shape[0] < SAMPLE_RATE * 15:
            sen_asr_s = runtime["whisper_model_s"].transcribe(wav, fp16=False)["text"]
            sen_asr_w = runtime["whisper_model_w"].transcribe(wav, fp16=False)["text"]
            assessment = inference_one_seg(
                sen_asr_s,
                sen_asr_w,
                wav,
                runtime["alignment_model"],
                runtime["word_model"],
                runtime["assessment_model"],
                runtime["device"],
            )
            results.update(assessment)
            results["transcript_S"] = sen_asr_s
            results["transcript_W"] = sen_asr_w
            return results

        sen_asr_s_all = runtime["whisper_model_s"].transcribe(wav, fp16=False)
        sen_asr_w_all = ""
        segment_results: List[Dict[str, Any]] = []

        for seg in sen_asr_s_all["segments"]:
            sen_asr_s = seg["text"]
            start = float(seg["start"])
            end = float(seg["end"])
            the_wav = wav[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
            sen_asr_w = runtime["whisper_model_w"].transcribe(the_wav, fp16=False)["text"]
            sen_asr_w_all = (sen_asr_w_all + " " + sen_asr_w).strip()

            segment_results.append(
                inference_one_seg(
                    sen_asr_s,
                    sen_asr_w,
                    the_wav,
                    runtime["alignment_model"],
                    runtime["word_model"],
                    runtime["assessment_model"],
                    runtime["device"],
                )
            )

        if not segment_results:
            raise RuntimeError("Whisper returned no segments.")
        score_names = ("accuracy", "fluency", "prosodic", "total")
        utterance_scores = {
            name: sum(item["utterance_scores"][name] for item in segment_results)
            / len(segment_results)
            for name in score_names
        }
        total_words = sum(len(item["word_text"]) for item in segment_results)
        utterance_scores["completeness"] = (
            sum(
                item["utterance_scores"]["completeness"] * len(item["word_text"])
                for item in segment_results
            )
            / max(1, total_words)
        )
        results.update(
            {
                "utterance_scores": utterance_scores,
                "word_text": [
                    value for item in segment_results for value in item["word_text"]
                ],
                "word_total": [
                    value for item in segment_results for value in item["word_total"]
                ],
                "phone_text": [
                    value for item in segment_results for value in item["phone_text"]
                ],
                "phone_accuracy": [
                    value
                    for item in segment_results
                    for value in item["phone_accuracy"]
                ],
                "visual_word_score": [
                    value
                    for item in segment_results
                    for value in item["visual_word_score"]
                ],
                "word_mdd_prob": [
                    value
                    for item in segment_results
                    for value in item["word_mdd_prob"]
                ],
                "contrastive_diagnostics": None,
                "transcript_S": sen_asr_s_all["text"],
                "transcript_W": sen_asr_w_all,
            }
        )
        return results


def save_result_txt(
    out_path: str,
    result: Dict[str, Any],
    dataset_scores: Optional[Dict[str, Any]],
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"WAV_PATH: {result.get('wav_path', '')}\n")
        f.write(f"REF_TEXT: {dataset_scores.get('text', '') if dataset_scores else ''}\n")

        if "error" in result:
            f.write(f"ERROR: {result['error']}\n")
            return

        f.write(f"MULTIPA_ASR_SENTENCE: {result.get('transcript_S', '')}\n")
        f.write(f"MULTIPA_ASR_WORD: {result.get('transcript_W', '')}\n\n")

        f.write("MULTIPA_UTTERANCE_SCORES:\n")
        for name, value in (result.get("utterance_scores") or {}).items():
            f.write(f"  {name}: {value}\n")

        f.write("\nMULTIPA_WORD_SCORES:\n")
        word_text = result.get("word_text", [])
        word_total = result.get("word_total", [])
        word_mdd_prob = result.get("word_mdd_prob", [])
        visual_word_score = result.get("visual_word_score", [])
        for idx, word in enumerate(word_text):
            the_total = word_total[idx] if idx < len(word_total) else None
            the_mdd = word_mdd_prob[idx] if idx < len(word_mdd_prob) else None
            the_visual = (
                visual_word_score[idx] if idx < len(visual_word_score) else None
            )
            f.write(
                f"  {idx:02d}  word={word}  "
                f"total={the_total}  mdd_prob={the_mdd}  visual={the_visual}\n"
            )

        f.write("\nMULTIPA_PHONE_SCORES:\n")
        for phone, accuracy in zip(
            result.get("phone_text", []),
            result.get("phone_accuracy", []),
        ):
            f.write(f"  phone={phone}  accuracy={accuracy}\n")

        if dataset_scores:
            f.write("\nDATASET_SCORES (utterance-level from scores.json):\n")
            for key in ["accuracy", "completeness", "fluency", "prosodic", "total", "text"]:
                if key in dataset_scores:
                    f.write(f"  {key}: {dataset_scores[key]}\n")

            words = dataset_scores.get("words")
            if isinstance(words, list):
                f.write("\nDATASET_WORD_SCORES (per-word from scores.json):\n")
                for w in words:
                    w_text = w.get("text", "")
                    w_total = w.get("total", "")
                    phones = " ".join(w.get("phones", []))
                    phones_acc = ", ".join(str(x) for x in w.get("phones-accuracy", []))
                    f.write(
                        f"  {w_text:<15}  total={w_total}  "
                        f"phones=[{phones}]  phones-acc=[{phones_acc}]\n"
                    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MultiPA on selected wav files and save txt + summary.json outputs."
    )
    parser.add_argument("--selected-root", default=script_path("..", "selected_speechocean_samples"))
    parser.add_argument("--output-root", default=script_path("..", "selected_speechocean_samples", "multipa"))
    parser.add_argument("--scores-path", default=script_path("..", "speechocean762", "resource", "scores.json"))
    parser.add_argument("--subset", choices=["correct", "error", "all"], default="all")
    parser.add_argument("--max-files", type=int, default=10)
    parser.add_argument("--fairseq-base-model", default=script_path("fairseq_hubert", "hubert_base_ls960.pt"))
    parser.add_argument("--fairseq-roberta", default=script_path("fairseq_roberta"))
    parser.add_argument("--ckptdir", default=script_path("model_assessment"))
    parser.add_argument("--whisper-sentence-model", default="medium.en")
    parser.add_argument("--whisper-word-model", default="base.en")
    parser.add_argument("--local-model-cache", default="~/.cache/multipa_selected_models")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_root = normalize_path(args.selected_root)
    output_root = normalize_path(args.output_root)
    scores_path = normalize_path(args.scores_path)

    os.makedirs(output_root, exist_ok=True)

    print(f"Selected root: {selected_root}")
    print(f"Output root  : {output_root}")
    print(f"Scores path  : {scores_path}")

    scores_data = load_scores(scores_path)
    wavs = list_selected_wavs(selected_root, args.subset, args.max_files)
    if not wavs:
        raise FileNotFoundError("No wav files found under selected_root.")

    print(f"Processing {len(wavs)} wav files.")
    runtime = load_models(args)
    print(f"Model cache  : {runtime['local_paths']}")
    print(f"Device       : {runtime['device']}")

    results: List[Dict[str, Any]] = []
    for index, wav_path in enumerate(wavs, start=1):
        utt_id = os.path.splitext(os.path.basename(wav_path))[0]
        subset = "error" if "/error/" in wav_path.replace("\\", "/").lower() else "correct"
        dataset_scores = scores_data.get(utt_id) if isinstance(scores_data.get(utt_id), dict) else None

        print(f"[{index}/{len(wavs)}] {utt_id}")
        start_time = time.time()
        try:
            result = predict_one_file(wav_path, runtime)
            result["process_time_sec"] = time.time() - start_time
            result["utt_id"] = utt_id
            result["subset"] = subset
            result["ref_text"] = dataset_scores.get("text", "") if dataset_scores else ""
            result["dataset_scores"] = dataset_scores
            print(f"  done in {result['process_time_sec']:.2f}s")
        except Exception as exc:
            result = {
                "utt_id": utt_id,
                "subset": subset,
                "wavname": os.path.basename(wav_path),
                "wav_path": wav_path,
                "ref_text": dataset_scores.get("text", "") if dataset_scores else "",
                "dataset_scores": dataset_scores,
                "error": repr(exc),
                "process_time_sec": time.time() - start_time,
            }
            print(f"  failed: {result['error']}")

        txt_path = os.path.join(output_root, subset, f"{utt_id}.txt")
        save_result_txt(txt_path, result, dataset_scores)
        results.append(result)

    summary_path = os.path.join(output_root, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "selected_root": selected_root,
                "scores_path": scores_path,
                "subset": args.subset,
                "count": len(results),
                "model_paths": runtime["local_paths"],
                "whisper_sentence_model": args.whisper_sentence_model,
                "whisper_word_model": args.whisper_word_model,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
