#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/DATA_2/guest/MultiPA_pic}
PYTHON=${PYTHON:-/DATA_4/guest/envs/custom-whisper-mm/bin/python}
GPU_ID=${GPU_ID:-4}
TRAIN_N=${TRAIN_N:-20}
VAL_N=${VAL_N:-10}
DRY_RUN_BATCHES=${DRY_RUN_BATCHES:-2}

if [[ "${GPU_ID}" == "3" ]]; then
  echo "GPU 3 is prohibited for this experiment." >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

TRAIN_FULL=${TRAIN_FULL:-/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/train_manifest.jsonl}
VAL_FULL=${VAL_FULL:-/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/val_manifest.jsonl}
SCORE_JSON=${SCORE_JSON:-/DATA_4/guest/custom-whisper/data/flickr8k/prepared/xfyun_ise/scores_speechocean_like.json}
DATA_DIR=${DATA_DIR:-/DATA_2/guest/custom-whisper/data/flickr8k/audio}
CLIP_MODEL=${CLIP_MODEL:-/DATA_2/guest/custom-whisper/data/models/clip/clip-vit-base-patch32}
WHISPER_MODEL=${WHISPER_MODEL:-/DATA_2/guest/custom-whisper/data/models/whisper/base.en.pt}
FAIRSEQ_BASE=${FAIRSEQ_BASE:-${ROOT}/fairseq_hubert/hubert_base_ls960.pt}

EXP_DIR=${EXP_DIR:-${ROOT}/experiments/v2_debug_flickr8k_xfyun_$(date +%Y%m%d_%H%M%S)}
FEATURE_ROOT=${FEATURE_ROOT:-${EXP_DIR}/feature_base}
SEMANTIC_DIR=${SEMANTIC_DIR:-${FEATURE_ROOT}/multimodal_semantic}
COMPETITOR_DIR=${COMPETITOR_DIR:-${FEATURE_ROOT}/competitors}
OUTDIR=${OUTDIR:-${EXP_DIR}/model_assessment_v2_debug}

mkdir -p "${EXP_DIR}/manifests" "${EXP_DIR}/logs" "${FEATURE_ROOT}" "${OUTDIR}"
ln -sfn "${EXP_DIR}" "${ROOT}/experiments/v2_debug_latest"
exec > >(tee -a "${EXP_DIR}/pipeline.log") 2>&1
trap 'rc=$?; echo "FAILED rc=${rc} at $(date -Is)" | tee "${EXP_DIR}/status.failed"; exit ${rc}' ERR

cd "${ROOT}"
echo "[START] $(date -Is)"
echo "[CONFIG] ROOT=${ROOT}"
echo "[CONFIG] EXP_DIR=${EXP_DIR}"
echo "[CONFIG] GPU_ID=${GPU_ID}"
echo "[CONFIG] TRAIN_N=${TRAIN_N} VAL_N=${VAL_N} DRY_RUN_BATCHES=${DRY_RUN_BATCHES}"

rewrite_subset_manifest() {
  local src=$1
  local dst=$2
  local limit=$3
  "${PYTHON}" - "${src}" "${dst}" "${limit}" "${SCORE_JSON}" <<'PY'
import json
import sys

src, dst, raw_limit, score_json = sys.argv[1:5]
limit = int(raw_limit)
written = 0
with open(src, "r", encoding="utf-8-sig") as inp, open(dst, "w", encoding="utf-8") as out:
    for line in inp:
        if not line.strip():
            continue
        row = json.loads(line)
        xfyun = row.get("xfyun_ise")
        if isinstance(xfyun, dict) and xfyun.get("available", False):
            xfyun = dict(xfyun)
            xfyun["scores_path"] = score_json
            row["xfyun_ise"] = xfyun
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1
        if written >= limit:
            break
print(f"wrote {written} rows to {dst}")
PY
}

rewrite_subset_manifest "${TRAIN_FULL}" "${EXP_DIR}/manifests/train_manifest.jsonl" "${TRAIN_N}"
rewrite_subset_manifest "${VAL_FULL}" "${EXP_DIR}/manifests/val_manifest.jsonl" "${VAL_N}"

cat > "${EXP_DIR}/config.json" <<EOF
{
  "task": "v2_debug_visual_semantic_open_pronunciation_diagnosis",
  "root": "${ROOT}",
  "exp_dir": "${EXP_DIR}",
  "gpu_id": "${GPU_ID}",
  "train_full": "${TRAIN_FULL}",
  "val_full": "${VAL_FULL}",
  "score_json": "${SCORE_JSON}",
  "data_dir": "${DATA_DIR}",
  "train_n": ${TRAIN_N},
  "val_n": ${VAL_N},
  "dry_run_batches": ${DRY_RUN_BATCHES},
  "feature_root": "${FEATURE_ROOT}",
  "semantic_feature_dir": "${SEMANTIC_DIR}",
  "competitor_feature_dir": "${COMPETITOR_DIR}",
  "clip_model": "${CLIP_MODEL}",
  "whisper_model": "${WHISPER_MODEL}",
  "fairseq_base": "${FAIRSEQ_BASE}"
}
EOF

echo "[STEP] manifest audit"
"${PYTHON}" audit_flickr8k_v2_dataset.py \
  --manifest train="${EXP_DIR}/manifests/train_manifest.jsonl" \
  --manifest val="${EXP_DIR}/manifests/val_manifest.jsonl" \
  --output-json "${EXP_DIR}/audit_manifest.json" \
  > "${EXP_DIR}/logs/audit_manifest.log"

echo "[STEP] initial semantic CLIP features"
"${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${EXP_DIR}/manifests/train_manifest.jsonl" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda \
  > "${EXP_DIR}/logs/semantic_train_initial.log" 2>&1
"${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${EXP_DIR}/manifests/val_manifest.jsonl" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda \
  > "${EXP_DIR}/logs/semantic_val_initial.log" 2>&1

echo "[STEP] original MultiPA, competitor, and alignment features"
"${PYTHON}" get_training_features.py \
  --train-list "${EXP_DIR}/manifests/train_manifest.jsonl" \
  --wav-dir /DATA_2/guest/custom-whisper/data/flickr8k/audio \
  --feature-root "${FEATURE_ROOT}" \
  --whisper-model "${WHISPER_MODEL}" \
  --max-competitors-per-word 3 \
  --num-dictionary-neighbors 2 \
  --max-phoneme-distance 2 \
  --semantic-feature-dir "${SEMANTIC_DIR}" \
  > "${EXP_DIR}/logs/features_train.log" 2>&1
"${PYTHON}" get_training_features.py \
  --train-list "${EXP_DIR}/manifests/val_manifest.jsonl" \
  --wav-dir /DATA_2/guest/custom-whisper/data/flickr8k/audio \
  --feature-root "${FEATURE_ROOT}" \
  --whisper-model "${WHISPER_MODEL}" \
  --max-competitors-per-word 3 \
  --num-dictionary-neighbors 2 \
  --max-phoneme-distance 2 \
  --semantic-feature-dir "${SEMANTIC_DIR}" \
  > "${EXP_DIR}/logs/features_val.log" 2>&1

echo "[STEP] refresh semantic features with competitor CLIP embeddings while preserving confidence fields"
"${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${EXP_DIR}/manifests/train_manifest.jsonl" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda \
  > "${EXP_DIR}/logs/semantic_train_refresh.log" 2>&1
"${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${EXP_DIR}/manifests/val_manifest.jsonl" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda \
  > "${EXP_DIR}/logs/semantic_val_refresh.log" 2>&1

echo "[STEP] feature completeness audit"
"${PYTHON}" audit_flickr8k_v2_dataset.py \
  --manifest train="${EXP_DIR}/manifests/train_manifest.jsonl" \
  --manifest val="${EXP_DIR}/manifests/val_manifest.jsonl" \
  --feature-root "${FEATURE_ROOT}" \
  --semantic-feature-dir "${SEMANTIC_DIR}" \
  --competitor-feature-dir "${COMPETITOR_DIR}" \
  --limit-torch-loads 100 \
  --output-json "${EXP_DIR}/audit_features.json" \
  > "${EXP_DIR}/logs/audit_features.log"

echo "[STEP] model_assessment V2 dry-run training"
"${PYTHON}" model_assessment.py \
  --train-manifest "${EXP_DIR}/manifests/train_manifest.jsonl" \
  --valid-manifest "${EXP_DIR}/manifests/val_manifest.jsonl" \
  --datadir "${DATA_DIR}" \
  --feature-root "${FEATURE_ROOT}" \
  --semantic-feature-dir "${SEMANTIC_DIR}" \
  --competitor-feature-dir "${COMPETITOR_DIR}" \
  --outdir "${OUTDIR}" \
  --fairseq_base_model "${FAIRSEQ_BASE}" \
  --contrastive-scoring semantic_cosine \
  --mdd-threshold 8.0 \
  --mdd-loss-weight 0.3 \
  --contrast-good-threshold 8.0 \
  --contrast-bad-threshold 6.0 \
  --contrast-margin 0.1 \
  --contrast-loss-weight 0.1 \
  --tri-temperature 0.07 \
  --tri-loss-weight 0.1 \
  --confidence-loss-weight 0.1 \
  --gate-regularization-weight 0.01 \
  --gate-temperature 1.0 \
  --modality-dropout 0.15 \
  --dry-run-batches "${DRY_RUN_BATCHES}" \
  > "${EXP_DIR}/logs/train_dry_run.log" 2>&1

echo "DONE $(date -Is)" | tee "${EXP_DIR}/status.done"
echo "[DONE] EXP_DIR=${EXP_DIR}"
