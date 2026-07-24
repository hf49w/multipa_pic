#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/DATA_2/guest/MultiPA_pic}
PYTHON=${PYTHON:-/DATA_4/guest/envs/custom-whisper-mm/bin/python}
GPU_ID=${GPU_ID:-4}

if [[ "${GPU_ID}" == "3" ]]; then
  echo "GPU 3 is prohibited for this experiment." >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

EXP_DIR=${EXP_DIR:-$(readlink -f "${ROOT}/experiments/v2_debug_latest")}
DATA_DIR=${DATA_DIR:-/DATA_2/guest/custom-whisper/data/flickr8k/audio}
FAIRSEQ_BASE=${FAIRSEQ_BASE:-${ROOT}/fairseq_hubert/hubert_base_ls960.pt}
FEATURE_ROOT=${FEATURE_ROOT:-${EXP_DIR}/feature_base}
SEMANTIC_DIR=${SEMANTIC_DIR:-${FEATURE_ROOT}/multimodal_semantic}
COMPETITOR_DIR=${COMPETITOR_DIR:-${FEATURE_ROOT}/competitors}
OUTDIR=${OUTDIR:-${EXP_DIR}/model_assessment_v2_small_train}
LOG=${LOG:-${EXP_DIR}/logs/train_small.log}

mkdir -p "${EXP_DIR}/logs" "${OUTDIR}/PRO"
echo "RUNNING $(date -Is) gpu=${GPU_ID}" > "${EXP_DIR}/status.small_train.running"
rm -f "${EXP_DIR}/status.small_train.done" "${EXP_DIR}/status.small_train.failed"
trap 'rc=$?; echo "FAILED rc=${rc} at $(date -Is)" | tee "${EXP_DIR}/status.small_train.failed"; rm -f "${EXP_DIR}/status.small_train.running"; exit ${rc}' ERR

cd "${ROOT}"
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
  > "${LOG}" 2>&1

echo "DONE $(date -Is)" | tee "${EXP_DIR}/status.small_train.done"
rm -f "${EXP_DIR}/status.small_train.running"
