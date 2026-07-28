#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/DATA_2/guest/MultiPA_pic}
PYTHON=${PYTHON:-/DATA_4/guest/envs/custom-whisper-mm/bin/python}
SOURCE_EXP=${SOURCE_EXP:-${ROOT}/experiments/v2_full_flickr8k_xfyun_20260715_093929}
EXP_DIR=${EXP_DIR:-${ROOT}/experiments/v2_full_flickr8k_xfyun_20epoch}
DATA_DIR=${DATA_DIR:-/DATA_2/guest/custom-whisper/data/flickr8k/audio}
FAIRSEQ_BASE=${FAIRSEQ_BASE:-${ROOT}/fairseq_hubert/hubert_base_ls960.pt}
EPOCHS=${EPOCHS:-20}
BATCH_SIZE=${BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-2}
PATIENCE=${PATIENCE:-999}

TRAIN_MANIFEST=${TRAIN_MANIFEST:-${SOURCE_EXP}/manifests/train_manifest.jsonl}
VAL_MANIFEST=${VAL_MANIFEST:-${SOURCE_EXP}/manifests/val_manifest.jsonl}
TEST_MANIFEST=${TEST_MANIFEST:-${SOURCE_EXP}/manifests/test_manifest.jsonl}
FEATURE_ROOT=${FEATURE_ROOT:-${SOURCE_EXP}/feature_base}
SEMANTIC_DIR=${SEMANTIC_DIR:-${FEATURE_ROOT}/multimodal_semantic}
COMPETITOR_DIR=${COMPETITOR_DIR:-${FEATURE_ROOT}/competitors}
ABLATION_ROOT=${ABLATION_ROOT:-${EXP_DIR}/ablations}

A0_GPU=${A0_GPU:-0}
A1_GPU=${A1_GPU:-1}
A2_GPU=${A2_GPU:-2}
A3_GPU=${A3_GPU:-4}
A4_GPU=${A4_GPU:-5}

export TMPDIR=${TMPDIR:-/DATA_2/guest/tmp}
export TMP=${TMP:-${TMPDIR}}
export TEMP=${TEMP:-${TMPDIR}}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/DATA_2/guest/.cache}
export HF_HOME=${HF_HOME:-/DATA_2/guest/custom-gopt/server_assets/hf_cache}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-/DATA_2/guest/custom-gopt/server_assets/hf_cache/transformers}
export TORCH_HOME=${TORCH_HOME:-/DATA_2/guest/.cache/torch}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/DATA_2/guest/.cache/matplotlib}
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

for gpu in "${A0_GPU}" "${A1_GPU}" "${A2_GPU}" "${A3_GPU}" "${A4_GPU}"; do
  if [[ "${gpu}" == "3" ]]; then
    echo "GPU 3 is prohibited for this experiment." >&2
    exit 2
  fi
done

mkdir -p \
  "${EXP_DIR}/logs" \
  "${EXP_DIR}/status" \
  "${EXP_DIR}/manifests" \
  "${ABLATION_ROOT}" \
  "${TMPDIR}" \
  "${XDG_CACHE_HOME}" \
  "${TORCH_HOME}" \
  "${MPLCONFIGDIR}"

ln -sfn "${TRAIN_MANIFEST}" "${EXP_DIR}/manifests/train_manifest.jsonl"
ln -sfn "${VAL_MANIFEST}" "${EXP_DIR}/manifests/val_manifest.jsonl"
ln -sfn "${TEST_MANIFEST}" "${EXP_DIR}/manifests/test_manifest.jsonl"
ln -sfn "${FEATURE_ROOT}" "${EXP_DIR}/feature_base"

cd "${ROOT}"

cat > "${EXP_DIR}/run_config.json" <<EOF
{
  "task": "A0-A4 fixed 20 epoch ablation training",
  "source_exp": "${SOURCE_EXP}",
  "exp_dir": "${EXP_DIR}",
  "train_manifest": "${TRAIN_MANIFEST}",
  "val_manifest": "${VAL_MANIFEST}",
  "test_manifest": "${TEST_MANIFEST}",
  "feature_root": "${FEATURE_ROOT}",
  "semantic_dir": "${SEMANTIC_DIR}",
  "competitor_dir": "${COMPETITOR_DIR}",
  "epochs": ${EPOCHS},
  "patience": ${PATIENCE},
  "batch_size": ${BATCH_SIZE},
  "num_workers": ${NUM_WORKERS},
  "gpus": {
    "A0_baseline_no_v2": "${A0_GPU}",
    "A1_mdd_phone": "${A1_GPU}",
    "A2_semantic_contrastive": "${A2_GPU}",
    "A3_trimodal_static_gate": "${A3_GPU}",
    "A4_full_dynamic_gate": "${A4_GPU}"
  }
}
EOF

COMMON_MODEL_ARGS=(
  --train-manifest "${TRAIN_MANIFEST}"
  --valid-manifest "${VAL_MANIFEST}"
  --datadir "${DATA_DIR}"
  --feature-root "${FEATURE_ROOT}"
  --semantic-feature-dir "${SEMANTIC_DIR}"
  --competitor-feature-dir "${COMPETITOR_DIR}"
  --fairseq_base_model "${FAIRSEQ_BASE}"
  --mdd-threshold 8.0
  --contrast-good-threshold 8.0
  --contrast-bad-threshold 6.0
  --contrast-margin 0.1
  --tri-temperature 0.07
  --gate-temperature 1.0
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --patience "${PATIENCE}"
)

launch_ablation() {
  local name=$1
  local gpu=$2
  shift 2
  local outdir="${ABLATION_ROOT}/${name}"
  local log_file="${EXP_DIR}/logs/train_${name}.gpu${gpu}.log"
  local done_file="${EXP_DIR}/status/train_${name}.done"
  local running_file="${EXP_DIR}/status/train_${name}.running"
  local failed_file="${EXP_DIR}/status/train_${name}.failed"
  local pid_file="${EXP_DIR}/status/train_${name}.pid"

  if [[ -f "${done_file}" ]]; then
    echo "[SKIP] ${name} already done"
    return 0
  fi
  if [[ -f "${running_file}" ]]; then
    echo "[SKIP] ${name} already marked running"
    return 0
  fi

  mkdir -p "${outdir}/PRO"
  rm -f "${failed_file}"
  echo "RUNNING $(date -Is) gpu=${gpu} epochs=${EPOCHS} patience=${PATIENCE}" > "${running_file}"

  bash -lc "
    set -euo pipefail
    cd '${ROOT}'
    export CUDA_VISIBLE_DEVICES='${gpu}'
    if '${PYTHON}' model_assessment.py \
      ${COMMON_MODEL_ARGS[*]@Q} \
      --outdir '${outdir}' \
      --experiment-name '${name}' \
      ${*@Q}; then
      echo 'DONE '\"\$(date -Is)\" > '${done_file}'
      rm -f '${running_file}'
    else
      rc=\$?
      echo 'FAILED rc='\"\${rc}\"' '\"\$(date -Is)\" > '${failed_file}'
      rm -f '${running_file}'
      exit \"\${rc}\"
    fi
  " > "${log_file}" 2>&1 &

  local pid=$!
  echo "${pid}" > "${pid_file}"
  echo "[START] ${name} gpu=${gpu} pid=${pid} log=${log_file}"
}

echo "RUNNING $(date -Is)" > "${EXP_DIR}/status/parallel_A0_A4_20epoch.running"
rm -f "${EXP_DIR}/status/parallel_A0_A4_20epoch.failed" "${EXP_DIR}/status/parallel_A0_A4_20epoch.done"

launch_ablation A0_baseline_no_v2 "${A0_GPU}" \
  --disable-v2-evidence \
  --disable-visual-modality \
  --disable-contrastive \
  --gate-mode acoustic_only \
  --modality-dropout 0.0 \
  --phone-loss-weight 0.0 \
  --mdd-loss-weight 0.0 \
  --contrast-loss-weight 0.0 \
  --tri-loss-weight 0.0 \
  --confidence-loss-weight 0.0 \
  --gate-regularization-weight 0.0

launch_ablation A1_mdd_phone "${A1_GPU}" \
  --disable-v2-evidence \
  --disable-visual-modality \
  --disable-contrastive \
  --gate-mode acoustic_only \
  --modality-dropout 0.0 \
  --phone-loss-weight 1.0 \
  --mdd-loss-weight 0.3 \
  --contrast-loss-weight 0.0 \
  --tri-loss-weight 0.0 \
  --confidence-loss-weight 0.0 \
  --gate-regularization-weight 0.0

launch_ablation A2_semantic_contrastive "${A2_GPU}" \
  --disable-v2-evidence \
  --disable-visual-modality \
  --gate-mode acoustic_only \
  --modality-dropout 0.0 \
  --contrastive-scoring semantic_cosine \
  --phone-loss-weight 1.0 \
  --mdd-loss-weight 0.3 \
  --contrast-loss-weight 0.1 \
  --tri-loss-weight 0.0 \
  --confidence-loss-weight 0.0 \
  --gate-regularization-weight 0.0

launch_ablation A3_trimodal_static_gate "${A3_GPU}" \
  --gate-mode static_uniform \
  --modality-dropout 0.0 \
  --contrastive-scoring semantic_cosine \
  --phone-loss-weight 1.0 \
  --mdd-loss-weight 0.3 \
  --contrast-loss-weight 0.1 \
  --tri-loss-weight 0.1 \
  --confidence-loss-weight 0.0 \
  --gate-regularization-weight 0.0

launch_ablation A4_full_dynamic_gate "${A4_GPU}" \
  --gate-mode dynamic \
  --modality-dropout 0.15 \
  --contrastive-scoring semantic_cosine \
  --phone-loss-weight 1.0 \
  --mdd-loss-weight 0.3 \
  --contrast-loss-weight 0.1 \
  --tri-loss-weight 0.1 \
  --confidence-loss-weight 0.1 \
  --gate-regularization-weight 0.01

failed=0
for name in A0_baseline_no_v2 A1_mdd_phone A2_semantic_contrastive A3_trimodal_static_gate A4_full_dynamic_gate; do
  pid_file="${EXP_DIR}/status/train_${name}.pid"
  [[ -f "${pid_file}" ]] || continue
  pid=$(cat "${pid_file}")
  if wait "${pid}"; then
    echo "[DONE] ${name}"
  else
    echo "[FAILED] ${name}" >&2
    failed=1
  fi
done

if [[ "${failed}" == "0" ]]; then
  echo "DONE $(date -Is)" > "${EXP_DIR}/status/parallel_A0_A4_20epoch.done"
  rm -f "${EXP_DIR}/status/parallel_A0_A4_20epoch.running"
else
  echo "FAILED $(date -Is)" > "${EXP_DIR}/status/parallel_A0_A4_20epoch.failed"
  rm -f "${EXP_DIR}/status/parallel_A0_A4_20epoch.running"
  exit 1
fi
