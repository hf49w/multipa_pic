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

TRAIN_FULL=${TRAIN_FULL:-/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/train_manifest.jsonl}
VAL_FULL=${VAL_FULL:-/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/val_manifest.jsonl}
TEST_FULL=${TEST_FULL:-/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/test_manifest.jsonl}
SCORE_JSON=${SCORE_JSON:-/DATA_4/guest/custom-whisper/data/flickr8k/prepared/xfyun_ise/scores_speechocean_like.json}
DATA_DIR=${DATA_DIR:-/DATA_2/guest/custom-whisper/data/flickr8k/audio}
CLIP_MODEL=${CLIP_MODEL:-/DATA_2/guest/custom-whisper/data/models/clip/clip-vit-base-patch32}
WHISPER_MODEL=${WHISPER_MODEL:-/DATA_2/guest/custom-whisper/data/models/whisper/base.en.pt}
FAIRSEQ_BASE=${FAIRSEQ_BASE:-${ROOT}/fairseq_hubert/hubert_base_ls960.pt}
CHARSIU_TOKENIZER=${CHARSIU_TOKENIZER:-${ROOT}/charsiu_tokenizer_en_cmu}
CHARSIU_ALIGNER=${CHARSIU_ALIGNER:-/DATA_2/guest/custom-gopt/server_assets/models/charsiu-en_w2v2_fc_10ms}
export CHARSIU_TOKENIZER CHARSIU_ALIGNER

EXP_DIR=${EXP_DIR:-${ROOT}/experiments/v2_full_flickr8k_xfyun_$(date +%Y%m%d_%H%M%S)}
FEATURE_ROOT=${FEATURE_ROOT:-${EXP_DIR}/feature_base}
SEMANTIC_DIR=${SEMANTIC_DIR:-${FEATURE_ROOT}/multimodal_semantic}
COMPETITOR_DIR=${COMPETITOR_DIR:-${FEATURE_ROOT}/competitors}
ABLATION_ROOT=${ABLATION_ROOT:-${EXP_DIR}/ablations}

TRAIN_LIMIT=${TRAIN_LIMIT:-0}
VAL_LIMIT=${VAL_LIMIT:-0}
TEST_LIMIT=${TEST_LIMIT:-0}
RUN_TEST_FEATURES=${RUN_TEST_FEATURES:-1}
EPOCHS=${EPOCHS:-9}
BATCH_SIZE=${BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-2}
PATIENCE=${PATIENCE:-2}
ABLATIONS=${ABLATIONS:-"A0 A1 A2 A3 A4"}
TRAIN_USE_AMP=${TRAIN_USE_AMP:-0}
FEATURE_GPU_IDS=${FEATURE_GPU_IDS:-"1 2 0 4 5"}
FEATURE_PROCS_PER_GPU=${FEATURE_PROCS_PER_GPU:-12}
FEATURE_GPUS=${FEATURE_GPUS:-}
if [[ -z "${FEATURE_GPUS}" ]]; then
  FEATURE_GPUS=""
  for gpu in ${FEATURE_GPU_IDS}; do
    for _ in $(seq 1 "${FEATURE_PROCS_PER_GPU}"); do
      FEATURE_GPUS="${FEATURE_GPUS}${FEATURE_GPUS:+ }${gpu}"
    done
  done
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p "${EXP_DIR}/manifests" "${EXP_DIR}/logs" "${EXP_DIR}/status" "${FEATURE_ROOT}" "${ABLATION_ROOT}" "${ROOT}/experiments" "${TMPDIR}" "${XDG_CACHE_HOME}" "${TORCH_HOME}" "${MPLCONFIGDIR}"
ln -sfn "${EXP_DIR}" "${ROOT}/experiments/v2_full_latest"

exec > >(tee -a "${EXP_DIR}/pipeline.log") 2>&1
trap 'rc=$?; echo "FAILED rc=${rc} at $(date -Is)" | tee "${EXP_DIR}/status/pipeline.failed"; rm -f "${EXP_DIR}/status/pipeline.running"; exit ${rc}' ERR

cd "${ROOT}"
echo "RUNNING $(date -Is) gpu=${GPU_ID}" > "${EXP_DIR}/status/pipeline.running"
rm -f "${EXP_DIR}/status/pipeline.done" "${EXP_DIR}/status/pipeline.failed"

echo "[START] $(date -Is)"
echo "[CONFIG] ROOT=${ROOT}"
echo "[CONFIG] EXP_DIR=${EXP_DIR}"
echo "[CONFIG] GPU_ID=${GPU_ID}"
echo "[CONFIG] EPOCHS=${EPOCHS} BATCH_SIZE=${BATCH_SIZE} NUM_WORKERS=${NUM_WORKERS} PATIENCE=${PATIENCE}"
echo "[CONFIG] TRAIN_USE_AMP=${TRAIN_USE_AMP}"
echo "[CONFIG] ABLATIONS=${ABLATIONS}"
echo "[CONFIG] FEATURE_GPU_IDS=${FEATURE_GPU_IDS}"
echo "[CONFIG] FEATURE_PROCS_PER_GPU=${FEATURE_PROCS_PER_GPU}"
echo "[CONFIG] FEATURE_GPUS=${FEATURE_GPUS}"
echo "[CONFIG] OMP_NUM_THREADS=${OMP_NUM_THREADS}"
echo "[CONFIG] PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
echo "[CONFIG] CHARSIU_TOKENIZER=${CHARSIU_TOKENIZER}"
echo "[CONFIG] CHARSIU_ALIGNER=${CHARSIU_ALIGNER}"

rewrite_manifest() {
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
        if limit > 0 and written >= limit:
            break
print(f"wrote {written} rows to {dst}")
PY
}

run_step() {
  local name=$1
  shift
  local done_file="${EXP_DIR}/status/${name}.done"
  local running_file="${EXP_DIR}/status/${name}.running"
  local failed_file="${EXP_DIR}/status/${name}.failed"
  local log_file="${EXP_DIR}/logs/${name}.log"
  if [[ -f "${done_file}" ]]; then
    echo "[SKIP] ${name} already done"
    return 0
  fi
  echo "RUNNING $(date -Is)" > "${running_file}"
  rm -f "${failed_file}"
  echo "[STEP] ${name} $(date -Is)"
  if "$@" > "${log_file}" 2>&1; then
    echo "DONE $(date -Is)" > "${done_file}"
    rm -f "${running_file}"
    echo "[DONE] ${name}"
  else
    local rc=$?
    echo "FAILED rc=${rc} $(date -Is)" > "${failed_file}"
    rm -f "${running_file}"
    echo "[FAILED] ${name}, see ${log_file}" >&2
    return "${rc}"
  fi
}

run_feature_shards() {
  local name=$1
  local manifest=$2
  local gpus_raw=${3:-${FEATURE_GPUS}}
  local done_file="${EXP_DIR}/status/${name}.done"
  local running_file="${EXP_DIR}/status/${name}.running"
  local failed_file="${EXP_DIR}/status/${name}.failed"
  local pid_file="${EXP_DIR}/status/${name}.pids"
  if [[ -f "${done_file}" ]]; then
    echo "[SKIP] ${name} already done"
    return 0
  fi

  read -r -a shard_gpus <<< "${gpus_raw}"
  if [[ ${#shard_gpus[@]} -lt 1 ]]; then
    echo "No GPUs configured for ${name}" >&2
    return 2
  fi
  for gpu in "${shard_gpus[@]}"; do
    if [[ "${gpu}" == "3" ]]; then
      echo "GPU 3 is prohibited for ${name}." >&2
      return 2
    fi
  done

  echo "RUNNING $(date -Is) gpus=${shard_gpus[*]}" > "${running_file}"
  rm -f "${failed_file}" "${pid_file}"
  echo "[STEP] ${name} parallel shards=$((${#shard_gpus[@]})) gpus=${shard_gpus[*]} $(date -Is)"

  local pids=()
  local shard_index=0
  local num_shards=${#shard_gpus[@]}
  for gpu in "${shard_gpus[@]}"; do
    local shard_log="${EXP_DIR}/logs/${name}.shard${shard_index}.gpu${gpu}.log"
    local shard_error_log="${EXP_DIR}/logs/errors_${name}.shard${shard_index}.gpu${gpu}.txt"
    (
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export PYTHONNOUSERSITE=1
      export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
      export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
      export TMPDIR="${TMPDIR}"
      export TMP="${TMP}"
      export TEMP="${TEMP}"
      export XDG_CACHE_HOME="${XDG_CACHE_HOME}"
      export HF_HOME="${HF_HOME}"
      export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
      export TORCH_HOME="${TORCH_HOME}"
      export MPLCONFIGDIR="${MPLCONFIGDIR}"
      export CHARSIU_TOKENIZER="${CHARSIU_TOKENIZER}"
      export CHARSIU_ALIGNER="${CHARSIU_ALIGNER}"
      cd "${ROOT}"
      "${PYTHON}" get_training_features.py \
        --train-list "${manifest}" \
        --wav-dir "${DATA_DIR}" \
        --feature-root "${FEATURE_ROOT}" \
        --whisper-model "${WHISPER_MODEL}" \
        --max-competitors-per-word 3 \
        --num-dictionary-neighbors 2 \
        --max-phoneme-distance 2 \
        --semantic-feature-dir "${SEMANTIC_DIR}" \
        --skip-existing \
        --num-shards "${num_shards}" \
        --shard-index "${shard_index}" \
        --error-list "${shard_error_log}"
    ) > "${shard_log}" 2>&1 &
    local pid=$!
    pids+=("${pid}")
    echo "shard=${shard_index} gpu=${gpu} pid=${pid} log=${shard_log}" | tee -a "${pid_file}"
    shard_index=$((shard_index + 1))
  done

  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if [[ "${failed}" != "0" ]]; then
    echo "FAILED $(date -Is)" > "${failed_file}"
    rm -f "${running_file}"
    echo "[FAILED] ${name}; inspect ${EXP_DIR}/logs/${name}.shard*.log" >&2
    return 1
  fi
  echo "DONE $(date -Is)" > "${done_file}"
  rm -f "${running_file}"
  echo "[DONE] ${name}"
}

TRAIN_MANIFEST="${EXP_DIR}/manifests/train_manifest.jsonl"
VAL_MANIFEST="${EXP_DIR}/manifests/val_manifest.jsonl"
TEST_MANIFEST="${EXP_DIR}/manifests/test_manifest.jsonl"

run_step rewrite_train_manifest rewrite_manifest "${TRAIN_FULL}" "${TRAIN_MANIFEST}" "${TRAIN_LIMIT}"
run_step rewrite_val_manifest rewrite_manifest "${VAL_FULL}" "${VAL_MANIFEST}" "${VAL_LIMIT}"
run_step rewrite_test_manifest rewrite_manifest "${TEST_FULL}" "${TEST_MANIFEST}" "${TEST_LIMIT}"

cat > "${EXP_DIR}/config.json" <<EOF
{
  "task": "v2_full_visual_semantic_open_pronunciation_diagnosis",
  "root": "${ROOT}",
  "exp_dir": "${EXP_DIR}",
  "gpu_id": "${GPU_ID}",
  "train_full": "${TRAIN_FULL}",
  "val_full": "${VAL_FULL}",
  "test_full": "${TEST_FULL}",
  "score_json": "${SCORE_JSON}",
  "data_dir": "${DATA_DIR}",
  "feature_root": "${FEATURE_ROOT}",
  "semantic_feature_dir": "${SEMANTIC_DIR}",
  "competitor_feature_dir": "${COMPETITOR_DIR}",
  "clip_model": "${CLIP_MODEL}",
  "whisper_model": "${WHISPER_MODEL}",
  "fairseq_base": "${FAIRSEQ_BASE}",
  "epochs": ${EPOCHS},
  "batch_size": ${BATCH_SIZE},
  "num_workers": ${NUM_WORKERS},
  "patience": ${PATIENCE},
  "ablations": "${ABLATIONS}"
}
EOF

run_step audit_manifest "${PYTHON}" audit_flickr8k_v2_dataset.py \
  --manifest train="${TRAIN_MANIFEST}" \
  --manifest val="${VAL_MANIFEST}" \
  --manifest test="${TEST_MANIFEST}" \
  --output-json "${EXP_DIR}/audit_manifest.json"

run_step semantic_train_initial "${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${TRAIN_MANIFEST}" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda \
  --skip-existing

run_step semantic_val_initial "${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${VAL_MANIFEST}" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda \
  --skip-existing

if [[ "${RUN_TEST_FEATURES}" == "1" ]]; then
  run_step semantic_test_initial "${PYTHON}" prepare_multimodal_semantic_features.py \
    --manifest "${TEST_MANIFEST}" \
    --clip-model "${CLIP_MODEL}" \
    --output-dir "${SEMANTIC_DIR}" \
    --competitor-dir "${COMPETITOR_DIR}" \
    --device cuda \
    --skip-existing
fi

run_feature_shards features_train "${TRAIN_MANIFEST}" "${FEATURE_GPUS}"

run_feature_shards features_val "${VAL_MANIFEST}" "${FEATURE_GPUS}"

if [[ "${RUN_TEST_FEATURES}" == "1" ]]; then
  run_feature_shards features_test "${TEST_MANIFEST}" "${FEATURE_GPUS}"
fi

run_step semantic_train_refresh "${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${TRAIN_MANIFEST}" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda

run_step semantic_val_refresh "${PYTHON}" prepare_multimodal_semantic_features.py \
  --manifest "${VAL_MANIFEST}" \
  --clip-model "${CLIP_MODEL}" \
  --output-dir "${SEMANTIC_DIR}" \
  --competitor-dir "${COMPETITOR_DIR}" \
  --device cuda

if [[ "${RUN_TEST_FEATURES}" == "1" ]]; then
  run_step semantic_test_refresh "${PYTHON}" prepare_multimodal_semantic_features.py \
    --manifest "${TEST_MANIFEST}" \
    --clip-model "${CLIP_MODEL}" \
    --output-dir "${SEMANTIC_DIR}" \
    --competitor-dir "${COMPETITOR_DIR}" \
    --device cuda
fi

run_step audit_features "${PYTHON}" audit_flickr8k_v2_dataset.py \
  --manifest train="${TRAIN_MANIFEST}" \
  --manifest val="${VAL_MANIFEST}" \
  --manifest test="${TEST_MANIFEST}" \
  --feature-root "${FEATURE_ROOT}" \
  --semantic-feature-dir "${SEMANTIC_DIR}" \
  --competitor-feature-dir "${COMPETITOR_DIR}" \
  --limit-torch-loads 1000 \
  --output-json "${EXP_DIR}/audit_features.json"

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

if [[ "${TRAIN_USE_AMP}" == "1" ]]; then
  COMMON_MODEL_ARGS+=(--amp)
fi

run_ablation() {
  local name=$1
  shift
  local outdir="${ABLATION_ROOT}/${name}"
  mkdir -p "${outdir}/PRO"
  run_step "train_${name}" "${PYTHON}" model_assessment.py \
    "${COMMON_MODEL_ARGS[@]}" \
    --outdir "${outdir}" \
    --experiment-name "${name}" \
    "$@"
}

for ablation in ${ABLATIONS}; do
  case "${ablation}" in
    A0)
      run_ablation A0_baseline_no_v2 \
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
      ;;
    A1)
      run_ablation A1_mdd_phone \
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
      ;;
    A2)
      run_ablation A2_semantic_contrastive \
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
      ;;
    A3)
      run_ablation A3_trimodal_static_gate \
        --gate-mode static_uniform \
        --modality-dropout 0.0 \
        --contrastive-scoring semantic_cosine \
        --phone-loss-weight 1.0 \
        --mdd-loss-weight 0.3 \
        --contrast-loss-weight 0.1 \
        --tri-loss-weight 0.1 \
        --confidence-loss-weight 0.0 \
        --gate-regularization-weight 0.0
      ;;
    A4)
      run_ablation A4_full_dynamic_gate \
        --gate-mode dynamic \
        --modality-dropout 0.15 \
        --contrastive-scoring semantic_cosine \
        --phone-loss-weight 1.0 \
        --mdd-loss-weight 0.3 \
        --contrast-loss-weight 0.1 \
        --tri-loss-weight 0.1 \
        --confidence-loss-weight 0.1 \
        --gate-regularization-weight 0.01
      ;;
    *)
      echo "Unknown ablation: ${ablation}" >&2
      exit 2
      ;;
  esac
done

echo "DONE $(date -Is)" | tee "${EXP_DIR}/status/pipeline.done"
rm -f "${EXP_DIR}/status/pipeline.running"
echo "[DONE] EXP_DIR=${EXP_DIR}"
