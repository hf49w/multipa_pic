#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/DATA_2/guest/MultiPA_pic}
EXP=${EXP:-$(readlink -f "${ROOT}/experiments/v2_full_latest")}

if [[ ! -d "${EXP}" ]]; then
  echo "Experiment directory not found: ${EXP}" >&2
  exit 1
fi

echo "EXP=${EXP}"
if [[ -f "${EXP}/pipeline.pid" ]]; then
  PID=$(cat "${EXP}/pipeline.pid")
  echo "PID=${PID}"
  ps -fp "${PID}" || true
  pstree -ap "${PID}" 2>/dev/null | head -60 || true
fi

echo
echo "[status]"
ls -la "${EXP}/status" 2>/dev/null || true
for pid_file in "${EXP}"/status/*.pids; do
  if [[ -f "${pid_file}" ]]; then
    echo
    echo "[$(basename "${pid_file}")]"
    cat "${pid_file}"
  fi
done

echo
echo "[feature counts]"
for subdir in \
  multimodal_semantic \
  pred_words_gt \
  pred_phones_gt \
  features_p \
  features_w \
  phone_vector \
  gt_word_embed \
  asr_word_embed \
  word_phone_map \
  competitors
do
  dir="${EXP}/feature_base/${subdir}"
  if [[ -d "${dir}" ]]; then
    count=$(find "${dir}" -maxdepth 1 -type f -name '*.pt' | wc -l)
    size=$(du -sh "${dir}" | awk '{print $1}')
    printf "%-24s %8s files %8s\n" "${subdir}" "${count}" "${size}"
  fi
done

echo
echo "[pipeline tail]"
tail -40 "${EXP}/pipeline.log" 2>/dev/null || true

echo
echo "[latest logs]"
ls -lt "${EXP}/logs" 2>/dev/null | head -12 || true

echo
echo "[active shard tails]"
current_pid_file="${EXP}/status/features_train.pids"
if [[ -f "${current_pid_file}" ]]; then
  while IFS= read -r line; do
    log=$(printf '%s\n' "${line}" | sed -n 's/.* log=\(.*\)$/\1/p')
    if [[ -f "${log}" ]]; then
      echo "--- $(basename "${log}")"
      tail -5 "${log}" || true
    fi
  done < "${current_pid_file}"
else
  for log in "${EXP}"/logs/features_train.shard*.log; do
    if [[ -f "${log}" ]]; then
      echo "--- $(basename "${log}")"
      tail -5 "${log}" || true
    fi
  done
fi

echo
echo "[gpu]"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits || true
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits || true
