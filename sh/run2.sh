#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

RUN_ID="run2"
GPU_ID="7"
MODEL="lite-mono-8m"
OUTPUT_DIR="${PROJECT_DIR}/all_run/${RUN_ID}"
LOG_DIR="${SCRIPT_DIR}/logs"
STAMP="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/${RUN_ID}_${STAMP}.log"
LATEST_LOG="${LOG_DIR}/${RUN_ID}_latest.log"
PID_FILE="${LOG_DIR}/${RUN_ID}.pid"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
cd "${PROJECT_DIR}"

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

CMD=(
  /home/yxy/miniconda3/envs/litemono/bin/python -u train.py
  --data_path /home/yxy/lgw/split_data
  --dataset custom
  --split custom
  --model "${MODEL}"
  --model_name "${RUN_ID}"
  --log_dir "${PROJECT_DIR}/all_run"
  --height 480
  --width 640
  --batch_size 8
  --num_epochs 60
  --num_workers 12
  --seed 42
  --save_frequency 1
  --log_frequency 250
  --weights_init scratch
  --mypretrain "${PROJECT_DIR}/setting/weights/lite_mono_8m_imagenet.pth"
  --lr 0.0001 5e-6 61 0.0001 1e-5 61
)

echo "$$" > "${PID_FILE}"
ln -sfn "${LOG_FILE}" "${LATEST_LOG}"

{
  echo "Run: ${RUN_ID}"
  echo "Model: ${MODEL}"
  echo "GPU: ${GPU_ID}"
  echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Output: ${OUTPUT_DIR}"
  echo "Log: ${LOG_FILE}"
  printf 'Command:'
  printf ' %q' "${CMD[@]}"
  echo
  echo
} | tee -a "${LOG_FILE}"

set +e
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
status=${PIPESTATUS[0]}
set -e

{
  echo
  echo "Finished: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Exit code: ${status}"
} | tee -a "${LOG_FILE}"

exit "${status}"
