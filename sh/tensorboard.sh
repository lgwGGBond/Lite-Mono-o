#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# =========================
# 可修改配置
# =========================
# TensorBoard 要读取的训练结果目录。
# 默认读取本项目的 all_run，也就是：
#   /home/yxy/lgw/Lite-Mono-o/all_run
#
# 如果你只想看某一次训练，可以改成：
#   TB_LOGDIR="${PROJECT_DIR}/all_run/run1"
#   TB_LOGDIR="${PROJECT_DIR}/all_run/run2"
#
# 如果要看其他项目，直接写绝对路径，例如：
#   TB_LOGDIR="/home/yxy/lgw/Lite-Mono-ir/allrun_pscd_final"
TB_LOGDIR="${PROJECT_DIR}/all_run"

# 默认端口。执行脚本时也可以临时指定端口：
#   /home/yxy/lgw/Lite-Mono-o/sh/tensorboard.sh 6007
PORT="${1:-6006}"

# 远程访问用 0.0.0.0；只允许本机访问可改成 127.0.0.1
HOST="0.0.0.0"

# =========================
# 通常不用修改
# =========================
LOG_DIR="${SCRIPT_DIR}/logs"
LOG_FILE="${LOG_DIR}/tensorboard_${PORT}.log"
PID_FILE="${LOG_DIR}/tensorboard_${PORT}.pid"
STATE_FILE="${LOG_DIR}/tensorboard_${PORT}.state"
LATEST_STATE_FILE="${LOG_DIR}/tensorboard_latest.state"

mkdir -p "${LOG_DIR}" "${TB_LOGDIR}"

if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "TensorBoard is already running on port ${PORT}, PID $(cat "${PID_FILE}")"
  echo "Log: ${LOG_FILE}"
  exit 0
fi

TB_CMD=(
  /home/yxy/miniconda3/envs/litemono/bin/tensorboard
  --logdir "${TB_LOGDIR}" \
  --host "${HOST}"
  --port "${PORT}"
)

nohup "${TB_CMD[@]}" > "${LOG_FILE}" 2>&1 &

echo "$!" > "${PID_FILE}"

# 不要删除这个状态文件写入逻辑。
# stop_tensorboard.sh 会读取这里记录的“实际启动方式”来关闭 TensorBoard。
# 这样即使你之后修改了上面的 TB_LOGDIR / PORT / HOST，也能关闭上一次启动的进程。
{
  printf 'PID=%q\n' "$(cat "${PID_FILE}")"
  printf 'PORT=%q\n' "${PORT}"
  printf 'HOST=%q\n' "${HOST}"
  printf 'TB_LOGDIR=%q\n' "${TB_LOGDIR}"
  printf 'LOG_FILE=%q\n' "${LOG_FILE}"
  printf 'PID_FILE=%q\n' "${PID_FILE}"
  printf 'START_SCRIPT=%q\n' "${BASH_SOURCE[0]}"
  printf 'COMMAND=%s\n' "$(printf '%q ' "${TB_CMD[@]}")"
} > "${STATE_FILE}"
cp "${STATE_FILE}" "${LATEST_STATE_FILE}"

echo "TensorBoard started"
echo "PID: $(cat "${PID_FILE}")"
echo "Logdir: ${TB_LOGDIR}"
echo "Log: ${LOG_FILE}"
echo "URL: http://127.0.0.1:${PORT}"
