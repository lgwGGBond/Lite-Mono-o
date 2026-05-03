#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

START_SCRIPT="${SCRIPT_DIR}/tensorboard.sh"
LOG_DIR="${SCRIPT_DIR}/logs"

# 默认关闭最近一次由 tensorboard.sh 启动的 TensorBoard。
# 如果你想关闭指定端口，可以传端口：
#   /home/yxy/lgw/Lite-Mono-o/sh/stop_tensorboard.sh 6007
if [ "${1:-}" != "" ]; then
  STATE_FILE="${LOG_DIR}/tensorboard_${1}.state"
else
  STATE_FILE="${LOG_DIR}/tensorboard_latest.state"
fi

echo "TensorBoard start script:"
echo "  ${START_SCRIPT}"
echo

if [ -f "${START_SCRIPT}" ]; then
  echo "Current configurable lines in tensorboard.sh:"
  grep -nE '^(TB_LOGDIR|PORT|HOST)=|tensorboard|--logdir|--host|--port|STATE_FILE|LATEST_STATE_FILE' "${START_SCRIPT}" || true
  echo
fi

PID=""
PORT=""
HOST=""
TB_LOGDIR=""
LOG_FILE=""
PID_FILE=""
COMMAND=""

read_state_value() {
  local key="$1"
  local file="$2"
  grep -m1 "^${key}=" "${file}" | cut -d= -f2- || true
}

if [ -f "${STATE_FILE}" ]; then
  # 这个 state 文件由 tensorboard.sh 自动生成，只记录上一次实际启动方式。
  # 逐行解析，不 source 执行，避免 COMMAND 这类内容被当作 shell 命令运行。
  PID="$(read_state_value "PID" "${STATE_FILE}")"
  PORT="$(read_state_value "PORT" "${STATE_FILE}")"
  HOST="$(read_state_value "HOST" "${STATE_FILE}")"
  TB_LOGDIR="$(read_state_value "TB_LOGDIR" "${STATE_FILE}")"
  LOG_FILE="$(read_state_value "LOG_FILE" "${STATE_FILE}")"
  PID_FILE="$(read_state_value "PID_FILE" "${STATE_FILE}")"
  COMMAND="$(read_state_value "COMMAND" "${STATE_FILE}")"
  echo "Last recorded TensorBoard launch:"
  echo "  State:   ${STATE_FILE}"
  echo "  PID:     ${PID:-unknown}"
  echo "  Port:    ${PORT:-unknown}"
  echo "  Host:    ${HOST:-unknown}"
  echo "  Logdir:  ${TB_LOGDIR:-unknown}"
  echo "  Log:     ${LOG_FILE:-unknown}"
  echo "  Command: ${COMMAND:-unknown}"
  echo
else
  echo "No state file found: ${STATE_FILE}"
  echo "Falling back to PID files and process search."
  echo
fi

stopped=0

stop_pid() {
  local pid="$1"
  if [ -z "${pid}" ]; then
    return 0
  fi

  if kill -0 "${pid}" 2>/dev/null; then
    echo "Process command:"
    ps -fp "${pid}" || true
    echo "Stopping TensorBoard PID ${pid}..."
    kill "${pid}" 2>/dev/null || true
    sleep 2
    if kill -0 "${pid}" 2>/dev/null; then
      echo "PID ${pid} did not stop after SIGTERM, sending SIGKILL..."
      kill -9 "${pid}" 2>/dev/null || true
    fi
    stopped=1
  fi
}

stop_pid "${PID:-}"

if [ "${stopped}" -eq 0 ] && [ -n "${PID_FILE:-}" ] && [ -f "${PID_FILE}" ]; then
  pid_from_file="$(cat "${PID_FILE}")"
  echo "Trying PID file: ${PID_FILE} -> ${pid_from_file}"
  stop_pid "${pid_from_file}"
fi

if [ "${stopped}" -eq 0 ] && [ -n "${PORT:-}" ]; then
  matching_pids="$(pgrep -f "tensorboard.*--port ${PORT}" || true)"
  if [ -n "${matching_pids}" ]; then
    echo "TensorBoard processes matching port ${PORT}:"
    ps -fp ${matching_pids} || true
    kill ${matching_pids} 2>/dev/null || true
    stopped=1
  fi
fi

if [ "${stopped}" -eq 0 ] && [ -n "${TB_LOGDIR:-}" ]; then
  matching_pids="$(pgrep -f "tensorboard.*--logdir ${TB_LOGDIR}" || true)"
  if [ -n "${matching_pids}" ]; then
    echo "TensorBoard processes matching logdir ${TB_LOGDIR}:"
    ps -fp ${matching_pids} || true
    kill ${matching_pids} 2>/dev/null || true
    stopped=1
  fi
fi

if [ "${stopped}" -eq 0 ]; then
  echo "No running TensorBoard process found from the recorded launch."
else
  echo "TensorBoard stop requested."
fi

rm -f "${PID_FILE:-}" "${STATE_FILE}" 2>/dev/null || true
if [ "${STATE_FILE}" != "${LOG_DIR}/tensorboard_latest.state" ]; then
  rm -f "${LOG_DIR}/tensorboard_latest.state" 2>/dev/null || true
fi

echo
echo "To start again:"
echo "  ${START_SCRIPT}${PORT:+ ${PORT}}"
