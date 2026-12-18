#!/usr/bin/env bash
set -euo pipefail

show_usage() {
  cat <<'EOF'
Uso: ./transcribir.sh <ruta_al_zip_o_video> [nombre_exacto_video.mp4]
  1 video (ZIP): ./transcribir.sh ./clases.zip "Clase 01.mp4"
  Lote (ZIP)   : ./transcribir.sh ./clases.zip
  Video suelto : ./transcribir.sh ./clase.mp4
Perfil CPU fijo (i9-10850KF): faster-whisper cpu/int8, 10 hilos, 1 worker, beam 2, bloques 60s.
Opcionales: TRANSCRIBE_ENGINE, TRANSCRIBE_MODEL, TRANSCRIBE_BATCH_SIZE, TRANSCRIBE_BEAM_SIZE, TRANSCRIBE_SRT=1.
EOF
}

is_truthy() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|si|SI|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

is_falsy() {
  case "${1:-}" in
    0|false|FALSE|no|NO|off|OFF) return 0 ;;
    *) return 1 ;;
  esac
}

find_system_python() {
  local check_code="import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
  if command -v python3 >/dev/null 2>&1 && python3 -c "$check_code" >/dev/null 2>&1; then
    SYS_PYTHON=(python3)
    return 0
  fi
  if command -v python >/dev/null 2>&1 && python -c "$check_code" >/dev/null 2>&1; then
    SYS_PYTHON=(python)
    return 0
  fi
  if command -v py >/dev/null 2>&1 && py -3 -c "$check_code" >/dev/null 2>&1; then
    SYS_PYTHON=(py -3)
    return 0
  fi
  return 1
}

resolve_venv_python() {
  local venv_dir="$1"
  if [[ -x "$venv_dir/Scripts/python.exe" ]]; then
    VENV_PYTHON="$venv_dir/Scripts/python.exe"
    return 0
  elif [[ -x "$venv_dir/bin/python" ]]; then
    VENV_PYTHON="$venv_dir/bin/python"
    return 0
  fi
  return 1
}

cleanup_incomplete_venv() {
  local venv_dir="$1"
  if [[ -d "$venv_dir" ]]; then
    echo "[SETUP] Limpiando entorno virtual incompleto..." >&2
    rm -rf "$venv_dir" || echo "[WARN] No se pudo borrar completamente '$venv_dir'. Borralo manualmente antes de reintentar." >&2
  fi
}

setup_venv() {
  local venv_dir="$1"
  local req_file="$2"

  if [[ ! -f "$req_file" ]]; then
    echo "[ERROR] No se encontro '$req_file' para instalar dependencias." >&2
    exit 1
  fi

  local -a SYS_PYTHON=()
  if ! find_system_python; then
    echo "[ERROR] No se encontro Python 3.10+ en el sistema (se probo 'python3', 'python' y 'py -3'). Instalalo y reinicia la terminal." >&2
    exit 1
  fi

  echo "[SETUP] Preparando entorno virtual por primera vez..."
  if [[ -d "$venv_dir" ]]; then
    cleanup_incomplete_venv "$venv_dir"
  fi

  trap 'cleanup_incomplete_venv "$VENV_DIR"; exit 1' INT TERM

  echo "[SETUP] Creando .venv..."
  if ! "${SYS_PYTHON[@]}" -m venv "$venv_dir" || ! resolve_venv_python "$venv_dir"; then
    echo "[ERROR] Fallo la creacion del entorno virtual (.venv)." >&2
    cleanup_incomplete_venv "$venv_dir"
    exit 1
  fi

  echo "[SETUP] Actualizando pip..."
  if ! "$VENV_PYTHON" -m pip install --upgrade pip; then
    echo "[ERROR] Fallo la actualizacion de pip dentro de .venv." >&2
    cleanup_incomplete_venv "$venv_dir"
    exit 1
  fi

  echo "[SETUP] Instalando dependencias desde requirements.txt (puede demorar unos minutos la primera vez)..."
  if ! "$VENV_PYTHON" -m pip install -r "$req_file"; then
    echo "[ERROR] Fallo la instalacion de requirements.txt. Verifica tu conexion a internet y reintenta." >&2
    cleanup_incomplete_venv "$venv_dir"
    exit 1
  fi

  trap - INT TERM
  echo "[SETUP] Entorno virtual listo."
}

if [[ $# -eq 0 ]]; then
  show_usage
  exit 1
fi

case "$1" in
  -h|--help)
    show_usage
    exit 0
    ;;
esac

if [[ $# -gt 2 ]]; then
  echo "[ERROR] Se recibieron demasiados argumentos ($#). Si la ruta o el nombre del video tienen espacios, encerralos entre comillas dobles (\"...\")." >&2
  show_usage
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN_PY="$SCRIPT_DIR/main.py"
VENV_DIR="$SCRIPT_DIR/.venv"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements.txt"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[ERROR] No se encontro 'ffmpeg' en el PATH. Instalalo (Windows: winget install Gyan.FFmpeg) y reinicia la terminal." >&2
  exit 1
fi

INPUT_PATH="$1"
if [[ ! -e "$INPUT_PATH" ]]; then
  echo "[ERROR] No existe la ruta indicada: '$INPUT_PATH'" >&2
  exit 1
fi

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

VENV_PYTHON=""
if ! resolve_venv_python "$VENV_DIR"; then
  setup_venv "$VENV_DIR" "$REQUIREMENTS_FILE"
fi

ENGINE="${TRANSCRIBE_ENGINE:-faster-whisper}"
DEVICE="${TRANSCRIBE_DEVICE:-cpu}"
COMPUTE_TYPE="${TRANSCRIBE_COMPUTE_TYPE:-int8}"
if [[ "$ENGINE" == "whisper-cpp-vulkan" ]]; then
  DEFAULT_THREADS=6
  DEFAULT_BEAM=1
else
  DEFAULT_THREADS=10
  DEFAULT_BEAM=2
fi
CPU_THREADS="${TRANSCRIBE_CPU_THREADS:-$DEFAULT_THREADS}"
BEAM_SIZE="${TRANSCRIBE_BEAM_SIZE:-$DEFAULT_BEAM}"
TIMESTAMP_MODE="${TRANSCRIBE_TIMESTAMP_MODE:-block}"
TIMESTAMP_INTERVAL="${TRANSCRIBE_TIMESTAMP_INTERVAL:-60}"

CLI_ARGS=(
  "$MAIN_PY"
  "$INPUT_PATH"
  --engine "$ENGINE"
  --device "$DEVICE"
  --compute-type "$COMPUTE_TYPE"
  --cpu-threads "$CPU_THREADS"
  --num-workers 1
  --beam-size "$BEAM_SIZE"
  --timestamp-mode "$TIMESTAMP_MODE"
  --timestamp-interval "$TIMESTAMP_INTERVAL"
)

if [[ $# -eq 2 && -n "${2:-}" ]]; then
  CLI_ARGS+=(--target-video "$2")
fi

if [[ -n "${TRANSCRIBE_MODEL:-}" ]]; then
  CLI_ARGS+=(--model "$TRANSCRIBE_MODEL")
fi

if [[ -n "${TRANSCRIBE_BATCH_SIZE:-}" ]]; then
  CLI_ARGS+=(--batch-size "$TRANSCRIBE_BATCH_SIZE")
fi

if [[ -n "${TRANSCRIBE_VAD_MIN_SILENCE_MS:-}" ]]; then
  CLI_ARGS+=(--vad-min-silence-ms "$TRANSCRIBE_VAD_MIN_SILENCE_MS")
fi

if [[ -n "${TRANSCRIBE_VAD_SPEECH_PAD_MS:-}" ]]; then
  CLI_ARGS+=(--vad-speech-pad-ms "$TRANSCRIBE_VAD_SPEECH_PAD_MS")
fi

if [[ -n "${TRANSCRIBE_INITIAL_PROMPT:-}" ]]; then
  CLI_ARGS+=(--initial-prompt "$TRANSCRIBE_INITIAL_PROMPT")
fi

if [[ -n "${TRANSCRIBE_CONTEXT_NOTE:-}" ]]; then
  CLI_ARGS+=(--context-note "$TRANSCRIBE_CONTEXT_NOTE")
fi

if is_truthy "${TRANSCRIBE_USE_DEFAULT_ELECTRONICS_CONTEXT:-}"; then
  CLI_ARGS+=(--use-default-electronics-context)
fi

if is_truthy "${TRANSCRIBE_NO_CONTEXT_NOTE:-}"; then
  CLI_ARGS+=(--no-context-note)
fi

if [[ -n "${TRANSCRIBE_WHISPER_CPP_BIN:-}" ]]; then
  CLI_ARGS+=(--whisper-cpp-bin "$TRANSCRIBE_WHISPER_CPP_BIN")
fi

if [[ -n "${TRANSCRIBE_WHISPER_CPP_MODEL:-}" ]]; then
  CLI_ARGS+=(--whisper-cpp-model "$TRANSCRIBE_WHISPER_CPP_MODEL")
fi

if [[ -n "${TRANSCRIBE_BEST_OF:-}" ]]; then
  CLI_ARGS+=(--whisper-cpp-best-of "$TRANSCRIBE_BEST_OF")
fi

if [[ -n "${TRANSCRIBE_VAD_MODEL:-}" ]]; then
  CLI_ARGS+=(--whisper-cpp-vad-model "$TRANSCRIBE_VAD_MODEL")
fi

if is_truthy "${TRANSCRIBE_NO_FLASH_ATTN:-}"; then
  CLI_ARGS+=(--whisper-cpp-no-flash-attn)
elif is_falsy "${TRANSCRIBE_NO_FLASH_ATTN:-}"; then
  CLI_ARGS+=(--no-whisper-cpp-no-flash-attn)
fi

if is_truthy "${TRANSCRIBE_DISABLE_COOPMAT:-}"; then
  CLI_ARGS+=(--whisper-cpp-disable-coopmat)
elif is_falsy "${TRANSCRIBE_DISABLE_COOPMAT:-}"; then
  CLI_ARGS+=(--no-whisper-cpp-disable-coopmat)
fi

if is_truthy "${TRANSCRIBE_DISABLE_F16:-}"; then
  CLI_ARGS+=(--whisper-cpp-disable-f16)
elif is_falsy "${TRANSCRIBE_DISABLE_F16:-}"; then
  CLI_ARGS+=(--no-whisper-cpp-disable-f16)
fi

if is_truthy "${TRANSCRIBE_SUPPRESS_NST:-}"; then
  CLI_ARGS+=(--whisper-cpp-suppress-nst)
elif is_falsy "${TRANSCRIBE_SUPPRESS_NST:-}"; then
  CLI_ARGS+=(--no-whisper-cpp-suppress-nst)
fi

if is_truthy "${TRANSCRIBE_VAD:-}"; then
  CLI_ARGS+=(--whisper-cpp-vad)
elif is_falsy "${TRANSCRIBE_VAD:-}"; then
  CLI_ARGS+=(--no-whisper-cpp-vad)
fi

if [[ -n "${TRANSCRIBE_LANG:-}" ]]; then
  CLI_ARGS+=(--lang "$TRANSCRIBE_LANG")
fi

if [[ -n "${TRANSCRIBE_OUTPUT_DIR:-}" ]]; then
  CLI_ARGS+=(--output-dir "$TRANSCRIBE_OUTPUT_DIR")
fi

if is_truthy "${TRANSCRIBE_SRT:-}"; then
  CLI_ARGS+=(--srt)
fi

if is_truthy "${TRANSCRIBE_KEEP_AUDIO:-}"; then
  CLI_ARGS+=(--keep-audio)
fi

if is_truthy "${TRANSCRIBE_NO_PREV_TEXT:-}"; then
  CLI_ARGS+=(--no-condition-on-previous-text)
fi

exec "$VENV_PYTHON" "${CLI_ARGS[@]}"
