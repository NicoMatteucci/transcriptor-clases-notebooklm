"""CLI para transcribir clases grabadas (ZIP o videos sueltos) hacia fuentes de NotebookLM."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import sys
import time
from typing import Literal
import zipfile

from src.asr_cleanup import clean_asr_repetitions
from src.extractor import (
    DEFAULT_CHUNK_SIZE,
    VIDEO_EXTENSIONS,
    AudioExtractionError,
    FFmpegNotFoundError,
    VideoEntry,
    build_video_entry_from_file,
    check_ffmpeg_available,
    extract_audio_from_file,
    extract_audio_from_zip,
    extract_audio_to_wav,
    extract_wav_from_zip,
    is_supported_video_path,
    list_zip_videos,
)
from src.manifest import upsert_manifest_entry, write_notebooklm_index
from src.run_logger import (
    DEFAULT_WATCHDOG_SECONDS,
    RunLogger,
    create_default_log_path,
)
from src.transcriber import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONTEXT_NOTE,
    DEFAULT_CPU_THREADS,
    DEFAULT_ELECTRONICA_PROMPT,
    DEFAULT_NUM_WORKERS,
    DEFAULT_VAD_MIN_SILENCE_MS,
    DEFAULT_VAD_SPEECH_PAD_MS,
    TranscriptionResult,
    WhisperTranscriber,
    format_timestamp_hms,
    format_transcript_srt,
    format_transcript_txt,
    resolve_runtime_config,
    write_text_atomic,
)
from src.whisper_cpp_backend import (
    DEFAULT_VULKAN_BEAM_SIZE,
    DEFAULT_VULKAN_BEST_OF,
    DEFAULT_VULKAN_CPU_THREADS,
    DEFAULT_VULKAN_MODEL,
    WhisperCppConfig,
    WhisperCppRuntimeError,
    WhisperCppSetupError,
    WhisperCppTranscriber,
    resolve_whisper_cpp_binary,
    resolve_whisper_cpp_model,
    resolve_whisper_cpp_vad_model,
)

SourceKind = Literal["zip", "video"]
EngineKind = Literal["faster-whisper", "whisper-cpp-vulkan"]
GUI_EVENT_PREFIX = "@@EVENT@@ "


def emit_gui_event(enabled: bool, event_type: str, **payload: object) -> None:
    """Emite una línea JSON estructurada para consumo en tiempo real desde la GUI."""
    if not enabled:
        return
    data = {"type": event_type, **payload}
    print(f"{GUI_EVENT_PREFIX}{json.dumps(data, ensure_ascii=False)}", flush=True)


@dataclass(frozen=True)
class ScheduledJob:
    """Unidad de trabajo programada para extracción y transcripción."""

    source_path: Path
    source_kind: SourceKind
    entry: VideoEntry
    output_stem: str


def _configure_console_utf8() -> None:
    """Reconfigura stdout y stderr a UTF-8 (errors='replace') para evitar UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _safe_unlink(path: Path) -> None:
    """Elimina un archivo ignorando errores de handles aún en liberación en Windows."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("El valor debe ser un entero mayor a 0.")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("El valor debe ser un entero mayor o igual a 0.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Define la interfaz de línea de comandos."""
    parser = argparse.ArgumentParser(
        prog="transcribir-clases",
        description=(
            "Extrae audio optimizado para voz desde videos dentro de archivos .zip "
            "(sin descomprimir el ZIP completo) o videos sueltos, y los transcribe "
            "localmente con faster-whisper (CPU/CUDA) o whisper.cpp (GPU AMD Vulkan) "
            "para usarlos como fuentes en NotebookLM."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help=(
            "Uno o más archivos .zip, archivos de video (.mp4, .mkv, .mov, .avi, .webm, .m4v) "
            "o carpetas que los contengan."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("salida_clases"),
        help="Directorio base de salida (default: salida_clases).",
    )
    parser.add_argument(
        "--engine",
        choices=["faster-whisper", "whisper-cpp-vulkan"],
        default="faster-whisper",
        help=(
            "Motor de transcripción: 'faster-whisper' (CPU int8 o NVIDIA CUDA) o "
            "'whisper-cpp-vulkan' (GPU AMD Vulkan vía whisper-cli.exe)."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            f"Modelo Whisper a usar (default: medium en CPU, large-v3 en CUDA, "
            f"{DEFAULT_VULKAN_MODEL} en Vulkan; ej. small, base, medium, large-v3-turbo, "
            "large-v3-turbo-q5_0, small-q5_1, medium-q5_0)."
        ),
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="es",
        help="Código de idioma (default: es). Usá 'auto' para detección automática.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Dispositivo para faster-whisper (default: auto -> prioriza CPU si no hay CUDA).",
    )
    parser.add_argument(
        "--compute-type",
        choices=["auto", "int8", "float16", "int8_float16", "int8_float32", "float32"],
        default="auto",
        help="Tipo de precisión de CTranslate2 (default: auto -> int8 en CPU, float16 en CUDA).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=_non_negative_int,
        default=None,
        help=(
            f"Hilos de CPU (default: {DEFAULT_CPU_THREADS} en CPU faster-whisper, "
            f"{DEFAULT_VULKAN_CPU_THREADS} en GPU Vulkan; 0 = automático)."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=_positive_int,
        default=DEFAULT_NUM_WORKERS,
        help=(
            f"Workers concurrentes de WhisperModel (default: {DEFAULT_NUM_WORKERS}, "
            "evita contención de caché/RAM en videos largos)."
        ),
    )
    parser.add_argument(
        "--beam-size",
        type=_positive_int,
        default=None,
        help="Beam size para decodificación (default: 2 en CPU, 5 en CUDA).",
    )
    parser.add_argument(
        "--batch-size",
        type=_non_negative_int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Tamaño de lote para faster-whisper: 0 o 1 usa transcripción secuencial; "
            ">= 2 activa BatchedInferencePipeline (ej. 8 para acelerar en CPU)."
        ),
    )
    parser.add_argument(
        "--vad-min-silence-ms",
        type=_non_negative_int,
        default=DEFAULT_VAD_MIN_SILENCE_MS,
        help=(
            f"Duración mínima de silencio en ms para el filtro VAD "
            f"(default: {DEFAULT_VAD_MIN_SILENCE_MS})."
        ),
    )
    parser.add_argument(
        "--vad-speech-pad-ms",
        type=_non_negative_int,
        default=DEFAULT_VAD_SPEECH_PAD_MS,
        help=(
            f"Padding de voz en ms antes y después de cada segmento VAD "
            f"(default: {DEFAULT_VAD_SPEECH_PAD_MS})."
        ),
    )
    parser.add_argument(
        "--no-condition-on-previous-text",
        action="store_true",
        default=False,
        help=(
            "Desactiva condition_on_previous_text en Whisper (por defecto el flag es False, "
            "manteniendo condition_on_previous_text=True; al pasarlo se envía False para "
            "reducir bucles de repetición en audios largos)."
        ),
    )
    parser.add_argument(
        "--initial-prompt",
        type=str,
        default="",
        help="Prompt/vocabulario técnico inicial para orientar el reconocimiento de voz.",
    )
    parser.add_argument(
        "--context-note",
        type=str,
        default="",
        help="Nota breve de contexto ASR insertada al inicio del .txt debajo del encabezado.",
    )
    parser.add_argument(
        "--no-context-note",
        action="store_true",
        default=False,
        help="Omite la nota de contexto en el .txt incluso si se activó el contexto por defecto.",
    )
    parser.add_argument(
        "--use-default-electronics-context",
        action="store_true",
        default=False,
        help=(
            "Aplica el vocabulario y la nota de contexto por defecto de Electrónica Aplicada "
            "(salvo que se sobrescriban con --initial-prompt / --context-note / --no-context-note)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-bin",
        type=Path,
        default=None,
        help=(
            "Ruta a whisper-cli.exe para --engine whisper-cpp-vulkan "
            "(si se omite, busca en tools/whisper_cpp/whisper-cli.exe o en PATH)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-model",
        type=Path,
        default=None,
        help=(
            "Ruta al modelo ggml-*.bin para --engine whisper-cpp-vulkan "
            "(si se omite, busca en models/ggml-<modelo>.bin o tools/whisper_cpp/)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-no-flash-attn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Desactiva Flash Attention (-nfa) en whisper.cpp Vulkan por estabilidad en drivers "
            "AMD Windows (default: True; usá --no-whisper-cpp-no-flash-attn para habilitarla)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-disable-coopmat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Define GGML_VK_DISABLE_COOPMAT=1 y GGML_VK_DISABLE_COOPMAT2=1 en whisper.cpp Vulkan "
            "para evitar cuelgues en AMD Windows (default: True)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-best-of",
        type=_positive_int,
        default=DEFAULT_VULKAN_BEST_OF,
        help=(
            f"Parámetro -bo (--best-of) para whisper.cpp Vulkan (default: {DEFAULT_VULKAN_BEST_OF}; "
            "evita que -bs 1 quede penalizado por el default interno -bo 5)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-suppress-nst",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Suprime tokens de no-voz (-sns / --suppress-nst) en whisper.cpp Vulkan "
            "(default: True)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-disable-f16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Define GGML_VK_DISABLE_F16=1 en whisper.cpp Vulkan para forzar FP32 "
            "(Safe Mode para drivers AMD inestables; default: False)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-vad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Habilita Silero VAD (--vad) en whisper.cpp Vulkan si está disponible el modelo "
            "ggml-silero-v6.2.0.bin (default: True)."
        ),
    )
    parser.add_argument(
        "--whisper-cpp-vad-model",
        type=Path,
        default=None,
        help=(
            "Ruta opcional al modelo Silero VAD para whisper.cpp Vulkan "
            "(si se omite, auto-detecta models/ggml-silero-v6.2.0.bin)."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=_positive_int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Tamaño de chunk de lectura del ZIP en bytes (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--timestamp-mode",
        choices=["block", "line"],
        default="block",
        help="Modo de timestamps en el .txt: 'block' (cada N seg) o 'line' (cada línea).",
    )
    parser.add_argument(
        "--timestamp-interval",
        type=_positive_int,
        default=60,
        help="Intervalo en segundos para --timestamp-mode block (default: 60; ej. 300 para 5 min).",
    )
    parser.add_argument(
        "--srt",
        action="store_true",
        help="Generar además subtítulos en salida_clases/srt/<clase>.srt.",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help=(
            "Conservar el audio extraído (.opus o .wav) en salida_clases/audio/ tras transcribir "
            "(si ya existe no vacío, se reutiliza sin re-extraer)."
        ),
    )
    parser.add_argument(
        "--clean-asr-loops",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Limpia automáticamente rachas degeneradas de caracteres y bucles de repetición ASR "
            "(default: True; usá --no-clean-asr-loops para desactivarlo)."
        ),
    )
    parser.add_argument(
        "--write-index",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Genera/actualiza <output_dir>/transcripts/00_INDICE.md para NotebookLM "
            "(default: True; usá --no-write-index para omitirlo)."
        ),
    )
    parser.add_argument(
        "--force",
        "--overwrite",
        dest="force",
        action="store_true",
        default=False,
        help=(
            "Volver a transcribir los videos seleccionados aunque ya exista su .txt "
            "(anula el [SKIP] por defecto)."
        ),
    )
    parser.add_argument(
        "--target-video",
        type=str,
        default=None,
        help=(
            "Procesar únicamente el video cuyo nombre de archivo exacto (basename, ignorando "
            "carpetas internas del .zip) coincida literalmente con este valor."
        ),
    )
    parser.add_argument(
        "--target-videos-file",
        type=Path,
        default=None,
        help=(
            "Archivo UTF-8 con una lista de nombres exactos de video (un basename por línea; "
            "ignora líneas vacías y comentarios con #). Compatible con --target-video y --limit."
        ),
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help=(
            "Recorte posicional: procesar como máximo N clases nuevas "
            "(compatible con --target-video y --target-videos-file)."
        ),
    )
    parser.add_argument(
        "--gui-events",
        action="store_true",
        default=False,
        help="Emite líneas estructuradas @@EVENT@@ {...} para integración con la interfaz gráfica.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help=(
            "Ruta del archivo .log persistente para esta corrida "
            "(si se omite, crea <output_dir>/logs/run_YYYYMMDD_HHMMSS_<pid>.log)."
        ),
    )
    parser.add_argument(
        "--watchdog-seconds",
        type=_non_negative_int,
        default=DEFAULT_WATCHDOG_SECONDS,
        help=(
            f"Intervalo del watchdog faulthandler en segundos "
            f"(default: {DEFAULT_WATCHDOG_SECONDS}; 0 = desactivado)."
        ),
    )
    return parser


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def _format_rtf(elapsed_seconds: float, audio_duration: float) -> str:
    if audio_duration <= 0:
        return "N/D"
    return f"{elapsed_seconds / audio_duration:.2f}x"


def collect_input_sources(inputs: list[Path]) -> list[tuple[Path, SourceKind]]:
    """Expande archivos .zip, videos sueltos y carpetas que contengan .zip y/o videos."""
    sources: list[tuple[Path, SourceKind]] = []
    seen: set[Path] = set()

    def _register(path: Path, kind: SourceKind) -> None:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            sources.append((path, kind))

    for raw_path in inputs:
        path = raw_path.expanduser()
        if path.is_dir():
            children = sorted(path.iterdir(), key=lambda p: p.name.casefold())
            for item in children:
                if not item.is_file() or item.name.startswith("._"):
                    continue
                suffix = item.suffix.lower()
                if suffix == ".zip":
                    _register(item, "zip")
                elif suffix in VIDEO_EXTENSIONS:
                    _register(item, "video")
        elif path.is_file():
            suffix = path.suffix.lower()
            if suffix == ".zip":
                _register(path, "zip")
            elif is_supported_video_path(path):
                _register(path, "video")
            else:
                print(f"[WARN] Se ignora '{path}': no es un .zip ni un video soportado.", flush=True)
        else:
            print(f"[ERROR] Ruta no encontrada: {path}", file=sys.stderr, flush=True)

    return sources


def load_target_videos_file(path: Path) -> list[str]:
    """Lee un archivo UTF-8 con un basename exacto por línea (ignora vacías y comentarios #)."""
    resolved = path.expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo indicado en --target-videos-file: {resolved}"
        )

    raw_text = resolved.read_text(encoding="utf-8-sig")
    targets: list[str] = []
    seen: set[str] = set()
    for raw_line in raw_text.splitlines():
        cleaned = raw_line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            targets.append(cleaned)

    if not targets:
        raise ValueError(
            f"El archivo '{resolved}' indicado en --target-videos-file no contiene "
            "ningún nombre de video válido."
        )
    return targets


def filter_scheduled_by_targets(
    scheduled: list[ScheduledJob],
    target_basenames: set[str],
) -> list[ScheduledJob]:
    """Filtra las entradas programadas cuyos basenames estén en target_basenames."""
    cleaned_targets = {name.strip() for name in target_basenames if name.strip()}
    if not cleaned_targets:
        return []
    return [job for job in scheduled if job.entry.basename in cleaned_targets]


def filter_scheduled_by_target(
    scheduled: list[ScheduledJob],
    target_video: str,
) -> list[ScheduledJob]:
    """Filtra las entradas programadas por coincidencia exacta del basename."""
    cleaned = target_video.strip()
    if not cleaned:
        return []
    return filter_scheduled_by_targets(scheduled, {cleaned})


def _is_transcript_ready(transcript_path: Path) -> bool:
    return transcript_path.is_file() and transcript_path.stat().st_size > 0


def _is_audio_ready(audio_path: Path) -> bool:
    return audio_path.is_file() and audio_path.stat().st_size > 0


def _make_progress_printer(
    gui_events: bool = False,
    index: int = 1,
    total: int = 1,
    title: str = "",
    run_log: RunLogger | None = None,
) -> tuple[Callable[[float, float], None], Callable[[], None]]:
    """Devuelve un callback de progreso en consola/GUI con RTF/ETA parcial y cierre de línea."""
    started = time.perf_counter()
    min_interval = 0.5 if gui_events else 1.5
    state = {"last_print": 0.0, "printed": False}

    def on_progress(current_sec: float, total_sec: float) -> None:
        if run_log is not None:
            run_log.touch_progress()
        now = time.monotonic()
        if (now - state["last_print"]) < min_interval and current_sec < total_sec:
            return
        state["last_print"] = now
        elapsed = time.perf_counter() - started

        pct = 0.0
        rtf: float | None = None
        eta_video: float | None = None
        if total_sec > 0 and current_sec > 0:
            pct = min(100.0, (current_sec / total_sec) * 100.0)
            rtf = elapsed / current_sec
            rem_audio = max(0.0, total_sec - current_sec)
            eta_video = rem_audio * rtf

        if gui_events:
            emit_gui_event(
                True,
                "progress",
                index=index,
                total=total,
                title=title,
                percent=round(pct, 2),
                current_sec=round(current_sec, 2),
                total_sec=round(total_sec, 2),
                rtf=round(rtf, 3) if rtf is not None else None,
                eta_video=round(eta_video, 1) if eta_video is not None else None,
            )
            return

        state["printed"] = True
        if total_sec > 0 and current_sec > 0 and rtf is not None and eta_video is not None:
            msg = (
                f"\r    [PROGRESO] {pct:5.1f}% "
                f"({format_timestamp_hms(current_sec)} / {format_timestamp_hms(total_sec)}) "
                f"| RTF ~{rtf:.2f}x | ETA video ~{format_timestamp_hms(eta_video)}   "
            )
        elif total_sec > 0:
            msg = (
                f"\r    [PROGRESO]   0.0% "
                f"({format_timestamp_hms(current_sec)} / {format_timestamp_hms(total_sec)})   "
            )
        else:
            msg = f"\r    [PROGRESO] {format_timestamp_hms(current_sec)}   "
        print(msg, end="", flush=True)

    def finish() -> None:
        if state["printed"]:
            print(flush=True)

    return on_progress, finish


def _count_remaining_pending(
    scheduled: list[ScheduledJob],
    start_index: int,
    transcripts_dir: Path,
    remaining_limit: int | None,
    force: bool = False,
) -> int:
    """Cuenta cuántas clases faltan procesar (excluyendo las que ya están listas para [SKIP])."""
    pending = 0
    for job in scheduled[start_index:]:
        if force or not _is_transcript_ready(transcripts_dir / f"{job.output_stem}.txt"):
            pending += 1
    if remaining_limit is not None:
        return min(pending, remaining_limit)
    return pending


def _resolve_context_texts(args: argparse.Namespace) -> tuple[str | None, str | None]:
    """Resuelve initial_prompt y context_note efectivos a partir de los flags CLI."""
    prompt = args.initial_prompt.strip()
    if not prompt and args.use_default_electronics_context:
        prompt = DEFAULT_ELECTRONICA_PROMPT

    if args.no_context_note:
        note = ""
    else:
        note = args.context_note.strip()
        if not note and args.use_default_electronics_context:
            note = DEFAULT_CONTEXT_NOTE

    return (prompt or None), (note or None)


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada principal de la CLI."""
    _configure_console_utf8()

    parser = build_parser()
    args = parser.parse_args(argv)
    gui_events = bool(args.gui_events)
    project_dir = Path(__file__).resolve().parent

    log_path = (
        args.log_file.expanduser()
        if args.log_file is not None
        else create_default_log_path(args.output_dir, include_pid=True)
    )

    with RunLogger(
        log_path=log_path,
        watchdog_seconds=args.watchdog_seconds,
        console_warn_cb=lambda msg: print(msg, flush=True),
    ) as run_log:
        invoked_tokens = [sys.executable, *(sys.argv if argv is None else ["main.py", *argv])]
        try:
            cmd_line = shlex.join(invoked_tokens)
        except Exception:
            cmd_line = " ".join(invoked_tokens)
        run_log.log(f"=== Inicio main.py (PID {os.getpid()}) ===")
        run_log.log(f"Comando: {cmd_line}")
        emit_gui_event(gui_events, "log_file", path=str(log_path.resolve()))
        return _run_pipeline(
            args=args,
            gui_events=gui_events,
            project_dir=project_dir,
            run_log=run_log,
        )


def _run_pipeline(
    args: argparse.Namespace,
    gui_events: bool,
    project_dir: Path,
    run_log: RunLogger,
) -> int:
    def _out(msg: str, *, err: bool = False, prefix: str = "MAIN") -> None:
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)
        run_log.log(msg, prefix="ERROR" if err else prefix)

    run_log.set_stage("validate")
    try:
        ffmpeg_bin = check_ffmpeg_available()
    except FFmpegNotFoundError as exc:
        _out(f"[ERROR] {exc}", err=True)
        emit_gui_event(gui_events, "fatal_error", error=str(exc))
        return 1

    input_sources = collect_input_sources(args.inputs)
    if not input_sources:
        msg = "No se encontraron archivos .zip ni videos soportados para procesar."
        _out(f"[ERROR] {msg}", err=True)
        emit_gui_event(gui_events, "fatal_error", error=msg)
        return 1

    target_video: str | None = None
    if args.target_video is not None:
        target_video = args.target_video.strip()
        if not target_video:
            msg = "--target-video no puede estar vacío."
            _out(f"[ERROR] {msg}", err=True)
            emit_gui_event(gui_events, "fatal_error", error=msg)
            return 1

    target_videos_from_file: list[str] = []
    if args.target_videos_file is not None:
        try:
            target_videos_from_file = load_target_videos_file(args.target_videos_file)
        except (FileNotFoundError, ValueError, OSError) as exc:
            _out(f"[ERROR] {exc}", err=True)
            emit_gui_event(gui_events, "fatal_error", error=str(exc))
            return 1

    requested_targets_ordered: list[str] = []
    target_basenames: set[str] = set()
    if target_video is not None:
        requested_targets_ordered.append(target_video)
        target_basenames.add(target_video)
    for name in target_videos_from_file:
        if name not in target_basenames:
            requested_targets_ordered.append(name)
            target_basenames.add(name)

    engine: EngineKind = args.engine
    effective_cpu_threads = (
        args.cpu_threads
        if args.cpu_threads is not None
        else (
            DEFAULT_VULKAN_CPU_THREADS
            if engine == "whisper-cpp-vulkan"
            else DEFAULT_CPU_THREADS
        )
    )
    language: str | None = None if args.lang.strip().lower() == "auto" else args.lang.strip()

    runtime = resolve_runtime_config(
        device=args.device,
        compute_type=args.compute_type,
        model=args.model,
        cpu_threads=effective_cpu_threads,
        num_workers=args.num_workers,
        beam_size=args.beam_size,
        batch_size=args.batch_size,
    )

    if engine == "faster-whisper" and args.device == "cuda" and not runtime.cuda_available:
        msg = (
            "Se solicitó '--device cuda' con '--engine faster-whisper', pero no se detectó "
            "ninguna GPU NVIDIA CUDA. En placas AMD Radeon (ej. RX 5600 XT) debés usar "
            "'--engine whisper-cpp-vulkan' o volver a CPU ('--device cpu')."
        )
        _out(f"[ERROR] {msg}", err=True)
        emit_gui_event(gui_events, "fatal_error", error=msg)
        return 1

    whisper_cpp_cfg: WhisperCppConfig | None = None
    if engine == "whisper-cpp-vulkan":
        vk_model_name = args.model or DEFAULT_VULKAN_MODEL
        try:
            vk_bin = resolve_whisper_cpp_binary(args.whisper_cpp_bin, project_dir)
            vk_model = resolve_whisper_cpp_model(
                args.whisper_cpp_model,
                vk_model_name,
                project_dir,
                language=language or "auto",
            )
        except WhisperCppSetupError as exc:
            _out(f"[ERROR] {exc}", err=True)
            emit_gui_event(gui_events, "fatal_error", error=str(exc))
            return 1

        vk_vad_path = (
            resolve_whisper_cpp_vad_model(args.whisper_cpp_vad_model, project_dir)
            if args.whisper_cpp_vad
            else None
        )
        whisper_cpp_cfg = WhisperCppConfig(
            binary_path=vk_bin,
            model_path=vk_model,
            model_name=vk_model.stem,
            cpu_threads=effective_cpu_threads,
            beam_size=(
                args.beam_size if args.beam_size is not None else DEFAULT_VULKAN_BEAM_SIZE
            ),
            best_of=args.whisper_cpp_best_of,
            suppress_nst=bool(args.whisper_cpp_suppress_nst),
            vad_enabled=bool(args.whisper_cpp_vad),
            vad_model_path=vk_vad_path,
            no_flash_attn=bool(args.whisper_cpp_no_flash_attn),
            disable_coopmat=bool(args.whisper_cpp_disable_coopmat),
            disable_f16=bool(args.whisper_cpp_disable_f16),
        )

    condition_on_previous_text = not args.no_condition_on_previous_text
    initial_prompt, context_note = _resolve_context_texts(args)

    transcripts_dir: Path = args.output_dir / "transcripts"
    srt_dir: Path = args.output_dir / "srt"
    audio_dir: Path = args.output_dir / "audio"
    audio_ext = ".wav" if engine == "whisper-cpp-vulkan" else ".opus"

    threads_label = "auto" if effective_cpu_threads == 0 else str(effective_cpu_threads)
    _out("=== Transcriptor de Clases (ZIP / Video) ===")
    _out(f"Log          : {run_log.log_path.resolve()} (watchdog={args.watchdog_seconds}s)")
    _out(f"ffmpeg       : {ffmpeg_bin}")
    _out(f"Motor        : {engine}")
    if engine == "whisper-cpp-vulkan" and whisper_cpp_cfg is not None:
        _out(f"whisper-cli  : {whisper_cpp_cfg.binary_path}")
        _out(f"Modelo ggml  : {whisper_cpp_cfg.model_path}")
        _out(
            f"Vulkan opts  : threads={threads_label}, beam_size={whisper_cpp_cfg.beam_size}, "
            f"best_of={whisper_cpp_cfg.best_of}, suppress_nst={whisper_cpp_cfg.suppress_nst}, "
            f"no_flash_attn={whisper_cpp_cfg.no_flash_attn}, "
            f"disable_coopmat={whisper_cpp_cfg.disable_coopmat}, "
            f"disable_f16={whisper_cpp_cfg.disable_f16}"
        )
        if whisper_cpp_cfg.vad_enabled:
            if whisper_cpp_cfg.vad_model_path is not None:
                vad_desc = f"activo ({whisper_cpp_cfg.vad_model_path})"
            else:
                vad_desc = "activado pero falta models/ggml-silero-v6.2.0.bin (continuará sin VAD)"
        else:
            vad_desc = "desactivado"
        _out(f"Silero VAD   : {vad_desc}")
    else:
        batch_label = (
            f"batched (batch_size={runtime.batch_size})"
            if runtime.batch_size >= 2
            else "secuencial"
        )
        _out(
            f"Dispositivo  : {runtime.device} (compute_type={runtime.compute_type}, "
            f"CUDA detectada={'sí' if runtime.cuda_available else 'no'})"
        )
        _out(
            f"CPU / Hilos  : cpu_threads={threads_label}, num_workers={runtime.num_workers}, "
            f"chunk_size={_format_size(args.chunk_size)}"
        )
        _out(
            f"Modelo       : {runtime.model_name} "
            f"(beam_size={runtime.beam_size}, modo={batch_label}, vad_filter=True, "
            f"condition_on_previous_text={condition_on_previous_text})"
        )
        _out(
            f"VAD          : min_silence_duration_ms={args.vad_min_silence_ms}, "
            f"speech_pad_ms={args.vad_speech_pad_ms}"
        )
    _out(f"Idioma       : {language or 'auto'}")
    _out(
        f"Contexto ASR : initial_prompt={'sí' if initial_prompt else 'no'} | "
        f"nota en .txt={'sí' if context_note else 'no'}"
    )
    ts_desc = (
        f"block (cada {args.timestamp_interval}s)"
        if args.timestamp_mode == "block"
        else "line (cada segmento)"
    )
    _out(f"Timestamps   : {ts_desc}")
    _out(f"Salida       : {args.output_dir.resolve()}")
    extra_flags = (
        f"Extraer SRT  : {'sí' if args.srt else 'no'} | "
        f"Conservar audio ({audio_ext}): {'sí' if args.keep_audio else 'no'} | "
        f"Limpiar bucles ASR: {'sí' if args.clean_asr_loops else 'no'} | "
        f"Índice MD: {'sí' if args.write_index else 'no'}"
    )
    if args.force:
        extra_flags += " | Sobrescribir (--force): sí"
    if target_video is not None:
        extra_flags += f" | Video objetivo: {target_video}"
    if args.target_videos_file is not None:
        extra_flags += (
            f" | Lista objetivos: {args.target_videos_file} "
            f"({len(target_videos_from_file)} video(s))"
        )
    if args.limit is not None:
        extra_flags += f" | Límite: {args.limit} clase(s)"
    _out(extra_flags)
    print(flush=True)

    run_log.set_stage("discover")
    raw_jobs: list[tuple[Path, SourceKind, VideoEntry]] = []
    for source_path, source_kind in input_sources:
        if source_kind == "zip":
            try:
                videos = list_zip_videos(source_path)
            except (FileNotFoundError, zipfile.BadZipFile) as exc:
                _out(f"[ERROR] No se pudo leer '{source_path}': {exc}", err=True)
                run_log.log_exception(f"Error leyendo ZIP '{source_path}'", exc)
                continue

            if not videos:
                _out(f"[INFO] Sin videos soportados en '{source_path.name}'.")
                continue

            _out(f"[ZIP] {source_path.name}: {len(videos)} video(s) encontrado(s).")
            for entry in videos:
                raw_jobs.append((source_path, "zip", entry))
        else:
            try:
                entry = build_video_entry_from_file(source_path)
            except (FileNotFoundError, ValueError, OSError) as exc:
                _out(f"[ERROR] No se pudo leer '{source_path}': {exc}", err=True)
                run_log.log_exception(f"Error leyendo video '{source_path}'", exc)
                continue
            _out(f"[VIDEO] {source_path.name} ({_format_size(entry.file_size)})")
            raw_jobs.append((source_path, "video", entry))

    if not raw_jobs:
        _out("[INFO] No hay videos para procesar.")
        emit_gui_event(
            gui_events,
            "batch_done",
            total=0,
            succeeded=0,
            skipped=0,
            failed=0,
            elapsed_seconds=0.0,
            avg_rtf=None,
        )
        return 0

    # Garantizar nombres únicos si se procesan varias fuentes en la misma ejecución
    used_output_names: dict[str, int] = {}
    scheduled: list[ScheduledJob] = []
    for source_path, source_kind, entry in raw_jobs:
        key = entry.safe_name.casefold()
        count = used_output_names.get(key, 0) + 1
        used_output_names[key] = count
        output_stem = entry.safe_name if count == 1 else f"{entry.safe_name}_{count}"
        scheduled.append(
            ScheduledJob(
                source_path=source_path,
                source_kind=source_kind,
                entry=entry,
                output_stem=output_stem,
            )
        )

    if target_basenames:
        original_total = len(scheduled)
        matched = filter_scheduled_by_targets(scheduled, target_basenames)
        if not matched:
            available = [job.entry.basename for job in scheduled]
            preview_limit = 30
            if len(requested_targets_ordered) == 1:
                not_found_msg = (
                    f"No se encontró ningún video con nombre exacto "
                    f"'{requested_targets_ordered[0]}' en las entradas indicadas."
                )
            else:
                not_found_msg = (
                    f"Ninguno de los {len(requested_targets_ordered)} video(s) solicitados "
                    "coincidió exactamente con los videos disponibles en las entradas indicadas."
                )
            _out(f"[ERROR] {not_found_msg}", err=True)
            _out("Videos disponibles (basename exacto):", err=True)
            for name in available[:preview_limit]:
                _out(f"  - {name}", err=True)
            if len(available) > preview_limit:
                _out(
                    f"  ... y {len(available) - preview_limit} video(s) más.",
                    err=True,
                )
            emit_gui_event(gui_events, "fatal_error", error=not_found_msg)
            return 1

        matched_basenames = {job.entry.basename for job in matched}
        missing = [name for name in requested_targets_ordered if name not in matched_basenames]
        if missing:
            _out(
                f"[WARN] No se encontraron {len(missing)} video(s) de la selección solicitada "
                f"(se continúa con los coincidentes): {', '.join(missing)}",
                prefix="WARN",
            )

        scheduled = matched
        _out(f"[FILTRO] {len(scheduled)} de {original_total} video(s) seleccionados")

    transcriber: WhisperTranscriber | WhisperCppTranscriber | None = None
    total = len(scheduled)
    initial_pending = _count_remaining_pending(
        scheduled=scheduled,
        start_index=0,
        transcripts_dir=transcripts_dir,
        remaining_limit=args.limit,
        force=bool(args.force),
    )
    emit_gui_event(
        gui_events,
        "batch_start",
        total=total,
        pending=initial_pending,
        log_file=str(run_log.log_path.resolve()),
    )
    skipped = 0
    succeeded = 0
    failed = 0
    processed_video_times: list[float] = []
    total_audio_duration = 0.0
    total_processing_time = 0.0
    overall_start = time.perf_counter()

    for idx, job in enumerate(scheduled, start=1):
        entry = job.entry
        txt_path = transcripts_dir / f"{job.output_stem}.txt"
        srt_path = srt_dir / f"{job.output_stem}.srt"
        audio_path = audio_dir / f"{job.output_stem}{audio_ext}"

        prefix = f"[{idx}/{total}] {entry.display_name}"
        if not args.force and _is_transcript_ready(txt_path):
            _out(f"[SKIP] {prefix} -> ya existe {txt_path}")
            skipped += 1
            emit_gui_event(
                gui_events,
                "class_skip",
                index=idx,
                total=total,
                title=entry.display_name,
                output_path=str(txt_path),
                completed=skipped + succeeded + failed,
            )
            continue
        if args.force and _is_transcript_ready(txt_path):
            _out(f"[FORCE] {prefix} -> sobrescribiendo {txt_path}")

        if args.limit is not None and (succeeded + failed) >= args.limit:
            _out(
                f"\n[LIMITE] Se alcanzó --limit {args.limit}. "
                "Resto pendiente para próxima ejecución."
            )
            break

        _out(f"\n[CLASE] {prefix} ({_format_size(entry.file_size)})")
        emit_gui_event(
            gui_events,
            "class_start",
            index=idx,
            total=total,
            title=entry.display_name,
            basename=entry.basename,
            file_size=entry.file_size,
        )

        def _log_fallback(reason: str, is_moov: bool) -> None:
            run_log.set_stage("audio_fallback", entry.display_name)
            if is_moov:
                _out(
                    "    [AUDIO] pipe:0 falló por 'moov atom' al final del video; "
                    "pasando a fallback temporal (solo este archivo)..."
                )
                emit_gui_event(
                    gui_events,
                    "stage",
                    stage="audio",
                    detail="Extrayendo audio (fallback temporal por moov atom)...",
                    index=idx,
                    total=total,
                    title=entry.display_name,
                )
            else:
                _out(
                    "    [AUDIO] pipe:0 falló; pasando a fallback temporal (solo este archivo)..."
                )
                emit_gui_event(
                    gui_events,
                    "stage",
                    stage="audio",
                    detail="Extrayendo audio (fallback temporal)...",
                    index=idx,
                    total=total,
                    title=entry.display_name,
                )
            if reason:
                for line in reason.splitlines():
                    _out(f"    [FFMPEG stderr] {line}", prefix="FFMPEG")

        try:
            run_log.set_stage("audio", entry.display_name)
            if args.keep_audio and _is_audio_ready(audio_path):
                emit_gui_event(
                    gui_events,
                    "stage",
                    stage="audio",
                    detail=f"Reutilizando {audio_ext} existente...",
                    index=idx,
                    total=total,
                    title=entry.display_name,
                )
                extract_elapsed = 0.0
                _out(
                    f"    [AUDIO] Reutilizando {audio_ext} existente: {audio_path} "
                    f"({_format_size(audio_path.stat().st_size)})."
                )
            elif job.source_kind == "video":
                stage_detail = (
                    "Extrayendo audio WAV 16 kHz (FFmpeg)..."
                    if engine == "whisper-cpp-vulkan"
                    else "Extrayendo audio (FFmpeg)..."
                )
                emit_gui_event(
                    gui_events,
                    "stage",
                    stage="audio",
                    detail=stage_detail,
                    index=idx,
                    total=total,
                    title=entry.display_name,
                )
                _out(f"    [AUDIO] Extrayendo {audio_ext} desde video directo '{job.source_path.name}'...")
                if engine == "whisper-cpp-vulkan":
                    extraction = extract_audio_to_wav(
                        video_path=job.source_path,
                        output_wav=audio_path,
                        ffmpeg_bin=ffmpeg_bin,
                    )
                else:
                    extraction = extract_audio_from_file(
                        video_path=job.source_path,
                        output_opus=audio_path,
                        ffmpeg_bin=ffmpeg_bin,
                    )
                extract_elapsed = extraction.elapsed_seconds
                audio_size_str = _format_size(audio_path.stat().st_size)
                _out(
                    f"    [AUDIO] Listo (video directo) en {extract_elapsed:.1f}s "
                    f"({audio_size_str})."
                )
            else:
                stage_detail = (
                    "Extrayendo audio WAV 16 kHz (FFmpeg)..."
                    if engine == "whisper-cpp-vulkan"
                    else "Extrayendo audio (FFmpeg)..."
                )
                emit_gui_event(
                    gui_events,
                    "stage",
                    stage="audio",
                    detail=stage_detail,
                    index=idx,
                    total=total,
                    title=entry.display_name,
                )
                _out(
                    f"    [AUDIO] Extrayendo {audio_ext} desde '{job.source_path.name}' -> "
                    f"'{entry.zip_member}'..."
                )
                if engine == "whisper-cpp-vulkan":
                    extraction = extract_wav_from_zip(
                        zip_path=job.source_path,
                        entry=entry,
                        output_wav=audio_path,
                        ffmpeg_bin=ffmpeg_bin,
                        chunk_size=args.chunk_size,
                        on_fallback=_log_fallback,
                    )
                else:
                    extraction = extract_audio_from_zip(
                        zip_path=job.source_path,
                        entry=entry,
                        output_opus=audio_path,
                        ffmpeg_bin=ffmpeg_bin,
                        chunk_size=args.chunk_size,
                        on_fallback=_log_fallback,
                    )
                extract_elapsed = extraction.elapsed_seconds
                audio_size_str = _format_size(audio_path.stat().st_size)
                if extraction.method == "pipe":
                    _out(
                        f"    [AUDIO] Listo vía pipe:0 en {extract_elapsed:.1f}s "
                        f"({audio_size_str})."
                    )
                else:
                    fallback_tag = (
                        "moov atom" if extraction.moov_atom_fallback else "fallback temporal"
                    )
                    _out(
                        f"    [AUDIO] Completado vía {fallback_tag} en "
                        f"{extract_elapsed:.1f}s ({audio_size_str})."
                    )

            if transcriber is None:
                run_log.set_stage("model", entry.display_name)
                if engine == "whisper-cpp-vulkan" and whisper_cpp_cfg is not None:
                    emit_gui_event(
                        gui_events,
                        "stage",
                        stage="model",
                        detail=f"Preparando whisper.cpp Vulkan ({whisper_cpp_cfg.model_name})...",
                        model=whisper_cpp_cfg.model_name,
                        index=idx,
                        total=total,
                        title=entry.display_name,
                    )
                    transcriber = WhisperCppTranscriber(whisper_cpp_cfg)
                else:
                    emit_gui_event(
                        gui_events,
                        "stage",
                        stage="model",
                        detail=f"Cargando modelo Whisper ({runtime.model_name})...",
                        model=runtime.model_name,
                        index=idx,
                        total=total,
                        title=entry.display_name,
                    )
                    _out(
                        f"    [MODELO] Cargando faster-whisper '{runtime.model_name}' "
                        f"en {runtime.device} ({runtime.compute_type}, "
                        f"cpu_threads={threads_label}, num_workers={runtime.num_workers}, "
                        f"batch_size={runtime.batch_size})..."
                    )
                    load_start = time.perf_counter()
                    transcriber = WhisperTranscriber(runtime)
                    _out(f"    [MODELO] Cargado en {time.perf_counter() - load_start:.1f}s.")

            run_log.set_stage("transcribe", entry.display_name)
            transcribe_label = (
                "Transcribiendo (GPU AMD Vulkan)..."
                if engine == "whisper-cpp-vulkan"
                else "Transcribiendo..."
            )
            emit_gui_event(
                gui_events,
                "stage",
                stage="transcribe",
                detail=transcribe_label,
                index=idx,
                total=total,
                title=entry.display_name,
            )
            _out(f"    [TRANSCRIBE] {transcribe_label}")
            _out(
                "    [TRANSCRIBE] Decodificando audio y ejecutando VAD inicial "
                "(puede demorar en clases largas)..."
            )
            on_progress, finish_progress = _make_progress_printer(
                gui_events=gui_events,
                index=idx,
                total=total,
                title=entry.display_name,
                run_log=run_log,
            )
            try:
                effective_beam = (
                    whisper_cpp_cfg.beam_size
                    if engine == "whisper-cpp-vulkan" and whisper_cpp_cfg is not None
                    else runtime.beam_size
                )
                transcribe_kwargs: dict[str, object] = {
                    "audio_path": audio_path,
                    "language": language,
                    "beam_size": effective_beam,
                    "batch_size": runtime.batch_size,
                    "vad_filter": True,
                    "vad_min_silence_ms": args.vad_min_silence_ms,
                    "vad_speech_pad_ms": args.vad_speech_pad_ms,
                    "condition_on_previous_text": condition_on_previous_text,
                    "initial_prompt": initial_prompt,
                    "progress_callback": on_progress,
                }
                if isinstance(transcriber, WhisperCppTranscriber):
                    transcribe_kwargs["on_output_line"] = lambda ln: run_log.log(
                        ln, prefix="WHISPER_CPP"
                    )
                result = transcriber.transcribe(**transcribe_kwargs)  # type: ignore[arg-type]
            finally:
                finish_progress()

            run_log.set_stage("format_save", entry.display_name)
            if args.clean_asr_loops:
                cleaned_segments, cleanup_stats = clean_asr_repetitions(result.segments)
                run_log.log(
                    f"Limpieza ASR '{entry.display_name}': {cleanup_stats.total_fixes} bucle(s)/racha(s) "
                    f"(chars={cleanup_stats.char_runs_cleaned}, frases={cleanup_stats.phrase_loops_cleaned}, "
                    f"modificados={cleanup_stats.segments_modified}, omitidos={cleanup_stats.segments_dropped})",
                    prefix="ASR_CLEAN",
                )
                if cleanup_stats.total_fixes > 0:
                    _out(
                        f"    [ASR-CLEAN] Limpiados {cleanup_stats.total_fixes} bucle(s)/racha(s) "
                        f"({cleanup_stats.segments_dropped} omitidos, {cleanup_stats.segments_modified} ajustados)."
                    )
                result = TranscriptionResult(
                    segments=cleaned_segments,
                    language=result.language,
                    language_probability=result.language_probability,
                    duration=result.duration,
                    elapsed_seconds=result.elapsed_seconds,
                )

            txt_content = format_transcript_txt(
                title=entry.display_name,
                result=result,
                timestamp_mode=args.timestamp_mode,
                timestamp_interval=args.timestamp_interval,
                context_note=context_note,
            )
            write_text_atomic(txt_path, txt_content)

            saved_files = [str(txt_path)]
            if args.srt:
                srt_content = format_transcript_srt(result.segments)
                write_text_atomic(srt_path, srt_content)
                saved_files.append(str(srt_path))

            video_elapsed = extract_elapsed + result.elapsed_seconds
            processed_video_times.append(video_elapsed)
            total_processing_time += video_elapsed
            if result.duration > 0:
                total_audio_duration += result.duration

            rtf_total = _format_rtf(video_elapsed, result.duration)
            rtf_transcribe = _format_rtf(result.elapsed_seconds, result.duration)
            rtf_total_val = (video_elapsed / result.duration) if result.duration > 0 else None
            rtf_motor_val = (
                (result.elapsed_seconds / result.duration) if result.duration > 0 else None
            )

            used_model = (
                whisper_cpp_cfg.model_name
                if engine == "whisper-cpp-vulkan" and whisper_cpp_cfg is not None
                else runtime.model_name
            )
            used_device = "vulkan" if engine == "whisper-cpp-vulkan" else runtime.device
            used_compute = "ggml" if engine == "whisper-cpp-vulkan" else runtime.compute_type
            used_beam = (
                whisper_cpp_cfg.beam_size
                if engine == "whisper-cpp-vulkan" and whisper_cpp_cfg is not None
                else runtime.beam_size
            )
            used_batch = 0 if engine == "whisper-cpp-vulkan" else runtime.batch_size
            used_best_of = (
                whisper_cpp_cfg.best_of
                if engine == "whisper-cpp-vulkan" and whisper_cpp_cfg is not None
                else None
            )
            try:
                upsert_manifest_entry(
                    args.output_dir,
                    job.output_stem,
                    {
                        "basename": entry.basename,
                        "display_name": entry.display_name,
                        "safe_name": job.output_stem,
                        "engine": engine,
                        "model": used_model,
                        "device": used_device,
                        "compute_type": used_compute,
                        "beam_size": used_beam,
                        "batch_size": used_batch,
                        "best_of": used_best_of,
                        "duration_seconds": round(result.duration, 2),
                        "elapsed_seconds": round(video_elapsed, 2),
                        "extract_seconds": round(extract_elapsed, 2),
                        "motor_seconds": round(result.elapsed_seconds, 2),
                        "rtf_total": round(rtf_total_val, 4) if rtf_total_val is not None else None,
                        "rtf_motor": round(rtf_motor_val, 4) if rtf_motor_val is not None else None,
                        "segments": len(result.segments),
                        "language": result.language,
                        "language_probability": round(result.language_probability, 4),
                        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "txt_path": str(txt_path),
                        "srt_path": str(srt_path) if args.srt else None,
                    },
                )
            except OSError as manifest_exc:
                run_log.log(
                    f"No se pudo actualizar .manifest.json: {manifest_exc}",
                    prefix="WARN",
                )

            _out(
                f"    [OK] {len(result.segments)} segmentos | "
                f"audio {format_timestamp_hms(result.duration)} | "
                f"proceso {format_timestamp_hms(video_elapsed)} "
                f"(audio {extract_elapsed:.1f}s + motor {result.elapsed_seconds:.1f}s) | "
                f"RTF {rtf_total} (motor {rtf_transcribe}) | "
                f"idioma {result.language} ({result.language_probability * 100:.1f}%)"
            )
            _out(f"    [ARCHIVO] Guardado: {', '.join(saved_files)}")
            succeeded += 1

            emit_gui_event(
                gui_events,
                "class_done",
                index=idx,
                total=total,
                title=entry.display_name,
                segments=len(result.segments),
                duration=round(result.duration, 2),
                elapsed=round(video_elapsed, 2),
                rtf=round(rtf_total_val, 3) if rtf_total_val is not None else None,
                output_path=str(txt_path),
                completed=skipped + succeeded + failed,
            )

            remaining_limit = (
                None if args.limit is None else max(0, args.limit - (succeeded + failed))
            )
            remaining_pending = _count_remaining_pending(
                scheduled=scheduled,
                start_index=idx,
                transcripts_dir=transcripts_dir,
                remaining_limit=remaining_limit,
                force=bool(args.force),
            )
            if remaining_pending > 0:
                avg_seconds = sum(processed_video_times) / len(processed_video_times)
                eta_seconds = avg_seconds * remaining_pending
                _out(
                    f"    [ETA] Restan {remaining_pending} clase(s) pendiente(s) | "
                    f"ETA estimado: {format_timestamp_hms(eta_seconds)} "
                    f"(promedio {format_timestamp_hms(avg_seconds)}/clase)"
                )
                emit_gui_event(
                    gui_events,
                    "batch_eta",
                    remaining=remaining_pending,
                    eta_seconds=round(eta_seconds, 1),
                    avg_seconds=round(avg_seconds, 1),
                )

        except (
            AudioExtractionError,
            WhisperCppRuntimeError,
            WhisperCppSetupError,
            zipfile.BadZipFile,
            OSError,
            RuntimeError,
        ) as exc:
            _out(f"    [ERROR] No se pudo procesar '{entry.display_name}': {exc}", err=True)
            run_log.log_exception(f"Error procesando '{entry.display_name}'", exc)
            failed += 1
            emit_gui_event(
                gui_events,
                "class_error",
                index=idx,
                total=total,
                title=entry.display_name,
                error=str(exc),
                completed=skipped + succeeded + failed,
            )
        except KeyboardInterrupt as exc:
            _out("\n[INTERRUMPIDO] Ejecución cancelada por el usuario.", err=True)
            run_log.log_exception("KeyboardInterrupt recibido", exc)
            if not args.keep_audio:
                _safe_unlink(audio_path)
            return 130
        finally:
            if not args.keep_audio:
                _safe_unlink(audio_path)

    # Actualizar 00_INDICE.md para NotebookLM si corresponde
    if args.write_index and transcripts_dir.is_dir():
        has_any_txt = any(
            p.is_file() and p.stat().st_size > 0 for p in transcripts_dir.glob("*.txt")
        )
        if has_any_txt:
            try:
                index_path = write_notebooklm_index(
                    args.output_dir,
                    context_note=context_note,
                )
                _out(f"[INDICE] Actualizado: {index_path}")
            except OSError as idx_exc:
                _out(f"[WARN] No se pudo escribir 00_INDICE.md: {idx_exc}", prefix="WARN")

    # Limpiar carpeta audio/ si quedó vacía y no se pidió conservar audio
    if not args.keep_audio and audio_dir.is_dir():
        try:
            audio_dir.rmdir()
        except OSError:
            pass

    run_log.set_stage("done", "")
    elapsed_total = time.perf_counter() - overall_start
    avg_rtf_str = _format_rtf(total_processing_time, total_audio_duration)
    avg_rtf_val = (total_processing_time / total_audio_duration) if total_audio_duration > 0 else None
    _out("\n=== Resumen ===")
    _out(
        f"Total: {total} | Transcritas: {succeeded} | Saltadas: {skipped} | "
        f"Errores: {failed} | Tiempo total: {format_timestamp_hms(elapsed_total)} | "
        f"RTF promedio: {avg_rtf_str}"
    )
    emit_gui_event(
        gui_events,
        "batch_done",
        total=total,
        succeeded=succeeded,
        skipped=skipped,
        failed=failed,
        elapsed_seconds=round(elapsed_total, 2),
        avg_rtf=round(avg_rtf_val, 3) if avg_rtf_val is not None else None,
    )
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
