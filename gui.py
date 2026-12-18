"""Interfaz gráfica moderna (CustomTkinter) para el Transcriptor de Clases → NotebookLM."""

from __future__ import annotations

import codecs
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import threading
import time
from tkinter import filedialog, messagebox
from typing import Any
import zipfile

import customtkinter as ctk

from main import GUI_EVENT_PREFIX, collect_input_sources
from src.extractor import (
    FFmpegNotFoundError,
    VIDEO_EXTENSIONS,
    build_video_entry_from_file,
    check_ffmpeg_available,
    list_zip_videos,
)
from src.run_logger import (
    append_log_line,
    create_default_log_path,
    read_stream_chunk,
)
from src.transcriber import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONTEXT_NOTE,
    DEFAULT_CPU_THREADS,
    DEFAULT_ELECTRONICA_PROMPT,
    DEFAULT_NUM_WORKERS,
    DEFAULT_VAD_MIN_SILENCE_MS,
    DEFAULT_VAD_SPEECH_PAD_MS,
    format_timestamp_hms,
)
from src.whisper_cpp_backend import (
    DEFAULT_VULKAN_BEAM_SIZE,
    DEFAULT_VULKAN_BEST_OF,
    DEFAULT_VULKAN_CPU_THREADS,
    DEFAULT_VULKAN_MODEL,
    get_vulkan_setup_status,
)

ALL_VIDEOS_OPTION = "Todos los videos (lote completo)"

MODE_CPU = "CPU (i9-10850KF)"
MODE_AMD_VULKAN = "GPU AMD (Vulkan)"
MODE_NVIDIA_CUDA = "GPU NVIDIA (CUDA)"
HARDWARE_MODES: list[str] = [MODE_CPU, MODE_AMD_VULKAN, MODE_NVIDIA_CUDA]

DEFAULT_PRESET_NAME = "i9-10850KF Turbo (Recomendado)"
DEFAULT_AMD_VULKAN_PRESET = "GPU AMD RX 5600 XT Sweet Spot (Turbo q5_0)"
DEFAULT_NVIDIA_CUDA_PRESET = "GPU NVIDIA (CUDA)"

DEFAULT_PRESET_BY_MODE: dict[str, str] = {
    MODE_CPU: DEFAULT_PRESET_NAME,
    MODE_AMD_VULKAN: DEFAULT_AMD_VULKAN_PRESET,
    MODE_NVIDIA_CUDA: DEFAULT_NVIDIA_CUDA_PRESET,
}

SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
DIMMED_OPTION_COLOR = "#334155"

MODEL_CHOICES: list[str] = ["small", "base", "medium", "large-v3-turbo", "large-v3"]
FASTER_WHISPER_MODEL_CHOICES: list[str] = MODEL_CHOICES
VULKAN_MODEL_CHOICES: list[str] = [
    "large-v3-turbo-q5_0",
    "large-v3-turbo",
    "medium-q5_0",
    "small-q5_1",
    "small-q8_0",
    "small",
    "base-q5_1",
    "large-v3-q5_0",
]

DEVICE_CHOICES: list[str] = ["cpu", "auto", "cuda"]
COMPUTE_TYPE_CHOICES: list[str] = [
    "int8",
    "auto",
    "float16",
    "int8_float16",
    "int8_float32",
    "float32",
]
LANGUAGE_CHOICES: list[str] = ["es", "auto", "en", "pt"]
TIMESTAMP_MODE_CHOICES: list[str] = ["block", "line"]


@dataclass(frozen=True)
class EnginePreset:
    """Preset predefinido de parámetros del motor de transcripción."""

    name: str
    mode: str
    engine: str
    device: str
    compute_type: str
    model: str
    cpu_threads: int
    num_workers: int
    beam_size: int
    batch_size: int = DEFAULT_BATCH_SIZE
    vad_min_silence_ms: int = DEFAULT_VAD_MIN_SILENCE_MS
    vad_speech_pad_ms: int = DEFAULT_VAD_SPEECH_PAD_MS
    no_condition_on_previous_text: bool = False
    whisper_cpp_best_of: int = DEFAULT_VULKAN_BEST_OF
    whisper_cpp_suppress_nst: bool = True
    whisper_cpp_vad: bool = True
    whisper_cpp_no_flash_attn: bool = True
    whisper_cpp_disable_coopmat: bool = True
    whisper_cpp_disable_f16: bool = False


ENGINE_PRESETS: dict[str, EnginePreset] = {
    DEFAULT_PRESET_NAME: EnginePreset(
        name=DEFAULT_PRESET_NAME,
        mode=MODE_CPU,
        engine="faster-whisper",
        device="cpu",
        compute_type="int8",
        model="small",
        cpu_threads=DEFAULT_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=1,
        batch_size=8,
        vad_min_silence_ms=500,
        vad_speech_pad_ms=250,
        no_condition_on_previous_text=True,
    ),
    "i9-10850KF Rápido (Base)": EnginePreset(
        name="i9-10850KF Rápido (Base)",
        mode=MODE_CPU,
        engine="faster-whisper",
        device="cpu",
        compute_type="int8",
        model="base",
        cpu_threads=DEFAULT_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=1,
        batch_size=8,
        vad_min_silence_ms=500,
        vad_speech_pad_ms=250,
        no_condition_on_previous_text=True,
    ),
    "i9-10850KF Calidad (Medium)": EnginePreset(
        name="i9-10850KF Calidad (Medium)",
        mode=MODE_CPU,
        engine="faster-whisper",
        device="cpu",
        compute_type="int8",
        model="medium",
        cpu_threads=DEFAULT_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=2,
        batch_size=0,
        vad_min_silence_ms=600,
        vad_speech_pad_ms=200,
        no_condition_on_previous_text=False,
    ),
    DEFAULT_AMD_VULKAN_PRESET: EnginePreset(
        name=DEFAULT_AMD_VULKAN_PRESET,
        mode=MODE_AMD_VULKAN,
        engine="whisper-cpp-vulkan",
        device="cpu",
        compute_type="int8",
        model=DEFAULT_VULKAN_MODEL,
        cpu_threads=DEFAULT_VULKAN_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=DEFAULT_VULKAN_BEAM_SIZE,
        batch_size=0,
        vad_min_silence_ms=600,
        vad_speech_pad_ms=200,
        no_condition_on_previous_text=True,
        whisper_cpp_best_of=1,
        whisper_cpp_suppress_nst=True,
        whisper_cpp_vad=True,
        whisper_cpp_no_flash_attn=True,
        whisper_cpp_disable_coopmat=True,
        whisper_cpp_disable_f16=False,
    ),
    "GPU AMD RX 5600 XT Rápido (small-q5_1)": EnginePreset(
        name="GPU AMD RX 5600 XT Rápido (small-q5_1)",
        mode=MODE_AMD_VULKAN,
        engine="whisper-cpp-vulkan",
        device="cpu",
        compute_type="int8",
        model="small-q5_1",
        cpu_threads=DEFAULT_VULKAN_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=1,
        batch_size=0,
        vad_min_silence_ms=600,
        vad_speech_pad_ms=200,
        no_condition_on_previous_text=True,
        whisper_cpp_best_of=1,
        whisper_cpp_suppress_nst=True,
        whisper_cpp_vad=True,
        whisper_cpp_no_flash_attn=True,
        whisper_cpp_disable_coopmat=True,
        whisper_cpp_disable_f16=False,
    ),
    "GPU AMD RX 5600 XT Turbo (Flash Attn ON)": EnginePreset(
        name="GPU AMD RX 5600 XT Turbo (Flash Attn ON)",
        mode=MODE_AMD_VULKAN,
        engine="whisper-cpp-vulkan",
        device="cpu",
        compute_type="int8",
        model=DEFAULT_VULKAN_MODEL,
        cpu_threads=DEFAULT_VULKAN_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=1,
        batch_size=0,
        vad_min_silence_ms=600,
        vad_speech_pad_ms=200,
        no_condition_on_previous_text=True,
        whisper_cpp_best_of=1,
        whisper_cpp_suppress_nst=True,
        whisper_cpp_vad=True,
        whisper_cpp_no_flash_attn=False,
        whisper_cpp_disable_coopmat=False,
        whisper_cpp_disable_f16=False,
    ),
    "GPU AMD RX 5600 XT Estable (Safe Mode)": EnginePreset(
        name="GPU AMD RX 5600 XT Estable (Safe Mode)",
        mode=MODE_AMD_VULKAN,
        engine="whisper-cpp-vulkan",
        device="cpu",
        compute_type="int8",
        model=DEFAULT_VULKAN_MODEL,
        cpu_threads=DEFAULT_VULKAN_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=1,
        batch_size=0,
        vad_min_silence_ms=600,
        vad_speech_pad_ms=200,
        no_condition_on_previous_text=True,
        whisper_cpp_best_of=1,
        whisper_cpp_suppress_nst=True,
        whisper_cpp_vad=True,
        whisper_cpp_no_flash_attn=True,
        whisper_cpp_disable_coopmat=True,
        whisper_cpp_disable_f16=True,
    ),
    DEFAULT_NVIDIA_CUDA_PRESET: EnginePreset(
        name=DEFAULT_NVIDIA_CUDA_PRESET,
        mode=MODE_NVIDIA_CUDA,
        engine="faster-whisper",
        device="cuda",
        compute_type="float16",
        model="large-v3-turbo",
        cpu_threads=DEFAULT_CPU_THREADS,
        num_workers=DEFAULT_NUM_WORKERS,
        beam_size=5,
        batch_size=0,
        vad_min_silence_ms=600,
        vad_speech_pad_ms=200,
        no_condition_on_previous_text=False,
    ),
}


def get_presets_for_mode(mode: str) -> list[str]:
    """Devuelve únicamente los nombres de ENGINE_PRESETS correspondientes al modo indicado."""
    return [name for name, preset in ENGINE_PRESETS.items() if preset.mode == mode]


def find_active_part_download_bytes(models_dir: Path) -> int | None:
    """Devuelve el tamaño en bytes del archivo .part más grande en models/ o None si no hay."""
    if not models_dir.is_dir():
        return None
    largest: int | None = None
    try:
        for part_file in models_dir.glob("*.part"):
            try:
                size = part_file.stat().st_size
            except OSError:
                continue
            if largest is None or size > largest:
                largest = size
    except OSError:
        return None
    return largest


@dataclass(frozen=True)
class RunConfig:
    """Configuración validada para lanzar una corrida de main.py."""

    input_path: Path
    output_dir: Path
    target_video: str | None = None
    engine: str = "faster-whisper"
    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = DEFAULT_CPU_THREADS
    num_workers: int = DEFAULT_NUM_WORKERS
    beam_size: int = 1
    batch_size: int = 8
    lang: str = "es"
    vad_min_silence_ms: int = 500
    vad_speech_pad_ms: int = 250
    no_condition_on_previous_text: bool = True
    initial_prompt: str = ""
    context_note: str = ""
    include_context_note: bool = True
    whisper_cpp_bin: Path | None = None
    whisper_cpp_model: Path | None = None
    whisper_cpp_best_of: int = DEFAULT_VULKAN_BEST_OF
    whisper_cpp_suppress_nst: bool = True
    whisper_cpp_vad: bool = True
    whisper_cpp_vad_model: Path | None = None
    whisper_cpp_no_flash_attn: bool = True
    whisper_cpp_disable_coopmat: bool = True
    whisper_cpp_disable_f16: bool = False
    limit: int | None = None
    timestamp_mode: str = "block"
    timestamp_interval: int = 60
    srt: bool = False
    keep_audio: bool = False
    log_file: Path | None = None


@dataclass(frozen=True)
class InputInspectionResult:
    """Resumen de videos descubiertos al inspeccionar una entrada."""

    input_path: Path
    zip_count: int
    standalone_count: int
    video_basenames: list[str]
    total_bytes: int
    warnings: list[str]

    @property
    def video_count(self) -> int:
        return len(self.video_basenames)

    def format_summary(self) -> str:
        parts: list[str] = []
        if self.zip_count > 0:
            parts.append(f"{self.zip_count} ZIP(s)")
        if self.standalone_count > 0:
            parts.append(f"{self.standalone_count} video(s) suelto(s)")
        parts.append(f"{self.video_count} video(s) encontrados")
        if self.total_bytes > 0:
            parts.append(_format_bytes(self.total_bytes))
        summary = " · ".join(parts)
        if self.warnings:
            summary += f" ({len(self.warnings)} aviso(s))"
        return summary


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def parse_gui_event(line: str) -> dict[str, Any] | None:
    """Parsea una línea emitida con el prefijo @@EVENT@@ {...} por main.py --gui-events."""
    if not line.startswith(GUI_EVENT_PREFIX):
        return None
    raw_json = line[len(GUI_EVENT_PREFIX) :].strip()
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def resolve_child_python(executable: str | Path | None = None) -> str:
    """Devuelve python.exe hermano cuando la GUI se inició con pythonw.exe en Windows."""
    exe_path = Path(executable if executable is not None else sys.executable)
    if exe_path.name.lower() == "pythonw.exe":
        sibling = exe_path.with_name("python.exe")
        if sibling.is_file():
            return str(sibling)
    return str(exe_path)


def build_cli_command(
    config: RunConfig,
    main_py: Path,
    python_exe: str | None = None,
) -> list[str]:
    """Construye la lista exacta de argumentos para ejecutar main.py --gui-events."""
    py_bin = python_exe if python_exe is not None else resolve_child_python()
    cmd: list[str] = [
        py_bin,
        str(main_py),
        str(config.input_path),
        "-o",
        str(config.output_dir),
        "--engine",
        config.engine,
        "--device",
        config.device,
        "--compute-type",
        config.compute_type,
        "--model",
        config.model,
        "--cpu-threads",
        str(config.cpu_threads),
        "--num-workers",
        str(config.num_workers),
        "--beam-size",
        str(config.beam_size),
        "--batch-size",
        str(config.batch_size),
        "--lang",
        config.lang,
        "--vad-min-silence-ms",
        str(config.vad_min_silence_ms),
        "--vad-speech-pad-ms",
        str(config.vad_speech_pad_ms),
        "--timestamp-mode",
        config.timestamp_mode,
        "--timestamp-interval",
        str(config.timestamp_interval),
        "--gui-events",
    ]
    if config.target_video:
        cmd.extend(["--target-video", config.target_video])
    if config.no_condition_on_previous_text:
        cmd.append("--no-condition-on-previous-text")

    cleaned_prompt = config.initial_prompt.strip()
    if cleaned_prompt:
        cmd.extend(["--initial-prompt", cleaned_prompt])

    if config.include_context_note:
        cleaned_note = config.context_note.strip()
        if cleaned_note:
            cmd.extend(["--context-note", cleaned_note])
    else:
        cmd.append("--no-context-note")

    if config.engine == "whisper-cpp-vulkan":
        if config.whisper_cpp_bin is not None:
            cmd.extend(["--whisper-cpp-bin", str(config.whisper_cpp_bin)])
        if config.whisper_cpp_model is not None:
            cmd.extend(["--whisper-cpp-model", str(config.whisper_cpp_model)])
        cmd.extend(["--whisper-cpp-best-of", str(config.whisper_cpp_best_of)])
        cmd.append(
            "--whisper-cpp-suppress-nst"
            if config.whisper_cpp_suppress_nst
            else "--no-whisper-cpp-suppress-nst"
        )
        cmd.append(
            "--whisper-cpp-vad"
            if config.whisper_cpp_vad
            else "--no-whisper-cpp-vad"
        )
        if config.whisper_cpp_vad_model is not None:
            cmd.extend(["--whisper-cpp-vad-model", str(config.whisper_cpp_vad_model)])
        cmd.append(
            "--whisper-cpp-no-flash-attn"
            if config.whisper_cpp_no_flash_attn
            else "--no-whisper-cpp-no-flash-attn"
        )
        cmd.append(
            "--whisper-cpp-disable-coopmat"
            if config.whisper_cpp_disable_coopmat
            else "--no-whisper-cpp-disable-coopmat"
        )
        cmd.append(
            "--whisper-cpp-disable-f16"
            if config.whisper_cpp_disable_f16
            else "--no-whisper-cpp-disable-f16"
        )

    if config.limit is not None:
        cmd.extend(["--limit", str(config.limit)])
    if config.srt:
        cmd.append("--srt")
    if config.keep_audio:
        cmd.append("--keep-audio")
    if config.log_file is not None:
        cmd.extend(["--log-file", str(config.log_file)])
    return cmd


def inspect_input_path(path: Path) -> InputInspectionResult:
    """Inspecciona una carpeta, .zip o video suelto y devuelve los basenames disponibles."""
    sources = collect_input_sources([path])
    zip_count = 0
    standalone_count = 0
    basenames: list[str] = []
    seen_basenames: set[str] = set()
    total_bytes = 0
    warnings: list[str] = []

    for src_path, kind in sources:
        if kind == "zip":
            zip_count += 1
            try:
                videos = list_zip_videos(src_path)
            except (FileNotFoundError, zipfile.BadZipFile, OSError) as exc:
                warnings.append(f"No se pudo leer '{src_path.name}': {exc}")
                continue
            for entry in videos:
                total_bytes += entry.file_size
                if entry.basename not in seen_basenames:
                    seen_basenames.add(entry.basename)
                    basenames.append(entry.basename)
        else:
            standalone_count += 1
            try:
                entry = build_video_entry_from_file(src_path)
            except (FileNotFoundError, ValueError, OSError) as exc:
                warnings.append(f"No se pudo leer '{src_path.name}': {exc}")
                continue
            total_bytes += entry.file_size
            if entry.basename not in seen_basenames:
                seen_basenames.add(entry.basename)
                basenames.append(entry.basename)

    return InputInspectionResult(
        input_path=path,
        zip_count=zip_count,
        standalone_count=standalone_count,
        video_basenames=basenames,
        total_bytes=total_bytes,
        warnings=warnings,
    )


def terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Finaliza limpiamente el proceso y todos sus hijos (ej. ffmpeg / whisper-cli / setup)."""
    if proc.poll() is not None:
        return

    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                timeout=10,
                check=False,
            )
            proc.wait(timeout=5)
            return
        except (OSError, subprocess.SubprocessError):
            pass

    try:
        proc.terminate()
        proc.wait(timeout=4)
    except (OSError, subprocess.SubprocessError):
        try:
            proc.kill()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            pass


def _open_folder_in_explorer(folder: Path) -> None:
    """Abre una carpeta en el explorador del sistema."""
    if sys.platform == "win32":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])


class TranscriberApp(ctk.CTk):
    """Ventana principal del Transcriptor de Clases para NotebookLM."""

    _STAGE_STYLES: dict[str, tuple[str, str]] = {
        "idle": ("#2b303b", "#cbd5e1"),
        "running": ("#1d4ed8", "#ffffff"),
        "model": ("#b45309", "#ffffff"),
        "transcribe": ("#0284c7", "#ffffff"),
        "done": ("#15803d", "#ffffff"),
        "stopped": ("#c2410c", "#ffffff"),
        "error": ("#b91c1c", "#ffffff"),
    }

    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.project_dir = Path(__file__).resolve().parent
        self.main_py = self.project_dir / "main.py"
        self.setup_gpu_ps1 = self.project_dir / "setup_gpu_vulkan.ps1"

        self.title("Transcriptor de Clases → NotebookLM")
        self.geometry("1120x900")
        self.minsize(920, 720)

        self._process: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stop_requested = False
        self._is_running = False
        self._active_task_kind = "transcribe"
        self._inspect_seq = 0
        self._advanced_visible = False
        self._context_visible = False
        self._vulkan_visible = False
        self._video_bar_indeterminate = False
        self._last_log_was_cr = False
        self._batch_total = 0
        self._batch_completed = 0
        self._current_video_title = ""
        self._spinner_index = 0
        self._spinner_after_id: str | None = None
        self._run_started_mono = 0.0
        self._last_batch_elapsed: float | None = None
        self._current_log_path: Path | None = None
        self._last_part_check_mono = 0.0
        self._cached_part_mb: float | None = None
        self._lockable_widgets: list[Any] = []
        self._fw_only_widgets: list[Any] = []
        self._option_menu_default_colors: dict[Any, tuple[Any, Any]] = {}

        self._build_variables()
        self._build_layout()
        self._apply_preset(DEFAULT_PRESET_NAME)
        self._load_default_electronics_context()
        self._sync_mode_widgets()
        self._update_interval_state()

        self.protocol("WM_DELETE_WINDOW", self._on_close_window)
        self.after(60, self._poll_queue)

    def _build_variables(self) -> None:
        self.input_path_var = ctk.StringVar(value="")
        self.video_choice_var = ctk.StringVar(value=ALL_VIDEOS_OPTION)
        self.input_summary_var = ctk.StringVar(
            value="Elegí una carpeta, un archivo .zip o un video suelto para empezar."
        )

        self.mode_var = ctk.StringVar(value=MODE_CPU)
        self.engine_var = ctk.StringVar(value="faster-whisper")
        self.preset_var = ctk.StringVar(value=DEFAULT_PRESET_NAME)
        self.model_var = ctk.StringVar(value="small")
        self.device_var = ctk.StringVar(value="cpu")
        self.compute_type_var = ctk.StringVar(value="int8")
        self.cpu_threads_var = ctk.StringVar(value=str(DEFAULT_CPU_THREADS))
        self.num_workers_var = ctk.StringVar(value=str(DEFAULT_NUM_WORKERS))
        self.beam_size_var = ctk.StringVar(value="1")
        self.batch_size_var = ctk.StringVar(value="8")
        self.lang_var = ctk.StringVar(value="es")

        self.vad_silence_var = ctk.StringVar(value="500")
        self.vad_pad_var = ctk.StringVar(value="250")
        self.limit_var = ctk.StringVar(value="")
        self.no_prev_text_var = ctk.BooleanVar(value=True)

        self.vk_status_var = ctk.StringVar(value="Estado Vulkan: sin comprobar")
        self.whisper_cpp_bin_var = ctk.StringVar(value="")
        self.whisper_cpp_model_var = ctk.StringVar(value="")
        self.vk_best_of_var = ctk.StringVar(value=str(DEFAULT_VULKAN_BEST_OF))
        self.vk_vad_model_var = ctk.StringVar(value="")
        self.vk_vad_var = ctk.BooleanVar(value=True)
        self.vk_suppress_nst_var = ctk.BooleanVar(value=True)
        self.vk_no_flash_var = ctk.BooleanVar(value=True)
        self.vk_disable_coopmat_var = ctk.BooleanVar(value=True)
        self.vk_disable_f16_var = ctk.BooleanVar(value=False)

        self.include_context_note_var = ctk.BooleanVar(value=True)

        self.output_dir_var = ctk.StringVar(value="salida_clases")
        self.timestamp_mode_var = ctk.StringVar(value="block")
        self.timestamp_interval_var = ctk.StringVar(value="60")
        self.srt_var = ctk.BooleanVar(value=False)
        self.keep_audio_var = ctk.BooleanVar(value=False)

        self.stage_var = ctk.StringVar(value="Inactivo")
        self.video_title_var = ctk.StringVar(value="Video actual: —")
        self.video_metrics_var = ctk.StringVar(
            value="0.0% · 00:00:00 / 00:00:00 · RTF — · ETA video —"
        )
        self.batch_count_var = ctk.StringVar(value="Lote: 0 / 0")
        self.batch_eta_var = ctk.StringVar(value="ETA total estimado: —")
        self.console_activity_var = ctk.StringVar(value="")

    def _register_lockable(self, widget: Any, fw_only: bool = False) -> Any:
        self._lockable_widgets.append(widget)
        if fw_only:
            self._fw_only_widgets.append(widget)
        return widget

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        # Header
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 4))
        header.grid_columnconfigure(0, weight=1)

        title_col = ctk.CTkFrame(header, fg_color="transparent")
        title_col.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            title_col,
            text="Transcriptor de Clases → NotebookLM",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col,
            text="CPU i9-10850KF (faster-whisper batched) · GPU AMD RX 5600 XT (whisper.cpp Vulkan) · GPU CUDA",
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
        ).pack(anchor="w")

        self.stage_badge = ctk.CTkLabel(
            header,
            textvariable=self.stage_var,
            font=ctk.CTkFont(size=12, weight="bold"),
            corner_radius=8,
            padx=14,
            pady=6,
            fg_color="#2b303b",
            text_color="#cbd5e1",
        )
        self.stage_badge.grid(row=0, column=1, sticky="e")

        self._build_input_card()
        self._build_settings_card()
        self._build_progress_card()
        self._build_console_card()

    def _build_input_card(self) -> None:
        card = ctk.CTkFrame(self, corner_radius=10)
        card.grid(row=1, column=0, sticky="ew", padx=16, pady=4)
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card,
            text="1. Entrada (carpeta, archivo .zip o video suelto)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, columnspan=5, sticky="w", padx=14, pady=(8, 4))

        ctk.CTkLabel(card, text="Ruta:", font=ctk.CTkFont(size=12)).grid(
            row=1, column=0, sticky="w", padx=(14, 6), pady=3
        )
        self.input_entry = self._register_lockable(
            ctk.CTkEntry(
                card,
                textvariable=self.input_path_var,
                placeholder_text="Seleccioná una carpeta, un .zip o un video...",
            )
        )
        self.input_entry.grid(row=1, column=1, sticky="ew", padx=(0, 8), pady=3)
        self.input_entry.bind("<Return>", lambda _e: self._trigger_inspection())

        btn_dir = self._register_lockable(
            ctk.CTkButton(card, text="Carpeta", width=88, command=self._choose_directory)
        )
        btn_dir.grid(row=1, column=2, padx=3, pady=3)

        btn_zip = self._register_lockable(
            ctk.CTkButton(card, text="Archivo .zip", width=98, command=self._choose_zip)
        )
        btn_zip.grid(row=1, column=3, padx=3, pady=3)

        btn_vid = self._register_lockable(
            ctk.CTkButton(
                card, text="Video suelto", width=100, command=self._choose_standalone_video
            )
        )
        btn_vid.grid(row=1, column=4, padx=(3, 14), pady=3)

        ctk.CTkLabel(card, text="Video:", font=ctk.CTkFont(size=12)).grid(
            row=2, column=0, sticky="w", padx=(14, 6), pady=(3, 2)
        )
        self.video_combo = self._register_lockable(
            ctk.CTkComboBox(
                card,
                variable=self.video_choice_var,
                values=[ALL_VIDEOS_OPTION],
                state="readonly",
            )
        )
        self.video_combo.grid(row=2, column=1, columnspan=4, sticky="ew", padx=(0, 14), pady=(3, 2))

        self.input_summary_label = ctk.CTkLabel(
            card,
            textvariable=self.input_summary_var,
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
        )
        self.input_summary_label.grid(
            row=3, column=0, columnspan=5, sticky="w", padx=14, pady=(1, 7)
        )

    def _build_settings_card(self) -> None:
        card = ctk.CTkFrame(self, corner_radius=10)
        card.grid(row=2, column=0, sticky="ew", padx=16, pady=4)
        card.grid_columnconfigure(0, weight=1)

        # Row 0: Mode segmented selector
        mode_row = ctk.CTkFrame(card, fg_color="transparent")
        mode_row.grid(row=0, column=0, sticky="ew", padx=14, pady=(8, 4))
        mode_row.grid_columnconfigure(2, weight=1)

        ctk.CTkLabel(
            mode_row,
            text="2. Motor y salida",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=(0, 12))

        ctk.CTkLabel(mode_row, text="Modo:", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=1, sticky="w", padx=(0, 6)
        )
        self.mode_selector = self._register_lockable(
            ctk.CTkSegmentedButton(
                mode_row,
                values=HARDWARE_MODES,
                variable=self.mode_var,
                command=self._on_mode_changed,
            )
        )
        self.mode_selector.grid(row=0, column=2, sticky="w")

        self.restore_btn = self._register_lockable(
            ctk.CTkButton(
                mode_row,
                text="Restaurar defaults",
                width=134,
                fg_color="#334155",
                hover_color="#475569",
                command=self._restore_defaults,
            )
        )
        self.restore_btn.grid(row=0, column=3, sticky="e")

        # Row 1: Preset selector + compact collapsible toggles (fits cleanly at 920px)
        preset_row = ctk.CTkFrame(card, fg_color="transparent")
        preset_row.grid(row=1, column=0, sticky="ew", padx=14, pady=(2, 4))
        preset_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(preset_row, text="Preset:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self.preset_menu = self._register_lockable(
            ctk.CTkOptionMenu(
                preset_row,
                variable=self.preset_var,
                values=get_presets_for_mode(MODE_CPU),
                width=295,
                command=self._apply_preset,
            )
        )
        self.preset_menu.grid(row=0, column=1, sticky="w")

        self.ctx_toggle_btn = ctk.CTkButton(
            preset_row,
            text="▸ Contexto (Electrónica)",
            width=185,
            fg_color="#1e293b",
            hover_color="#334155",
            command=self._toggle_context,
        )
        self.ctx_toggle_btn.grid(row=0, column=2, padx=(8, 6), sticky="e")

        self.adv_toggle_btn = ctk.CTkButton(
            preset_row,
            text="▸ Avanzado (VAD)",
            width=145,
            fg_color="#1e293b",
            hover_color="#334155",
            command=self._toggle_advanced,
        )
        self.adv_toggle_btn.grid(row=0, column=3, sticky="e")

        # Row 2: Engine grid (2 compact rows)
        eng = ctk.CTkFrame(card, fg_color="transparent")
        eng.grid(row=2, column=0, sticky="ew", padx=14, pady=2)
        for col in range(8):
            eng.grid_columnconfigure(col, weight=1 if col in (1, 3, 5, 7) else 0)

        ctk.CTkLabel(eng, text="Modelo:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=0, sticky="w", padx=(0, 6), pady=3
        )
        self.model_combo = self._register_lockable(
            ctk.CTkComboBox(
                eng,
                variable=self.model_var,
                values=FASTER_WHISPER_MODEL_CHOICES,
                command=lambda _v: self._refresh_vulkan_status(),
            )
        )
        self.model_combo.grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=3)

        ctk.CTkLabel(eng, text="Dispositivo:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=2, sticky="w", padx=(0, 6), pady=3
        )
        self.device_menu = self._register_lockable(
            ctk.CTkOptionMenu(eng, variable=self.device_var, values=DEVICE_CHOICES),
            fw_only=True,
        )
        self.device_menu.grid(row=0, column=3, sticky="ew", padx=(0, 10), pady=3)

        ctk.CTkLabel(eng, text="Precisión:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=4, sticky="w", padx=(0, 6), pady=3
        )
        self.compute_menu = self._register_lockable(
            ctk.CTkOptionMenu(eng, variable=self.compute_type_var, values=COMPUTE_TYPE_CHOICES),
            fw_only=True,
        )
        self.compute_menu.grid(row=0, column=5, sticky="ew", padx=(0, 10), pady=3)

        self._option_menu_default_colors = {
            self.device_menu: (
                self.device_menu.cget("fg_color"),
                self.device_menu.cget("button_color"),
            ),
            self.compute_menu: (
                self.compute_menu.cget("fg_color"),
                self.compute_menu.cget("button_color"),
            ),
        }

        ctk.CTkLabel(eng, text="Idioma:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=6, sticky="w", padx=(0, 6), pady=3
        )
        self.lang_combo = self._register_lockable(
            ctk.CTkComboBox(eng, variable=self.lang_var, values=LANGUAGE_CHOICES, width=85)
        )
        self.lang_combo.grid(row=0, column=7, sticky="ew", pady=3)

        ctk.CTkLabel(eng, text="cpu_threads:", font=ctk.CTkFont(size=12)).grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=3
        )
        self.threads_entry = self._register_lockable(
            ctk.CTkEntry(eng, textvariable=self.cpu_threads_var, width=72)
        )
        self.threads_entry.grid(row=1, column=1, sticky="ew", padx=(0, 10), pady=3)

        ctk.CTkLabel(eng, text="num_workers:", font=ctk.CTkFont(size=12)).grid(
            row=1, column=2, sticky="w", padx=(0, 6), pady=3
        )
        self.workers_entry = self._register_lockable(
            ctk.CTkEntry(eng, textvariable=self.num_workers_var, width=72),
            fw_only=True,
        )
        self.workers_entry.grid(row=1, column=3, sticky="ew", padx=(0, 10), pady=3)

        ctk.CTkLabel(eng, text="beam_size:", font=ctk.CTkFont(size=12)).grid(
            row=1, column=4, sticky="w", padx=(0, 6), pady=3
        )
        self.beam_entry = self._register_lockable(
            ctk.CTkEntry(eng, textvariable=self.beam_size_var, width=72)
        )
        self.beam_entry.grid(row=1, column=5, sticky="ew", padx=(0, 10), pady=3)

        ctk.CTkLabel(eng, text="batch_size:", font=ctk.CTkFont(size=12)).grid(
            row=1, column=6, sticky="w", padx=(0, 6), pady=3
        )
        self.batch_entry = self._register_lockable(
            ctk.CTkEntry(eng, textvariable=self.batch_size_var, width=72),
            fw_only=True,
        )
        self.batch_entry.grid(row=1, column=7, sticky="ew", pady=3)

        # Row 3 (conditional): Expanded Vulkan panel (only shown in GPU AMD Vulkan mode)
        self.vulkan_frame = ctk.CTkFrame(card, fg_color="#1a202c", corner_radius=8)
        self.vulkan_frame.grid_columnconfigure(1, weight=1)
        self.vulkan_frame.grid_columnconfigure(4, weight=1)

        # Row 3.0: Live status bar + Auto-setup button
        vk_top = ctk.CTkFrame(self.vulkan_frame, fg_color="transparent")
        vk_top.grid(row=0, column=0, columnspan=6, sticky="ew", padx=10, pady=(7, 3))
        vk_top.grid_columnconfigure(0, weight=1)

        self.vk_status_label = ctk.CTkLabel(
            vk_top,
            textvariable=self.vk_status_var,
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#fbbf24",
            anchor="w",
        )
        self.vk_status_label.grid(row=0, column=0, sticky="w")

        self.vk_refresh_btn = self._register_lockable(
            ctk.CTkButton(
                vk_top,
                text="Refrescar",
                width=78,
                height=26,
                font=ctk.CTkFont(size=11),
                fg_color="#334155",
                hover_color="#475569",
                command=self._refresh_vulkan_status,
            )
        )
        self.vk_refresh_btn.grid(row=0, column=1, padx=(6, 6))

        self.vk_setup_btn = self._register_lockable(
            ctk.CTkButton(
                vk_top,
                text="Preparar GPU AMD (Auto-setup)",
                width=212,
                height=26,
                font=ctk.CTkFont(size=11, weight="bold"),
                fg_color="#2563eb",
                hover_color="#1d4ed8",
                command=self._run_vulkan_auto_setup,
            )
        )
        self.vk_setup_btn.grid(row=0, column=2)

        # Row 3.1: whisper-cli.exe + ggml model path
        ctk.CTkLabel(self.vulkan_frame, text="whisper-cli.exe:", font=ctk.CTkFont(size=11)).grid(
            row=1, column=0, sticky="w", padx=(10, 6), pady=2
        )
        self.vk_bin_entry = self._register_lockable(
            ctk.CTkEntry(
                self.vulkan_frame,
                textvariable=self.whisper_cpp_bin_var,
                placeholder_text="Auto (tools/whisper_cpp/whisper-cli.exe)",
                height=26,
            )
        )
        self.vk_bin_entry.grid(row=1, column=1, sticky="ew", padx=(0, 5), pady=2)
        self.vk_bin_btn = self._register_lockable(
            ctk.CTkButton(
                self.vulkan_frame,
                text="Examinar",
                width=74,
                height=26,
                font=ctk.CTkFont(size=11),
                command=self._choose_whisper_cpp_bin,
            )
        )
        self.vk_bin_btn.grid(row=1, column=2, padx=(0, 10), pady=2)

        ctk.CTkLabel(self.vulkan_frame, text="Modelo ggml:", font=ctk.CTkFont(size=11)).grid(
            row=1, column=3, sticky="w", padx=(0, 6), pady=2
        )
        self.vk_model_entry = self._register_lockable(
            ctk.CTkEntry(
                self.vulkan_frame,
                textvariable=self.whisper_cpp_model_var,
                placeholder_text="Auto (models/ggml-<modelo>.bin)",
                height=26,
            )
        )
        self.vk_model_entry.grid(row=1, column=4, sticky="ew", padx=(0, 5), pady=2)
        self.vk_model_btn = self._register_lockable(
            ctk.CTkButton(
                self.vulkan_frame,
                text="Examinar",
                width=74,
                height=26,
                font=ctk.CTkFont(size=11),
                command=self._choose_whisper_cpp_model,
            )
        )
        self.vk_model_btn.grid(row=1, column=5, padx=(0, 10), pady=2)

        # Row 3.2: best_of (-bo) + Silero VAD model path
        ctk.CTkLabel(self.vulkan_frame, text="best_of (-bo):", font=ctk.CTkFont(size=11)).grid(
            row=2, column=0, sticky="w", padx=(10, 6), pady=2
        )
        self.vk_best_of_entry = self._register_lockable(
            ctk.CTkEntry(
                self.vulkan_frame,
                textvariable=self.vk_best_of_var,
                width=72,
                height=26,
            )
        )
        self.vk_best_of_entry.grid(row=2, column=1, sticky="w", padx=(0, 10), pady=2)

        ctk.CTkLabel(self.vulkan_frame, text="Silero VAD (.bin):", font=ctk.CTkFont(size=11)).grid(
            row=2, column=3, sticky="w", padx=(0, 6), pady=2
        )
        self.vk_vad_entry = self._register_lockable(
            ctk.CTkEntry(
                self.vulkan_frame,
                textvariable=self.vk_vad_model_var,
                placeholder_text="Auto (models/ggml-silero-v6.2.0.bin)",
                height=26,
            )
        )
        self.vk_vad_entry.grid(row=2, column=4, sticky="ew", padx=(0, 5), pady=2)
        self.vk_vad_btn = self._register_lockable(
            ctk.CTkButton(
                self.vulkan_frame,
                text="Examinar",
                width=74,
                height=26,
                font=ctk.CTkFont(size=11),
                command=self._choose_whisper_cpp_vad,
            )
        )
        self.vk_vad_btn.grid(row=2, column=5, padx=(0, 10), pady=2)

        # Row 3.3 & 3.4: Checkboxes split cleanly into 2 rows (safe at 920px)
        vk_cb_row1 = ctk.CTkFrame(self.vulkan_frame, fg_color="transparent")
        vk_cb_row1.grid(row=3, column=0, columnspan=6, sticky="w", padx=10, pady=(3, 1))
        self.vk_vad_cb = self._register_lockable(
            ctk.CTkCheckBox(
                vk_cb_row1,
                text="Usar Silero VAD (--vad)",
                variable=self.vk_vad_var,
                font=ctk.CTkFont(size=11),
            )
        )
        self.vk_vad_cb.pack(side="left", padx=(0, 16))
        self.vk_sns_cb = self._register_lockable(
            ctk.CTkCheckBox(
                vk_cb_row1,
                text="Suprimir no-voz (-sns)",
                variable=self.vk_suppress_nst_var,
                font=ctk.CTkFont(size=11),
            )
        )
        self.vk_sns_cb.pack(side="left", padx=(0, 16))
        self.vk_nfa_cb = self._register_lockable(
            ctk.CTkCheckBox(
                vk_cb_row1,
                text="Desactivar Flash Attention (-nfa)",
                variable=self.vk_no_flash_var,
                font=ctk.CTkFont(size=11),
            )
        )
        self.vk_nfa_cb.pack(side="left")

        vk_cb_row2 = ctk.CTkFrame(self.vulkan_frame, fg_color="transparent")
        vk_cb_row2.grid(row=4, column=0, columnspan=6, sticky="w", padx=10, pady=(1, 7))
        self.vk_coop_cb = self._register_lockable(
            ctk.CTkCheckBox(
                vk_cb_row2,
                text="Desactivar CoopMat (GGML_VK_DISABLE_COOPMAT=1)",
                variable=self.vk_disable_coopmat_var,
                font=ctk.CTkFont(size=11),
            )
        )
        self.vk_coop_cb.pack(side="left", padx=(0, 18))
        self.vk_f16_cb = self._register_lockable(
            ctk.CTkCheckBox(
                vk_cb_row2,
                text="Forzar FP32 (GGML_VK_DISABLE_F16=1)",
                variable=self.vk_disable_f16_var,
                font=ctk.CTkFont(size=11),
            )
        )
        self.vk_f16_cb.pack(side="left")

        # Row 4 (collapsible): Advanced VAD / Context
        self.adv_frame = ctk.CTkFrame(card, fg_color="#1a202c", corner_radius=8)
        self.adv_frame.grid_columnconfigure(1, weight=1)
        self.adv_frame.grid_columnconfigure(3, weight=1)
        self.adv_frame.grid_columnconfigure(5, weight=1)

        ctk.CTkLabel(self.adv_frame, text="vad_min_silence_ms:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=0, sticky="w", padx=(10, 6), pady=(7, 4)
        )
        self.vad_silence_entry = self._register_lockable(
            ctk.CTkEntry(self.adv_frame, textvariable=self.vad_silence_var, width=80),
            fw_only=True,
        )
        self.vad_silence_entry.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=(7, 4))

        ctk.CTkLabel(self.adv_frame, text="vad_speech_pad_ms:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=2, sticky="w", padx=(0, 6), pady=(7, 4)
        )
        self.vad_pad_entry = self._register_lockable(
            ctk.CTkEntry(self.adv_frame, textvariable=self.vad_pad_var, width=80),
            fw_only=True,
        )
        self.vad_pad_entry.grid(row=0, column=3, sticky="ew", padx=(0, 12), pady=(7, 4))

        ctk.CTkLabel(self.adv_frame, text="limit (opcional):", font=ctk.CTkFont(size=12)).grid(
            row=0, column=4, sticky="w", padx=(0, 6), pady=(7, 4)
        )
        self.limit_entry = self._register_lockable(
            ctk.CTkEntry(
                self.adv_frame,
                textvariable=self.limit_var,
                placeholder_text="Sin límite",
                width=90,
            )
        )
        self.limit_entry.grid(row=0, column=5, sticky="ew", padx=(0, 10), pady=(7, 4))

        self.no_prev_cb = self._register_lockable(
            ctk.CTkCheckBox(
                self.adv_frame,
                text="Desactivar contexto previo (--no-condition-on-previous-text)",
                variable=self.no_prev_text_var,
                font=ctk.CTkFont(size=12),
            )
        )
        self.no_prev_cb.grid(row=1, column=0, columnspan=6, sticky="w", padx=10, pady=(2, 7))

        # Row 5 (collapsible): Context / Prompt (Electrónica Aplicada)
        self.context_frame = ctk.CTkFrame(card, fg_color="#1a202c", corner_radius=8)
        self.context_frame.grid_columnconfigure(0, weight=1)

        ctx_head = ctk.CTkFrame(self.context_frame, fg_color="transparent")
        ctx_head.grid(row=0, column=0, sticky="ew", padx=10, pady=(7, 3))
        ctx_head.grid_columnconfigure(0, weight=1)

        self.include_ctx_cb = self._register_lockable(
            ctk.CTkCheckBox(
                ctx_head,
                text="Incluir nota de contexto ASR en el .txt",
                variable=self.include_context_note_var,
                font=ctk.CTkFont(size=12),
            )
        )
        self.include_ctx_cb.grid(row=0, column=0, sticky="w")

        self.load_elec_btn = self._register_lockable(
            ctk.CTkButton(
                ctx_head,
                text="Cargar vocabulario Electrónica Aplicada",
                width=245,
                height=26,
                font=ctk.CTkFont(size=11),
                command=self._load_default_electronics_context,
            )
        )
        self.load_elec_btn.grid(row=0, column=1, padx=(0, 6))

        self.clear_ctx_btn = self._register_lockable(
            ctk.CTkButton(
                ctx_head,
                text="Limpiar",
                width=74,
                height=26,
                font=ctk.CTkFont(size=11),
                fg_color="#334155",
                hover_color="#475569",
                command=self._clear_context_fields,
            )
        )
        self.clear_ctx_btn.grid(row=0, column=2)

        ctk.CTkLabel(
            self.context_frame,
            text="Initial prompt (vocabulario técnico para Whisper):",
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
        ).grid(row=1, column=0, sticky="w", padx=10, pady=(2, 1))
        self.prompt_box = self._register_lockable(
            ctk.CTkTextbox(self.context_frame, height=52, font=ctk.CTkFont(size=11), wrap="word")
        )
        self.prompt_box.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 4))

        ctk.CTkLabel(
            self.context_frame,
            text="Nota de contexto al inicio del .txt (para NotebookLM):",
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
        ).grid(row=3, column=0, sticky="w", padx=10, pady=(0, 1))
        self.note_box = self._register_lockable(
            ctk.CTkTextbox(self.context_frame, height=42, font=ctk.CTkFont(size=11), wrap="word")
        )
        self.note_box.grid(row=4, column=0, sticky="ew", padx=10, pady=(0, 7))

        # Row 6 & 7: Output section
        out_row1 = ctk.CTkFrame(card, fg_color="transparent")
        out_row1.grid(row=6, column=0, sticky="ew", padx=14, pady=(5, 3))
        out_row1.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(out_row1, text="Carpeta salida:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self.output_entry = self._register_lockable(
            ctk.CTkEntry(out_row1, textvariable=self.output_dir_var)
        )
        self.output_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))

        btn_browse_out = self._register_lockable(
            ctk.CTkButton(out_row1, text="Examinar", width=90, command=self._choose_output_dir)
        )
        btn_browse_out.grid(row=0, column=2, padx=(0, 6))

        btn_open_out = ctk.CTkButton(
            out_row1,
            text="Abrir carpeta",
            width=106,
            fg_color="#334155",
            hover_color="#475569",
            command=self._open_output_dir,
        )
        btn_open_out.grid(row=0, column=3)

        out_row2 = ctk.CTkFrame(card, fg_color="transparent")
        out_row2.grid(row=7, column=0, sticky="ew", padx=14, pady=(2, 8))

        ctk.CTkLabel(out_row2, text="Timestamps:", font=ctk.CTkFont(size=12)).pack(
            side="left", padx=(0, 6)
        )
        self.ts_mode_menu = self._register_lockable(
            ctk.CTkOptionMenu(
                out_row2,
                variable=self.timestamp_mode_var,
                values=TIMESTAMP_MODE_CHOICES,
                width=90,
                command=lambda _v: self._update_interval_state(),
            )
        )
        self.ts_mode_menu.pack(side="left", padx=(0, 14))

        ctk.CTkLabel(out_row2, text="Intervalo (s):", font=ctk.CTkFont(size=12)).pack(
            side="left", padx=(0, 6)
        )
        self.ts_interval_entry = self._register_lockable(
            ctk.CTkEntry(out_row2, textvariable=self.timestamp_interval_var, width=66)
        )
        self.ts_interval_entry.pack(side="left", padx=(0, 18))

        self.srt_cb = self._register_lockable(
            ctk.CTkCheckBox(
                out_row2,
                text="Generar .srt",
                variable=self.srt_var,
                font=ctk.CTkFont(size=12),
            )
        )
        self.srt_cb.pack(side="left", padx=(0, 18))

        self.keep_audio_cb = self._register_lockable(
            ctk.CTkCheckBox(
                out_row2,
                text="Conservar audio (.opus / .wav)",
                variable=self.keep_audio_var,
                font=ctk.CTkFont(size=12),
            )
        )
        self.keep_audio_cb.pack(side="left")

    def _build_progress_card(self) -> None:
        card = ctk.CTkFrame(self, corner_radius=10)
        card.grid(row=3, column=0, sticky="ew", padx=16, pady=4)
        card.grid_columnconfigure(0, weight=1)

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.grid(row=0, column=0, sticky="ew", padx=14, pady=(8, 6))
        btn_row.grid_columnconfigure(2, weight=1)

        self.start_btn = self._register_lockable(
            ctk.CTkButton(
                btn_row,
                text="▶  Iniciar transcripción",
                height=36,
                width=210,
                font=ctk.CTkFont(size=14, weight="bold"),
                fg_color="#16a34a",
                hover_color="#15803d",
                command=self._start_transcription,
            )
        )
        self.start_btn.grid(row=0, column=0, padx=(0, 10))

        self.stop_btn = ctk.CTkButton(
            btn_row,
            text="■  Detener",
            height=36,
            width=128,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#dc2626",
            hover_color="#b91c1c",
            state="disabled",
            command=self._stop_transcription,
        )
        self.stop_btn.grid(row=0, column=1, padx=(0, 14))

        self.stage_detail_label = ctk.CTkLabel(
            btn_row,
            textvariable=self.stage_var,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#e2e8f0",
            anchor="e",
        )
        self.stage_detail_label.grid(row=0, column=2, sticky="e")

        # Current video progress
        vid_info = ctk.CTkFrame(card, fg_color="transparent")
        vid_info.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 2))
        vid_info.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            vid_info,
            textvariable=self.video_title_var,
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            vid_info,
            textvariable=self.video_metrics_var,
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
            anchor="e",
        ).grid(row=0, column=1, sticky="e")

        self.video_progress = ctk.CTkProgressBar(card, height=12)
        self.video_progress.set(0.0)
        self.video_progress.grid(row=2, column=0, sticky="ew", padx=14, pady=(2, 6))

        # Batch progress
        batch_info = ctk.CTkFrame(card, fg_color="transparent")
        batch_info.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 2))
        batch_info.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            batch_info,
            textvariable=self.batch_count_var,
            font=ctk.CTkFont(size=12),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            batch_info,
            textvariable=self.batch_eta_var,
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
            anchor="e",
        ).grid(row=0, column=1, sticky="e")

        self.batch_progress = ctk.CTkProgressBar(card, height=10)
        self.batch_progress.set(0.0)
        self.batch_progress.grid(row=4, column=0, sticky="ew", padx=14, pady=(2, 10))

    def _build_console_card(self) -> None:
        card = ctk.CTkFrame(self, corner_radius=10)
        card.grid(row=4, column=0, sticky="nsew", padx=16, pady=(4, 12))
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=14, pady=(7, 4))
        top.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            top,
            text="Consola en vivo",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#cbd5e1",
        ).grid(row=0, column=0, sticky="w")

        self.console_activity_label = ctk.CTkLabel(
            top,
            textvariable=self.console_activity_var,
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#38bdf8",
            anchor="w",
        )
        self.console_activity_label.grid(row=0, column=1, sticky="w", padx=(14, 8))

        self.open_logs_btn = ctk.CTkButton(
            top,
            text="Abrir logs",
            width=86,
            height=26,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._open_logs_dir,
        )
        self.open_logs_btn.grid(row=0, column=2, padx=(0, 6))

        ctk.CTkButton(
            top,
            text="Limpiar consola",
            width=112,
            height=26,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._clear_console,
        ).grid(row=0, column=3, padx=(0, 6))

        ctk.CTkButton(
            top,
            text="Copiar log",
            width=92,
            height=26,
            font=ctk.CTkFont(size=11),
            fg_color="#334155",
            hover_color="#475569",
            command=self._copy_console,
        ).grid(row=0, column=4)

        self.console_box = ctk.CTkTextbox(
            card,
            font=ctk.CTkFont(family="Consolas", size=12),
            fg_color="#0d1117",
            text_color="#e6edf3",
            wrap="word",
            state="disabled",
        )
        self.console_box.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))

    # --- UI Helpers ---

    def _set_stage(self, text: str, style_key: str = "idle") -> None:
        self.stage_var.set(text)
        fg, tc = self._STAGE_STYLES.get(style_key, self._STAGE_STYLES["idle"])
        self.stage_badge.configure(fg_color=fg, text_color=tc)

    def _set_video_bar_indeterminate(self, active: bool) -> None:
        if active and not self._video_bar_indeterminate:
            self.video_progress.configure(mode="indeterminate")
            self.video_progress.start()
            self._video_bar_indeterminate = True
        elif not active and self._video_bar_indeterminate:
            self.video_progress.stop()
            self.video_progress.configure(mode="determinate")
            self._video_bar_indeterminate = False

    def _toggle_advanced(self) -> None:
        if self._advanced_visible:
            self.adv_frame.grid_forget()
            self.adv_toggle_btn.configure(text="▸ Avanzado (VAD)")
            self._advanced_visible = False
        else:
            self.adv_frame.grid(row=4, column=0, sticky="ew", padx=14, pady=(4, 4))
            self.adv_toggle_btn.configure(text="▾ Avanzado (VAD)")
            self._advanced_visible = True

    def _toggle_context(self) -> None:
        if self._context_visible:
            self.context_frame.grid_forget()
            self.ctx_toggle_btn.configure(text="▸ Contexto (Electrónica)")
            self._context_visible = False
        else:
            self.context_frame.grid(row=5, column=0, sticky="ew", padx=14, pady=(4, 4))
            self.ctx_toggle_btn.configure(text="▾ Contexto (Electrónica)")
            self._context_visible = True

    def _set_textbox_value(self, box: ctk.CTkTextbox, text: str) -> None:
        prev_state = str(box.cget("state"))
        box.configure(state="normal")
        box.delete("1.0", "end")
        if text:
            box.insert("1.0", text)
        box.configure(state=prev_state)

    def _load_default_electronics_context(self) -> None:
        self._set_textbox_value(self.prompt_box, DEFAULT_ELECTRONICA_PROMPT)
        self._set_textbox_value(self.note_box, DEFAULT_CONTEXT_NOTE)
        self.include_context_note_var.set(True)

    def _clear_context_fields(self) -> None:
        self._set_textbox_value(self.prompt_box, "")
        self._set_textbox_value(self.note_box, "")
        self.include_context_note_var.set(False)

    def _refresh_vulkan_status(self) -> None:
        raw_bin = self.whisper_cpp_bin_var.get().strip()
        raw_model = self.whisper_cpp_model_var.get().strip()
        raw_vad = self.vk_vad_model_var.get().strip()
        model_name = self.model_var.get().strip() or DEFAULT_VULKAN_MODEL

        status = get_vulkan_setup_status(
            project_dir=self.project_dir,
            model_name=model_name,
            explicit_bin=Path(raw_bin) if raw_bin else None,
            explicit_model=Path(raw_model) if raw_model else None,
            explicit_vad=Path(raw_vad) if raw_vad else None,
        )
        self.vk_status_var.set(status.format_compact())
        if status.ready and status.vad_ok:
            color = "#4ade80"
        elif status.ready:
            color = "#38bdf8"
        else:
            color = "#fbbf24"
        self.vk_status_label.configure(text_color=color)

    def _apply_fw_option_menu_colors(self, dimmed: bool) -> None:
        for menu, (orig_fg, orig_btn) in self._option_menu_default_colors.items():
            if dimmed:
                menu.configure(fg_color=DIMMED_OPTION_COLOR, button_color=DIMMED_OPTION_COLOR)
            else:
                menu.configure(fg_color=orig_fg, button_color=orig_btn)

    def _start_activity_spinner(self) -> None:
        if self._spinner_after_id is not None:
            try:
                self.after_cancel(self._spinner_after_id)
            except Exception:
                pass
            self._spinner_after_id = None
        self._spinner_index = 0
        self._run_started_mono = time.monotonic()
        self._last_part_check_mono = 0.0
        self._cached_part_mb = None
        self._tick_activity_spinner()

    def _tick_activity_spinner(self) -> None:
        if not self._is_running:
            self._spinner_after_id = None
            return
        frame = SPINNER_FRAMES[self._spinner_index % len(SPINNER_FRAMES)]
        self._spinner_index += 1
        now = time.monotonic()
        elapsed_str = format_timestamp_hms(now - self._run_started_mono)

        if self._active_task_kind == "setup_gpu":
            if (now - self._last_part_check_mono) >= 1.0:
                self._last_part_check_mono = now
                part_bytes = find_active_part_download_bytes(self.project_dir / "models")
                self._cached_part_mb = (
                    (part_bytes / (1024.0 * 1024.0)) if part_bytes is not None else None
                )
            if self._cached_part_mb is not None:
                label = f"{frame} Descargando... {self._cached_part_mb:.1f} MB · {elapsed_str}"
            else:
                label = f"{frame} Preparando GPU... {elapsed_str}"
        else:
            label = f"{frame} Trabajando... {elapsed_str}"

        self.console_activity_var.set(label)
        self.console_activity_label.configure(text_color="#38bdf8")
        self._spinner_after_id = self.after(100, self._tick_activity_spinner)

    def _stop_activity_spinner(
        self,
        status: str = "idle",
        elapsed_seconds: float | None = None,
    ) -> None:
        if self._spinner_after_id is not None:
            try:
                self.after_cancel(self._spinner_after_id)
            except Exception:
                pass
            self._spinner_after_id = None

        if status == "idle":
            self.console_activity_var.set("")
            self.console_activity_label.configure(text_color="#94a3b8")
            return

        if elapsed_seconds is not None:
            eff_elapsed = max(0.0, float(elapsed_seconds))
        elif self._run_started_mono > 0.0:
            eff_elapsed = max(0.0, time.monotonic() - self._run_started_mono)
        else:
            eff_elapsed = 0.0
        elapsed_str = format_timestamp_hms(eff_elapsed)

        status_styles: dict[str, tuple[str, str]] = {
            "done": (f"● Listo · {elapsed_str}", "#4ade80"),
            "stopped": (f"● Detenido · {elapsed_str}", "#fb923c"),
            "error": (f"● Error · {elapsed_str}", "#f87171"),
        }
        text, color = status_styles.get(status, ("", "#94a3b8"))
        self.console_activity_var.set(text)
        self.console_activity_label.configure(text_color=color)

    def _sync_mode_widgets(self) -> None:
        active_mode = self.mode_var.get()
        is_vulkan = self.engine_var.get() == "whisper-cpp-vulkan"

        filtered_presets = get_presets_for_mode(active_mode)
        if not filtered_presets:
            filtered_presets = [DEFAULT_PRESET_NAME]
        self.preset_menu.configure(values=filtered_presets)
        if self.preset_var.get() not in filtered_presets:
            fallback_preset = DEFAULT_PRESET_BY_MODE.get(active_mode, filtered_presets[0])
            self.preset_var.set(fallback_preset)

        target_models = VULKAN_MODEL_CHOICES if is_vulkan else FASTER_WHISPER_MODEL_CHOICES
        self.model_combo.configure(values=target_models)

        if is_vulkan and not self._vulkan_visible:
            self.vulkan_frame.grid(row=3, column=0, sticky="ew", padx=14, pady=(4, 4))
            self._vulkan_visible = True
        elif not is_vulkan and self._vulkan_visible:
            self.vulkan_frame.grid_forget()
            self._vulkan_visible = False

        if is_vulkan:
            self._refresh_vulkan_status()

        self._apply_fw_option_menu_colors(dimmed=is_vulkan)

        if self._is_running:
            return
        fw_state = "disabled" if is_vulkan else "normal"
        for widget in self._fw_only_widgets:
            widget.configure(state=fw_state)

    def _on_mode_changed(self, selected_mode: str) -> None:
        self.mode_var.set(selected_mode)
        current_preset = ENGINE_PRESETS.get(self.preset_var.get())

        if selected_mode == MODE_CPU:
            if current_preset is None or current_preset.mode != MODE_CPU:
                self._apply_preset(DEFAULT_PRESET_NAME)
                return
            self.engine_var.set("faster-whisper")
            self.device_var.set("cpu")
            self.compute_type_var.set("int8")
        elif selected_mode == MODE_AMD_VULKAN:
            if current_preset is None or current_preset.mode != MODE_AMD_VULKAN:
                self._apply_preset(DEFAULT_AMD_VULKAN_PRESET)
                return
            self.engine_var.set("whisper-cpp-vulkan")
            self.device_var.set("cpu")
            self.compute_type_var.set("int8")
        elif selected_mode == MODE_NVIDIA_CUDA:
            if current_preset is None or current_preset.mode != MODE_NVIDIA_CUDA:
                self._apply_preset(DEFAULT_NVIDIA_CUDA_PRESET)
                return
            self.engine_var.set("faster-whisper")
            self.device_var.set("cuda")
            self.compute_type_var.set("float16")

        self._sync_mode_widgets()

    def _update_interval_state(self) -> None:
        if self._is_running:
            self.ts_interval_entry.configure(state="disabled")
            return
        state = "normal" if self.timestamp_mode_var.get() == "block" else "disabled"
        self.ts_interval_entry.configure(state=state)

    def _apply_preset(self, preset_name: str) -> None:
        preset = ENGINE_PRESETS.get(preset_name)
        if preset is None:
            return
        self.preset_var.set(preset.name)
        self.mode_var.set(preset.mode)
        self.engine_var.set(preset.engine)
        self.device_var.set(preset.device)
        self.compute_type_var.set(preset.compute_type)
        self.model_var.set(preset.model)
        self.cpu_threads_var.set(str(preset.cpu_threads))
        self.num_workers_var.set(str(preset.num_workers))
        self.beam_size_var.set(str(preset.beam_size))
        self.batch_size_var.set(str(preset.batch_size))
        self.vad_silence_var.set(str(preset.vad_min_silence_ms))
        self.vad_pad_var.set(str(preset.vad_speech_pad_ms))
        self.no_prev_text_var.set(preset.no_condition_on_previous_text)
        self.vk_best_of_var.set(str(preset.whisper_cpp_best_of))
        self.vk_suppress_nst_var.set(preset.whisper_cpp_suppress_nst)
        self.vk_vad_var.set(preset.whisper_cpp_vad)
        self.vk_no_flash_var.set(preset.whisper_cpp_no_flash_attn)
        self.vk_disable_coopmat_var.set(preset.whisper_cpp_disable_coopmat)
        self.vk_disable_f16_var.set(preset.whisper_cpp_disable_f16)
        self._sync_mode_widgets()

    def _restore_defaults(self) -> None:
        self._apply_preset(DEFAULT_PRESET_NAME)
        self.lang_var.set("es")
        self.limit_var.set("")
        self.whisper_cpp_bin_var.set("")
        self.whisper_cpp_model_var.set("")
        self.vk_vad_model_var.set("")
        self._load_default_electronics_context()
        self.output_dir_var.set("salida_clases")
        self.timestamp_mode_var.set("block")
        self.timestamp_interval_var.set("60")
        self.srt_var.set(False)
        self.keep_audio_var.set(False)
        self._update_interval_state()

    def _set_controls_locked(self, locked: bool) -> None:
        self._is_running = locked
        for widget in self._lockable_widgets:
            if widget is self.video_combo:
                widget.configure(state="disabled" if locked else "readonly")
            else:
                widget.configure(state="disabled" if locked else "normal")
        self.stop_btn.configure(state="normal" if locked else "disabled")
        if not locked:
            self._sync_mode_widgets()
        self._update_interval_state()

    # --- File Pickers & Async Inspection ---

    def _choose_directory(self) -> None:
        selected = filedialog.askdirectory(title="Seleccionar carpeta con .zip o videos")
        if selected:
            self.input_path_var.set(selected)
            self._trigger_inspection()

    def _choose_zip(self) -> None:
        selected = filedialog.askopenfilename(
            title="Seleccionar archivo .zip",
            filetypes=[("Archivos ZIP", "*.zip"), ("Todos los archivos", "*.*")],
        )
        if selected:
            self.input_path_var.set(selected)
            self._trigger_inspection()

    def _choose_standalone_video(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(VIDEO_EXTENSIONS))
        selected = filedialog.askopenfilename(
            title="Seleccionar video suelto",
            filetypes=[("Videos soportados", patterns), ("Todos los archivos", "*.*")],
        )
        if selected:
            self.input_path_var.set(selected)
            self._trigger_inspection()

    def _choose_whisper_cpp_bin(self) -> None:
        selected = filedialog.askopenfilename(
            title="Seleccionar whisper-cli.exe (whisper.cpp Vulkan)",
            filetypes=[("Ejecutables", "*.exe"), ("Todos los archivos", "*.*")],
        )
        if selected:
            self.whisper_cpp_bin_var.set(selected)
            self._refresh_vulkan_status()

    def _choose_whisper_cpp_model(self) -> None:
        selected = filedialog.askopenfilename(
            title="Seleccionar modelo ggml-*.bin",
            filetypes=[("Modelos GGML", "*.bin"), ("Todos los archivos", "*.*")],
        )
        if selected:
            self.whisper_cpp_model_var.set(selected)
            self._refresh_vulkan_status()

    def _choose_whisper_cpp_vad(self) -> None:
        selected = filedialog.askopenfilename(
            title="Seleccionar modelo Silero VAD (ggml-silero-v6.2.0.bin)",
            filetypes=[("Modelos GGML", "*.bin"), ("Todos los archivos", "*.*")],
        )
        if selected:
            self.vk_vad_model_var.set(selected)
            self._refresh_vulkan_status()

    def _choose_output_dir(self) -> None:
        selected = filedialog.askdirectory(title="Seleccionar carpeta de salida")
        if selected:
            self.output_dir_var.set(selected)

    def _open_output_dir(self) -> None:
        raw = self.output_dir_var.get().strip() or "salida_clases"
        base = Path(raw)
        if not base.is_absolute():
            base = self.project_dir / base
        transcripts_dir = base / "transcripts"
        target = transcripts_dir if transcripts_dir.is_dir() else base
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
        try:
            _open_folder_in_explorer(target)
        except OSError as exc:
            messagebox.showerror("Error al abrir carpeta", f"No se pudo abrir '{target}':\n{exc}")

    def _open_logs_dir(self) -> None:
        raw = self.output_dir_var.get().strip() or "salida_clases"
        base = Path(raw)
        if not base.is_absolute():
            base = self.project_dir / base
        logs_dir = base / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            _open_folder_in_explorer(logs_dir)
        except OSError as exc:
            messagebox.showerror("Error al abrir logs", f"No se pudo abrir '{logs_dir}':\n{exc}")

    def _trigger_inspection(self) -> None:
        raw = self.input_path_var.get().strip()
        if not raw:
            self.video_combo.configure(values=[ALL_VIDEOS_OPTION])
            self.video_choice_var.set(ALL_VIDEOS_OPTION)
            self.input_summary_var.set("Elegí una carpeta, un archivo .zip o un video suelto.")
            return

        path = Path(raw)
        if not path.exists():
            self.video_combo.configure(values=[ALL_VIDEOS_OPTION])
            self.video_choice_var.set(ALL_VIDEOS_OPTION)
            self.input_summary_var.set(f"La ruta no existe: {path}")
            return

        self._inspect_seq += 1
        seq = self._inspect_seq
        self.input_summary_var.set("Analizando entrada...")
        self.video_combo.configure(values=[ALL_VIDEOS_OPTION])
        self.video_choice_var.set(ALL_VIDEOS_OPTION)

        def worker() -> None:
            try:
                result = inspect_input_path(path)
                self._queue.put(("inspect_ok", (seq, result)))
            except Exception as exc:
                self._queue.put(("inspect_err", (seq, str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_inspection_result(self, seq: int, result: InputInspectionResult) -> None:
        if seq != self._inspect_seq:
            return
        values = [ALL_VIDEOS_OPTION, *result.video_basenames]
        self.video_combo.configure(values=values)
        self.video_choice_var.set(ALL_VIDEOS_OPTION)
        self.input_summary_var.set(result.format_summary())
        for warn in result.warnings:
            self._append_console(f"[WARN] {warn}\n")

    # --- Console Helpers ---

    def _append_console(self, text: str, replace_last_line: bool = False) -> None:
        self.console_box.configure(state="normal")
        if replace_last_line and self._last_log_was_cr:
            self.console_box.delete("end-2c linestart", "end-1c")
        self.console_box.insert("end", text)
        self._last_log_was_cr = replace_last_line
        self.console_box.see("end")
        self.console_box.configure(state="disabled")

    def _clear_console(self) -> None:
        self.console_box.configure(state="normal")
        self.console_box.delete("1.0", "end")
        self.console_box.configure(state="disabled")
        self._last_log_was_cr = False

    def _copy_console(self) -> None:
        content = self.console_box.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(content)
        self.update_idletasks()

    # --- GPU AMD Auto-Setup ---

    def _run_vulkan_auto_setup(self) -> None:
        if self._is_running:
            return
        if not self.setup_gpu_ps1.is_file():
            messagebox.showerror(
                "Script no encontrado",
                f"No se encontró '{self.setup_gpu_ps1}'.",
            )
            return

        model_name = self.model_var.get().strip() or DEFAULT_VULKAN_MODEL
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(self.setup_gpu_ps1),
            "-Model",
            model_name,
        ]
        if not self.vk_vad_var.get():
            cmd.append("-SkipVad")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

        self._stop_requested = False
        self._active_task_kind = "setup_gpu"
        self._current_log_path = None
        self._last_batch_elapsed = None
        self._set_controls_locked(True)
        self._set_stage("Preparando GPU AMD (Vulkan)...", "running")
        self._set_video_bar_indeterminate(True)
        self.video_title_var.set(f"Auto-setup Vulkan · modelo {model_name}")
        self.video_metrics_var.set("Descargando binario Vulkan / modelo ggml / Silero VAD...")
        self._append_console(
            f"\n>>> Ejecutando setup_gpu_vulkan.ps1 -Model {model_name}\n"
        )

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except OSError as exc:
            self._set_video_bar_indeterminate(False)
            self._set_controls_locked(False)
            self._set_stage("Error", "error")
            self._stop_activity_spinner("error", elapsed_seconds=0.0)
            messagebox.showerror("Error al iniciar auto-setup", f"No se pudo lanzar PowerShell:\n{exc}")
            return

        self._process = proc
        self._start_activity_spinner()
        self._reader_thread = threading.Thread(
            target=self._read_process_output,
            args=(proc, None),
            daemon=True,
        )
        self._reader_thread.start()

    # --- Validation & Execution ---

    def _parse_int_field(self, label: str, raw: str, min_value: int) -> int:
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"'{label}' debe ser un número entero válido.") from exc
        if val < min_value:
            raise ValueError(f"'{label}' debe ser mayor o igual a {min_value}.")
        return val

    def _collect_run_config(self) -> RunConfig:
        raw_input = self.input_path_var.get().strip()
        if not raw_input:
            raise ValueError("Seleccioná una carpeta, archivo .zip o video suelto.")
        input_path = Path(raw_input)
        if not input_path.exists():
            raise ValueError(f"La ruta seleccionada no existe:\n{input_path}")

        raw_out = self.output_dir_var.get().strip() or "salida_clases"
        output_dir = Path(raw_out)
        if not output_dir.is_absolute():
            output_dir = self.project_dir / output_dir

        model = self.model_var.get().strip()
        if not model:
            raise ValueError("El campo 'Modelo' no puede estar vacío.")

        lang = self.lang_var.get().strip() or "es"
        cpu_threads = self._parse_int_field("cpu_threads", self.cpu_threads_var.get(), 0)
        num_workers = self._parse_int_field("num_workers", self.num_workers_var.get(), 1)
        beam_size = self._parse_int_field("beam_size", self.beam_size_var.get(), 1)
        batch_size = self._parse_int_field("batch_size", self.batch_size_var.get(), 0)
        best_of = self._parse_int_field("best_of (-bo)", self.vk_best_of_var.get(), 1)
        vad_silence = self._parse_int_field("vad_min_silence_ms", self.vad_silence_var.get(), 0)
        vad_pad = self._parse_int_field("vad_speech_pad_ms", self.vad_pad_var.get(), 0)
        interval = self._parse_int_field("Intervalo (s)", self.timestamp_interval_var.get(), 1)

        raw_limit = self.limit_var.get().strip()
        limit: int | None = None
        if raw_limit:
            limit = self._parse_int_field("limit", raw_limit, 1)

        selected_video = self.video_choice_var.get().strip()
        target_video = (
            None
            if not selected_video or selected_video == ALL_VIDEOS_OPTION
            else selected_video
        )

        raw_vk_bin = self.whisper_cpp_bin_var.get().strip()
        raw_vk_model = self.whisper_cpp_model_var.get().strip()
        raw_vk_vad = self.vk_vad_model_var.get().strip()

        initial_prompt = self.prompt_box.get("1.0", "end-1c").strip()
        context_note = self.note_box.get("1.0", "end-1c").strip()

        return RunConfig(
            input_path=input_path,
            output_dir=output_dir,
            target_video=target_video,
            engine=self.engine_var.get().strip() or "faster-whisper",
            model=model,
            device=self.device_var.get().strip() or "cpu",
            compute_type=self.compute_type_var.get().strip() or "int8",
            cpu_threads=cpu_threads,
            num_workers=num_workers,
            beam_size=beam_size,
            batch_size=batch_size,
            lang=lang,
            vad_min_silence_ms=vad_silence,
            vad_speech_pad_ms=vad_pad,
            no_condition_on_previous_text=bool(self.no_prev_text_var.get()),
            initial_prompt=initial_prompt,
            context_note=context_note,
            include_context_note=bool(self.include_context_note_var.get()),
            whisper_cpp_bin=Path(raw_vk_bin) if raw_vk_bin else None,
            whisper_cpp_model=Path(raw_vk_model) if raw_vk_model else None,
            whisper_cpp_best_of=best_of,
            whisper_cpp_suppress_nst=bool(self.vk_suppress_nst_var.get()),
            whisper_cpp_vad=bool(self.vk_vad_var.get()),
            whisper_cpp_vad_model=Path(raw_vk_vad) if raw_vk_vad else None,
            whisper_cpp_no_flash_attn=bool(self.vk_no_flash_var.get()),
            whisper_cpp_disable_coopmat=bool(self.vk_disable_coopmat_var.get()),
            whisper_cpp_disable_f16=bool(self.vk_disable_f16_var.get()),
            limit=limit,
            timestamp_mode=self.timestamp_mode_var.get().strip() or "block",
            timestamp_interval=interval,
            srt=bool(self.srt_var.get()),
            keep_audio=bool(self.keep_audio_var.get()),
        )

    def _start_transcription(self) -> None:
        if self._is_running:
            return

        try:
            check_ffmpeg_available()
        except FFmpegNotFoundError as exc:
            messagebox.showerror("FFmpeg no encontrado", str(exc))
            return

        try:
            config = self._collect_run_config()
        except ValueError as exc:
            messagebox.showwarning("Revisá la configuración", str(exc))
            return

        log_path = create_default_log_path(config.output_dir, include_pid=False)
        config = replace(config, log_file=log_path)
        cmd = build_cli_command(config=config, main_py=self.main_py)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

        self._stop_requested = False
        self._active_task_kind = "transcribe"
        self._current_log_path = log_path
        self._last_batch_elapsed = None
        self._batch_total = 0
        self._batch_completed = 0
        self._current_video_title = ""
        self._set_controls_locked(True)
        self._set_stage("Iniciando proceso...", "running")
        self._set_video_bar_indeterminate(True)
        self.video_title_var.set("Video actual: preparando...")
        self.video_metrics_var.set("0.0% · 00:00:00 / 00:00:00 · RTF — · ETA video —")
        self.batch_count_var.set("Lote: preparando...")
        self.batch_eta_var.set("ETA total estimado: —")
        self.batch_progress.set(0.0)
        self._append_console(
            f"\n>>> Ejecutando [{config.engine}] sobre: {config.input_path}\n"
            f">>> Log persistente: {log_path}\n"
        )

        try:
            cmd_str = shlex.join(cmd)
        except Exception:
            cmd_str = " ".join(cmd)
        append_log_line(
            log_path,
            f"=== Inicio de corrida GUI [{config.engine}] ===\nComando: {cmd_str}",
            prefix="GUI",
        )

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except OSError as exc:
            append_log_line(log_path, f"Error al lanzar main.py: {exc}", prefix="GUI:ERROR")
            self._set_video_bar_indeterminate(False)
            self._set_controls_locked(False)
            self._set_stage("Error", "error")
            self._stop_activity_spinner("error", elapsed_seconds=0.0)
            messagebox.showerror("Error al iniciar", f"No se pudo lanzar main.py:\n{exc}")
            return

        self._process = proc
        self._start_activity_spinner()
        self._reader_thread = threading.Thread(
            target=self._read_process_output,
            args=(proc, log_path),
            daemon=True,
        )
        self._reader_thread.start()

    def _read_process_output(
        self,
        proc: subprocess.Popen[bytes],
        log_path: Path | None = None,
    ) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buffer = ""
        stream = proc.stdout

        def _dispatch_segment(segment: str, is_cr: bool) -> None:
            event = parse_gui_event(segment)
            if event is not None:
                ev_type = str(event.get("type", ""))
                if log_path is not None and ev_type != "progress":
                    append_log_line(log_path, json.dumps(event, ensure_ascii=False), prefix="GUI:EVENT")
                self._queue.put(("event", event))
                return
            if is_cr:
                cleaned = segment.strip()
                if cleaned:
                    if log_path is not None:
                        append_log_line(log_path, cleaned, prefix="GUI:OUT")
                    self._queue.put(("cr_log", cleaned + "\n"))
            else:
                if log_path is not None and segment.strip():
                    append_log_line(log_path, segment, prefix="GUI:OUT")
                self._queue.put(("log", segment + "\n"))

        if stream is not None:
            try:
                while True:
                    chunk = read_stream_chunk(stream, 4096)
                    if not chunk:
                        break
                    buffer += decoder.decode(chunk, final=False)
                    while True:
                        idx_n = buffer.find("\n")
                        idx_r = buffer.find("\r")
                        if idx_n == -1 and idx_r == -1:
                            break
                        if idx_n != -1 and (idx_r == -1 or idx_n < idx_r):
                            line = buffer[:idx_n]
                            buffer = buffer[idx_n + 1 :]
                            _dispatch_segment(line, is_cr=False)
                        else:
                            if idx_r + 1 < len(buffer) and buffer[idx_r + 1] == "\n":
                                line = buffer[:idx_r]
                                buffer = buffer[idx_r + 2 :]
                                _dispatch_segment(line, is_cr=False)
                            elif idx_r + 1 == len(buffer):
                                break
                            else:
                                line = buffer[:idx_r]
                                buffer = buffer[idx_r + 1 :]
                                _dispatch_segment(line, is_cr=True)
            finally:
                tail = buffer + decoder.decode(b"", final=True)
                if tail:
                    _dispatch_segment(tail.rstrip("\r\n"), is_cr=False)
                try:
                    stream.close()
                except OSError:
                    pass

        returncode = proc.wait()
        self._queue.put(("proc_exit", returncode))

    def _stop_transcription(self) -> None:
        proc = self._process
        if proc is None or proc.poll() is not None:
            return
        self._stop_requested = True
        self.stop_btn.configure(state="disabled")
        self._set_stage("Deteniendo proceso...", "stopped")
        self._append_console(
            "\n[DETENER] Solicitando backtrace y deteniendo proceso...\n"
        )

        log_path = self._current_log_path
        is_transcribe = self._active_task_kind == "transcribe"

        def _stop_worker() -> None:
            dump_req: Path | None = None
            dump_done: Path | None = None
            if is_transcribe and log_path is not None:
                dump_req = log_path.with_name(f"{log_path.name}.dump_req")
                dump_done = log_path.with_name(f"{log_path.name}.dump_done")
                try:
                    dump_req.write_text("stop\n", encoding="utf-8")
                except OSError:
                    pass
                deadline = time.monotonic() + 1.2
                while time.monotonic() < deadline:
                    if dump_done.is_file() or proc.poll() is not None:
                        break
                    time.sleep(0.05)

            terminate_process_tree(proc)

            for sig_path in (dump_req, dump_done):
                if sig_path is not None:
                    try:
                        sig_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            if is_transcribe and log_path is not None:
                append_log_line(
                    log_path,
                    "Fin forzado por el usuario (DETENIDO_POR_USUARIO). "
                    f"Backtrace y log en: {log_path}",
                    prefix="GUI",
                )
                self._queue.put(
                    ("log", f"[DETENER] Log y backtrace guardados en: {log_path}\n")
                )

        threading.Thread(target=_stop_worker, daemon=True).start()

    def _poll_queue(self) -> None:
        try:
            for _ in range(120):
                kind, payload = self._queue.get_nowait()
                if kind == "inspect_ok":
                    seq, result = payload
                    self._apply_inspection_result(seq, result)
                elif kind == "inspect_err":
                    seq, err = payload
                    if seq == self._inspect_seq:
                        self.input_summary_var.set(f"Error al inspeccionar: {err}")
                elif kind == "log":
                    self._append_console(payload, replace_last_line=False)
                elif kind == "cr_log":
                    self._append_console(payload, replace_last_line=True)
                elif kind == "event":
                    self._handle_gui_event(payload)
                elif kind == "proc_exit":
                    self._handle_process_exit(int(payload))
        except queue.Empty:
            pass
        finally:
            self.after(50, self._poll_queue)

    def _update_batch_progress(self, completed: int, total: int) -> None:
        self._batch_total = total
        self._batch_completed = completed
        self.batch_count_var.set(f"Lote: {completed} / {total}")
        ratio = (completed / total) if total > 0 else 0.0
        self.batch_progress.set(max(0.0, min(1.0, ratio)))

    def _handle_gui_event(self, event: dict[str, Any]) -> None:
        ev_type = event.get("type")

        if ev_type == "log_file":
            raw_path = event.get("path")
            if raw_path:
                self._current_log_path = Path(str(raw_path))

        elif ev_type == "batch_start":
            total = int(event.get("total", 0))
            raw_log = event.get("log_file")
            if raw_log:
                self._current_log_path = Path(str(raw_log))
            self._update_batch_progress(0, total)
            self.batch_eta_var.set("ETA total estimado: calculando...")

        elif ev_type == "class_skip":
            idx = int(event.get("index", 0))
            total = int(event.get("total", self._batch_total))
            completed = int(event.get("completed", self._batch_completed + 1))
            title = str(event.get("title", ""))
            self.video_title_var.set(f"[{idx}/{total}] {title} (ya transcrita · SKIP)")
            self._set_video_bar_indeterminate(False)
            self.video_progress.set(1.0)
            self._update_batch_progress(completed, total)

        elif ev_type == "class_start":
            idx = int(event.get("index", 0))
            total = int(event.get("total", self._batch_total))
            title = str(event.get("title", ""))
            self._current_video_title = f"[{idx}/{total}] {title}"
            self.video_title_var.set(self._current_video_title)
            self.video_metrics_var.set("0.0% · 00:00:00 / 00:00:00 · RTF — · ETA video —")
            self._set_video_bar_indeterminate(True)

        elif ev_type == "stage":
            stage = str(event.get("stage", ""))
            detail = str(event.get("detail", "Procesando..."))
            if stage == "audio":
                self._set_stage(detail, "running")
                self._set_video_bar_indeterminate(True)
            elif stage == "model":
                self._set_stage(detail, "model")
                self._set_video_bar_indeterminate(True)
            elif stage == "transcribe":
                self._set_stage(detail, "transcribe")
                self._set_video_bar_indeterminate(False)
                self.video_progress.set(0.0)

        elif ev_type == "progress":
            pct = float(event.get("percent", 0.0))
            cur_sec = float(event.get("current_sec", 0.0))
            tot_sec = float(event.get("total_sec", 0.0))
            rtf = event.get("rtf")
            eta_vid = event.get("eta_video")

            self._set_video_bar_indeterminate(False)
            self.video_progress.set(max(0.0, min(1.0, pct / 100.0)))

            rtf_str = f"{float(rtf):.2f}x" if rtf is not None else "—"
            eta_str = format_timestamp_hms(float(eta_vid)) if eta_vid is not None else "—"
            self.video_metrics_var.set(
                f"{pct:5.1f}% · {format_timestamp_hms(cur_sec)} / {format_timestamp_hms(tot_sec)} "
                f"· RTF ~{rtf_str} · ETA video ~{eta_str}"
            )

        elif ev_type == "class_done":
            total = int(event.get("total", self._batch_total))
            completed = int(event.get("completed", self._batch_completed + 1))
            dur = float(event.get("duration", 0.0))
            rtf = event.get("rtf")
            rtf_str = f"{float(rtf):.2f}x" if rtf is not None else "N/D"

            self._set_video_bar_indeterminate(False)
            self.video_progress.set(1.0)
            self.video_metrics_var.set(
                f"100.0% · {format_timestamp_hms(dur)} / {format_timestamp_hms(dur)} "
                f"· RTF {rtf_str} · Completado"
            )
            self._update_batch_progress(completed, total)

        elif ev_type == "class_error":
            total = int(event.get("total", self._batch_total))
            completed = int(event.get("completed", self._batch_completed + 1))
            self._set_video_bar_indeterminate(False)
            self._set_stage("Error en una clase (continuando)...", "error")
            self._update_batch_progress(completed, total)

        elif ev_type == "batch_eta":
            remaining = int(event.get("remaining", 0))
            eta_sec = float(event.get("eta_seconds", 0.0))
            avg_sec = float(event.get("avg_seconds", 0.0))
            self.batch_eta_var.set(
                f"ETA total estimado: {format_timestamp_hms(eta_sec)} "
                f"({remaining} pendiente(s) · prom. {format_timestamp_hms(avg_sec)}/clase)"
            )

        elif ev_type == "batch_done":
            total = int(event.get("total", self._batch_total))
            succeeded = int(event.get("succeeded", 0))
            skipped = int(event.get("skipped", 0))
            failed = int(event.get("failed", 0))
            elapsed = float(event.get("elapsed_seconds", 0.0))
            self._last_batch_elapsed = elapsed
            self._update_batch_progress(succeeded + skipped + failed, total)
            self.batch_eta_var.set(
                f"Finalizado en {format_timestamp_hms(elapsed)} "
                f"(OK: {succeeded} · Skip: {skipped} · Errores: {failed})"
            )

        elif ev_type == "fatal_error":
            err = str(event.get("error", "Error desconocido"))
            first_line = err.splitlines()[0] if err else "Error desconocido"
            self._set_stage(f"Error: {first_line[:64]}", "error")

    def _handle_process_exit(self, returncode: int) -> None:
        self._process = None
        task_kind = self._active_task_kind
        self._set_video_bar_indeterminate(False)
        self._set_controls_locked(False)

        if self._run_started_mono > 0.0:
            final_elapsed = max(0.0, time.monotonic() - self._run_started_mono)
        elif self._last_batch_elapsed is not None:
            final_elapsed = max(0.0, self._last_batch_elapsed)
        else:
            final_elapsed = 0.0

        if task_kind == "setup_gpu":
            self._refresh_vulkan_status()
            if self._stop_requested:
                self._set_stage("Auto-setup detenido", "stopped")
                self._stop_activity_spinner("stopped", elapsed_seconds=final_elapsed)
                self._stop_requested = False
            elif returncode == 0:
                self._set_stage("GPU AMD Vulkan lista", "done")
                self._stop_activity_spinner("done", elapsed_seconds=final_elapsed)
                self.video_progress.set(1.0)
                self.video_metrics_var.set("Auto-setup completado correctamente.")
            else:
                self._set_stage(f"Error en auto-setup (código {returncode})", "error")
                self._stop_activity_spinner("error", elapsed_seconds=final_elapsed)
            return

        reason_label = "DETENIDO_POR_USUARIO" if self._stop_requested else f"exit_code={returncode}"
        if self._current_log_path is not None:
            append_log_line(
                self._current_log_path,
                f"=== Fin de corrida GUI ({reason_label}) | Tiempo total: {format_timestamp_hms(final_elapsed)} ===",
                prefix="GUI",
            )

        if self._stop_requested:
            self._set_stage("Detenido por el usuario", "stopped")
            self._stop_activity_spinner("stopped", elapsed_seconds=final_elapsed)
            self._append_console(
                "[INFO] Proceso detenido. Los .txt ya completados quedaron intactos "
                "y se saltearán automáticamente al reanudar.\n"
            )
            self._stop_requested = False
        elif returncode == 0:
            self._set_stage("Completado", "done")
            self._stop_activity_spinner("done", elapsed_seconds=final_elapsed)
            if self._batch_total > 0:
                self.video_progress.set(1.0)
        else:
            if not self.stage_var.get().startswith("Error"):
                self._set_stage(f"Error (código {returncode})", "error")
            self._stop_activity_spinner("error", elapsed_seconds=final_elapsed)

    def _on_close_window(self) -> None:
        if self._process is not None and self._process.poll() is None:
            confirm = messagebox.askyesno(
                "Proceso en curso",
                "Hay un proceso en ejecución.\n\n"
                "¿Querés detenerlo y cerrar la aplicación?\n"
                "Las clases ya completadas quedarán guardadas y se saltearán al reanudar.",
            )
            if not confirm:
                return
            self._stop_requested = True
            terminate_process_tree(self._process)
        self._stop_activity_spinner("idle")
        self.destroy()


def main() -> int:
    app = TranscriberApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
