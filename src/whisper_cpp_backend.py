"""Backend opcional con whisper.cpp (Vulkan) para aceleración GPU AMD en Windows."""

from __future__ import annotations

import codecs
from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave

from src.run_logger import read_stream_chunk
from src.transcriber import TranscriptionResult, TranscriptSegment

DEFAULT_VULKAN_MODEL = "large-v3-turbo-q5_0"
DEFAULT_VULKAN_CPU_THREADS = 6
DEFAULT_VULKAN_BEAM_SIZE = 1
DEFAULT_VULKAN_BEST_OF = 1
DEFAULT_SILERO_VAD_FILENAME = "ggml-silero-v6.2.0.bin"

STATUS_DLL_NOT_FOUND_CODES: frozenset[int] = frozenset({3221225781, -1073741515})

_TS_LINE_RE = re.compile(
    r"^\s*\[(\d{2}:\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[.,]\d{3})\]\s*(.*)$"
)
_SRT_RANGE_RE = re.compile(
    r"^\s*(\d{2}:\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[.,]\d{3})\s*$"
)
_VULKAN_ERROR_HINTS: tuple[str, ...] = (
    "vulkan",
    "ggml_vk",
    "vk::",
    "vkerror",
    "coopmat",
    "flash",
    "device lost",
    "0xc0000005",
    "-1073741819",
)

_HELP_CACHE: dict[Path, str] = {}

_VULKAN_COMMUNITY_REPOS = (
    "  - https://github.com/eviscerations/whisper-windows-mcp/releases\n"
    "  - https://github.com/DomoticX/whisper.cpp-windows-vulkan\n"
    "  - https://github.com/jerryshell/whisper.cpp-windows-vulkan-bin"
)


class WhisperCppSetupError(RuntimeError):
    """Error claro cuando falta whisper-cli.exe, el modelo ggml-*.bin o es incompatible."""


class WhisperCppRuntimeError(RuntimeError):
    """Error durante la ejecución de whisper-cli.exe (incluyendo DLL faltante o crash Vulkan)."""


@dataclass(frozen=True)
class WhisperCppConfig:
    """Configuración efectiva para ejecutar whisper.cpp (Vulkan)."""

    binary_path: Path
    model_path: Path
    model_name: str
    cpu_threads: int = DEFAULT_VULKAN_CPU_THREADS
    beam_size: int = DEFAULT_VULKAN_BEAM_SIZE
    best_of: int = DEFAULT_VULKAN_BEST_OF
    suppress_nst: bool = True
    vad_enabled: bool = True
    vad_model_path: Path | None = None
    no_flash_attn: bool = True
    disable_coopmat: bool = True
    disable_f16: bool = False


@dataclass(frozen=True)
class VulkanSetupStatus:
    """Estado actual de los requisitos de GPU AMD (Vulkan) para mostrar en la GUI/CLI."""

    vulkan_dll_ok: bool
    whisper_cli_path: Path | None
    ggml_vulkan_dll_ok: bool
    model_path: Path | None
    vad_model_path: Path | None

    @property
    def binary_ok(self) -> bool:
        return self.whisper_cli_path is not None and self.ggml_vulkan_dll_ok

    @property
    def model_ok(self) -> bool:
        return self.model_path is not None

    @property
    def vad_ok(self) -> bool:
        return self.vad_model_path is not None

    @property
    def ready(self) -> bool:
        return self.vulkan_dll_ok and self.binary_ok and self.model_ok

    def format_compact(self) -> str:
        def _tag(ok: bool) -> str:
            return "OK" if ok else "Falta"

        return (
            f"Vulkan DLL: {_tag(self.vulkan_dll_ok)} · "
            f"whisper-cli+Vulkan: {_tag(self.binary_ok)} · "
            f"Modelo ggml: {_tag(self.model_ok)} · "
            f"Silero VAD: {_tag(self.vad_ok)}"
        )


def parse_whisper_cpp_timestamp(ts: str) -> float:
    """Convierte 'HH:MM:SS.mmm' o 'HH:MM:SS,mmm' a segundos en punto flotante."""
    normalized = ts.strip().replace(",", ".")
    hms, ms_str = normalized.split(".")
    hours, minutes, secs = hms.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(secs) + (int(ms_str) / 1000.0)


def parse_whisper_cpp_line(line: str) -> TranscriptSegment | None:
    """Parsea una línea de salida en vivo '[HH:MM:SS.mmm --> HH:MM:SS.mmm] texto'."""
    match = _TS_LINE_RE.match(line)
    if not match:
        return None
    start = parse_whisper_cpp_timestamp(match.group(1))
    end = parse_whisper_cpp_timestamp(match.group(2))
    text = match.group(3).strip()
    return TranscriptSegment(start=start, end=max(end, start), text=text)


def parse_srt_content(srt_text: str) -> list[TranscriptSegment]:
    """Parsea un archivo SRT generado por whisper-cli.exe en TranscriptSegment."""
    segments: list[TranscriptSegment] = []
    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    for block in blocks:
        raw_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not raw_lines:
            continue
        range_idx = -1
        range_match = None
        for idx, ln in enumerate(raw_lines):
            m = _SRT_RANGE_RE.match(ln)
            if m:
                range_idx = idx
                range_match = m
                break
        if range_match is None:
            continue
        text = " ".join(raw_lines[range_idx + 1 :]).strip()
        if not text:
            continue
        start = parse_whisper_cpp_timestamp(range_match.group(1))
        end = parse_whisper_cpp_timestamp(range_match.group(2))
        segments.append(TranscriptSegment(start=start, end=max(end, start), text=text))
    return segments


def get_wav_duration_seconds(wav_path: Path) -> float:
    """Lee la duración en segundos de un archivo WAV PCM sin herramientas externas."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            if rate <= 0:
                return 0.0
            return wf.getnframes() / float(rate)
    except (wave.Error, OSError):
        return 0.0


def _probe_binary_help(binary_path: Path) -> str:
    resolved = binary_path.resolve()
    cached = _HELP_CACHE.get(resolved)
    if cached is not None:
        return cached
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        completed = subprocess.run(
            [str(binary_path), "--help"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            timeout=8,
            check=False,
        )
        help_text = completed.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        help_text = ""
    _HELP_CACHE[resolved] = help_text
    return help_text


def binary_supports_flag(binary_path: Path, flag: str) -> bool:
    """Indica si el binario whisper-cli.exe documenta el flag indicado en --help."""
    help_text = _probe_binary_help(binary_path)
    return flag in help_text


def validate_model_language_compatibility(model_path: Path, language: str | None) -> None:
    """Rechaza modelos solo-inglés (*.en.bin) cuando el idioma no es inglés."""
    if not model_path.name.lower().endswith(".en.bin"):
        return
    lang_norm = (language or "").strip().lower()
    if lang_norm != "en":
        raise WhisperCppSetupError(
            f"El modelo '{model_path.name}' es solo para inglés (*.en.bin) y con idioma "
            f"'{language or 'auto'}' produce '[FOREIGN]' o transcripciones incorrectas.\n"
            "Usá un modelo multilingüe como 'ggml-large-v3-turbo-q5_0.bin', "
            "'ggml-medium-q5_0.bin' o 'ggml-small-q5_1.bin' "
            "(descargalo con: .\\setup_gpu_vulkan.ps1 -Model large-v3-turbo-q5_0)."
        )


def resolve_whisper_cpp_binary(
    explicit_path: Path | None,
    project_dir: Path,
) -> Path:
    """Resuelve la ruta de whisper-cli.exe o lanza instrucciones claras de instalación."""
    tools_dir = project_dir / "tools" / "whisper_cpp"
    if explicit_path is not None:
        candidate = explicit_path.expanduser()
        if candidate.is_file():
            return candidate
        raise WhisperCppSetupError(
            f"No se encontró el binario de whisper.cpp indicado: '{candidate}'.\n"
            "Nota: los releases oficiales de ggml-org/whisper.cpp en Windows solo traen CPU/CUDA.\n"
            "Ejecutá .\\setup_gpu_vulkan.ps1 o descargá un build comunitario Windows Vulkan:\n"
            f"{_VULKAN_COMMUNITY_REPOS}\n"
            f"Colocá whisper-cli.exe junto a ggml-vulkan.dll, ggml.dll, ggml-base.dll, "
            f"ggml-cpu.dll y whisper.dll en: {tools_dir}"
        )

    local_candidates = [
        tools_dir / "whisper-cli.exe",
        tools_dir / "whisper-cli",
        tools_dir / "main.exe",
    ]
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate

    for name in ("whisper-cli.exe", "whisper-cli"):
        found = shutil.which(name)
        if found:
            return Path(found)

    raise WhisperCppSetupError(
        "No se encontró 'whisper-cli.exe' para el motor 'whisper-cpp-vulkan'.\n"
        "Nota: los builds oficiales de ggml-org/whisper.cpp para Windows solo incluyen CPU/CUDA "
        "(no Vulkan).\n"
        "Opciones para prepararlo en Windows:\n"
        "  1. Automático (recomendado): ejecutá .\\setup_gpu_vulkan.ps1\n"
        "  2. Manual: descargá un build comunitario Windows con Vulkan desde:\n"
        f"{_VULKAN_COMMUNITY_REPOS}\n"
        f"     y descomprimilo dejando whisper-cli.exe junto a ggml-vulkan.dll, ggml.dll, "
        f"ggml-base.dll, ggml-cpu.dll y whisper.dll en:\n"
        f"     {tools_dir}\n"
        "  Tip: si preferís no configurar Vulkan ahora, usá --engine faster-whisper (CPU int8)."
    )


def resolve_whisper_cpp_model(
    explicit_path: Path | None,
    model_name: str,
    project_dir: Path,
    language: str | None = None,
) -> Path:
    """Resuelve el archivo ggml-*.bin para whisper.cpp y valida compatibilidad de idioma."""
    models_dir = project_dir / "models"
    if explicit_path is not None:
        candidate = explicit_path.expanduser()
        if candidate.is_file():
            if language is not None:
                validate_model_language_compatibility(candidate, language)
            return candidate
        raise WhisperCppSetupError(
            f"No se encontró el modelo ggml indicado: '{candidate}'.\n"
            "Ejecutá .\\setup_gpu_vulkan.ps1 -Model large-v3-turbo-q5_0 o descargalo desde "
            f"https://huggingface.co/ggerganov/whisper.cpp/tree/main en: {models_dir}"
        )

    direct = Path(model_name).expanduser()
    if direct.is_file() and direct.suffix.lower() == ".bin":
        if language is not None:
            validate_model_language_compatibility(direct, language)
        return direct

    clean_name = model_name.strip().lower()
    if clean_name.startswith("ggml-"):
        clean_name = clean_name[len("ggml-") :]
    if clean_name.endswith(".bin"):
        clean_name = clean_name[: -len(".bin")]

    filename_variants = [f"ggml-{clean_name}.bin"]
    if not re.search(r"-q\d_\d$", clean_name):
        filename_variants.extend(
            [
                f"ggml-{clean_name}-q5_0.bin",
                f"ggml-{clean_name}-q5_1.bin",
                f"ggml-{clean_name}-q8_0.bin",
            ]
        )

    search_dirs = [
        models_dir,
        project_dir / "tools" / "whisper_cpp",
    ]
    for folder in search_dirs:
        for fname in filename_variants:
            candidate = folder / fname
            if candidate.is_file():
                if language is not None:
                    validate_model_language_compatibility(candidate, language)
                return candidate

    raise WhisperCppSetupError(
        f"No se encontró un modelo ggml para '{model_name}' (buscado como "
        f"{', '.join(filename_variants)} en 'models/' y 'tools/whisper_cpp/').\n"
        "Para descargarlo automáticamente:\n"
        f"  .\\setup_gpu_vulkan.ps1 -Model {clean_name}\n"
        "O descargalo manualmente desde https://huggingface.co/ggerganov/whisper.cpp/tree/main\n"
        "(recomendados RX 5600 XT 6 GB VRAM: ggml-large-v3-turbo-q5_0.bin, "
        "ggml-medium-q5_0.bin o ggml-small-q5_1.bin) y guardalo en:\n"
        f"  {models_dir}"
    )


def resolve_whisper_cpp_vad_model(
    explicit_path: Path | None,
    project_dir: Path,
) -> Path | None:
    """Busca el modelo Silero VAD ggml-silero-v6.2.0.bin sin lanzar excepción si falta."""
    if explicit_path is not None:
        candidate = explicit_path.expanduser()
        return candidate if candidate.is_file() else None

    for candidate in (
        project_dir / "models" / DEFAULT_SILERO_VAD_FILENAME,
        project_dir / "tools" / "whisper_cpp" / DEFAULT_SILERO_VAD_FILENAME,
    ):
        if candidate.is_file():
            return candidate
    return None


def get_vulkan_setup_status(
    project_dir: Path,
    model_name: str = DEFAULT_VULKAN_MODEL,
    explicit_bin: Path | None = None,
    explicit_model: Path | None = None,
    explicit_vad: Path | None = None,
) -> VulkanSetupStatus:
    """Inspecciona el estado de Vulkan DLL, whisper-cli + ggml-vulkan.dll, modelo ggml y Silero VAD."""
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    vulkan_dll_ok = (sys_root / "System32" / "vulkan-1.dll").is_file()

    whisper_cli_path: Path | None = None
    try:
        whisper_cli_path = resolve_whisper_cpp_binary(explicit_bin, project_dir)
    except WhisperCppSetupError:
        whisper_cli_path = None

    ggml_vulkan_dll_ok = (
        whisper_cli_path is not None
        and (whisper_cli_path.parent / "ggml-vulkan.dll").is_file()
    )

    model_path: Path | None = None
    try:
        model_path = resolve_whisper_cpp_model(explicit_model, model_name, project_dir)
    except WhisperCppSetupError:
        model_path = None

    vad_model_path = resolve_whisper_cpp_vad_model(explicit_vad, project_dir)

    return VulkanSetupStatus(
        vulkan_dll_ok=vulkan_dll_ok,
        whisper_cli_path=whisper_cli_path,
        ggml_vulkan_dll_ok=ggml_vulkan_dll_ok,
        model_path=model_path,
        vad_model_path=vad_model_path,
    )


def build_whisper_cpp_env(
    disable_coopmat: bool = True,
    disable_f16: bool = False,
) -> dict[str, str]:
    """Construye el entorno para whisper-cli.exe con mitigaciones opcionales de drivers AMD."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    if disable_coopmat:
        env["GGML_VK_DISABLE_COOPMAT"] = "1"
        env["GGML_VK_DISABLE_COOPMAT2"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_COOPMAT", None)
        env.pop("GGML_VK_DISABLE_COOPMAT2", None)

    if disable_f16:
        env["GGML_VK_DISABLE_F16"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_F16", None)
    return env


def build_whisper_cpp_command(
    config: WhisperCppConfig,
    wav_path: Path,
    output_prefix: Path,
    language: str | None = "es",
    beam_size: int | None = None,
    initial_prompt: str | None = None,
    condition_on_previous_text: bool = True,
    probe_help: bool = True,
    on_warning: Callable[[str], None] | None = None,
) -> list[str]:
    """Construye el comando CLI para whisper-cli.exe con soporte de -bo, -sns, --vad y -nfa."""
    effective_beam = config.beam_size if beam_size is None else beam_size
    lang_code = "auto" if not language else language.strip()

    def _supports(flag: str) -> bool:
        return (not probe_help) or binary_supports_flag(config.binary_path, flag)

    cmd: list[str] = [
        str(config.binary_path),
        "-m",
        str(config.model_path),
        "-f",
        str(wav_path),
        "-l",
        lang_code,
        "-osrt",
        "-of",
        str(output_prefix),
    ]
    if config.cpu_threads > 0:
        cmd.extend(["-t", str(config.cpu_threads)])
    if effective_beam > 0:
        cmd.extend(["-bs", str(effective_beam)])

    if config.best_of > 0:
        if _supports("-bo"):
            cmd.extend(["-bo", str(config.best_of)])
        elif _supports("--best-of"):
            cmd.extend(["--best-of", str(config.best_of)])

    if config.suppress_nst:
        if _supports("-sns"):
            cmd.append("-sns")
        elif _supports("--suppress-nst"):
            cmd.append("--suppress-nst")

    if config.no_flash_attn:
        if _supports("-nfa"):
            cmd.append("-nfa")
        elif _supports("--no-flash-attn"):
            cmd.append("--no-flash-attn")

    if config.vad_enabled:
        vad_path = config.vad_model_path
        if vad_path is not None and vad_path.is_file():
            if _supports("--vad"):
                cmd.append("--vad")
                if _supports("--vad-model"):
                    cmd.extend(["--vad-model", str(vad_path)])
                elif _supports("-vm"):
                    cmd.extend(["-vm", str(vad_path)])
            elif on_warning is not None:
                on_warning(
                    "El binario whisper-cli.exe actual no soporta '--vad'; "
                    "continuando sin Silero VAD."
                )
        elif on_warning is not None:
            on_warning(
                f"Silero VAD está activado pero no se encontró '{DEFAULT_SILERO_VAD_FILENAME}' "
                "en models/. Ejecutá .\\setup_gpu_vulkan.ps1 para descargarlo; "
                "continuando sin VAD."
            )

    if not condition_on_previous_text:
        if _supports("-mc"):
            cmd.extend(["-mc", "0"])

    cleaned_prompt = initial_prompt.strip() if initial_prompt else ""
    if cleaned_prompt:
        cmd.extend(["--prompt", cleaned_prompt])

    return cmd


def _looks_like_vulkan_crash(returncode: int, output_text: str) -> bool:
    lowered = output_text.lower()
    if returncode < 0 or returncode >= 128 or returncode == 3221225477:
        return True
    return any(hint in lowered for hint in _VULKAN_ERROR_HINTS)


def diagnose_whisper_cpp_failure(returncode: int, output_tail: str) -> str:
    """Genera un mensaje de diagnóstico accionable según el código de salida en Windows."""
    if returncode in STATUS_DLL_NOT_FOUND_CODES:
        return (
            f"whisper-cli.exe falló por DLL faltante (código {returncode} / 0xC0000135 / "
            "STATUS_DLL_NOT_FOUND).\n"
            "Solución en Windows:\n"
            "  1. Instalá Microsoft Visual C++ 2015-2022 Redistributable (x64):\n"
            "     winget install -e --id Microsoft.VCRedist.2015+.x64\n"
            "  2. Verificá que 'ggml-vulkan.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll' "
            "y 'whisper.dll' estén junto a 'whisper-cli.exe' en tools/whisper_cpp/.\n"
            "  3. Verificá que exista C:\\Windows\\System32\\vulkan-1.dll (driver AMD Adrenalin)."
        )

    advice = ""
    if _looks_like_vulkan_crash(returncode, output_tail):
        advice = (
            "\nSugerencia AMD Vulkan: reintentá con --whisper-cpp-no-flash-attn, "
            "--whisper-cpp-disable-coopmat y/o --whisper-cpp-disable-f16 (Forzar FP32), "
            "cerrá overlays de pantalla (ej. FPS Monitor / RivaTuner), probá un modelo "
            "más liviano (small-q5_1) o volvé a CPU con --engine faster-whisper."
        )
    return (
        f"whisper-cli.exe finalizó con código {returncode}.{advice}\n"
        f"Salida reciente:\n{output_tail}"
    )


class WhisperCppTranscriber:
    """Ejecuta whisper-cli.exe (Vulkan) y devuelve el mismo TranscriptionResult que faster-whisper."""

    def __init__(self, config: WhisperCppConfig) -> None:
        self.config = config

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = "es",
        beam_size: int | None = None,
        batch_size: int | None = None,  # noqa: ARG002 (compatibilidad de interfaz)
        vad_filter: bool = True,  # noqa: ARG002
        vad_min_silence_ms: int = 600,  # noqa: ARG002
        vad_speech_pad_ms: int = 200,  # noqa: ARG002
        condition_on_previous_text: bool = True,
        initial_prompt: str | None = None,
        progress_callback: Callable[[float, float], None] | None = None,
        on_output_line: Callable[[str], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe un archivo WAV 16 kHz mono usando whisper-cli.exe."""
        validate_model_language_compatibility(self.config.model_path, language)

        duration = get_wav_duration_seconds(audio_path)
        started = time.perf_counter()

        tmp_dir = Path(tempfile.mkdtemp(prefix="whisper_cpp_"))
        output_prefix = tmp_dir / "out"
        srt_output = tmp_dir / "out.srt"
        cmd = build_whisper_cpp_command(
            config=self.config,
            wav_path=audio_path,
            output_prefix=output_prefix,
            language=language,
            beam_size=beam_size,
            initial_prompt=initial_prompt,
            condition_on_previous_text=condition_on_previous_text,
            probe_help=True,
            on_warning=lambda msg: print(f"    [WARN] {msg}"),
        )
        env = build_whisper_cpp_env(
            disable_coopmat=self.config.disable_coopmat,
            disable_f16=self.config.disable_f16,
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )

        live_segments: list[TranscriptSegment] = []
        raw_lines: list[str] = []
        detected_lang = language or "auto"
        lang_prob = 1.0 if language else 0.0

        try:
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            buffer = ""
            assert proc.stdout is not None
            while True:
                chunk = read_stream_chunk(proc.stdout, 4096)
                if not chunk:
                    break
                buffer += decoder.decode(chunk, final=False)
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.rstrip("\r")
                    raw_lines.append(line)
                    if on_output_line is not None:
                        on_output_line(line)
                    seg = parse_whisper_cpp_line(line)
                    if seg is not None:
                        if seg.text:
                            live_segments.append(seg)
                        if progress_callback is not None:
                            progress_callback(seg.end, duration)
                    elif "auto-detected language:" in line.lower():
                        m = re.search(
                            r"auto-detected language:\s*([a-zA-Z_-]+)\s*\(p\s*=\s*([0-9.]+)\)",
                            line,
                            re.IGNORECASE,
                        )
                        if m:
                            detected_lang = m.group(1).lower()
                            try:
                                lang_prob = float(m.group(2))
                            except ValueError:
                                pass

            tail = buffer + decoder.decode(b"", final=True)
            if tail.strip():
                tail_line = tail.strip()
                raw_lines.append(tail_line)
                if on_output_line is not None:
                    on_output_line(tail_line)
                seg = parse_whisper_cpp_line(tail_line)
                if seg is not None:
                    if seg.text:
                        live_segments.append(seg)
                    if progress_callback is not None:
                        progress_callback(seg.end, duration)

            returncode = proc.wait()
            output_tail = "\n".join(raw_lines[-25:]).strip()
            if returncode != 0:
                raise WhisperCppRuntimeError(
                    diagnose_whisper_cpp_failure(returncode, output_tail)
                )

            segments = live_segments
            if srt_output.is_file() and srt_output.stat().st_size > 0:
                parsed_srt = parse_srt_content(
                    srt_output.read_text(encoding="utf-8", errors="replace")
                )
                if parsed_srt:
                    segments = parsed_srt

            final_duration = duration
            if final_duration <= 0 and segments:
                final_duration = segments[-1].end

            return TranscriptionResult(
                segments=segments,
                language=detected_lang,
                language_probability=lang_prob,
                duration=final_duration,
                elapsed_seconds=time.perf_counter() - started,
            )
        finally:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except (OSError, subprocess.SubprocessError):
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            shutil.rmtree(tmp_dir, ignore_errors=True)
